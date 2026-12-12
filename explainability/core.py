"""Models and attribution methods. Every method returns a signed or unsigned map on the same 16x16 cell grid."""

import sys, json
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["Clear sky", "Cb / Ns", "Cumulus", "Sc / As", "Stratus", "Cs / Ci", "Ac / Cc"]
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
R, G = 448, 16
CELL = R // G
_ax = (np.arange(R) + 0.5) / R * 2 - 1
DISC = (_ax[None] ** 2 + _ax[:, None] ** 2) < 1
_ag = (np.arange(G) + 0.5) / G * 2 - 1
CR = np.hypot(_ag[None], _ag[:, None])  # cell radius: 0 = zenith, 1 = horizon
IN = CR < 1  # cells whose centre is inside the sky circle
DT = torch.tensor(DISC, dtype=torch.float32, device=DEV)[None, None]


def load_images(ids, res=R):
    ax = (np.arange(res) + 0.5) / res * 2 - 1
    d = (ax[None] ** 2 + ax[:, None] ** 2) < 1
    return np.stack(
        [
            cv2.cvtColor(
                cv2.resize(
                    cv2.imread(str(ROOT / f"data/skyclass-dataset/images/{i}.png")),
                    (res, res),
                    interpolation=cv2.INTER_AREA,
                ),
                cv2.COLOR_BGR2RGB,
            )
            * d[..., None]
            for i in ids
        ]
    ).astype(np.uint8)


def to_x(u8):
    return torch.as_tensor(np.atleast_1d(u8), device=DEV).permute(0, 3, 1, 2).float() / 255


def cells(m):
    """Any (B,H,W) map -> (B,G,G). Fine maps are averaged per cell, coarse maps are interpolated."""
    t = torch.as_tensor(m).float()[:, None]
    t = F.interpolate(t, (R, R), mode="bilinear", align_corners=False) if t.shape[-1] != R else t
    return F.avg_pool2d(t, CELL)[:, 0].cpu().numpy()


# Models
class ProbeNet(nn.Module):
    """The measured baseline as ONE differentiable network: ResNet50 -> average pool -> standardise -> linear."""

    def __init__(s, coef, mu, sd, bias):
        super().__init__()
        r = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        s.body = nn.Sequential(
            r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4
        )
        W = coef / sd
        t = lambda a: torch.tensor(a, dtype=torch.float32)
        s.W = nn.Parameter(t(W))
        s.b = nn.Parameter(t(bias - W @ mu))
        s.ref = None
        s.register_buffer("m", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        s.register_buffer("s", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        s.eval().requires_grad_(False)

    def features(s, x):
        return s.body((x - s.m) / s.s), None

    def head(s, f, extra=None):
        return f.mean((2, 3)) @ s.W.T + s.b

    def forward(s, x):
        return s.head(*s.features(x))


class TeamNet(nn.Module):
    """Adapter for Plans A, B, C0 and D: loads foldK.safetensors written by src/train.py.
    Input is always a 448 px RGB image in [0,1]; resizing and normalisation happen inside."""

    def __init__(s, config, weights=None, pretrained=True):
        super().__init__()
        sys.path.insert(0, str(ROOT / "src"))
        import train, timm

        c = json.load(open(config))
        assert c["kind"] != "heal", "HealNet works on sphere faces: not supported here yet"
        s.c = c
        s.net = train.build(c, pretrained)
        s.ref = None
        if weights:
            from safetensors.torch import load_file

            sd = load_file(str(weights))
            r = s.net.load_state_dict(sd, strict=False)
            assert not r.unexpected_keys, r.unexpected_keys[:5]
            miss = [k for k in r.missing_keys if "num_batches" not in k]
            assert c.get("lora") or not miss, miss[:5]
        cfg = timm.data.resolve_model_data_config(s.net.backbone)
        s.register_buffer("m", torch.tensor(cfg["mean"])[None, :, None, None])
        s.register_buffer("s", torch.tensor(cfg["std"])[None, :, None, None])
        s.eval().requires_grad_(False)

    def features(s, x):
        return s.net.fmap_of(
            (F.interpolate(x, (s.c["res"],) * 2, mode="bilinear", align_corners=False) - s.m) / s.s
        )

    def head(s, f, extra=None):
        return s.net.head(s.net.norm(s.net.pool(f, extra)))

    def forward(s, x):
        return s.head(*s.features(x))


@torch.no_grad()
def set_reference(net, u8, bs=32):
    """Average training sky: per-position mean feature map (and CLS token), and the mean image."""
    f = e = None
    for a in range(0, len(u8), bs):
        m, c = net.features(to_x(u8[a : a + bs]))
        f = m.sum(0, keepdim=True) if f is None else f + m.sum(0, keepdim=True)
        if c is not None:
            e = c.sum(0, keepdim=True) if e is None else e + c.sum(0, keepdim=True)
    net.ref = (f / len(u8), None if e is None else e / len(u8))
    net.ref_img = to_x(u8.mean(0).astype(np.uint8)[None])


@torch.no_grad()
def logits(net, x, bs=48):
    return torch.cat([net(x[a : a + bs]).float() for a in range(0, len(x), bs)])


# Occluders (x: 1,3,R,R)
def blur(x, s=40):
    k = 4 * (s // 2) * 2 + 1
    g = torch.exp(-(torch.arange(k, device=x.device) - k // 2).float() ** 2 / 2 / s**2)
    g /= g.sum()
    c = x.shape[1]
    f = lambda t, n: F.conv2d(
        F.conv2d(t, g[None, None, None].expand(n, 1, 1, -1), padding=(0, k // 2), groups=n),
        g[None, None, :, None].expand(n, 1, -1, 1),
        padding=(k // 2, 0),
        groups=n,
    )
    return f(x * DT, c) / f(DT, 1).clamp(min=1e-3) * DT


def mean_fill(x):
    return (x * DT).sum((2, 3), keepdim=True) / DT.sum() * DT


# Attribution methods: f(net, x[1,3,R,R], target) -> (G,G)
def _fgrad(net, x, t):
    with torch.no_grad():
        f, e = net.features(x)
    f = f.detach().requires_grad_(True)
    net.head(f, e)[0, t].backward()
    return f.detach(), f.grad


def reference_evidence(net, x, t, steps=16, contrast=None, raw=False):
    """Integrated gradients in the LAST FEATURE MAP, from the average training sky to this sky.
    The cells (plus CLS for a ViT) sum to logit(image) - logit(average sky). With average pooling and a linear head the
    path gradient is constant, so this is the exact split of the score, not an approximation."""
    with torch.no_grad():
        f, e = net.features(x)
    r, re = net.ref
    steps = 1 if isinstance(net, ProbeNet) else steps
    gf = torch.zeros_like(f)
    ge = None if e is None else torch.zeros_like(e)
    for a in (np.arange(steps) + 0.5) / steps:
        p = (r + a * (f - r)).detach().requires_grad_(True)
        q = None if e is None else (re + a * (e - re)).detach().requires_grad_(True)
        o = net.head(p, q)[0]
        (o[t] - (o[contrast] if contrast is not None else 0)).backward()
        gf += p.grad / steps
        if e is not None:
            ge += q.grad / steps
    m = ((f - r) * gf).sum(1)
    return (
        (m[0].cpu().numpy(), 0.0 if e is None else float(((e - re) * ge).sum()))
        if raw
        else cells(m)[0]
    )


def hirescam(net, x, t):
    f, g = _fgrad(net, x, t)
    return cells((f * g).sum(1))[0]


def gradcam(net, x, t):
    f, g = _fgrad(net, x, t)
    return cells((f * g.mean((2, 3), keepdim=True)).sum(1).clamp(min=0))[0]


def layercam(net, x, t):
    f, g = _fgrad(net, x, t)
    return cells((f * g.clamp(min=0)).sum(1).clamp(min=0))[0]


def _igrad(net, x, t):
    x = x.detach().requires_grad_(True)
    net(x)[:, t].sum().backward()
    return x.grad


def saliency(net, x, t):
    return cells((_igrad(net, x, t) * DT).abs().sum(1))[0]


def smoothgrad(net, x, t, n=24, s=0.1):
    g = torch.Generator().manual_seed(0)
    return cells(
        sum(
            (
                _igrad(
                    net, (x + s * torch.randn(8, *x.shape[1:], generator=g).to(x.device)) * DT, t
                )
                ** 2
            ).sum((0, 1), keepdim=True)[0]
            for _ in range(n // 8)
        )
    )[0]


def integrated_gradients(net, x, t, n=32):
    b = net.ref_img
    g = 0
    for a in ((np.arange(n) + 0.5) / n).reshape(-1, 8):
        g = (
            g
            + _igrad(
                net,
                b
                + torch.tensor(a, dtype=torch.float32, device=x.device)[:, None, None, None]
                * (x - b),
                t,
            ).sum(0, keepdim=True)
            / n
        )
    return cells(((x - b) * g).sum(1))[0]


class _Gamma(nn.Module):
    """LRP gamma rule written as a modified gradient (relevance = activation x gradient). Inputs are post-ReLU (>= 0).
    Contributions with the SAME SIGN as the output are favoured, so the denominator can never cross zero.
    """

    def __init__(s, c, g=0.25):
        super().__init__()
        s.c = c
        s.g = g

    def forward(s, a):
        c, g = s.c, s.g
        run = lambda w, b: F.conv2d(a, w, b, c.stride, c.padding, c.dilation, c.groups)
        o = c(a).detach()
        z = torch.where(
            o > 0,
            run(c.weight + g * c.weight.clamp(min=0), c.bias + g * c.bias.clamp(min=0)),
            run(c.weight + g * c.weight.clamp(max=0), c.bias + g * c.bias.clamp(max=0)),
        )
        d = z.detach()
        return z * (o / (d + 1e-6 * torch.where(d >= 0, 1.0, -1.0)))


def lrp(net, x, t):
    """LRP: epsilon on the head, gamma on convolutions, batch-norm fused. Read out at the first conv's output. ResNet only."""
    import copy
    from torch.nn.utils.fusion import fuse_conv_bn_eval as fuse

    if getattr(net, "_lrp", None) is None:
        b = copy.deepcopy(net.body)
        for L in b[4:]:
            for k in L:
                for i in "123":
                    setattr(
                        k, f"conv{i}", _Gamma(fuse(getattr(k, f"conv{i}"), getattr(k, f"bn{i}")))
                    )
                    setattr(k, f"bn{i}", nn.Identity())
                k.relu = nn.ReLU()
                if k.downsample is not None:
                    k.downsample = _Gamma(fuse(k.downsample[0], k.downsample[1]))
        object.__setattr__(net, "_lrp", b)
    b = net._lrp
    with torch.no_grad():
        a = b[:3]((x - net.m) / net.s)
    a = a.clone().requires_grad_(True)
    net.head(b[3:](a))[0, t].backward()
    return cells((a.detach() * a.grad).sum(1))[0]


def occlusion(net, x, t, w=3):
    b = blur(x)
    rc = np.argwhere(IN)
    M = torch.zeros(len(rc), 1, G, G, device=x.device)
    for i, (r, c) in enumerate(rc):
        M[i, 0, max(0, r - w // 2) : r + w // 2 + 1, max(0, c - w // 2) : c + w // 2 + 1] = 1
    base = logits(net, x)[0, t]
    d = []
    for a in range(0, len(M), 48):
        m = F.interpolate(M[a : a + 48], (R, R), mode="nearest")
        d.append(base - logits(net, x * (1 - m) + b * m)[:, t])
    d = torch.cat(d)[:, None, None, None]
    return ((M * d).sum((0, 1)) / M.sum((0, 1)).clamp(min=1)).cpu().numpy()


def rise(net, x, t, n=320, s=8):
    g = torch.Generator().manual_seed(0)
    b = blur(x)
    S = 0
    W = 0
    for _ in range(0, n, 40):
        u = F.interpolate(
            (torch.rand(40, 1, s + 1, s + 1, generator=g) < 0.5).float().to(x.device),
            (R + R // s,) * 2,
            mode="bilinear",
            align_corners=False,
        )
        i, j = torch.randint(0, R // s, (2,), generator=g).tolist()
        m = u[:, :, i : i + R, j : j + R]
        p = logits(net, x * m + b * (1 - m)).softmax(1)[:, t][:, None, None, None]
        S = S + (p * m).sum(0)
        W = W + m.sum(0)
    return cells(S / W)[0]


def _regions():
    """29 roughly equal-area sky regions: zenith cap + rings of 6, 10 and 12 sectors."""
    X, Y = np.meshgrid(_ax, _ax)
    r = np.hypot(X, Y)
    ph = (np.arctan2(X, -Y) / 2 / np.pi) % 1
    L = np.zeros((R, R), int) - 1
    n = 0
    e = np.sqrt(np.array([0, 1, 7, 17, 29]) / 29)
    for k, (a, b) in enumerate(zip(e, e[1:])):
        q = [1, 6, 10, 12][k]
        o = (r >= a) & (r < b)
        L[o] = n + (ph[o] * q).astype(int)
        n += q
    return L, n


REG, NREG = _regions()


def polar_shap(net, x, t, n=320, raw=False):
    """KernelSHAP over 29 sky regions, paired sampling, absent region = blurred sky."""
    rng = np.random.default_rng(0)
    b = blur(x)
    k = np.arange(1, NREG)
    p = (NREG - 1) / (k * (NREG - k))
    p /= p.sum()
    Z = np.zeros((n, NREG), np.float32)
    for i in range(0, n, 2):
        Z[i, rng.permutation(NREG)[: rng.choice(k, p=p)]] = 1
        Z[i + 1] = 1 - Z[i]
    L = torch.tensor(np.maximum(REG, 0), device=x.device)
    v = []
    for a in range(0, n, 40):
        m = torch.tensor(Z[a : a + 40], device=x.device)[:, L][:, None]
        v.append(logits(net, x * m + b * (1 - m))[:, t])
    v = torch.cat(v).cpu().numpy()
    v0, v1 = float(logits(net, b)[0, t]), float(logits(net, x)[0, t])
    A = Z[:, :-1] - Z[:, -1:]
    y = v - v0 - Z[:, -1] * (v1 - v0)
    w = np.linalg.lstsq(A, y, rcond=None)[0]
    w = np.append(w, v1 - v0 - w.sum())
    if raw:
        return w
    area = np.bincount(REG[REG >= 0], minlength=NREG)
    return cells(np.where(REG >= 0, (w / area)[REG], 0)[None])[0]


def random_map(net, x, t):
    return np.random.default_rng(int(float(x.sum()) * 10) % 2**31).random((G, G))


def centre_first(net, x, t):
    return 1 - CR


METHODS = {
    "Reference evidence": reference_evidence,
    "Polar SHAP": polar_shap,
    "LRP (gamma)": lrp,
    "Occlusion": occlusion,
    "RISE": rise,
    "HiResCAM": hirescam,
    "Grad-CAM": gradcam,
    "LayerCAM": layercam,
    "Integrated gradients": integrated_gradients,
    "SmoothGrad²": smoothgrad,
    "Saliency": saliency,
    "Centre first (control)": centre_first,
    "Random (control)": random_map,
}


# Out-of-fold baseline
def fit_probe(C=0.01):
    """Fits (once, then cached) the five logistic-regression heads on folds.csv. Returns table, images, nets, OOF logits."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    fo = pd.read_csv(ROOT / "data/folds.csv")
    U = load_images(fo.image_id)
    y, k = fo.label.values, fo.fold.values
    cache = Path(__file__).parent / "results/probe.npz"
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        z = ProbeNet(np.zeros((7, 2048)), np.zeros(2048), np.ones(2048), np.zeros(7)).to(DEV)
        Fe = []
        with torch.no_grad():
            for a in range(0, len(U), 32):
                Fe.append(z.features(to_x(U[a : a + 32]))[0].mean((2, 3)).cpu())
        Fe = torch.cat(Fe).numpy()
        P = {n: [] for n in ("coef", "mu", "sd", "bias")}
        with threadpool_limits(4):
            for j in range(5):
                sc = StandardScaler().fit(Fe[k != j])
                m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Fe[k != j]), y[k != j])
                for n, v in zip(P, (m.coef_, sc.mean_, sc.scale_, m.intercept_)):
                    P[n].append(v)
        oof = np.stack(
            [
                (Fe[i] - P["mu"][k[i]]) / P["sd"][k[i]] @ P["coef"][k[i]].T + P["bias"][k[i]]
                for i in range(len(y))
            ]
        )
        np.savez(cache, oof=oof, **{n: np.stack(v) for n, v in P.items()})
    z = np.load(cache)
    nets = [ProbeNet(*(z[n][j] for n in ("coef", "mu", "sd", "bias"))).to(DEV) for j in range(5)]
    for n in nets[1:]:
        n.body = nets[0].body
    return fo, U, nets, z["oof"]
