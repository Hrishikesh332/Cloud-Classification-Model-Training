"""Shared trainer for every plan. Usage: python train.py --config cfg.json --data DIR --out DIR --seed 0
Protocol: fixed schedule, EMA weights of the LAST epoch are scored (no best-epoch picking on the validation fold)."""

import argparse, faulthandler, json, math, os, time, warnings
from pathlib import Path
import cv2, numpy as np, pandas as pd, timm, timm.data, timm.optim, torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")
NC = 7
mf1 = lambda y, p: f1_score(y, p, labels=range(NC), average="macro", zero_division=0)


# HEALPix geometry
def healpix_faces(nside=256, faces=range(8)):
    """Unit vectors (n_faces, nside, nside, 3) of HEALPix pixel centres, indexed [face, y, x] (nested face grid)."""
    jrll = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])
    jpll = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7])
    y, x = np.mgrid[:nside, :nside]
    out = []
    for f in faces:
        jr = jrll[f] * nside - x - y - 1
        north, south = jr < nside, jr > 3 * nside
        nr = np.where(north, jr, np.where(south, 4 * nside - jr, nside))
        z = np.where(
            north,
            1 - nr**2 / (3 * nside**2),
            np.where(south, nr**2 / (3 * nside**2) - 1, (2 * nside - jr) * 2 / (3 * nside)),
        )
        ks = np.where(north | south, 0, (jr - nside) & 1)
        jp = (jpll[f] * nr + x - y + 1 + ks) // 2
        jp = np.where(jp > 4 * nside, jp - 4 * nside, np.where(jp < 1, jp + 4 * nside, jp))
        phi = (jp - (ks + 1) * 0.5) * (np.pi / 2 / nr)
        s = np.sqrt(np.maximum(0, 1 - z**2))
        out.append(np.stack([s * np.cos(phi), s * np.sin(phi), z], -1))
    return np.stack(out).astype(np.float32)


def vec_to_disc(v):
    """Equidistant fisheye: radius proportional to zenith angle, horizon at radius 1. Returns normalised (x, y)."""
    th = np.arccos(np.clip(v[..., 2], -1, 1))
    r = th / (np.pi / 2)
    ph = np.arctan2(v[..., 1], v[..., 0])
    return np.stack([r * np.sin(ph), -r * np.cos(ph)], -1).astype(np.float32), th


# Models
class LoRA(nn.Module):
    def __init__(s, base, r=16, alpha=32, drop=0.1):
        super().__init__()
        s.base = base
        s.drop = nn.Dropout(drop)
        s.k = alpha / r
        s.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(r))
        s.B = nn.Parameter(torch.zeros(base.out_features, r))

    @property
    def weight(s):
        return s.base.weight

    @property
    def bias(s):
        return s.base.bias

    def forward(s, x):
        return s.base(x) + F.linear(F.linear(s.drop(x), s.A), s.B) * s.k


class FlatNet(nn.Module):
    def __init__(s, c, pretrained=True):
        super().__init__()
        s.c = c
        s.kind = c["kind"]
        kw = dict(num_classes=0, pretrained=pretrained, drop_path_rate=c.get("drop_path", 0.0))
        if s.kind in ("vit", "swin"):
            kw["img_size"] = c["res"]
        s.backbone = timm.create_model(c["model"], **kw)
        d = s.backbone.num_features
        s.dim = d * 2 if s.kind == "vit" else d
        if c.get("lora"):
            for p in s.backbone.parameters():
                p.requires_grad_(False)
            n = 0
            for b in s.backbone.blocks:
                for k in ("qkv", "proj"):
                    setattr(b.attn, k, LoRA(getattr(b.attn, k), c["lora"]))
                    n += 1
            print("LoRA layers", n)
        s.p = nn.Parameter(torch.tensor(3.0)) if c.get("gem") else None
        s.norm = nn.LayerNorm(s.dim)
        s.drop = nn.Dropout(c.get("drop", 0.3))
        s.head = nn.Linear(s.dim, NC)
        nn.init.trunc_normal_(s.head.weight, std=0.01)
        nn.init.zeros_(s.head.bias)
        s.fmap = None

    def fmap_of(s, x):
        t = s.backbone.forward_features(x)
        cls = None
        if s.kind == "vit":
            k = s.backbone.num_prefix_tokens
            cls = t[:, 0]
            t = t[:, k:]
            g = int(t.shape[1] ** 0.5)
            t = t.transpose(1, 2).reshape(len(t), -1, g, g)
        elif s.kind == "swin":
            t = t.permute(0, 3, 1, 2)
        return t, cls

    def pool(s, m, cls):
        h = m.shape[-1]
        ax = (torch.arange(h, device=m.device) + 0.5) / h * 2 - 1
        w = ((ax[None] ** 2 + ax[:, None] ** 2) < 1).to(m.dtype)[None, None]
        if s.p is not None:
            f = ((m.float().clamp(min=1e-6) ** s.p) * w).sum((2, 3)).div(w.sum()) ** (1 / s.p)
        else:
            f = (m.float() * w).sum((2, 3)) / w.sum()
        return torch.cat([cls.float(), f], 1) if cls is not None else f

    def forward(s, x, feat=False):
        m, cls = s.fmap_of(x)
        s.fmap = m
        if m.requires_grad and not s.training:
            m.retain_grad()
        f = s.norm(s.pool(m, cls))
        o = s.head(s.drop(f))
        return (o, f) if feat else o


class HealNet(nn.Module):
    """HEAL-SWIN idea with transferable weights: pretrained SwinV2 runs on the 8 HEALPix base faces that cover the
    upper hemisphere; a transformer layer with spherical position encoding then joins the faces."""

    def __init__(s, c, pretrained=True):
        super().__init__()
        s.c = c
        s.kind = "heal"
        n = c["nside"]
        s.backbone = timm.create_model(
            c["model"], pretrained=pretrained, num_classes=0, drop_path_rate=c.get("drop_path", 0.1)
        )
        d = s.dim = s.backbone.num_features
        v = healpix_faces(n)
        pts, th = vec_to_disc(v)
        g = n // 32
        s.register_buffer("pts", torch.tensor(pts).reshape(8 * n, n, 2), persistent=False)
        vt = v.reshape(8, g, 32, g, 32, 3).mean((2, 4))
        vt /= np.linalg.norm(vt, axis=-1, keepdims=True)
        s.register_buffer("tok", torch.tensor(vt).reshape(-1, 3), persistent=False)
        s.register_buffer(
            "ok",
            torch.tensor((th <= np.pi / 2).reshape(8, g, 32, g, 32).mean((2, 4)) > 0.25).reshape(
                -1
            ),
            persistent=False,
        )
        s.pos = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        s.face = nn.Parameter(torch.zeros(8, 1, d))
        s.mix = nn.TransformerEncoderLayer(
            d, 12, d * 2, 0.1, "gelu", batch_first=True, norm_first=True
        )
        s.att = nn.Linear(d, 1)
        s.norm = nn.LayerNorm(d)
        s.drop = nn.Dropout(c.get("drop", 0.3))
        s.head = nn.Linear(d, NC)
        s.fmap = None

    def forward(s, x, feat=False):
        B, n = len(x), s.c["nside"]
        x = x.reshape(B, 3, 8, n, n).transpose(1, 2).reshape(-1, 3, n, n)
        m = s.backbone.forward_features(x).permute(0, 3, 1, 2)
        s.fmap = m
        if m.requires_grad and not s.training:
            m.retain_grad()
        t = m.flatten(2).transpose(1, 2).reshape(B, 8, -1, m.shape[1]) + s.face
        t = t.reshape(B, -1, m.shape[1]) + s.pos(s.tok)
        bad = (~s.ok)[None].expand(B, -1)
        t = s.mix(t, src_key_padding_mask=bad).float()
        a = s.att(t).squeeze(-1).masked_fill(bad, -1e4).softmax(1)
        f = s.norm((t * a[..., None]).sum(1))
        o = s.head(s.drop(f))
        return (o, f) if feat else o


def build(c, pretrained=True):
    return (HealNet if c["kind"] == "heal" else FlatNet)(c, pretrained)


# GPU input pipeline
class Pipe:
    def __init__(s, data, paths, c, net, dev):
        r = 769 if c["kind"] == "heal" else c["res"]
        rd = lambda p: cv2.resize(
            cv2.cvtColor(cv2.imread(str(data / p)), cv2.COLOR_BGR2RGB),
            (r, r),
            interpolation=cv2.INTER_AREA,
        )
        with ThreadPoolExecutor(12) as ex:
            s.x = (
                torch.from_numpy(np.stack(list(ex.map(rd, paths))))
                .permute(0, 3, 1, 2)
                .contiguous()
                .to(dev)
            )
        s.prep = c.get("prep")
        s.xc = None
        if s.prep:
            import preprocess as pp

            s.pp = pp
            s.mask = torch.tensor(pp.circle(r, s.prep.get("rim", 1.0)), device=dev)[
                None, None
            ].float()
            with ThreadPoolExecutor(12) as ex:
                s.xc = (
                    torch.from_numpy(
                        np.stack(
                            list(
                                ex.map(
                                    lambda p: pp.clahe_rgb(
                                        rd(p), s.prep.get("clip", 2.0), s.prep.get("tiles", 8)
                                    ),
                                    paths,
                                )
                            )
                        )
                    )
                    .permute(0, 3, 1, 2)
                    .contiguous()
                    .to(dev)
                )
            print("prep", s.prep)
        cfg = timm.data.resolve_model_data_config(net.backbone)
        s.mu = torch.tensor(cfg["mean"], device=dev)[None, :, None, None]
        s.sd = torch.tensor(cfg["std"], device=dev)[None, :, None, None]
        print("images", tuple(s.x.shape), "norm", cfg["mean"], cfg["std"])
        s.dev = dev
        if c["kind"] == "heal":
            s.grid = net.pts.clone()
        else:
            ax = (torch.arange(r, device=dev) + 0.5) / r * 2 - 1
            s.grid = torch.stack(torch.meshgrid(ax, ax, indexing="xy"), -1)

    def __call__(s, i, ang, flip, scale=None, jitter=False, mix=None):
        x = s.x[i].float() / 255
        B = len(x)
        if s.prep:
            if mix is not None:
                x = torch.lerp(x, s.xc[i].float() / 255, mix[:, None, None, None])
            x = x * s.mask
        z = torch.ones(B, device=s.dev) if scale is None else 1 / scale
        c, n = torch.cos(ang) * z, torch.sin(ang) * z
        R = torch.stack([torch.stack([c * flip, -n], -1), torch.stack([n * flip, c], -1)], 1)
        g = torch.einsum("hwk,bjk->bhwj", s.grid, R)
        x = F.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=False)
        if jitter:
            u = lambda: 1 + (torch.rand(B, 1, 1, 1, device=s.dev) * 2 - 1) * 0.15
            on = (x.sum(1, keepdim=True) > 0).float()
            m = (x * on).sum((1, 2, 3), keepdim=True) / (on.sum((1, 2, 3), keepdim=True) * 3 + 1)
            x = (((x - m) * u() + m) * u()).clamp(0, 1) * on
            if s.prep:
                x = s.pp.colour(x, on, s.prep.get("gamma", 0.0), s.prep.get("sat", 0.0))
        return (x - s.mu) / s.sd

    def train(s, i):
        B = len(i)
        r = lambda: torch.rand(B, device=s.dev)
        return s(
            i,
            r() * 2 * math.pi,
            (r() > 0.5).float() * 2 - 1,
            0.92 + 0.16 * r(),
            True,
            r() * (r() < s.prep.get("p_clahe", 0.5)) if s.prep else None,
        )

    def view(s, i, k):
        o = torch.ones(len(i), device=s.dev)
        return s(
            i,
            o * (k % 4) * math.pi / 2,
            o if k < 4 else -o,
            mix=o * s.prep.get("tta", 0.5) if s.prep and k >= 4 else None,
        )


def groups(net, c):
    wd = c.get("wd", 0.05)
    seen = set()
    G = []
    if c.get("layer_decay"):
        for g in timm.optim.param_groups_layer_decay(
            net.backbone, wd, layer_decay=c["layer_decay"]
        ):
            ps = [p for p in g["params"] if p.requires_grad]
            if ps:
                G.append(
                    dict(
                        params=ps,
                        weight_decay=g["weight_decay"],
                        base=c["lr"] * g.get("lr_scale", 1),
                        bb=True,
                    )
                )
                seen |= {id(p) for p in ps}
    for n, p in net.named_parameters():
        if p.requires_grad and id(p) not in seen:
            bb = n.startswith("backbone")
            G.append(
                dict(
                    params=[p],
                    weight_decay=0 if p.ndim < 2 else wd,
                    base=c["lr"] if bb else c["head_lr"],
                    bb=bb,
                )
            )
    return G


def fit(c, P, y, tr, va, hid, dev, seed, tag, limit=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build(c, not c.get("no_pretrained")).to(dev)
    P_ = P or Pipe(c["_data"], c["_paths"], c, net, dev)
    prior = torch.tensor(
        np.log(np.maximum(np.bincount(y[tr], minlength=NC), 1) / len(tr)),
        dtype=torch.float32,
        device=dev,
    )
    opt = torch.optim.AdamW(groups(net, c), lr=1e-3)
    bs = c["batch"]
    spe = len(tr) // bs
    E = c["epochs"]
    he = c.get("head_epochs", 0)
    tot = E * spe
    tp = [p for p in net.parameters() if p.requires_grad]
    ema = [p.detach().clone() for p in tp]
    amp = lambda: torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda")
    Y = torch.tensor(y, device=dev)
    hist = []
    st = 0
    print(
        tag,
        "trainable M",
        round(sum(p.numel() for p in tp) / 1e6, 2),
        "total M",
        round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
        flush=True,
    )

    def swap():
        for p, e in zip(tp, ema):
            t = p.data.clone()
            p.data.copy_(e)
            e.copy_(t)

    @torch.no_grad()
    def infer(idx, views, feats=False):
        net.eval()
        O = []
        Fe = []
        for k in views:
            o = []
            fe = []
            for a in range(0, len(idx), bs * 2):
                with amp():
                    l, f = net(P_.view(torch.as_tensor(idx[a : a + bs * 2], device=dev), k), True)
                o.append(l.float().cpu())
                fe.append(f.float().cpu())
            O.append(torch.cat(o))
            Fe.append(torch.cat(fe))
        O = torch.stack(O, 1).numpy()
        return (O, torch.stack(Fe).mean(0).numpy()) if feats else O

    for ep in range(E):
        t0 = time.time()
        net.train()
        if c.get("freeze_bn"):
            for m in net.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        perm = np.random.permutation(tr)[: spe * bs]
        L = []
        H = []
        GN = []
        for b in range(spe):
            e = st / spe
            warm = min(1, (st + 1) / spe)
            cos = 0.5 * (1 + math.cos(math.pi * st / tot))
            bw = 0 if e < he else min(1, (e - he + 1 / spe) / 1)
            for g in opt.param_groups:
                g["lr"] = g["base"] * cos * (bw if g["bb"] else warm)
            i = torch.as_tensor(perm[b * bs : (b + 1) * bs], device=dev)
            x = P_.train(i)
            t = Y[i]
            lam = float(np.random.beta(c["mixup"], c["mixup"])) if c.get("mixup") else 1.0
            q = torch.randperm(len(i), device=dev)
            x = lam * x + (1 - lam) * x[q]
            with amp():
                o = net(x)
            o = o.float()
            a = o + prior * c.get("tau", 1.0)
            ce = lambda t: F.cross_entropy(a, t, label_smoothing=c.get("smooth", 0.1))
            l = lam * ce(t) + (1 - lam) * ce(t[q])
            opt.zero_grad(set_to_none=True)
            l.backward()
            gn = nn.utils.clip_grad_norm_(tp, 1.0)
            opt.step()
            st += 1
            d = min(0.99, (1 + st) / (10 + st))
            torch._foreach_mul_(ema, d)
            torch._foreach_add_(ema, [p.detach() for p in tp], alpha=1 - d)
            L.append(l.detach())
            H.append((o.argmax(1) == (t if lam >= 0.5 else t[q])).float().mean())
            GN.append(gn.detach())
        rec = dict(
            epoch=ep + 1,
            train_loss=float(torch.stack(L).mean()),
            train_acc=float(torch.stack(H).mean()),
            grad_norm=float(torch.stack(GN).mean()),
            lr_head=max(g["lr"] for g in opt.param_groups if not g["bb"]),
            lr_backbone=max([g["lr"] for g in opt.param_groups if g["bb"]] or [0]),
        )
        if len(va):
            swap()
            v = infer(va, [0])[:, 0]
            swap()
            pr = v.argmax(1)
            rec.update(
                val_loss=float(F.cross_entropy(torch.tensor(v) + prior.cpu(), torch.tensor(y[va]))),
                val_acc=accuracy_score(y[va], pr),
                val_macro_f1=mf1(y[va], pr),
            )
        rec["sec"] = time.time() - t0
        hist.append(rec)
        print(
            tag, {k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True
        )
        if not np.isfinite(rec["train_loss"]):
            raise RuntimeError("loss is not finite")
    swap()
    views = range(8)
    R = dict(hist=hist)
    print(tag, "training done, predicting", flush=True)
    R["hid"], R["hid_feat"] = infer(hid, views, True)
    print(tag, "hidden done", flush=True)
    if len(va):
        R["val"], R["val_feat"] = infer(va, views, True)
        print(tag, "val done", flush=True)
        R["cam"] = cams(net, P_, va, y, dev, amp)
        print(tag, "cams done", flush=True)
    R["state"] = {
        n: p.detach().half().cpu().contiguous()
        for n, p in net.state_dict().items()
        if p.is_floating_point()
        and (not c.get("lora") or ".A" in n or ".B" in n or not n.startswith("backbone"))
    }
    del net, opt, ema, tp
    return R, P_


def cams(net, P, va, y, dev, amp, G=48):
    """Class activation map of the predicted class, resampled to a G x G grid over the sky disc."""
    net.eval()
    out = []
    ax = (np.arange(G) + 0.5) / G * 2 - 1
    X, Yy = np.meshgrid(ax, ax)
    r = np.hypot(X, Yy)
    if net.kind == "heal":
        ph = np.arctan2(X, -Yy)
        th = r * np.pi / 2
        v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(
            -1, 3
        )
        near = (v @ net.tok.cpu().numpy().T).argmax(1)
    for a in range(0, len(va), 8):
        i = torch.as_tensor(va[a : a + 8], device=dev)
        x = P.view(i, 0).requires_grad_(True)
        with torch.enable_grad(), amp():
            o = net(x)
        o = o.float()
        o.gather(1, o.argmax(1, keepdim=True)).sum().backward()
        m, g = net.fmap.detach().float(), net.fmap.grad.float()
        if net.kind == "heal":
            B = len(i)
            w = g.reshape(B, 8, *g.shape[1:]).mean((1, 3, 4), keepdim=True)
            c = (
                (m.reshape(B, 8, *m.shape[1:]) * w)
                .sum(2)
                .clamp(min=0)
                .reshape(B, -1)
                .cpu()
                .numpy()[:, near]
                .reshape(B, G, G)
            )
        else:
            c = (
                F.interpolate(
                    (m * g.mean((2, 3), keepdim=True)).sum(1, keepdim=True).clamp(min=0),
                    (G, G),
                    mode="bilinear",
                )[:, 0]
                .cpu()
                .numpy()
            )
        out.append(c * (r < 1))
        net.zero_grad(set_to_none=True)
    return np.concatenate(out).astype(np.float16)


def probe(c, P, y, fold, n, dev):
    """Linear probe on the untouched pretrained backbone (no fine-tuning)."""
    net = build(dict(c, lora=None), not c.get("no_pretrained")).to(dev).eval()
    Fe = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
        for a in range(0, n, 32):
            m, cls = net.fmap_of(P.view(torch.arange(a, min(n, a + 32), device=dev), 0))
            Fe.append(FlatNet.pool(net, m, cls).float().cpu())
    return torch.cat(Fe).numpy()


def push(out, c, seed):
    if not c.get("repo"):
        return
    from huggingface_hub import HfApi

    for t in range(6):
        try:
            HfApi().upload_folder(
                folder_path=str(out),
                path_in_repo=f"runs/{c['name']}/seed{seed}",
                repo_id=c["repo"],
                commit_message=f"{c['name']} seed{seed}",
            )
            return
        except Exception as e:
            print("upload retry", t, str(e)[:200], flush=True)
            time.sleep(5 + 7 * t)
    raise RuntimeError("upload failed")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config")
    a.add_argument("--data")
    a.add_argument("--out")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--folds", default="0,1,2,3,4")
    a.add_argument("--smoke", action="store_true")
    a = a.parse_args()
    faulthandler.dump_traceback_later(240, repeat=True)
    torch.set_num_threads(8)
    c = json.load(open(a.config))
    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "mps"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        print(torch.cuda.get_device_name())
    man = pd.read_csv(data / "skyclass-dataset/manifest.csv")
    fo = pd.read_csv(data / "folds.csv")
    sub = pd.read_csv(data / "sample_submission.csv")
    path = dict(zip(man.image_id, man.path))
    ids = list(fo.image_id) + list(sub.image_id)
    N = len(fo)
    y = fo.label.values
    fold = fo.fold.values
    hid = np.arange(N, len(ids))
    c["_data"], c["_paths"] = data / "skyclass-dataset", [path[i] for i in ids]
    if a.smoke:
        c.update(
            epochs=2,
            batch=4,
            head_epochs=min(1, c.get("head_epochs", 0)),
            no_pretrained=not c.get("smoke_pretrained"),
        )
        hid = hid[:6]
    P = None
    t0 = time.time()
    oof = np.full((N, 8, NC), np.nan, np.float32)
    H = []
    hist = []
    feat = None
    cam = np.zeros((N, 48, 48), np.float16)
    per = []
    for k in map(int, a.folds.split(",")):
        tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
        if a.smoke:
            tr, va = np.random.default_rng(0).permutation(tr)[:16], va[:9]
        R, P = fit(c, P, y, tr, va, hid, dev, a.seed * 100 + k, f"[{c['name']} s{a.seed} f{k}]")
        if k == 0 and a.seed == 0 and c["kind"] != "heal" and not a.smoke:
            Fe = probe(c, P, y, fold, N, dev)
            np.savez(out / "probe.npz", feat=Fe.astype(np.float16))
            print("probe features saved (classifier is fitted in analyse.py)", flush=True)
        oof[va] = R["val"]
        H.append(R["hid"])
        cam[va] = R["cam"]
        if feat is None:
            feat = np.zeros((N, R["val_feat"].shape[1]), np.float16)
        feat[va] = R["val_feat"]
        hist += [dict(r, fold=k, seed=a.seed) for r in R["hist"]]
        p = R["val"].mean(1).argmax(1)
        pr = np.log(np.bincount(y[tr], minlength=NC).clip(1) / len(tr)) * c.get("tau", 1.0)
        e = np.exp(R["val"] - R["val"].max(-1, keepdims=True))
        pc = (np.log((e / e.sum(-1, keepdims=True)).mean(1) + 1e-7) + pr).argmax(
            1
        )  # class frequencies added back, as at submission time
        per.append(
            dict(
                fold=k,
                macro_f1=mf1(y[va], p),
                acc=accuracy_score(y[va], p),
                macro_f1_corrected=mf1(y[va], pc),
                acc_corrected=accuracy_score(y[va], pc),
            )
        )
        print(
            "FOLD DONE",
            c["name"],
            "seed",
            a.seed,
            per[-1],
            "elapsed min",
            round((time.time() - t0) / 60, 1),
            flush=True,
        )
        from safetensors.torch import save_file

        save_file(R["state"], str(out / f"fold{k}.safetensors"))
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        d = ~np.isnan(oof[:, 0, 0])
        q = oof[d].mean(1).argmax(1)
        np.savez_compressed(out / "preds.npz", oof=oof, hidden=np.stack(H), feat=feat, cam=cam)
        json.dump(
            dict(
                config={k: v for k, v in c.items() if k[0] != "_"},
                seed=a.seed,
                folds=per,
                oof_macro_f1=mf1(y[d], q),
                oof_acc=accuracy_score(y[d], q),
                minutes=(time.time() - t0) / 60,
                gpu=torch.cuda.get_device_name() if dev == "cuda" else dev,
            ),
            open(out / "metrics.json", "w"),
            indent=1,
        )
        if not a.smoke:
            push(out, c, a.seed)
        if dev == "cuda":
            torch.cuda.empty_cache()
            print("peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))
    print(
        "RUN DONE",
        c["name"],
        "seed",
        a.seed,
        "OOF macroF1",
        round(mf1(y[d], q), 4),
        "acc",
        round(accuracy_score(y[d], q), 4),
        flush=True,
    )


if __name__ == "__main__":
    main()
