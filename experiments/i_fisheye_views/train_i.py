"""Plan I: a model that knows the picture is a 180-degree fisheye.

The camera maps zenith angle linearly to radius, so clouds near the horizon are stretched sideways (up to 1.57x) and a
flat network sees them at a different shape than the same cloud overhead. Here the hemisphere is re-rendered as
ordinary perspective photos (virtual pinhole cameras), which is the kind of picture the backbone was pretrained on:
    view 0      the whole fisheye, unchanged      -> how much of the sky is covered, where the sun is
    view 1      camera pointing straight up       -> overhead sky, undistorted
    views 2-5   cameras tilted 55 deg, 4 azimuths -> sky down to the horizon, undistorted, horizon at the bottom
One shared backbone reads all 6 views; the whole-sky feature and the mean of the 5 undistorted features are joined.
Everything else (folds, loss, schedule, EMA, augmentation, CLAHE `prep` block) is the unchanged shared trainer.

Usage: python train_i.py --config cfg.json --data DIR --out DIR --seed 0 [--folds 0] [--smoke]"""

import base64, hashlib, io, json, math, sys, time
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H.parents[1] / "src")]
import numpy as np, pandas as pd, timm, torch, torch.nn as nn
import train as T


def view_grid(n, zen, az, fov):
    """Fisheye disc coordinates (n, n, 2) seen by a pinhole camera looking at zenith angle `zen`, azimuth `az`
    (degrees), with half field of view `fov`. Image bottom points to the horizon, top to the zenith.
    """
    ax = ((np.arange(n) + 0.5) / n * 2 - 1) * np.tan(np.radians(fov))
    u, v = np.meshgrid(ax, ax)
    d = np.stack([u, v, np.ones_like(u)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    t, a = np.radians(zen), np.radians(az)
    Rx = np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return T.vec_to_disc((d @ (Rz @ Rx).T).astype(np.float32))[
        0
    ]  # below the horizon -> radius > 1 -> black


def flat_grid(n):
    ax = ((np.arange(n) + 0.5) / n * 2 - 1).astype(np.float32)
    return np.stack(np.meshgrid(ax, ax), -1)


class ViewNet(nn.Module):
    def __init__(s, c, pretrained=True):
        super().__init__()
        s.c = c
        s.kind = "heal"
        n = s.n = c["view_res"]
        s.swin = c.get("arch") == "swin"
        kw = dict(num_classes=0, pretrained=pretrained, drop_path_rate=c.get("drop_path", 0.0))
        if s.swin:
            kw.update(img_size=n, window_size=c["window"])
        s.backbone = timm.create_model(c["model"], **kw)
        d = s.backbone.num_features
        s.dim = 2 * d
        g = [flat_grid(n)] + [view_grid(n, *v) for v in c["views"]]
        s.V = len(g)
        s.register_buffer("pts", torch.tensor(np.concatenate(g, 0)), persistent=False)
        s.norm = nn.LayerNorm(s.dim)
        s.drop = nn.Dropout(c.get("drop", 0.3))
        s.head = nn.Linear(s.dim, T.NC)
        nn.init.trunc_normal_(s.head.weight, std=0.01)
        nn.init.zeros_(s.head.bias)
        s.fmap = None

    def forward(s, x, feat=False):
        B, n, V = len(x), s.n, s.V
        x = x.reshape(B, 3, V, n, n).transpose(1, 2).reshape(B * V, 3, n, n)
        m = s.backbone.forward_features(x)
        m = m.permute(0, 3, 1, 2) if s.swin else m
        s.fmap = m
        m = m.float().reshape(B, V, *m.shape[1:])
        h = m.shape[-1]
        ax = (torch.arange(h, device=m.device) + 0.5) / h * 2 - 1
        w = (
            (ax[None] ** 2 + ax[:, None] ** 2) < 1
        ).float()  # the fisheye view is pooled inside the circle only
        f = torch.cat([(m[:, 0] * w).sum((2, 3)) / w.sum(), m[:, 1:].mean((1, 3, 4))], 1)
        f = s.norm(f)
        o = s.head(s.drop(f))
        return (o, f) if feat else o


def view(s, i, k):
    """8 test views: azimuth turned in 45-degree steps (a 90-degree step would only swap the tilted cameras), 4 of them mirrored."""
    o = torch.ones(len(i), device=s.dev)
    return s(
        i,
        o * k * math.pi / 4,
        o if k < 4 else -o,
        mix=o * s.prep.get("tta", 0.5) if s.prep and k >= 4 else None,
    )


def push(out, c, seed):
    """Predictions of the newest fold go to the job log first (the Hub limits commits per hour, the log does not), then to the Hub."""
    k = json.load(open(out / "metrics.json"))["folds"][-1]["fold"]
    z = np.load(out / "preds.npz")
    va = np.where(pd.read_csv(DATA / "folds.csv").fold.values == k)[0]
    b = io.BytesIO()
    np.savez_compressed(
        b, oof=z["oof"][va].astype(np.float16), hidden=z["hidden"][-1].astype(np.float16)
    )
    b = b.getvalue()
    t = base64.b64encode(b).decode()
    P = [t[i : i + 3000] for i in range(0, len(t), 3000)]
    for i, p in enumerate(P):
        print(
            f"@@PRED {c['name']} {seed} {k} {i} {len(P)} {hashlib.md5(b).hexdigest()} {p}",
            flush=True,
        )
    print("PRED PRINTED", c["name"], seed, k, flush=True)
    if not c.get("repo"):
        return
    from huggingface_hub import HfApi

    for t in range(3):
        try:
            HfApi().upload_folder(
                folder_path=str(out),
                path_in_repo=f"exp_i/{c['name']}/seed{seed}/fold{k}",
                repo_id=c["repo"],
                commit_message=f"{c['name']} seed{seed} fold{k}",
            )
            print("uploaded", flush=True)
            return
        except Exception as e:
            print("upload retry", t, str(e)[:200], flush=True)
            time.sleep(10 + 10 * t)
    print("upload gave up; predictions are in the log above", flush=True)


if __name__ == "__main__":
    DATA = Path(sys.argv[sys.argv.index("--data") + 1])
    T.build = lambda c, pretrained=True: ViewNet(c, pretrained)
    T.Pipe.view = view
    T.push = push
    T.cams = lambda net, P, va, y, dev, amp, G=48: np.zeros(
        (len(va), G, G), np.float16
    )  # no activation maps for this model
    T.faulthandler.dump_traceback_later = (
        lambda *a, **k: None
    )  # its periodic dump crashed one job (exit 139)
    T.main()
