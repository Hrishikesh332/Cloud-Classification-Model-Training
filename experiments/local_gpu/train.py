"""5-fold fine-tuning of a timm backbone on the cached 448px images. Everything (data + aug) lives on the GPU.

Example: python train.py --model convnext_small.fb_in22k_ft_in1k_384 --img 384 --bs 32 --lr 2e-4 --llrd 0.8 --tag cnx_s384
Saves outputs/oof_<tag>.npy, outputs/test_<tag>.npy (TTA-averaged probabilities), appends to outputs/results.txt
"""

import argparse, math, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from timm.optim import create_optimizer_v2
from timm.utils import ModelEmaV3
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--img", type=int, default=384)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--llrd", type=float, default=0.75)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--dp", type=float, default=0.1)
ap.add_argument("--ema", type=float, default=0.99)
ap.add_argument("--ls", type=float, default=0.1)
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--extra", default="")  # npz with pseudo-labels: idx, label
a = ap.parse_args()

dev = "cuda"
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
os.makedirs("outputs", exist_ok=True)
log = open(f"outputs/log_{a.tag}.txt", "a")


def P(*s):
    msg = " ".join(str(x) for x in s)
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()


P(vars(a))
m = pd.read_csv("folds.csv")
X = torch.from_numpy(np.load("data/cache/img448.npy")).to(dev)  # uint8 N,448,448,3
tr = np.where(m.split == "train")[0]
te = np.where(m.split != "train")[0]
y_all = torch.full((len(m),), -1, dtype=torch.long)
y_all[tr] = torch.from_numpy(m.label.values[tr].astype(np.int64))
fold = m.fold.values
extra_idx = np.array([], dtype=int)
if a.extra:
    z = np.load(a.extra)
    extra_idx = z["idx"]
    y_all[extra_idx] = torch.from_numpy(z["label"].astype(np.int64))
y_all = y_all.to(dev)
NC = 7
cnt = np.bincount(m.label.values[tr].astype(int), minlength=NC)
cw = torch.tensor((1 / np.sqrt(cnt)) / (1 / np.sqrt(cnt)).mean(), dtype=torch.float32, device=dev)


def make_model():
    kw = dict(pretrained=True, num_classes=NC, drop_path_rate=a.dp)
    if "dinov2" in a.model:
        kw["img_size"] = a.img
    return timm.create_model(a.model, **kw).to(dev).to(memory_format=torch.channels_last)


_m = make_model()
mean = torch.tensor(_m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1) * 255
std = torch.tensor(_m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1) * 255
del _m


def prep(idx):
    x = X[idx].permute(0, 3, 1, 2).float()
    if a.img != x.shape[-1]:
        x = F.interpolate(x, size=a.img, mode="bilinear", antialias=True, align_corners=False)
    return x


def augment(x):
    B = x.shape[0]
    ang = torch.rand(B, device=dev) * 2 * math.pi
    sc = 1 / (0.9 + 0.25 * torch.rand(B, device=dev))  # zoom 0.9..1.15
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack(
        [
            torch.stack([cos * flip, -sin, torch.zeros_like(cos)], 1),
            torch.stack([sin * flip, cos, torch.zeros_like(cos)], 1),
        ],
        1,
    )
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def norm(x):
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model, idx):
    model.eval()
    out = []
    for i in range(0, len(idx), a.bs * 2):
        x = norm(prep(idx[i : i + a.bs * 2]))
        p = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(4):
                xr = torch.rot90(x, k, (2, 3))
                p = p + model(xr).float().softmax(1) + model(xr.flip(3)).float().softmax(1)
        out.append((p / 8).cpu())
    return torch.cat(out).numpy()


oof = np.zeros((len(tr), NC), np.float32)
tr_pos = {g: i for i, g in enumerate(tr)}
test_p = np.zeros((len(te), NC), np.float32)
folds = [int(f) for f in a.folds.split(",")]
t0 = time.time()
os.makedirs("outputs/folds", exist_ok=True)
for f in folds:
    ck = f"outputs/folds/{a.tag}_f{f}.npz"
    if os.path.exists(ck):  # resume: this fold finished in an earlier run
        z = np.load(ck)
        oof[[tr_pos[g] for g in tr[fold[tr] == f]]] = z["pv"]
        test_p += z["pt"] / len(folds)
        P(f"fold {f} loaded from {ck}")
        continue
    torch.manual_seed(a.seed * 100 + f)
    np.random.seed(a.seed * 100 + f)
    tri = np.concatenate([tr[fold[tr] != f], extra_idx])
    vai = tr[fold[tr] == f]
    model = make_model()
    ema = ModelEmaV3(model, decay=a.ema, use_warmup=True)
    opt = create_optimizer_v2(model, opt="adamw", lr=a.lr, weight_decay=a.wd, layer_decay=a.llrd)
    for g in opt.param_groups:
        g.setdefault("lr_scale", 1.0)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=a.ls)
    spe = len(tri) // a.bs
    total, warm, step = spe * a.epochs, spe, 0
    yv = y_all[vai].cpu().numpy()
    for ep in range(a.epochs):
        model.train()
        perm = torch.from_numpy(np.random.permutation(tri))
        tl = 0.0
        for b in range(spe):
            idx = perm[b * a.bs : (b + 1) * a.bs]
            s = (
                step / warm
                if step < warm
                else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
            )
            for g in opt.param_groups:
                g["lr"] = a.lr * s * g["lr_scale"]
            x = norm(augment(prep(idx)))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(x).float(), y_all[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model, step=step)
            step += 1
            tl += loss.item()
        if ep >= a.epochs - 4 or ep % 3 == 0:
            pv = predict(ema.module, vai)
            P(
                f"fold {f} ep {ep+1:2d} loss {tl/spe:.4f} val macroF1 {f1_score(yv, pv.argmax(1), average='macro'):.4f} "
                f"acc {(pv.argmax(1) == yv).mean():.4f} t {time.time()-t0:.0f}s"
            )
    oof[[tr_pos[g] for g in vai]] = pv
    pt = predict(ema.module, te)
    test_p += pt / len(folds)
    np.savez(ck, pv=pv, pt=pt)
    del model, ema, opt
    torch.cuda.empty_cache()

y = m.label.values[tr].astype(int)
done = np.isin(fold[tr], folds)
f1 = f1_score(y[done], oof[done].argmax(1), average="macro")
P(
    f"== {a.tag} OOF macro-F1 {f1:.4f} acc {(oof[done].argmax(1) == y[done]).mean():.4f} "
    f"per-class {np.round(f1_score(y[done], oof[done].argmax(1), average=None), 3)} time {time.time()-t0:.0f}s"
)
if len(folds) == 5:
    np.save(f"outputs/oof_{a.tag}.npy", oof)
    np.save(f"outputs/test_{a.tag}.npy", test_p)
    with open("outputs/results.txt", "a") as fh:
        fh.write(f"{a.tag}\t{f1:.4f}\t{vars(a)}\n")
