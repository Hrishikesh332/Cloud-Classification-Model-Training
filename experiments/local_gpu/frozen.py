"""Frozen-backbone features + logistic regression on the fixed folds. Cheap, diverse ensemble members.
Usage: python frozen.py --model <timm name> --img 448 --tag <tag> [--bs 8]
Saves data/cache/emb_<tag>.npy, outputs/oof_<tag>.npy, outputs/test_<tag>.npy
"""

import argparse, os
import numpy as np, pandas as pd, torch, torch.nn.functional as F, timm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--img", type=int, default=448)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--setsize", action="store_true")
a = ap.parse_args()
dev = "cuda"
m = pd.read_csv("folds.csv")
tr = np.where(m.split == "train")[0]
te = np.where(m.split != "train")[0]
y = m.label.values[tr].astype(int)
fold = m.fold.values[tr]
ef = f"data/cache/emb_{a.tag}.npy"
if os.path.exists(ef):
    E = np.load(ef)
else:
    X = np.load("data/cache/img448.npy")
    kw = dict(pretrained=True, num_classes=0)
    if a.setsize:
        kw["img_size"] = a.img
    model = timm.create_model(a.model, **kw).to(dev).eval()
    mean = torch.tensor(model.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(model.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1) * 255
    npt = getattr(model, "num_prefix_tokens", 0)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), a.bs):
            x = torch.from_numpy(X[i : i + a.bs]).to(dev).permute(0, 3, 1, 2).float()
            if a.img != x.shape[-1]:
                x = F.interpolate(x, size=a.img, mode="bilinear", antialias=True)
            x = (x - mean) / std
            f = 0
            for v in (x, x.flip(3), torch.rot90(x, 1, (2, 3)), torch.rot90(x, 2, (2, 3))):
                tok = model.forward_features(v)
                pooled = model.forward_head(tok, pre_logits=True).float()
                if tok.ndim == 3:
                    pooled = torch.cat([pooled, tok[:, npt:].float().mean(1)], 1)
                f = f + pooled
            out.append((f / 4).cpu().numpy())
    E = np.concatenate(out).astype(np.float32)
    np.save(ef, E)
    del model
print(a.tag, "emb", E.shape, flush=True)

best = (-1, None, None)
for C in (0.003, 0.01, 0.03, 0.1):
    oof = np.zeros((len(tr), 7), np.float32)
    for k in range(5):
        clf = make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        )
        clf.fit(E[tr][fold != k], y[fold != k])
        oof[fold == k] = clf.predict_proba(E[tr][fold == k])
    s = f1_score(y, oof.argmax(1), average="macro")
    print(f"C={C} macro-F1 {s:.4f}", flush=True)
    if s > best[0]:
        best = (s, C, oof)
s, C, oof = best
clf = make_pipeline(
    StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
).fit(E[tr], y)
np.save(f"outputs/oof_{a.tag}.npy", oof)
np.save(f"outputs/test_{a.tag}.npy", clf.predict_proba(E[te]).astype(np.float32))
print(f"== {a.tag} best C {C} OOF macro-F1 {s:.4f}")
with open("outputs/results.txt", "a") as fh:
    fh.write(f"{a.tag}\t{s:.4f}\tfrozen {vars(a)}\n")
