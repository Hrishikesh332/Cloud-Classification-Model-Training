"""Builds everything the README shows: final ensemble metrics, and every figure (drawn in src/figures.py).

  python src/readme_assets.py --pack    also rebuilds results/predictions.npz from the raw per-view runs (needs the full run files)
  python src/readme_assets.py           uses results/predictions.npz, so the ensemble numbers can be checked from a plain clone

results/predictions.npz holds, per model, held-out class probabilities on the 1,381 training images (folds.csv order) BEFORE the
class prior is added. A decision is argmax(log p + log class frequency)."""

import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

R = Path(__file__).resolve().parents[1]
PK = R / "results/predictions.npz"
T = R / "results/tables"
CL = ["Clear sky", "Cb / Ns", "Cumulus", "Sc / As", "Stratus", "Cs / Ci", "Ac / Cc"]
fo = pd.read_csv(R / "data/folds.csv")
y, fold, grp = fo.label.values, fo.fold.values, fo.group.values
PR = np.log(np.bincount(y) / len(y))
f1 = lambda a, b: f1_score(a, b, labels=range(7), average="macro", zero_division=0)
sm = lambda z: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(z - z.max(-1, keepdims=True)))


def pack():
    sys.path.insert(0, str(R / "experiments/h_self_training"))
    import blend_h as B, team_h

    team_h.T = R / "experiments/local_gpu"
    M = team_h.add(B.load())
    np.savez_compressed(PK, **{k: sm(v[0]).astype(np.float32) for k, v in M.items()})
    print("packed", len(M), "models")


if "--pack" in sys.argv:
    pack()
Z = np.load(PK)
P = {k: np.log(Z[k] + 1e-7) for k in Z.files}
t = lambda *k: [P["t_" + i] for i in k]
mean = lambda L: np.mean(L, 0)
eff = np.log((2 * np.exp(P["d_effnetv2_m"]) + np.exp(P["f_hires704"])) / 3)
dino = P["a_dinov3_vitl"]
ENS = {  # name: held-out log-probabilities. Equal weight per model group, nothing tuned.
    "EfficientNetV2-M x3 + DINOv3 ViT-L x3": mean([eff, dino]),
    "  + six more models (EVA-02, DINOv2, ConvNeXt-S, 3 frozen)": mean(
        [
            eff,
            dino,
            mean(t("eva02_b448", "dinov2_b448", "cnx_s384", "dino_lr", "fz_dinov2L", "fz_siglip")),
        ]
    ),
    "EffNetV2-M x3 + EVA-02-B + ConvNeXt-S + DINOv2 + SigLIP": mean(
        [eff] + t("eva02_b448_s1", "cnx_s384", "dino_lr", "fz_siglip")
    ),
    "EffNetV2-M x3 + EVA-02-B x2 + ConvNeXt-S + DINOv2": mean(
        [eff] + t("eva02_b448_pl", "eva02_b448_s1", "cnx_s384", "dino_lr")
    ),
    "EVA-02-B + ConvNeXt-S + DINOv2-B/L + SigLIP": mean(
        t("eva02_b448_s1", "cnx_s384", "dino_lr", "fz_siglip", "fz_dinov2L")
    ),
    "EVA-02 Base (best single model)": P["t_eva02_b448_s1"],
    "EfficientNetV2-M, self-trained": P["hs_effm"],
    "EfficientNetV2-M x3": eff,
    "DINOv3 ViT-L x3": dino,
}
ix = [np.where(grp == g)[0] for g in np.unique(grp)]
rng = np.random.default_rng(0)
BS = [np.concatenate([ix[i] for i in rng.integers(0, len(ix), len(ix))]) for _ in range(2000)]


def score(L):
    q = sm(L + PR)
    p = q.argmax(1)
    c, ok = q.max(1), p == y
    b = np.minimum((c * 10).astype(int), 9)
    lo, hi = np.percentile([f1(y[i], p[i]) for i in BS], [2.5, 97.5])
    return dict(
        macro_f1=f1(y, p),
        ci_low=lo,
        ci_high=hi,
        accuracy=ok.mean(),
        balanced_accuracy=balanced_accuracy_score(y, p),
        mcc=matthews_corrcoef(y, p),
        macro_roc_auc=roc_auc_score(y, q / q.sum(1, keepdims=True), multi_class="ovr"),
        ece=sum(
            abs(c[b == i].mean() - ok[b == i].mean()) * (b == i).mean()
            for i in range(10)
            if (b == i).any()
        ),
        fold_sd=np.std([f1(y[fold == k], p[fold == k]) for k in range(5)], ddof=1),
        errors=int((~ok).sum()),
    )


S = pd.DataFrame([dict(model=k.strip(), **score(L)) for k, L in ENS.items()])
S.round(4).to_csv(T / "final_ensembles.csv", index=False)
print(S.round(4).to_string())
best = (ENS["EfficientNetV2-M x3 + DINOv3 ViT-L x3"] + PR).argmax(1)
C = pd.DataFrame({"class": CL, "images": np.bincount(y), "f1": f1_score(y, best, average=None)})
C.round(4).to_csv(T / "final_per_class.csv", index=False)
print(C.round(3).to_string())

singles = {
    **P,
    "baseline_resnet50": np.log(np.load(R / "results/baseline_resnet50_oof.npy") + 1e-9),
}
A = pd.DataFrame([dict(model=k.strip(), **score(L)) for k, L in {**ENS, **singles}.items()])
A.round(4).to_csv(T / "all_models.csv", index=False)

import figures

figures.draw_all(dict(y=y, P=P, ENS=ENS, PR=PR, BS=BS))
