"""Build the teacher for Plan H: an equal blend of finished 5-fold runs, with the class prior added once (natural posterior).
oof[i] comes only from models that never saw image i, so it can stand in for a pseudo-label in the cross-validation test.
hid_fold[k] labels the hidden images with ONLY the models that held out fold k. train_h.py --mode cv uses it for fold k, so no
label of fold k can reach the student through the hidden pseudo-labels (hid, the average of all 5 fold models, would leak).
Usage: python experiments/h_self_training/make_teacher.py <out.npz> <run> <run> ...   (run = runs/d_effnetv2_m or exp_f/f_tau0; seeds are averaged first)"""

import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[2]
fo = pd.read_csv(R / "data/folds.csv")
y, fold = fo.label.values, fo.fold.values
NC = 7
PR = np.log(np.bincount(y, minlength=NC) / len(y))
f = lambda a, b: f1_score(a, b, labels=range(NC), average="macro", zero_division=0)


def sm(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def member(run):
    O, H, HF = [], [], []
    for p in sorted((R / "experiments/h_self_training/hub" / run).glob("seed*/preds.npz")):
        z = np.load(p)
        if np.isnan(z["oof"]).any() or len(z["hidden"]) < 5:
            print("  skip unfinished", p)
            continue
        O.append(sm(z["oof"]).mean(1))
        h = sm(z["hidden"]).mean(2)
        H.append(h.mean(0))
        HF.append(h)
    assert O, "no finished seed for " + run
    return (
        np.log(np.mean(O, 0) + 1e-7),
        np.log(np.mean(H, 0) + 1e-7),
        len(O),
        np.log(np.mean(HF, 0) + 1e-7),
    )


def blend(runs):
    M = [member(r) for r in runs]
    o = sm(np.mean([m[0] for m in M], 0) + PR)
    h = sm(np.mean([m[1] for m in M], 0) + PR)
    return o, h, M, sm(np.mean([m[3] for m in M], 0) + PR)


if __name__ == "__main__":
    out, runs = sys.argv[1], sys.argv[2:]
    o, h, M, hf = blend(runs)
    for r, m in zip(runs, M):
        print(f"{r:28s} seeds {m[2]}  F1 {f(y, (m[0] + PR).argmax(1)):.4f}")
    p = o.argmax(1)
    print(
        f"TEACHER of {len(runs)}: F1 {f(y, p):.4f} acc {(p == y).mean():.4f} per fold",
        [round(f(y[fold == k], p[fold == k]), 3) for k in range(5)],
        "| hidden class counts",
        np.bincount(h.argmax(1), minlength=NC),
        "mean max prob",
        round(float(h.max(1).mean()), 3),
    )
    if out != "-":
        np.savez_compressed(
            out,
            oof=o.astype(np.float32),
            hid=h.astype(np.float32),
            hid_fold=hf.astype(np.float32),
            runs=np.array(runs),
        )
        print(
            "hid_fold vs hid: images whose pseudo-label changes, per fold",
            [(int((hf[k].argmax(1) != h.argmax(1)).sum())) for k in range(5)],
            "mean |prob diff|",
            round(float(np.abs(hf - h[None]).mean() * NC / 2), 4),
        )
        print("wrote", out)
