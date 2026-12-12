"""Phase 1: folds.csv (StratifiedGroupKFold on near-duplicate clusters) + frozen DINOv2 -> logistic regression baseline."""

import os
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, confusion_matrix

os.makedirs("outputs", exist_ok=True)
m = pd.read_csv("data/manifest.csv")
E = np.load("data/cache/dino_emb.npy")
En = E / np.linalg.norm(E, axis=1, keepdims=True)
s = En @ En.T
np.fill_diagonal(s, -1)
iu = np.triu_indices(len(s), 1)
k = s[iu] > 0.985
_, grp = connected_components(
    coo_matrix((np.ones(k.sum()), (iu[0][k], iu[1][k])), shape=s.shape), directed=False
)
m["group"] = grp

tr = np.where(m.split == "train")[0]
te = np.where(m.split != "train")[0]
y = m.label.values[tr].astype(int)

m["fold"] = -1
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
for f, (_, va) in enumerate(sgkf.split(tr, y, grp[tr])):
    m.loc[tr[va], "fold"] = f
m.to_csv("folds.csv", index=False)
print(m[m.fold >= 0].groupby("fold").label.value_counts().unstack().astype(int))
fold = m.fold.values[tr]


def cv(C, folds):
    oof = np.zeros((len(tr), 7))
    for f in range(5):
        a, b = folds != f, folds == f
        clf = make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        )
        clf.fit(E[tr][a], y[a])
        oof[b] = clf.predict_proba(E[tr][b])
    return oof


rand = np.zeros(len(tr), int)
for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y)):
    rand[va] = f

best = (-1, None, None)
for C in (0.003, 0.01, 0.03, 0.1, 0.3):
    oof = cv(C, fold)
    f1 = f1_score(y, oof.argmax(1), average="macro")
    f1r = f1_score(y, cv(C, rand).argmax(1), average="macro")
    print(
        f"C={C}: grouped macro-F1 {f1:.4f} | random-KFold {f1r:.4f} | acc {(oof.argmax(1) == y).mean():.4f}"
    )
    if f1 > best[0]:
        best = (f1, C, oof)

f1, C, oof = best
print("best C", C, "OOF macro-F1", round(f1, 4))
print("per-class F1", np.round(f1_score(y, oof.argmax(1), average=None), 3))
print(confusion_matrix(y, oof.argmax(1)))
np.save("outputs/oof_dino_lr.npy", oof)

clf = make_pipeline(
    StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
).fit(E[tr], y)
p = clf.predict_proba(E[te])
np.save("outputs/test_dino_lr.npy", p)
sub = pd.DataFrame({"image_id": m.image_id.values[te], "prediction": p.argmax(1)})
ss = pd.read_csv("data/sample_submission.csv")
assert set(sub.image_id) == set(ss.image_id) and len(sub) == len(ss)
sub.to_csv("outputs/sub_01_dino_lr.csv", index=False)
print("wrote outputs/sub_01_dino_lr.csv", sub.prediction.value_counts().sort_index().to_dict())
