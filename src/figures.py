"""Draws every README figure in one style. Called by src/readme_assets.py; reads saved results only, trains nothing.
Figures that show photos need the dataset in data/skyclass-dataset (some also dashboard/xai.npz or explainability/results) and are skipped without it."""

import re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[1]
W = R / "docs/figures"
V = R / "docs/figures/vector"
D = R / "results/tables"
T = R / "results/tables"
DS = R / "data/skyclass-dataset/images"
CL = ["Clear sky", "Cb / Ns", "Cumulus", "Sc / As", "Stratus", "Cs / Ci", "Ac / Cc"]

# Style: one accent, two supporting hues, quiet greys
INK, SEC, GRID, AXIS, MUTE = "#22303c", "#5f6b76", "#e9edf0", "#c5ccd2", "#a9b3bc"
BLUE, ORANGE, TEAL = "#2f74b5", "#d9773f", "#1f9e8f"
SEQ = LinearSegmentedColormap.from_list(
    "s", ["#f6f9fc", "#d6e5f2", "#9fc3e0", "#5c98cb", "#2f74b5", "#1c4f82"]
)
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica Neue", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.5,
        "text.color": INK,
        "axes.labelcolor": SEC,
        "axes.labelsize": 8.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": SEC,
        "ytick.color": SEC,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 5,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "savefig.dpi": 250,
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    }
)


def save(f, n, photo=False):
    V.mkdir(parents=True, exist_ok=True)
    W.mkdir(parents=True, exist_ok=True)
    f.savefig(V / f"{n}.pdf", bbox_inches="tight", pad_inches=0.12)
    p = W / f"{n}.png"
    f.savefig(p, bbox_inches="tight", pad_inches=0.12)
    plt.close(f)
    im = Image.open(p).convert("RGB")
    if photo:
        p.unlink()
        im.save(W / f"{n}.jpg", quality=90, optimize=True, progressive=True, subsampling=0)
    else:
        im.quantize(256, dither=Image.Dither.NONE).save(p, optimize=True)
    print(" ", n, im.size)


def tag(a, s, t, x=0):
    a.set_title("")
    a.annotate(
        s,
        (x, 1),
        xytext=(0, 9),
        xycoords="axes fraction",
        textcoords="offset points",
        size=10,
        weight="bold",
        color=BLUE,
    )
    a.annotate(
        t,
        (x, 1),
        xytext=(13, 9),
        xycoords="axes fraction",
        textcoords="offset points",
        size=9.5,
        weight="bold",
    )


def bare(a):
    a.set_xticks([])
    a.set_yticks([])
    a.spines[:].set_visible(False)


def rows(a, n, lab, **k):
    a.set_yticks(range(n), lab, color=INK, **k)
    a.spines["left"].set_visible(False)
    a.grid(axis="x")
    a.set_ylim(-0.6, n - 0.4)


def whisk(a, y, v, lo, hi, c, ms=6.5):
    a.plot([lo, hi], [y, y], color=c, lw=2, alpha=0.45)
    a.plot(v, y, "o", ms=ms, color=c, mec="white", mew=1.2)


sm = lambda z: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(z - z.max(-1, keepdims=True)))
f1 = lambda a, b: f1_score(a, b, labels=range(7), average="macro", zero_division=0)


def disc(s, rim=1):
    x = (np.arange(s) + 0.5) / s * 2 - 1
    return np.clip((rim - np.hypot(x[None], x[:, None])) * s / 2, 0, 1)[..., None]


def photo(i, s=420):
    return np.asarray(Image.open(DS / f"{i}.png").convert("RGB").resize((s, s), Image.LANCZOS))


def show(a, u, rim=1):
    m = disc(len(u), rim)
    a.imshow(np.clip(u * m + 1 - m, 0, 1), interpolation="antialiased", interpolation_stage="rgba")
    bare(a)  # blended onto white, so the rim stays smooth


def sky(a, u):
    show(a, np.asarray(u, float) / 255)


# Main figures
GLOW = LinearSegmentedColormap.from_list(
    "g", ["#0a2a3c", "#0f5d73", "#2aa6a6", "#8fe3c4", "#fff3c9"]
)  # model focus: dark = ignored, pale = decisive


def glow(u, m):
    import cv2

    n = len(u)
    x = (np.arange(n) + 0.5) / n * 2 - 1
    on = np.hypot(x[None], x[:, None]) < 0.95
    h = cv2.GaussianBlur(
        cv2.resize(np.clip(m, 0, None).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC),
        (0, 0),
        n * 0.016,
    )
    h = np.clip(h / (np.percentile(h[on], 99.5) + 1e-9), 0, 1)
    g = (u @ np.array([0.299, 0.587, 0.114]))[..., None]
    a = (0.18 + 0.74 * h)[..., None]
    return 0.72 * g * (1 - a) + GLOW(h)[..., :3] * a


def banner():
    z = np.load(R / "dashboard/xai.npz")
    N = [
        "Clear sky",
        "Cumulonimbus /\nNimbostratus",
        "Cumulus",
        "Stratocumulus /\nAltostratus",
        "Stratus",
        "Cirrostratus /\nCirrus",
        "Altocumulus /\nCirrocumulus",
    ]
    f, ax = plt.subplots(2, 7, figsize=(7.8, 2.66))
    f.subplots_adjust(left=0.04, right=0.999, top=0.86, bottom=0.07, wspace=0.045, hspace=0.045)
    for c in range(7):
        u = z["img"][c] / 255
        show(ax[0, c], u)
        show(ax[1, c], glow(u, z["maps"][c, c]))
        ax[0, c].set_title(N[c], loc="center", size=7.8, pad=5, linespacing=1.15)
        ax[1, c].text(
            0.5,
            -0.07,
            f"{100 * z['prob'][z['pick'][c], c]:.0f}% sure",
            transform=ax[1, c].transAxes,
            ha="center",
            va="top",
            size=7.4,
            color=SEC,
        )
    for a, t in zip(ax[:, 0], ["Camera", "Model focus"]):
        a.set_ylabel(t, size=8, color=SEC, labelpad=5)
    save(f, "banner", True)


def preprocessing(y):
    sys.path.insert(0, str(R / "experiments/g_preprocessing"))
    from methods import M

    fo = pd.read_csv(R / "data/folds.csv")
    X = pd.read_csv(D / "ideas.csv").set_index("idea").change
    N = [
        ("Original", None, None),
        ("Detail boost", "detail", "Detail boost"),
        ("Flatten light", "flat", "Flatten light"),
        ("CLAHE contrast", "clahe", "CLAHE contrast"),
        ("Sky colour", "sky", "Sky colour"),
        ("Zenith view", "zenith", "Zenith view"),
        ("Exposure fix", "expo", "Exposure fix"),
    ]
    f, ax = plt.subplots(4, 7, figsize=(7.8, 4.66))
    f.subplots_adjust(left=0.04, right=0.999, top=0.915, bottom=0.004, wspace=0.04, hspace=0.04)
    for q, c in enumerate([2, 3, 5, 6]):
        u = photo(fo.image_id[np.where(y == c)[0][5]], 769).copy()
        u[disc(769)[..., 0] == 0] = 0
        for a, (_, k, _) in zip(ax[q], N):
            show(a, (u if k is None else M[k](u)) / 255, 0.972)
        ax[q, 0].set_ylabel(CL[c], size=8.5, color=INK, labelpad=5)
    for a, (t, _, i) in zip(ax[0], N):
        a.text(0.5, 1.165, t, transform=a.transAxes, ha="center", size=8.4, weight="bold")
        a.text(
            0.5,
            1.04,
            "reference" if i is None else f"{X[i]:+.2f} points".replace("-", "−"),
            transform=a.transAxes,
            ha="center",
            size=7.6,
            color=SEC,
        )
    save(f, "preprocessing", True)


def model_focus(ctx):
    y, P, PR = ctx["y"], ctx["P"], ctx["PR"]
    fo = pd.read_csv(R / "data/folds.csv")
    K = [
        ("d_effnetv2_m", "EfficientNetV2-M"),
        ("d2_effnetv2_l", "EfficientNetV2-L"),
        ("b_convnext_l", "ConvNeXt-L"),
        ("c0_flat_swin_t", "SwinV2-T"),
        ("a_dinov3_vitl", "DINOv3 ViT-L"),
        ("c_healswin_t", "HEALPix Swin"),
        ("e_eva02_l", "EVA-02 ViT-L"),
    ]
    C = {
        k: np.load(R / f"results/runs/{k}/seed0/preds.npz")["cam"].astype(np.float32) for k, _ in K
    }
    Q = np.stack([sm(P[k] + PR) for k, _ in K])
    ok = (Q.argmax(2) == y).all(0)
    conf = Q.max(2).mean(0)
    pick = [
        (lambda s: s[np.argsort(conf[s])[len(s) // 2]])(np.where(ok & (y == c))[0])
        for c in range(7)
    ]  # median confidence, not the prettiest
    x = (np.arange(48) + 0.5) / 24 - 1
    on = np.hypot(x[None], x[:, None]) < 1
    S = {}
    for k, _ in K:
        v = np.sort(np.clip(C[k][ok][:, on], 0, None), 1)[:, ::-1]
        t = v.sum(1)
        S[k] = (v[t > 0][:, : int(0.1 * on.sum())].sum(1) / t[t > 0]).mean()
    K.sort(key=lambda k: -S[k[0]])
    print(
        "    share of focus in the top 10% of sky",
        {k: round(float(S[k]), 3) for k, _ in K},
        "images",
        int(ok.sum()),
        "shown",
        [fo.image_id[i] for i in pick],
    )
    f, ax = plt.subplots(8, 7, figsize=(7.8, 7.86))
    f.subplots_adjust(left=0.15, right=0.999, top=0.968, bottom=0.003, wspace=0.04, hspace=0.04)
    U = [photo(fo.image_id[i], 600) / 255 for i in pick]
    for j, i in enumerate(pick):
        show(ax[0, j], U[j])
        ax[0, j].text(
            0.5, 1.05, CL[y[i]], transform=ax[0, j].transAxes, ha="center", size=8.6, weight="bold"
        )
        for q, (k, _) in enumerate(K):
            show(ax[q + 1, j], glow(U[j], C[k][i]))
    ax[0, 0].text(
        -0.09,
        0.5,
        "Camera",
        transform=ax[0, 0].transAxes,
        ha="right",
        va="center",
        size=8.4,
        weight="bold",
    )
    for q, (k, n) in enumerate(K):
        a = ax[q + 1, 0]
        a.text(
            -0.09, 0.58, n, transform=a.transAxes, ha="right", va="center", size=8, weight="bold"
        )
        a.text(
            -0.09,
            0.40,
            f"{S[k]:.0%} in top 10%",
            transform=a.transAxes,
            ha="right",
            va="center",
            size=7.2,
            color=SEC,
        )
    save(f, "model_focus", True)


def compute():
    X = pd.read_csv(D / "runs_table.csv")
    X = X[(X.folds == 5) & X.minutes.notna() & (X.run != "EffM no balancing")]
    fam = X.run.map(
        lambda r: 0 if r.startswith(("EffM", "EffNetV2")) else 1 if r.startswith("DINOv3") else 2
    ).values
    C = [BLUE, TEAL, MUTE]
    G = pd.read_csv(D / "gpu_hours.csv")
    G = pd.concat(
        [G, pd.DataFrame([("RTX 5070 Ti", 10163 / 3600)], columns=["gpu", "hours"])]
    ).sort_values("hours")
    J = pd.read_csv(D / "job_timeline.csv")
    f = plt.figure(figsize=(7.8, 2.5))
    a, b, c = (
        f.add_axes([x, 0.2, w, 0.66]) for x, w in ((0.075, 0.3), (0.535, 0.17), (0.8, 0.195))
    )
    for g, l in enumerate(["EfficientNetV2", "DINOv3", "Other"]):
        a.plot(
            X.minutes[fam == g],
            X.f1[fam == g] / 100,
            "o",
            ms=6.5,
            color=C[g],
            mec="white",
            mew=1.1,
            label=l,
            zorder=3 - g,
        )
    for r, t, dx, dy, ha in [
        ("EffM self-trained", "EffNetV2-M, self-trained", 7, 0, "left"),
        ("EffM 704 px", "704 px", 0, 7, "center"),
        ("EVA-02 raw", "EVA-02 ViT-L", 0, 10.5, "center"),
        ("EffNetV2-L", "EffNetV2-L", 0, -11, "center"),
        ("ConvNeXt-L", "ConvNeXt-L", 7, 0, "left"),
        ("HEAL-Swin-T", "HEALPix SwinV2-T", 7, 0, "left"),
        ("Flat Swin-T", "SwinV2-T", 0, -11, "center"),
    ]:
        q = X[X.run == r].iloc[0]
        a.annotate(
            t,
            (q.minutes, q.f1 / 100),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            size=7.5,
        )
    a.set(
        xlim=(1.6, 10.2),
        ylim=(0.9045, 0.9385),
        xlabel="Training minutes per fold",
        ylabel="Held-out macro-F1",
    )
    a.set_xticks([2, 4, 6, 8, 10])
    a.set_yticks([0.91, 0.92, 0.93])
    a.grid()
    a.spines["left"].set_visible(False)
    a.legend(
        loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=3, columnspacing=1, handletextpad=0.1
    )
    tag(a, "a", f"{len(X)} cloud runs, cost against score", -0.2)
    print("    runs shown", len(X), "of", len(pd.read_csv(D / "runs_table.csv")))
    for i, v in enumerate(G.hours):
        b.barh(i, v, height=0.5, color=BLUE)
        b.text(v + 0.12, i, f"{v:.1f}", va="center", size=8)
    rows(b, len(G), G.gpu)
    b.set_xlim(0, 6.3)
    b.set_xticks([0, 2, 4, 6])
    b.set_xlabel("Logged training hours")
    tag(b, "b", f"{G.hours.sum():.1f} GPU-hours", -0.6)
    c.step(J.hour, J.jobs_launched, where="post", color=BLUE, lw=2)
    c.fill_between(J.hour, J.jobs_launched, step="post", color=BLUE, alpha=0.1, lw=0)
    c.set_xticks(range(14, 18), [f"{h}:00" for h in range(14, 18)])
    c.set_xlim(14.2, 17.6)
    c.set_ylim(0, 95)
    c.grid(axis="y")
    c.spines["left"].set_visible(False)
    c.set_ylabel("Cumulative jobs")
    c.text(17.5, J.jobs_launched.iloc[-1] + 3, str(J.jobs_launched.iloc[-1]), ha="right", size=8)
    tag(c, "c", "Cloud jobs launched", -0.24)
    save(f, "compute")


def results(ctx):
    y, P, ENS, PR, BS = (ctx[k] for k in ("y", "P", "ENS", "PR", "BS"))
    E = list(ENS.values())
    base = np.load(R / "results/baseline_resnet50_oof.npy")
    L = [
        ("EffNetV2-M ×3 + DINOv3-L ×3", E[0], 0),
        ("  + six more models", E[1], 0),
        ("EffNetV2-M ×3 + 4 others", E[2], 0),
        ("EVA-02 Base", P["t_eva02_b448_s1"], 1),
        ("DINOv2 Base", P["t_dinov2_b448"], 1),
        ("EfficientNetV2-M ×3", ENS["EfficientNetV2-M x3"], 1),
        ("DINOv3 ViT-L ×3", P["a_dinov3_vitl"], 1),
        ("DINOv3 ViT-H+", P["h0_dinohp"], 1),
        ("EVA-02 ViT-L", P["e_eva02_l"], 1),
        ("ConvNeXt-S", P["t_cnx_s384"], 1),
        ("EfficientNetV2-L", P["d2_effnetv2_l"], 1),
        ("SwinV2-T (flat)", P["c0_flat_swin_t"], 1),
        ("ConvNeXt-L", P["b_convnext_l"], 1),
        ("HEALPix SwinV2-T", P["c_healswin_t"], 1),
        ("DINOv2 Base, frozen", P["t_dino_lr"], 2),
        ("SigLIP, frozen", P["t_fz_siglip"], 2),
        ("DINOv2 Large, frozen", P["t_fz_dinov2L"], 2),
    ]
    pb = (np.log(base + 1e-9) + PR).argmax(1)
    Q = [(n, (z + PR).argmax(1), g) for n, z, g in L] + [("ResNet50, frozen (baseline)", pb, 2)]
    C = [BLUE, TEAL, MUTE]
    f, (a, b) = plt.subplots(
        1, 2, figsize=(7.8, 4.1), gridspec_kw=dict(width_ratios=[1, 1.02], wspace=0.36)
    )
    pos = []
    k = 0
    last = None
    for n, p, g in Q:
        k += 0.55 if last is not None and g != last else 0
        pos.append(-k)
        k += 1
        last = g
    for (n, p, g), q in zip(Q, pos):
        v = [f1(y[i], p[i]) for i in BS]
        lo, hi = np.percentile(v, [2.5, 97.5])
        s = f1(y, p)
        whisk(a, q, s, lo, hi, C[g], 6)
        a.text(
            0.99,
            q,
            f"{s:.3f}",
            va="center",
            ha="right",
            size=8,
            weight="bold" if q == 0 else "normal",
        )
        print(f"    {n:32s}{s:.4f} [{lo:.3f}, {hi:.3f}] errors {(p != y).sum()}")
    a.set_yticks(pos, [q[0] for q in Q], color=INK)
    a.spines["left"].set_visible(False)
    a.grid(axis="x")
    a.set_xlim(0.835, 0.992)
    a.set_ylim(pos[-1] - 0.7, 0.7)
    a.set_xticks([0.84, 0.88, 0.92, 0.96])
    a.set_xlabel("Held-out macro-F1, 95% interval")
    tag(a, "a", "Model comparison")
    for c, l in zip(C, ["Ensemble", "Fine-tuned", "Frozen features"]):
        a.plot([], [], "o", color=c, ms=6, label=l)
    a.legend(
        loc="upper center",
        bbox_to_anchor=(0.3, -0.13),
        ncol=3,
        columnspacing=1.2,
        handletextpad=0.2,
    )
    best = Q[0][1]
    m = np.zeros((7, 7), int)
    np.add.at(m, (y, best), 1)
    q = m / m.sum(1, keepdims=True)
    b.imshow(np.where(m > 0, q**0.6, 0), cmap=SEQ, vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            if m[i, j]:
                b.text(
                    j,
                    i,
                    m[i, j],
                    ha="center",
                    va="center",
                    size=8.5,
                    color="white" if q[i, j] > 0.4 else INK,
                    weight="bold" if i == j else "normal",
                )
    b.set_xticks(range(7), CL, rotation=38, ha="right", rotation_mode="anchor", color=INK)
    b.set_yticks(range(7), CL, color=INK)
    b.spines[:].set_visible(False)
    b.set_xticks(np.arange(-0.5, 7), minor=True)
    b.set_yticks(np.arange(-0.5, 7), minor=True)
    b.grid(which="minor", color="white", lw=2)
    b.tick_params(which="both", length=0)
    b.plot([6.5, 6.5], [-0.5, 6.5], color="white", lw=2, clip_on=False)
    b.set_xlim(-0.5, 6.5)
    b.set_ylim(6.5, -0.5)
    b.set_xlabel("Predicted")
    b.set_ylabel("Label")
    tag(b, "b", f"Best ensemble: {(best != y).sum()} errors in {len(y):,}")
    save(f, "results")


def gains(ctx):
    y, P, PR = ctx["y"], ctx["P"], ctx["PR"]
    X = pd.read_csv(D / "ideas.csv")
    X = X[X.idea != "No class balancing"].sort_values("change").reset_index(drop=True)
    f = plt.figure(figsize=(7.8, 4.7))
    g = f.add_gridspec(2, 2, width_ratios=[1, 1.05], height_ratios=[1, 1], wspace=0.42, hspace=0.5)
    a = f.add_subplot(g[:, 0])
    b = f.add_subplot(g[0, 1])
    c = f.add_subplot(g[1, 1])
    a.axvline(0, color=SEC, lw=1)
    for i, r in X.iterrows():
        q = BLUE if r.low95 > 0 else ORANGE if r.high95 < 0 else MUTE
        whisk(a, i, r.change, r.low95, r.high95, q)
        a.text(2.95, i, f"{r.change:+.2f}".replace("-", "−"), va="center", ha="right", size=8)
    rows(a, len(X), X.idea)
    a.set_xlim(-2.4, 3)
    a.set_xlabel("Change in macro-F1, points, 95% interval")
    tag(a, "a", "Single changes to EfficientNetV2-M")
    for q, l in [(BLUE, "Gain"), (MUTE, "No clear change"), (ORANGE, "Loss")]:
        a.plot([], [], "o", color=q, ms=6, label=l)
    a.legend(
        loc="upper center", bbox_to_anchor=(0.35, -0.1), ncol=3, columnspacing=1, handletextpad=0.2
    )
    B = pd.read_csv(T / "blend_combinations.csv")
    k0 = [
        "a_dinov3_vitl",
        "b_convnext_l",
        "c_healswin_t",
        "d_effnetv2_m",
        "c0_flat_swin_t",
        "d2_effnetv2_l",
        "e_eva02_l",
    ]
    mc = pd.read_csv(T / "model_comparison.csv")
    sc = mc[mc.model != "Blend"].macro_f1.values
    n = (
        np.r_[
            np.ones(len(sc)),
            B[B.models.str.count(r"\+") > 0]["Unnamed: 0"] if "Unnamed: 0" in B else B.iloc[:, 0],
        ]
        if len(B) < 121
        else B.iloc[:, 0].values
    )
    v = np.r_[sc, B.macro_f1] if len(B) < 121 else B.macro_f1.values
    jit = np.random.default_rng(0).uniform(-0.13, 0.13, len(n))
    b.plot(n + jit, v, "o", ms=4, color=BLUE, alpha=0.3, mec="none")
    u = np.unique(n)
    mu = [v[n == i].mean() for i in u]
    b.plot(u, mu, "-o", color=INK, lw=1.8, ms=5, mec="white", mew=1)
    b.text(u[0] + 0.2, mu[0] - 0.0008, f"{mu[0]:.3f}", size=8, va="center")
    b.text(u[-1] + 0.1, mu[-1] - 0.003, f"{mu[-1]:.3f}", size=8, va="top", ha="right")
    b.set_xticks(range(1, 8))
    b.set_xlabel("Models in an equal-weight blend")
    b.set_ylabel("Macro-F1")
    b.grid(axis="y")
    b.spines["left"].set_visible(False)
    tag(b, "b", "More models, better and steadier")
    L = [
        ("Best ensemble", ctx["ENS"]["EfficientNetV2-M x3 + DINOv3 ViT-L x3"]),
        ("EfficientNetV2-M", P["d_effnetv2_m"]),
        ("SwinV2-T (flat)", P["c0_flat_swin_t"]),
        ("ConvNeXt-L", P["b_convnext_l"]),
        ("DINOv3 ViT-L", P["a_dinov3_vitl"]),
        ("EVA-02 ViT-L", P["e_eva02_l"]),
        ("HEALPix SwinV2-T", P["c_healswin_t"]),
    ][::-1]
    for i, (l, z) in enumerate(L):
        p0, p1 = f1(y, z.argmax(1)), f1(y, (z + PR).argmax(1))
        c.plot([p0, p1], [i, i], color=BLUE, lw=2, alpha=0.35)
        c.plot(p0, i, "o", ms=6, color="white", mec=BLUE, mew=1.5)
        c.plot(p1, i, "o", ms=6.5, color=BLUE, mec="white", mew=1.2)
        c.text(0.9565, i, f"+{p1 - p0:.3f}", va="center", ha="right", size=8)
    rows(c, len(L), [l[0] for l in L])
    c.set_xlim(0.886, 0.957)
    c.set_xticks([0.89, 0.91, 0.93])
    c.set_xlabel("Macro-F1, before (open) and after (filled)")
    tag(c, "c", "Adding class frequencies back")
    save(f, "gains")


def dumbbell(a, i, lo, hi, gain):
    a.plot([lo, hi], [i, i], color=BLUE, lw=2, alpha=0.35)
    a.plot(lo, i, "o", ms=6, color="white", mec=BLUE, mew=1.5)
    a.plot(hi, i, "o", ms=6.5, color=BLUE, mec="white", mew=1.2)
    a.text(1.0, i, gain, transform=a.get_yaxis_transform(), va="center", ha="right", size=8)


def transfer(ctx):
    y, P, PR = ctx["y"], ctx["P"], ctx["PR"]
    fold = pd.read_csv(R / "data/folds.csv").fold.values
    f, (a, b, c) = plt.subplots(
        1, 3, figsize=(7.8, 2.5), gridspec_kw=dict(width_ratios=[1.05, 1, 0.95], wspace=0.95)
    )

    M = pd.read_csv(T / "model_comparison.csv").dropna(subset=["linear_probe_macro_f1"])
    M = M.sort_values("macro_f1").reset_index(drop=True)
    for i, m in M.iterrows():
        gain = m.macro_f1 - m.linear_probe_macro_f1
        dumbbell(a, i, m.linear_probe_macro_f1, m.macro_f1, f"+{gain:.3f}")
    names = [m.split(": ")[1].replace("Flat Swin-T", "SwinV2-T (flat)") for m in M.model]
    rows(a, len(M), names)
    a.set_xlim(0.805, 1.0)
    a.set_xticks([0.82, 0.86, 0.90, 0.94])
    a.set_xlabel("Macro-F1")
    tag(a, "a", "Frozen to fine-tuned", -0.62)

    L = [
        ("Best ensemble", list(ctx["ENS"].values())[0]),
        ("EfficientNetV2-M", P["d_effnetv2_m"]),
        ("DINOv3 ViT-L", P["a_dinov3_vitl"]),
        ("EVA-02 ViT-L", P["e_eva02_l"]),
        ("SwinV2-T (flat)", P["c0_flat_swin_t"]),
        ("ConvNeXt-L", P["b_convnext_l"]),
        ("HEALPix SwinV2-T", P["c_healswin_t"]),
    ][::-1]
    for i, (_, z) in enumerate(L):
        p = (z + PR).argmax(1)
        v = [f1(y[fold == k], p[fold == k]) for k in range(5)]
        b.plot(v, [i] * 5, "o", ms=5, color=BLUE, alpha=0.4, mec="none")
        b.plot(np.mean(v), i, "|", ms=12, mew=2, color=INK)
    rows(b, len(L), [n for n, _ in L])
    b.set_xlim(0.875, 0.975)
    b.set_xticks([0.88, 0.92, 0.96])
    b.set_xlabel("Macro-F1 of each fold")
    tag(b, "b", "Fold by fold", -0.62)

    S = pd.read_csv(T / "selftrain.csv").iloc[::-1].reset_index(drop=True)
    for i, m in S.iterrows():
        dumbbell(c, i, m.plain / 100, m.self_training / 100, f"+{m.gain:.1f}")
    rows(c, len(S), CL[::-1])
    c.set_xlim(0.89, 1.012)
    c.set_xticks([0.90, 0.93, 0.96])
    c.set_xlabel("F1")
    tag(c, "c", "Plain to self-trained", -0.36)
    save(f, "transfer")


def training():
    h = pd.read_csv(R / "results/training_curves/history_all_runs.csv")
    N = [
        ("d_effnetv2_m", "EfficientNetV2-M"),
        ("a_dinov3_vitl", "DINOv3 ViT-L + LoRA"),
        ("e_eva02_l", "EVA-02 ViT-L"),
        ("d2_effnetv2_l", "EfficientNetV2-L"),
        ("e_flat_swin_b", "SwinV2-B (flat)"),
        ("c0_flat_swin_t", "SwinV2-T (flat)"),
        ("b_convnext_l", "ConvNeXt-L"),
        ("c_healswin_t", "HEALPix SwinV2-T"),
    ]
    for col, name, yl, lim in [
        ("val_macro_f1", "training", "Validation macro-F1", (0.7, 0.96)),
        ("val_loss", "loss", "Cross-entropy", (0, 1.7)),
    ]:
        f, ax = plt.subplots(
            2,
            4,
            figsize=(7.8, 3.6),
            sharex=True,
            sharey=True,
            gridspec_kw=dict(wspace=0.12, hspace=0.42),
        )
        M = {k: h[h.model == k].groupby("epoch")[col].mean() for k, _ in N}
        for a, (k, t) in zip(ax.flat, N):
            q = h[h.model == k]
            s = q.groupby("epoch")[col]
            if col == "val_macro_f1":
                [a.plot(M[o].index, M[o], color="#d9dfe4", lw=1) for o in M if o != k]
            else:
                tr = q.groupby("epoch").train_loss.mean()
                a.plot(tr.index, tr, color=ORANGE, lw=1.8)
            a.fill_between(s.mean().index, s.min(), s.max(), color=BLUE, alpha=0.15, lw=0)
            a.plot(s.mean().index, s.mean(), color=BLUE, lw=2)
            e = s.mean().index[-1]
            a.plot(e, s.mean().iloc[-1], "o", ms=5.5, color=BLUE, mec="white", mew=1.2)
            a.set_title(t, size=8.5, pad=14)
            a.text(
                0,
                1.04,
                f"{len(q[['seed', 'fold']].drop_duplicates())} folds, final {s.mean().iloc[-1]:.3f}",
                transform=a.transAxes,
                size=7.5,
                color=SEC,
            )
            a.set_ylim(*lim)
            a.set_xlim(0.5, 20.5)
            a.set_xticks([1, 10, 20])
            a.grid(axis="y")
            a.spines["left"].set_visible(False)
        f.supxlabel("Epoch", size=8.5, color=SEC, y=-0.015)
        f.supylabel(yl, size=8.5, color=SEC, x=0.055)
        if col == "val_loss":
            from matplotlib.lines import Line2D

            f.legend(
                [Line2D([], [], color=ORANGE, lw=2), Line2D([], [], color=BLUE, lw=2)],
                ["Training (with Mixup and smoothing)", "Validation (plain)"],
                loc="upper center",
                bbox_to_anchor=(0.5, -0.03),
                ncol=2,
            )
        save(f, name)


def reliability(ctx):
    y, P, ENS, PR, BS = (ctx[k] for k in ("y", "P", "ENS", "PR", "BS"))
    q = sm(list(ENS.values())[0] + PR)
    p, c = q.argmax(1), q.max(1)
    ok = p == y
    f, (a, b, d) = plt.subplots(
        1, 3, figsize=(7.8, 2.75), gridspec_kw=dict(width_ratios=[1, 1, 1.05], wspace=0.42)
    )
    F = f1_score(y, p, average=None)
    B = np.array([f1_score(y[i], p[i], labels=range(7), average=None, zero_division=0) for i in BS])
    o = np.argsort(F)
    for r, j in enumerate(o):
        whisk(a, r, F[j], *np.percentile(B[:, j], [2.5, 97.5]), BLUE)
        a.text(1.055, r, f"{F[j]:.2f}", va="center", ha="right", size=8)
    rows(a, 7, [CL[j] for j in o])
    a.set_xlim(0.82, 1.058)
    a.set_xticks([0.85, 0.9, 0.95, 1])
    a.set_xlabel("F1, 95% interval")
    tag(a, "a", "Score by class")
    e = np.array([0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])
    k = np.digitize(c, e) - 1
    X = np.array([c[k == i].mean() for i in range(6)])
    Y = np.array([ok[k == i].mean() for i in range(6)])
    n = np.array([(k == i).sum() for i in range(6)])
    b.plot([0.35, 1], [0.35, 1], color=SEC, lw=1.2, ls=(0, (5, 3)))
    b.plot(X, Y, color=BLUE, lw=2)
    b.scatter(X, Y, s=18 + n * 0.12, color=BLUE, ec="white", lw=1.2, zorder=3)
    b.text(0.60, 0.535, "perfect", size=7.5, color=SEC, rotation=42)
    b.set_xlim(0.38, 1.03)
    b.set_ylim(0.38, 1.03)
    b.set_xticks([0.4, 0.6, 0.8, 1])
    b.set_yticks([0.4, 0.6, 0.8, 1])
    b.grid()
    b.spines["left"].set_visible(False)
    b.set_xlabel("Confidence")
    b.set_ylabel("Accuracy")
    tag(b, "b", "Calibration")
    print("    calibration bins", list(zip(X.round(3), Y.round(3), n)))
    cov = np.arange(1, len(y) + 1) / len(y)
    for i, kk in enumerate(
        [
            "a_dinov3_vitl",
            "d_effnetv2_m",
            "e_eva02_l",
            "b_convnext_l",
            "c0_flat_swin_t",
            "c_healswin_t",
            "d2_effnetv2_l",
        ]
    ):
        z = sm(P[kk] + PR)
        s = np.argsort(-z.max(1))
        d.plot(
            cov * 100,
            100 * np.cumsum((z.argmax(1) != y)[s]) / np.arange(1, len(y) + 1),
            color="#d3dae0",
            lw=1,
            label="Single models" if i == 0 else None,
        )
    s = np.argsort(-c)
    r = 100 * np.cumsum(~ok[s]) / np.arange(1, len(y) + 1)
    d.plot(cov * 100, r, color=BLUE, lw=2, label="Best ensemble")
    for t in (0.8, 1):
        j = int(t * len(y)) - 1
        d.plot(
            t * 100, r[j], "o", ms=6.5, color=BLUE, mec="white", mew=1.2, clip_on=False, zorder=5
        )
        d.annotate(
            f"{r[j]:.1f}%",
            (t * 100, r[j]),
            xytext=(6, -8) if t < 1 else (6, -3),
            textcoords="offset points",
            ha="left",
            size=8,
        )
        print(f"    error at {t:.0%} coverage {r[j]:.2f}%")
    d.set_xlim(30, 100)
    d.set_ylim(0, 8)
    d.set_xlabel("Share of images answered (%)")
    d.set_ylabel("Error rate (%)")
    d.grid(axis="y")
    d.spines["left"].set_visible(False)
    d.legend(loc="upper left", handlelength=1.4)
    tag(d, "c", "Skipping unsure skies")
    save(f, "reliability")


def shuffle(u, s=64):
    rng = np.random.default_rng(0)
    m = disc(len(u))[..., 0] > 0
    v = u.copy()
    c = [
        (r, q)
        for r in range(0, len(u), s)
        for q in range(0, len(u), s)
        if m[r : r + s, q : q + s].all()
    ]
    for (r, q), j in zip(c, rng.permutation(len(c))):
        v[r : r + s, q : q + s] = u[c[j][0] : c[j][0] + s, c[j][1] : c[j][1] + s]
    return v


def explain():
    import cv2

    z = np.load(R / "explainability/results/findings.npz")
    fo = pd.read_csv(R / "data/folds.csv")
    K = pd.read_csv(D / "cues_effnet.csv").set_index("cue").f1 / 100
    S = pd.read_csv(D / "raindrops_effnet.csv").storm.values
    V_ = pd.read_csv(D / "reveal.csv")
    f = plt.figure(figsize=(7.8, 3.75))
    top = f.add_gridspec(
        1, 6, left=0.02, right=0.99, top=0.95, bottom=0.62, wspace=0.08, width_ratios=[1] * 6
    )
    bot = f.add_gridspec(
        1, 3, left=0.12, right=0.985, top=0.47, bottom=0.07, wspace=0.5, width_ratios=[1, 1, 1.15]
    )
    u = photo(fo.image_id[np.where(fo.label == 2)[0][3]], 448)
    j = 2
    Z = [
        (u, "Original"),
        (np.repeat((u @ np.array([0.299, 0.587, 0.114]))[..., None], 3, 2), "Colour removed"),
        (cv2.GaussianBlur(u, (0, 0), 4), "Texture blurred"),
        (shuffle(u), "Layout shuffled"),
        (photo(fo.image_id[z["ins_ids"][j]], 448), "Plain Stratus"),
        (z["ins_ex"][j], "Raindrops added"),
    ]
    for i, (v, t) in enumerate(Z):
        a = f.add_subplot(top[i])
        sky(a, v)
        a.set_title(t, loc="center", size=8.5, pad=5, weight="normal")
    a = f.add_subplot(bot[0])
    l = ["Original photo", "No colour", "Texture blurred", "Layout shuffled"][::-1]
    v = K[l].values
    for i, q in enumerate(v):
        a.barh(i, q, height=0.5, color=BLUE if i < 3 else MUTE)
        a.text(q + 0.015, i, f"{q:.3f}", va="center", size=8)
    rows(a, 4, ["Original", "No colour", "No texture", "No layout"][::-1])
    a.set_xlim(0, 1.12)
    a.set_xticks([0, 0.5, 1])
    a.set_xlabel("Macro-F1")
    tag(a, "a", "What the model needs", -0.3)
    b = f.add_subplot(bot[1])
    for i, q in enumerate(S[::-1]):
        b.barh(i, q, height=0.5, color=ORANGE if i == 0 else MUTE)
        b.text(q + 0.8, i, f"{q:.1f}%", va="center", size=8)
    rows(b, 3, ["Stratus", "+ blank blobs", "+ raindrops"][::-1])
    b.set_xlim(0, 47)
    b.set_xticks([0, 20, 40])
    b.set_xlabel("Mean probability of Cb / Ns (%)")
    tag(b, "b", "Raindrops mislead it", -0.36)
    c = f.add_subplot(bot[2])
    c.plot(V_.sky_revealed, V_.random_order, color=MUTE, lw=2)
    c.plot(V_.sky_revealed, V_.model_focus, color=BLUE, lw=2)
    c.text(30, 89, "Model's own ranking", size=8, ha="left", va="bottom")
    c.text(50, 42, "Random order", size=8, ha="left", va="top")
    r = V_[V_.sky_revealed == 10].iloc[0]
    c.plot(10, r.model_focus, "o", ms=6, color=BLUE, mec="white", mew=1.2)
    c.annotate(
        f"{r.model_focus:.0f}%",
        (10, r.model_focus),
        xytext=(6, -9),
        textcoords="offset points",
        size=8,
    )
    c.set_xlim(0, 100)
    c.set_ylim(0, 100)
    c.set_xticks([0, 50, 100])
    c.set_yticks([0, 50, 100])
    c.grid(axis="y")
    c.spines["left"].set_visible(False)
    c.set_xlabel("Sky revealed (%)")
    c.set_ylabel("Confidence (%)")
    tag(c, "c", "A few regions decide", -0.14)
    save(f, "explainability", True)


FAM = dict(
    a_dinov3_vitl="DINOv3 ViT-L",
    d_effnetv2_m="EfficientNetV2-M",
    e_eva02_l="EVA-02 ViT-L",
    b_convnext_l="ConvNeXt-L",
    c0_flat_swin_t="SwinV2-T (flat)",
    c_healswin_t="HEALPix SwinV2-T",
    d2_effnetv2_l="EfficientNetV2-L",
    t_eva02_b448_s1="EVA-02 Base",
    t_dinov2_b448="DINOv2 Base",
    t_cnx_s384="ConvNeXt-S",
)


def leaderboard():
    X = pd.read_csv(D / "cv_vs_board.csv")
    L = (
        pd.read_csv(T / "uploads.csv")
        .rename(columns={"upload": "n", "leaderboard_macro_f1": "s"})
        .sort_values("n")
    )
    f, (a, b) = plt.subplots(1, 2, figsize=(7.8, 2.9), gridspec_kw=dict(wspace=0.26))
    a.plot([89, 97], [89, 97], color=SEC, lw=1.2, ls=(0, (5, 3)))
    a.plot(X.cv_f1, X.leaderboard_f1, "o", ms=7, color=BLUE, mec="white", mew=1.2)
    off = {
        "HEAL-Swin-T": (0, -14, "center"),
        "EffNetV2-M x2": (-2, 7, "center"),
        "EVA-02 ViT-L": (-5, -13, "right"),
    }
    for r in X.itertuples():
        dx, dy, ha = off.get(r.model, (7, 4, "left"))
        a.annotate(
            r.model.replace("HEAL-Swin-T", "HEALPix SwinV2-T").replace(" x2", " ×2"),
            (r.cv_f1, r.leaderboard_f1),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            size=8,
        )
    a.text(93.25, 92.95, "equal", size=7.5, color=SEC, va="top")
    a.set(
        xlim=(89, 94),
        ylim=(91, 97),
        xlabel="Held-out macro-F1 of the file (%)",
        ylabel="Leaderboard macro-F1 (%)",
    )
    a.grid()
    a.spines["left"].set_visible(False)
    tag(a, "a", "Held-out against leaderboard")
    b.plot(L.n, L.s, "o", ms=4.5, color=MUTE, mec="none", label="Upload")
    b.step(L.n, L.s.cummax(), where="post", color=BLUE, lw=2, label="Best so far")
    b.text(L.n.max(), L.s.max() + 0.35, f"{L.s.max():.2f}%", ha="right", size=8)
    b.set_ylim(85, 99.6)
    b.set_xlabel("Upload")
    b.set_ylabel("Leaderboard macro-F1 (%)")
    b.grid(axis="y")
    b.spines["left"].set_visible(False)
    b.legend(loc="lower right", handlelength=1.3)
    tag(b, "b", f"All {len(L)} uploads")
    save(f, "leaderboard")


def examples(y):
    fo = pd.read_csv(R / "data/folds.csv")
    rng = np.random.default_rng(7)
    f, ax = plt.subplots(7, 10, figsize=(7.8, 5.6), gridspec_kw=dict(wspace=0.04, hspace=0.05))
    for c in range(7):
        for a, i in zip(ax[c], rng.choice(np.where(y == c)[0], 10, replace=False)):
            sky(a, photo(fo.image_id[i], 190))
        ax[c, 0].set_ylabel(
            f"{CL[c]}\n{(y == c).sum()} images",
            rotation=0,
            ha="right",
            va="center",
            size=8,
            color=INK,
            labelpad=6,
            linespacing=1.3,
        )
    save(f, "examples", True)


def healpix(y):
    import cv2
    from train import healpix_faces, vec_to_disc

    pts, th = vec_to_disc(healpix_faces(256))
    pts, th = (np.asarray(v) for v in (pts, th))
    fo = pd.read_csv(R / "data/folds.csv")
    u = photo(fo.image_id[np.where(y == 6)[0][3]], 769).copy()
    f = plt.figure(figsize=(7.8, 2.9))
    g = f.add_gridspec(
        2,
        5,
        width_ratios=[2.12, 1, 1, 1, 1],
        wspace=0.06,
        hspace=0.22,
        left=0,
        right=1,
        top=0.9,
        bottom=0,
    )
    a = f.add_subplot(g[:, 0])
    sky(a, u)
    a.set_title("Fisheye image with face borders", loc="center", size=9, pad=6)
    q = (pts + 1) * 769 / 2 - 0.5
    for k in range(8):
        lo = th[k] >= np.pi / 2
        e = np.concatenate(
            [
                np.c_[q[k][i], lo[i]]
                for i in (np.s_[0], np.s_[:, -1], np.s_[-1, ::-1], np.s_[::-1, 0])
            ]
        )
        e[e[:, 2] > 0] = np.nan
        a.plot(e[:, 0], e[:, 1], color="white", lw=2.6)
        a.plot(e[:, 0], e[:, 1], color=ORANGE, lw=1.4)
        v = cv2.remap(
            u,
            q[k][..., 0].astype(np.float32),
            q[k][..., 1].astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).copy()
        v[lo] = 240
        b = f.add_subplot(g[k // 4, 1 + k % 4])
        b.imshow(v)
        bare(b)
        b.set_title(f"Face {k + 1}", loc="center", size=8, pad=4, weight="normal", color=SEC)
    a.set_xlim(-5, 774)
    a.set_ylim(774, -5)
    save(f, "healpix", True)


def curves(ctx):
    y = ctx["y"]
    q = sm(list(ctx["ENS"].values())[0] + ctx["PR"])
    f, ax = plt.subplots(2, 7, figsize=(7.8, 3.1), gridspec_kw=dict(wspace=0.14, hspace=0.62))
    for c in range(7):
        t = y == c
        for k in FAM:
            z = sm(ctx["P"][k] + ctx["PR"])[:, c]
            ax[0, c].plot(*roc_curve(t, z)[:2], color="#d3dae0", lw=0.8)
            pr, rc, _ = precision_recall_curve(t, z)
            ax[1, c].plot(rc, pr, color="#d3dae0", lw=0.8)
        ax[0, c].plot(*roc_curve(t, q[:, c])[:2], color=BLUE, lw=1.8)
        pr, rc, _ = precision_recall_curve(t, q[:, c])
        ax[1, c].plot(rc, pr, color=BLUE, lw=1.8)
        ax[0, c].set(xlim=(-0.005, 0.2), ylim=(0.6, 1.01), xticks=[0, 0.1], yticks=[0.6, 0.8, 1])
        ax[1, c].set(xlim=(0.6, 1.01), ylim=(0.6, 1.01), xticks=[0.6, 0.8], yticks=[0.6, 0.8, 1])
        ax[0, c].set_title(CL[c], size=8.5, pad=5)
        ax[0, c].text(0.19, 0.62, f"AUC {roc_auc_score(t, q[:, c]):.3f}", ha="right", size=7.5)
        ax[1, c].text(0.62, 0.62, f"AP {average_precision_score(t, q[:, c]):.3f}", size=7.5)
        for a in ax[:, c]:
            a.grid()
            a.spines["left"].set_visible(False)
            a.tick_params(labelsize=7)
            [a.set_yticklabels([]) if c else None]
    ax[0, 0].set_ylabel("True positive rate")
    ax[1, 0].set_ylabel("Precision")
    ax[0, 3].set_xlabel("False positive rate")
    ax[1, 3].set_xlabel("Recall")
    save(f, "roc_pr")


def heat(a, M, xl, yl, fmt, lo, hi, thr=0.55):
    n = np.clip((M - lo) / (hi - lo), 0, 1)
    a.imshow(np.ma.masked_invalid(n), cmap=SEQ, vmin=0, vmax=1.08, aspect="auto")
    a.set_xticks(range(len(xl)), xl, rotation=35, ha="right", rotation_mode="anchor", color=INK)
    a.set_yticks(range(len(yl)), yl, color=INK)
    a.spines[:].set_visible(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                a.text(
                    j,
                    i,
                    fmt.format(M[i, j]),
                    ha="center",
                    va="center",
                    size=7.5,
                    color="white" if n[i, j] > thr else INK,
                )
    a.set_xticks(np.arange(-0.5, len(xl)), minor=True)
    a.set_yticks(np.arange(-0.5, len(yl)), minor=True)
    a.grid(which="minor", color="white", lw=2)
    a.tick_params(which="both", length=0)


def agreement(ctx):
    y, P, PR = ctx["y"], ctx["P"], ctx["PR"]
    K = sorted(FAM, key=lambda k: -f1(y, (P[k] + PR).argmax(1)))
    p = {k: (P[k] + PR).argmax(1) for k in K}
    F = np.array([f1_score(y, p[k], average=None) for k in K])
    e = np.array([p[k] != y for k in K], float)
    C = np.corrcoef(e)
    C[np.triu_indices(len(K))] = np.nan
    nm = [FAM[k] for k in K]
    f, (a, b) = plt.subplots(
        1, 2, figsize=(7.8, 3.3), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.52)
    )
    F = np.vstack([f1_score(y, (list(ctx["ENS"].values())[0] + PR).argmax(1), average=None), F])
    heat(a, F, CL, ["Best ensemble"] + nm, "{:.2f}", 0.83, 0.98)
    tag(a, "a", "F1 by class")
    heat(b, C[1:, :-1], nm[:-1], nm[1:], "{:.2f}", 0.45, 0.8)
    tag(b, "b", "Correlation of errors")
    save(f, "agreement")


def geography():
    z = pd.read_csv(D / "zenith.csv")
    C = list(z.columns[1:])
    f, ax = plt.subplots(1, 7, figsize=(7.8, 1.7), sharey=True, gridspec_kw=dict(wspace=0.2))
    for a, c, t in zip(ax, C, CL):
        [a.plot(z.zenith_angle, z[o], color="#dce2e7", lw=0.9) for o in C if o != c]
        a.axhline(1, color=SEC, lw=1, ls=(0, (5, 3)))
        a.plot(z.zenith_angle, z[c], color=BLUE, lw=2)
        a.set_title(t, size=8.5, pad=5)
        a.set_xticks([0, 45, 90], ["0", "45", "90"], size=7.5)
        a.set_xlim(0, 90)
        a.set_ylim(0, 2.8)
        a.grid(axis="y")
        a.spines["left"].set_visible(False)
    ax[0].set_ylabel("Relative focus")
    ax[3].set_xlabel("Angle from overhead (degrees)")
    save(f, "geography")


def faithfulness():
    import pickle

    sys.path.insert(0, str(R / "explainability"))
    from core import METHODS

    N = list(METHODS)
    Z = pickle.load(open(R / "explainability/results/faithfulness.pkl", "rb"))
    C = np.stack([d["curves"] for d in Z.values()])
    st = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0])
    A = (getattr(np, "trapezoid", None) or np.trapz)(C, st, axis=-1)
    G = (A[:, :, 1] - A[:, :, 0]).mean(2)
    o = np.argsort(G.mean(0))
    rng = np.random.default_rng(0)
    f, a = plt.subplots(figsize=(5.2, 3.1))
    a.axvline(0, color=SEC, lw=1.2, ls=(0, (5, 3)))
    for r, j in enumerate(o):
        v = G[:, j]
        lo, hi = np.percentile(v[rng.integers(0, len(v), (4000, len(v)))].mean(1), [2.5, 97.5])
        whisk(a, r, v.mean(), lo, hi, MUTE if "control" in N[j] else BLUE)
        a.text(0.47, r, f"{v.mean():.2f}".replace("-", "−"), va="center", ha="right", size=8)
    rows(a, len(o), [N[j] for j in o])
    a.set_xlim(-0.13, 0.475)
    a.set_xlabel("Symmetric relevance gain, 95% interval (0 = chance)")
    save(f, "faithfulness")


def draw_all(ctx):
    y = ctx["y"]
    for n, g in dict(
        results=lambda: results(ctx),
        gains=lambda: gains(ctx),
        transfer=lambda: transfer(ctx),
        training=training,
        reliability=lambda: reliability(ctx),
        leaderboard=leaderboard,
        curves=lambda: curves(ctx),
        agreement=lambda: agreement(ctx),
        geography=geography,
        compute=compute,
        banner=banner,
        preprocessing=lambda: preprocessing(y),
        model_focus=lambda: model_focus(ctx),
        explain=explain,
        examples=lambda: examples(y),
        healpix=lambda: healpix(y),
        faithfulness=faithfulness,
    ).items():
        print(n)
        try:
            g()
        except (FileNotFoundError, ModuleNotFoundError) as e:
            print("  skipped, missing:", e)
