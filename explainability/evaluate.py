"""python evaluate.py [findings] [faithfulness] [sanity] [splitsky]   (default: all). Writes results/*.npz|csv. Resumable."""

import time, copy, pickle
from core import *
from masks import hardware_mask, drop_mask, inpaint

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
N_PER_CLASS, N_SANITY, N_SPLIT = 7, 7, 21
STEPS = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0])  # fraction of sky cells replaced
CI = np.argwhere(IN)


def setup():
    fo, U, nets, oof = fit_probe()
    k = fo.fold.values
    for j, n in enumerate(nets):
        set_reference(n, U[np.random.default_rng(j).permutation(np.where(k != j)[0])[:300]])
    return fo, U, nets, oof


def softmax(a):
    a = a - a.max(-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(-1, keepdims=True)


def predict(U, fold, nets, bs=48):
    """Out-of-fold logits for (possibly edited) images; the backbone is shared so each image needs one pass."""
    o = []
    with torch.no_grad():
        for a in range(0, len(U), bs):
            f = nets[0].features(to_x(U[a : a + bs]))[0].mean((2, 3))
            o.append(
                np.stack(
                    [
                        (f[i] @ nets[j].W.T + nets[j].b).cpu().numpy()
                        for i, j in enumerate(fold[a : a + bs])
                    ]
                )
            )
    return np.concatenate(o)


def findings(fo, U, nets, oof):
    """Cheap whole-dataset analysis: exact evidence map for every image, plus causal shortcut tests."""
    y, k = fo.label.values, fo.fold.values
    p = oof.argmax(1)
    rng = np.random.default_rng(0)
    E = np.zeros((len(y), 7, 14, 14), np.float32)  # exact evidence for ALL seven classes
    with torch.no_grad():
        for a in range(0, len(y), 32):
            f = nets[0].features(to_x(U[a : a + 32]))[0]
            for i in range(len(f)):
                n = nets[k[a + i]]
                E[a + i] = torch.einsum("chw,kc->khw", f[i] - n.ref[0][0], n.W).cpu().numpy() / 196
    base = np.stack([n.head(*n.ref)[0].cpu().numpy() for n in nets])[k]
    err = np.abs(E.sum((2, 3)) + base - oof).max()
    print("largest completeness error over all images and classes", err)
    hw, med = hardware_mask(U)
    rot = hw[::-1, ::-1].copy()  # control: same shape on the opposite side of the sky
    R_ = dict(E=E, oof=oof, y=y, completeness=err, hw=hw, med=med)
    R_["no_hw"] = predict(np.stack([inpaint(u, hw) for u in U]), k, nets)
    R_["no_rot"] = predict(np.stack([inpaint(u, rot) for u in U]), k, nets)
    print("hardware done")
    # raindrops, removal: Cb/Ns images with detected drops. control = same blobs rotated 180 degrees
    ids = np.array(
        [i for i in np.where(y == 1)[0] if drop_mask(U[i], hw).sum() > 0.003 * DISC.sum()]
    )
    M = [drop_mask(U[i], hw) for i in ids]
    R_["rm_ids"] = ids
    R_["rm"] = predict(np.stack([inpaint(U[i], m) for i, m in zip(ids, M)]), k[ids], nets)
    R_["rm_ctrl"] = predict(
        np.stack([inpaint(U[i], m[::-1, ::-1]) for i, m in zip(ids, M)]), k[ids], nets
    )
    # raindrops, insertion: multiply real drops (image / inpainted image) onto Stratus skies. control = same blobs, texture from another Stratus sky
    st = rng.permutation(np.where((y == 4) & (p == 4))[0])[:100]
    don = rng.choice(np.argsort([-m.sum() for m in M])[:20], len(st))
    A, B = [], []
    for s, d in zip(st, don):
        m = cv2.GaussianBlur(M[d].astype(np.float32), (0, 0), 1)[..., None]
        u = U[ids[d]].astype(np.float32) + 1
        r = u / (inpaint(U[ids[d]], M[d]).astype(np.float32) + 1)
        A.append(np.clip(U[s] * (1 + m * (r - 1)), 0, 255).astype(np.uint8))
        o = U[rng.choice(st)].astype(np.float32) + 1
        q = o / (inpaint((o - 1).astype(np.uint8), M[d]).astype(np.float32) + 1)
        B.append(np.clip(U[s] * (1 + m * (q - 1)), 0, 255).astype(np.uint8))
    R_.update(
        ins_ids=st,
        ins=predict(np.stack(A), k[st], nets),
        ins_ctrl=predict(np.stack(B), k[st], nets),
        ins_ex=np.stack(A[:6]),
        ins_don=ids[don[:6]],
    )

    # what kind of cue matters? the same pictures with one property destroyed
    def shuffle(u):
        v = u.copy()
        s = 64
        c = [
            (r, q)
            for r in range(0, R, s)
            for q in range(0, R, s)
            if DISC[r : r + s, q : q + s].all()
        ]
        for (r, q), j in zip(c, rng.permutation(len(c))):
            v[r : r + s, q : q + s] = u[c[j][0] : c[j][0] + s, c[j][1] : c[j][1] + s]
        return v

    cue = {
        "No colour": lambda u: np.repeat(
            (u @ np.array([0.299, 0.587, 0.114]))[..., None], 3, 2
        ).astype(np.uint8),
        "No fine texture": lambda u: cv2.GaussianBlur(u, (0, 0), 4) * DISC[..., None],
        "No layout": shuffle,
    }
    for q, f in cue.items():
        R_["cue_" + q] = predict(np.stack([f(u) for u in U]), k, nets)
        print(q, "done")
    np.savez_compressed(OUT / "findings.npz", **R_)


def order_curves(net, x, t, A):
    """Pixel flipping. Returns P(target) for every method x {most relevant first, least relevant first} x occluder x step."""
    g = torch.Generator().manual_seed(1)
    other = net.donor
    fills = {"blur": blur(x), "mean": mean_fill(x), "other sky": other}
    n = len(CI)
    out = np.zeros((len(A), 2, 3, len(STEPS)), np.float32)
    p0 = float(logits(net, x).softmax(1)[0, t])
    X, idx = [], []
    for a, m in enumerate(A):
        v = m[IN] + 1e-9 * np.random.default_rng(0).random(n)
        o = np.argsort(-v)
        for d, q in enumerate((o, o[::-1])):
            for s, fr in enumerate(STEPS):
                M = np.zeros((G, G), np.float32)
                c = CI[q[: round(fr * n)]]
                M[c[:, 0], c[:, 1]] = 1
                X.append(M)
                idx.append((a, d, s))
    X = torch.tensor(np.stack(X), device=DEV)[:, None]
    idx = np.array(idx)
    for f, b in enumerate(fills.values()):
        full = float(logits(net, b if f == 2 else x * 0 + b)[0].softmax(0)[t])
        v = np.zeros(len(idx), np.float32)
        v[idx[:, 2] == 0] = p0
        e = idx[:, 2] == len(STEPS) - 1
        todo = np.where((idx[:, 2] > 0))[0]
        for a in range(0, len(todo), 48):
            j = todo[a : a + 48]
            m = F.interpolate(X[j], (R, R), mode="nearest")
            v[j] = logits(net, x * (1 - m) + b * m).softmax(1)[:, t].cpu().numpy()
        out[idx[:, 0], idx[:, 1], f, idx[:, 2]] = v
    return out


def faithfulness(fo, U, nets, oof):
    y, k = fo.label.values, fo.fold.values
    rng = np.random.default_rng(7)
    pick = np.stack(
        [rng.permutation(np.where(y == c)[0])[:N_PER_CLASS] for c in range(7)], 1
    ).ravel()
    f = OUT / "faithfulness.pkl"
    D = pickle.load(open(f, "rb")) if f.exists() else {}
    for z, i in enumerate(pick):
        if i in D:
            continue
        t0 = time.time()
        net = nets[k[i]]
        x = to_x(U[i : i + 1])
        t = int(oof[i].argmax())
        A, T = [], []
        net.donor = to_x(U[rng.choice(np.where((k != k[i]) & (y != t))[0])][None])
        for m in METHODS.values():
            s = time.time()
            A.append(m(net, x, t))
            T.append(time.time() - s)
        D[i] = dict(target=t, maps=np.stack(A), sec=T, curves=order_curves(net, x, t, A))
        pickle.dump(D, open(f, "wb"))
        print("faithfulness", z + 1, "/", len(pick), round(time.time() - t0), "s", flush=True)


def randomise(net, what, seed=0):
    """Shuffle the learned weights inside each tensor: same statistics, knowledge destroyed."""
    n = copy.deepcopy(net)
    n._lrp = None
    g = torch.Generator().manual_seed(seed)

    def sh(p):
        p.data = p.data.flatten()[torch.randperm(p.numel(), generator=g).to(p.device)].reshape(
            p.shape
        )

    sh(n.W)
    if what != "head":
        for p in n.body[7].parameters() if what == "head + last block" else n.body.parameters():
            sh(p)
    return n


def sanity(fo, U, nets, oof):
    from scipy.stats import spearmanr

    y, k = fo.label.values, fo.fold.values
    D = pickle.load(open(OUT / "faithfulness.pkl", "rb"))
    ids = list(D)[:N_SANITY]
    rows = []
    B = {}
    for i in ids:
        x = to_x(U[i : i + 1])
        t = D[i]["target"]
        for w in ("head", "head + last block", "everything"):
            if (w, k[i]) not in B:
                n = randomise(nets[k[i]], w)
                set_reference(n, U[np.where(k != k[i])[0][:64]])
                B[w, k[i]] = n
            for a, (q, m) in enumerate(METHODS.items()):
                if "control" in q:
                    continue
                r = m(B[w, k[i]], x, t)[IN]
                rows.append(
                    dict(
                        image=i,
                        stage=w,
                        method=q,
                        rho=spearmanr(r, D[i]["maps"][a][IN])[0] if np.ptp(r) > 0 else 0.0,
                    )
                )
        pd.DataFrame(rows).to_csv(OUT / "sanity.csv", index=False)
        print("sanity", i, flush=True)


def splitsky(fo, U, nets, oof):
    """Ground-truth localisation: left half from sky A, right half from sky B. The map for class A must prefer A's half."""
    from sklearn.metrics import roc_auc_score

    y, k = fo.label.values, fo.fold.values
    P = softmax(oof)
    rng = np.random.default_rng(3)
    X = np.arange(R)[None, :, None] < R // 2
    left = (np.arange(G) < G // 2)[None].repeat(G, 0)[IN]
    rows, ex = [], []
    good = [np.where((y == c) & (P[:, c] > 0.9))[0] for c in range(7)]
    tries = 0
    while len(ex) < N_SPLIT and tries < 500:
        tries += 1
        a, b = rng.choice(7, 2, replace=False)
        j = rng.integers(5)
        ia, ib = [
            rng.choice(good[c][k[good[c]] == j]) if (k[good[c]] == j).any() else -1 for c in (a, b)
        ]
        if min(ia, ib) < 0:
            continue
        u = np.where(X, U[ia], U[ib]).astype(np.uint8)
        x = to_x(u[None])
        net = nets[j]
        L = logits(net, x)[0].softmax(0).cpu().numpy()
        t, side = (a, left) if len(ex) % 2 == 0 else (b, ~left)
        M = []
        for q, m in METHODS.items():
            r = m(net, x, int(t))
            M.append(r)
            rows.append(
                dict(
                    pair=len(ex),
                    method=q,
                    auc=roc_auc_score(side, r[IN]),
                    a=a,
                    b=b,
                    target=t,
                    p_target=L[t],
                )
            )
        ex.append(
            dict(
                u=u,
                a=a,
                b=b,
                target=t,
                maps=np.stack(M),
                other=reference_evidence(net, x, int(b if t == a else a)),
            )
        )
        pd.DataFrame(rows).to_csv(OUT / "splitsky.csv", index=False)
        pickle.dump(ex, open(OUT / "splitsky.pkl", "wb"))
        print("split sky", len(ex), flush=True)


if __name__ == "__main__":
    S = setup()
    for s in sys.argv[1:] or ["findings", "faithfulness", "sanity", "splitsky"]:
        t = time.time()
        globals()[s](*S)
        print("==", s, round((time.time() - t) / 60, 1), "min", flush=True)
