"""EfficientNetV2-M with targeted fixes. Same folds, schedule, augmentation and EMA rule as src/train.py; each fix is a config switch.

  res           704 instead of 480: raindrops and thin cirrus are small and faint.
  extra         3 extra input channels computed from the image: fine local contrast, broad local contrast, red/blue balance.
                extra=1: new stem weights start at zero. INVALID as a test: they only reached ~3% of the RGB weights.
                extra=2: they start from the pretrained brightness filters and the maps are scaled to the RGB signal.
                "use" in the log = strength of the extra-channel signal relative to the RGB signal after the first layer.
  tau           0 = plain cross-entropy, 1 = logit adjustment. Saved logits are always converted to the tau=1 convention, so
                src/final_blend.py can treat every run the same way (add the class prior once).
  soft + pairs  Label noise: target = (1-soft)*label + soft*teacher. The teacher for an image never saw that image AND never
                saw the validation fold (10 models, one per pair of held-out folds), so cross-validation stays honest.

Usage: python train_f.py --config cfg.json --data DIR --out DIR --seed 0 [--pairs 01,02,...] [--teacher pairs1.npz,pairs2.npz] [--smoke]"""

import argparse, copy, json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import train as T

NC = T.NC
mf1 = T.mf1


class StemPlus(nn.Module):
    """Pretrained RGB stem + a second stem for the extra channels."""

    def __init__(s, base, mode):
        super().__init__()
        s.base = base
        s.extra = copy.deepcopy(base)
        s.use = None
        w = base.weight.detach()
        s.register_buffer(
            "gain",
            torch.tensor([3.5, 2.2, 2.2] if mode == 2 else [1.0, 1.0, 1.0])[None, :, None, None],
            persistent=False,
        )
        with torch.no_grad():
            s.extra.weight.copy_(
                w.sum(1, keepdim=True).expand_as(w) / 3 if mode == 2 else torch.zeros_like(w)
            )

    def forward(s, x):
        a, b = s.base(x[:, :3]), s.extra(x[:, 3:] * s.gain)
        if not s.training:
            ac = lambda z: z.float().std((2, 3)).mean()
            s.use = (ac(b) / ac(a)).item()
        return a + b


def sky_channels(x, mu, sd):
    """x: normalised RGB, black outside the circle. Returns 3 maps in -1..1, zero outside the circle."""
    r = x.shape[-1]
    ax = (torch.arange(r, device=x.device) + 0.5) / r * 2 - 1
    m = ((ax[None] ** 2 + ax[:, None] ** 2) < 0.97**2).float()[None, None]
    rgb = (x.float() * sd + mu).clamp(0, 1)
    Y = rgb.mean(1, keepdim=True)

    def blur(k):  # mean over the sky only, so the black corners do not leak in
        g = lambda z: F.avg_pool2d(F.avg_pool2d(z, k, 1, k // 2), k, 1, k // 2)
        return g(Y * m) / g(m).clamp(min=1e-3)

    q = (rgb[:, :1] - rgb[:, 2:]) / (rgb[:, :1] + rgb[:, 2:] + 0.05)
    odd = lambda f: 2 * round(f * r / 2) + 1
    return (
        torch.cat(
            [
                torch.tanh(8 * (Y - blur(odd(0.02)))),
                torch.tanh(8 * (Y - blur(odd(0.08)))),
                torch.tanh(4 * (q + 0.1)),
            ],
            1,
        )
        * m
    )


class Net(T.FlatNet):
    def __init__(s, c, pretrained=True):
        super().__init__(c, pretrained)
        cfg = T.timm.data.resolve_model_data_config(s.backbone)
        s.register_buffer("mu_", torch.tensor(cfg["mean"])[None, :, None, None], persistent=False)
        s.register_buffer("sd_", torch.tensor(cfg["std"])[None, :, None, None], persistent=False)
        if c.get("extra"):
            s.backbone.conv_stem = StemPlus(s.backbone.conv_stem, int(c["extra"]))

    def fmap_of(s, x):
        if s.c.get("extra"):
            with torch.autocast(x.device.type, enabled=False):
                e = sky_channels(x, s.mu_, s.sd_)
            x = torch.cat([x, e], 1)
        return super().fmap_of(x)


def groups(net, c):
    G = T.groups(net, c)
    if c.get("extra"):
        p = net.backbone.conv_stem.extra.weight
        for g in G:
            g["params"] = [q for q in g["params"] if q is not p]
        G = [g for g in G if g["params"]] + [
            dict(params=[p], weight_decay=0, base=c["head_lr"], bb=True)
        ]
    return G


def fit(c, P, y, tr, va, hid, dev, seed, tag, teacher=None, light=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(c, not c.get("no_pretrained")).to(dev)
    P = P or T.Pipe(c["_data"], c["_paths"], c, net, dev)
    tau, sm, beta = c.get("tau", 1.0), c.get("smooth", 0.1), c.get("soft", 0.0)
    prior = torch.tensor(
        np.log(np.maximum(np.bincount(y[tr], minlength=NC), 1) / len(tr)),
        dtype=torch.float32,
        device=dev,
    )
    tgt = F.one_hot(torch.tensor(y), NC).float()
    if teacher is not None:
        assert np.isfinite(teacher[tr]).all(), "teacher missing for a training image"
        tgt[tr] = (1 - beta) * tgt[tr] + beta * torch.tensor(teacher[tr], dtype=torch.float32)
    tgt = (tgt * (1 - sm) + sm / NC).to(dev)
    opt = torch.optim.AdamW(groups(net, c), lr=1e-3)
    bs = c["batch"]
    spe = len(tr) // bs
    E = c["epochs"]
    he = c.get("head_epochs", 0)
    tot = E * spe
    tp = [p for p in net.parameters() if p.requires_grad]
    ema = [p.detach().clone() for p in tp]
    amp = lambda: torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda")
    hist = []
    st = 0

    def swap():
        for p, e in zip(tp, ema):
            t = p.data.clone()
            p.data.copy_(e)
            e.copy_(t)

    @torch.no_grad()
    def infer(idx, views):
        net.eval()
        O = []
        Fe = []
        for k in views:
            o = []
            fe = []
            for a in range(0, len(idx), bs * 2):
                with amp():
                    l, f = net(P.view(torch.as_tensor(idx[a : a + bs * 2], device=dev), k), True)
                o.append((l.float() + (tau - 1) * prior).cpu())
                fe.append(f.float().cpu())
            O.append(torch.cat(o))
            Fe.append(torch.cat(fe))
        return torch.stack(O, 1).numpy(), torch.stack(Fe).mean(0).numpy()

    pc = prior.cpu().numpy()
    for ep in range(E):
        t0 = time.time()
        net.train()
        if c.get("freeze_bn"):
            for m in net.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        perm = np.random.permutation(tr)[: spe * bs]
        L = []
        for b in range(spe):
            e = st / spe
            warm = min(1, (st + 1) / spe)
            cos = 0.5 * (1 + math.cos(math.pi * st / tot))
            bw = 0 if e < he else min(1, e - he + 1 / spe)
            for g in opt.param_groups:
                g["lr"] = g["base"] * cos * (bw if g["bb"] else warm)
            i = torch.as_tensor(perm[b * bs : (b + 1) * bs], device=dev)
            x = P.train(i)
            t = tgt[i]
            lam = float(np.random.beta(c["mixup"], c["mixup"])) if c.get("mixup") else 1.0
            q = torch.randperm(len(i), device=dev)
            x = lam * x + (1 - lam) * x[q]
            t = lam * t + (1 - lam) * t[q]
            with amp():
                o = net(x)
            l = -(F.log_softmax(o.float() + tau * prior, 1) * t).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            l.backward()
            nn.utils.clip_grad_norm_(tp, 1.0)
            opt.step()
            st += 1
            d = min(0.99, (1 + st) / (10 + st))
            torch._foreach_mul_(ema, d)
            torch._foreach_add_(ema, [p.detach() for p in tp], alpha=1 - d)
            L.append(l.detach())
        rec = dict(epoch=ep + 1, train_loss=float(torch.stack(L).mean()))
        if not light or ep == E - 1:
            swap()
            v = infer(va, [0])[0][:, 0] + pc
            swap()
            rec.update(
                val_acc=T.accuracy_score(y[va], v.argmax(1)), val_macro_f1=mf1(y[va], v.argmax(1))
            )
        if c.get("extra") and not light:
            rec["use"] = net.backbone.conv_stem.use
        rec["sec"] = time.time() - t0
        hist.append(rec)
        if ep % 4 == 3 or ep == E - 1:
            print(tag, {k: round(v, 4) for k, v in rec.items()}, flush=True)
        if not np.isfinite(rec["train_loss"]):
            raise RuntimeError("loss is not finite")
    swap()
    R = dict(hist=hist, prior=pc)
    R["val"], R["val_feat"] = infer(va, range(8))
    if not light:
        R["hid"], _ = infer(hid, range(8))
        R["state"] = {
            n: p.detach().half().cpu().contiguous()
            for n, p in net.state_dict().items()
            if p.is_floating_point()
        }
    del net, opt, ema, tp
    return R, P


def emit(**arrays):
    """Backup copy of the predictions in the job log (16-bit, compressed, base64), so a failed upload never loses a fold."""
    import base64, io

    b = io.BytesIO()
    np.savez_compressed(b, **{k: v.astype(np.float16) for k, v in arrays.items()})
    t = base64.b64encode(b.getvalue()).decode()
    n = 4000
    for i in range(0, len(t), n):
        print(f"B64 {i // n:03d}/{(len(t) - 1) // n + 1:03d} {t[i:i + n]}", flush=True)


def push(out, c, seed):
    """One upload per run: Hugging Face allows 128 commits per hour for the whole repository, shared by every plan. Never fatal."""
    if not c.get("repo"):
        return
    from huggingface_hub import HfApi

    for t in range(20):
        try:
            HfApi().upload_folder(
                folder_path=str(out),
                path_in_repo=f"exp_f/{c['name']}/seed{seed}",
                repo_id=c["repo"],
                commit_message=f"{c['name']} seed{seed}",
            )
            return
        except Exception as e:
            print("upload retry", t, str(e)[:200], flush=True)
            time.sleep(min(10 + 10 * t, 60))
    print("UPLOAD FAILED, use the B64 lines in this log", flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config")
    a.add_argument("--data")
    a.add_argument("--out")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--folds", default="0,1,2,3,4")
    a.add_argument("--pairs")
    a.add_argument("--teacher")
    a.add_argument("--smoke", action="store_true")
    a = a.parse_args()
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
            head_epochs=1,
            no_pretrained=not c.get("smoke_pretrained"),
            repo=None,
            res=c.get("smoke_res", 128),
        )
        hid = hid[:6]
    P = None
    t0 = time.time()
    cut = (
        (lambda tr, va: (np.random.default_rng(0).permutation(tr)[:16], va[:9]))
        if a.smoke
        else (lambda tr, va: (tr, va))
    )
    sm = lambda z: np.exp(z - z.max(-1, keepdims=True)) / np.exp(z - z.max(-1, keepdims=True)).sum(
        -1, keepdims=True
    )
    if a.pairs:
        S = {}
        for ij in a.pairs.split(","):
            i, j = int(ij[0]), int(ij[1])
            hold = (fold == i) | (fold == j)
            tr, va = cut(np.where(~hold)[0], np.where(hold)[0])
            R, P = fit(c, P, y, tr, va, hid, dev, 1000 + i * 10 + j, f"[pair {ij}]", light=True)
            q = np.full((N, NC), np.nan, np.float32)
            q[va] = sm(R["val"] + R["prior"]).mean(1)
            S["p" + ij] = q
            print(
                "PAIR DONE",
                ij,
                "macroF1",
                round(mf1(y[va], q[va].argmax(1)), 4),
                "min",
                round((time.time() - t0) / 60, 1),
                flush=True,
            )
            np.savez_compressed(out / "pairs.npz", **S)
        if not a.smoke:
            push(out, c, a.seed)
        print("RUN DONE pairs", flush=True)
        return
    TP = None
    if a.teacher:
        TP = {}
        [TP.update({k: z[k] for k in z.files}) for z in map(np.load, a.teacher.split(","))]
    oof = np.full((N, 8, NC), np.nan, np.float32)
    H = []
    hist = []
    feat = None
    per = []
    for k in map(int, a.folds.split(",")):
        tr, va = cut(np.where(fold != k)[0], np.where(fold == k)[0])
        te = None
        if TP:  # teacher for fold m = the model that saw neither fold m nor fold k
            te = np.full((N, NC), np.nan, np.float32)
            for m in range(5):
                if m != k:
                    te[fold == m] = TP[f"p{min(m, k)}{max(m, k)}"][fold == m]
        R, P = fit(c, P, y, tr, va, hid, dev, a.seed * 100 + k, f"[{c['name']} s{a.seed} f{k}]", te)
        oof[va] = R["val"]
        H.append(R["hid"])
        hist += [dict(r, fold=k, seed=a.seed) for r in R["hist"]]
        p = sm(R["val"] + R["prior"]).mean(1).argmax(1)
        if feat is None:
            feat = np.zeros((N, R["val_feat"].shape[1]), np.float16)
        feat[va] = R["val_feat"]
        per.append(dict(fold=k, macro_f1=mf1(y[va], p), acc=T.accuracy_score(y[va], p)))
        print(
            "FOLD DONE",
            c["name"],
            "seed",
            a.seed,
            per[-1],
            "min",
            round((time.time() - t0) / 60, 1),
            flush=True,
        )
        from safetensors.torch import save_file

        save_file(R["state"], str(out / f"fold{k}.safetensors"))
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        d = ~np.isnan(oof[:, 0, 0])
        np.savez_compressed(out / "preds.npz", oof=oof, hidden=np.stack(H), feat=feat)
        json.dump(
            dict(
                config={i: v for i, v in c.items() if i[0] != "_"},
                seed=a.seed,
                folds=per,
                minutes=(time.time() - t0) / 60,
                gpu=torch.cuda.get_device_name() if dev == "cuda" else dev,
                note="folds scored with class prior added",
            ),
            open(out / "metrics.json", "w"),
            indent=1,
        )
        ms = lambda z: np.log(sm(z).mean(1, keepdims=True) + 1e-7)
        print("B64 BEGIN", c["name"], a.seed, k)
        emit(val=ms(R["val"]), hid=ms(R["hid"]))
        if dev == "cuda":
            print("peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    if not a.smoke:
        push(out, c, a.seed)
    print(
        "RUN DONE",
        c["name"],
        "seed",
        a.seed,
        "folds",
        [round(x["macro_f1"], 4) for x in per],
        flush=True,
    )


if __name__ == "__main__":
    main()
