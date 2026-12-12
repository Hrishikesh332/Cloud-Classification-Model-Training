"""Plan H: self-training on the hidden images + models that use ALL labelled images.

Idea. The hidden images (validation + test) come from other observation days than the training images. A "teacher" (blend of
the finished 5-fold runs) labels them with soft probabilities; the student then trains on true labels + those pseudo-labels,
so it adapts to the hidden days. Everything else (folds, augmentation, schedule, EMA, last-epoch rule, 8 test views) is the
shared recipe of src/train.py, so results are comparable with the other plans.

  --mode cv    Honest test AND usable models. For fold k the student trains on the 4 other folds (true labels), on fold k with
               TEACHER labels only (the teacher's models never saw fold k) and on the hidden images with labels from the teacher
               models that held out fold k (hid_fold; the all-fold average would leak fold k labels into the score). It is
               scored on the true labels of fold k, which it never saw. That is exactly the situation of the hidden images.
  --mode full  No hold-out: all 1,381 labelled images + hidden pseudo-labels, one model per seed. Cannot be scored locally;
               its quality is estimated by the cv mode (which has 20% fewer true labels, so the estimate is conservative).

Saved logits use the tau=1 convention of the other plans (add the class prior once at prediction time).
Usage: python train_h.py --config cfg.json --data DIR --out DIR --teacher teacher.npz --mode cv|full [--seed 0] [--seeds 0,1,2] [--smoke]"""

import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import train as T

NC = T.NC
mf1 = T.mf1


def sm(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def fit(c, P, tgt, w, tr, va, yva, pred, dev, seed, tag):
    """tgt (n_all, 7) soft targets, w (n_all,) sample weights, tr = indices trained on, va = indices scored every epoch
    (may be empty), pred = {name: indices} predicted with 8 views at the end. Returns logits in the tau=1 convention.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = T.build(c, not c.get("no_pretrained")).to(dev)
    P = P or T.Pipe(c["_data"], c["_paths"], c, net, dev)
    tau, s = c.get("tau", 1.0), c.get("smooth", 0.1)
    cnt = (tgt[tr] * w[tr, None]).sum(0)
    prior = torch.tensor(np.log(np.maximum(cnt, 1e-3) / cnt.sum()), dtype=torch.float32, device=dev)
    pc = prior.cpu().numpy()
    Tg = torch.tensor(tgt * (1 - s) + s / NC, dtype=torch.float32, device=dev)
    W = torch.tensor(w, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(T.groups(net, c), lr=1e-3)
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
    print(
        tag,
        "train images",
        len(tr),
        "steps/epoch",
        spe,
        "trainable M",
        round(sum(p.numel() for p in tp) / 1e6, 2),
        flush=True,
    )

    def swap():
        for p, e in zip(tp, ema):
            t = p.data.clone()
            p.data.copy_(e)
            e.copy_(t)

    @torch.no_grad()
    def infer(idx, views):
        net.eval()
        O = []
        for k in views:
            o = []
            for a in range(0, len(idx), bs * 2):
                with amp():
                    l = net(P.view(torch.as_tensor(idx[a : a + bs * 2], device=dev), k))
                o.append((l.float() + (tau - 1) * prior).cpu())
            O.append(torch.cat(o))
        return torch.stack(O, 1).numpy()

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
            t = Tg[i]
            wi = W[i]
            lam = float(np.random.beta(c["mixup"], c["mixup"])) if c.get("mixup") else 1.0
            q = torch.randperm(len(i), device=dev)
            x = lam * x + (1 - lam) * x[q]
            t = lam * t + (1 - lam) * t[q]
            wi = lam * wi + (1 - lam) * wi[q]
            with amp():
                o = net(x)
            l = (-(F.log_softmax(o.float() + tau * prior, 1) * t).sum(1) * wi).sum() / wi.sum()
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
        if len(va):
            swap()
            v = infer(va, [0])[:, 0] + pc
            swap()
            rec.update(
                val_acc=float((v.argmax(1) == yva).mean()), val_macro_f1=mf1(yva, v.argmax(1))
            )
        rec["sec"] = time.time() - t0
        hist.append(rec)
        print(tag, {k: round(v, 4) for k, v in rec.items()}, flush=True)
        if not np.isfinite(rec["train_loss"]):
            raise RuntimeError("loss is not finite")
    swap()
    R = dict(hist=hist, prior=pc)
    print(tag, "training done, predicting", flush=True)
    for n, idx in pred.items():
        R[n] = infer(idx, range(8))
    R["state"] = {
        n: p.detach().half().cpu().contiguous()
        for n, p in net.state_dict().items()
        if p.is_floating_point()
        and (not c.get("lora") or ".A" in n or ".B" in n or not n.startswith("backbone"))
    }
    del net, opt, ema, tp
    return R, P


def push(out, c, name, seed, final=False):
    """Results go to a repo of their own (push_repo): the shared results repo allows 128 commits an hour in total and every job
    of every plan commits after each fold, so pushes there fail with HTTP 429. A mid-run push (no weights) may fail without
    stopping the run; the final push keeps trying for 30 minutes, alternating with the shared repo.
    """
    if not c.get("repo"):
        return True
    from huggingface_hub import HfApi

    repos = [c.get("push_repo", c["repo"]), c["repo"]]
    t0 = time.time()
    t = 0
    while True:
        r = repos[t % 2] if final else repos[0]
        try:
            HfApi().upload_folder(
                folder_path=str(out),
                path_in_repo=f"exp_h/{name}/seed{seed}",
                repo_id=r,
                commit_message=f"{name} seed{seed}",
                ignore_patterns=None if final else ["*.safetensors"],
            )
            print("pushed to", r, flush=True)
            return True
        except Exception as e:
            print(
                "upload attempt", t, "failed", r, str(e)[:160].replace("Error", "Err"), flush=True
            )
        t += 1
        if (not final and t >= 3) or time.time() - t0 > 1800:
            break
        time.sleep(20 if final else 5)
    if final:
        raise RuntimeError("upload failed")
    print("mid-run push skipped, training continues", flush=True)
    return False


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config")
    a.add_argument("--data")
    a.add_argument("--out")
    a.add_argument("--teacher")
    a.add_argument("--mode", default="cv")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--seeds", default="0,1,2,3,4")
    a.add_argument("--folds", default="0,1,2,3,4")
    a.add_argument("--smoke", action="store_true")
    a = a.parse_args()
    torch.set_num_threads(8)
    c = json.load(open(a.config))
    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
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
    te = np.load(a.teacher)
    toof, thid = te["oof"].astype(np.float64), te["hid"].astype(np.float64)
    assert (
        toof.shape == (N, NC)
        and thid.shape == (len(hid), NC)
        and np.isfinite(toof).all()
        and np.isfinite(thid).all()
    ), "teacher does not match the data"
    thf = (
        te["hid_fold"].astype(np.float64) if "hid_fold" in te.files else None
    )  # (5, 352, 7): hidden labels from the models that held out fold k
    sharp = lambda p: (lambda q: q / q.sum(1, keepdims=True))(p ** (1 / c.get("pl_temp", 1.0)))
    plw = c.get("pl_w", 1.0)
    name = f"{c['name']}_{a.mode}"
    PRIOR = np.log(np.bincount(y, minlength=NC) / N)
    nat = lambda z: sm(np.log(sm(z).mean(1) + 1e-7) + PRIOR)
    tgt = np.zeros((len(ids), NC))
    tgt[np.arange(N), y] = 1
    tgt[hid] = sharp(thid)
    w = np.ones(len(ids))
    w[hid] = plw
    print(
        "teacher on its own held-out images: F1",
        round(mf1(y, toof.argmax(1)), 4),
        "| hidden pseudo-label class counts",
        np.bincount(thid.argmax(1), minlength=NC),
        "| mode",
        a.mode,
        "pl_w",
        plw,
        flush=True,
    )
    if a.smoke:
        c.update(
            epochs=2,
            batch=4,
            head_epochs=1,
            no_pretrained=True,
            repo=None,
            res=c.get("smoke_res", 128),
        )
        hid = hid[:6]
    cut = (
        (lambda tr, va: (np.random.default_rng(0).permutation(tr)[:16], va[:9]))
        if a.smoke
        else (lambda tr, va: (tr, va))
    )
    P = None
    t0 = time.time()
    hist = []
    H = []
    from safetensors.torch import save_file

    if a.mode == "cv":
        oof = np.full((N, 8, NC), np.nan, np.float32)
        per = []
        for k in map(int, a.folds.split(",")):
            trl, va = cut(np.where(fold != k)[0], np.where(fold == k)[0])
            t = tgt.copy()
            t[va] = sharp(toof[va])
            ww = w.copy()
            ww[va] = plw
            if c.get(
                "pl_hidden", True
            ):  # hidden pseudo-labels must not carry labels of fold k either
                assert (
                    thf is not None
                ), "teacher file has no hid_fold: rebuild it with make_teacher.py (cv score would be optimistic)"
                t[N:] = sharp(thf[k])
            tr = np.concatenate(
                [trl]
                + ([va] if c.get("pl_val", True) else [])
                + ([hid] if c.get("pl_hidden", True) else [])
            )  # pl_val=pl_hidden=false: plain supervised 5-fold run
            R, P = fit(
                c,
                P,
                t,
                ww,
                tr,
                va,
                y[va],
                dict(val=va, hid=hid),
                dev,
                a.seed * 100 + k,
                f"[{name} s{a.seed} f{k}]",
            )
            oof[va] = R["val"]
            H.append(R["hid"])
            hist += [dict(r, fold=k, seed=a.seed) for r in R["hist"]]
            ps = nat(R["val"])
            pt = toof[va]
            pb = np.sqrt(ps * pt)
            per.append(
                dict(
                    fold=k,
                    student=mf1(y[va], ps.argmax(1)),
                    teacher=mf1(y[va], pt.argmax(1)),
                    both=mf1(y[va], pb.argmax(1)),
                    student_acc=float((ps.argmax(1) == y[va]).mean()),
                    agree_with_teacher=float((ps.argmax(1) == pt.argmax(1)).mean()),
                )
            )
            print(
                "FOLD DONE",
                name,
                "seed",
                a.seed,
                {i: round(v, 4) for i, v in per[-1].items()},
                "min",
                round((time.time() - t0) / 60, 1),
                flush=True,
            )
            save_file(R["state"], str(out / f"fold{k}.safetensors"))
            pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
            d = ~np.isnan(oof[:, 0, 0])
            po = nat(oof[d])
            summ = dict(
                student=mf1(y[d], po.argmax(1)),
                teacher=mf1(y[d], toof[d].argmax(1)),
                both=mf1(y[d], np.sqrt(po * toof[d]).argmax(1)),
                student_acc=float((po.argmax(1) == y[d]).mean()),
                n=int(d.sum()),
            )
            np.savez_compressed(out / "preds.npz", oof=oof, hidden=np.stack(H))
            json.dump(
                dict(
                    config={i: v for i, v in c.items() if i[0] != "_"},
                    mode="cv",
                    seed=a.seed,
                    teacher=str(a.teacher),
                    folds=per,
                    pooled=summ,
                    minutes=(time.time() - t0) / 60,
                    gpu=torch.cuda.get_device_name() if dev == "cuda" else dev,
                ),
                open(out / "metrics.json", "w"),
                indent=1,
            )
            if not a.smoke:
                push(out, c, name, a.seed, final=(k == int(a.folds.split(",")[-1])))
            if dev == "cuda":
                print("peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        print(
            "RUN DONE",
            name,
            "seed",
            a.seed,
            "pooled",
            {i: round(v, 4) for i, v in summ.items()},
            flush=True,
        )
    else:
        tr = np.concatenate([np.arange(N), hid])
        per = []
        if a.smoke:
            tr = np.concatenate([np.random.default_rng(0).permutation(N)[:16], hid])
        for s in map(int, a.seeds.split(",")):
            R, P = fit(
                c,
                P,
                tgt,
                w,
                tr,
                np.array([], int),
                None,
                dict(hid=hid),
                dev,
                1000 + s,
                f"[{name} seed {s}]",
            )
            H.append(R["hid"])
            hist += [dict(r, seed=s) for r in R["hist"]]
            ps = nat(R["hid"])
            pa = nat(np.concatenate(H, 1))
            per.append(
                dict(
                    seed=s,
                    agree_with_teacher=float((ps.argmax(1) == thid[: len(hid)].argmax(1)).mean()),
                    all_seeds_agree_with_teacher=float(
                        (pa.argmax(1) == thid[: len(hid)].argmax(1)).mean()
                    ),
                    class_counts=np.bincount(pa.argmax(1), minlength=NC).tolist(),
                )
            )
            print("SEED DONE", name, per[-1], "min", round((time.time() - t0) / 60, 1), flush=True)
            save_file(R["state"], str(out / f"full_seed{s}.safetensors"))
            pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
            np.savez_compressed(out / "preds.npz", hidden=np.stack(H))
            json.dump(
                dict(
                    config={i: v for i, v in c.items() if i[0] != "_"},
                    mode="full",
                    teacher=str(a.teacher),
                    seeds=per,
                    minutes=(time.time() - t0) / 60,
                    gpu=torch.cuda.get_device_name() if dev == "cuda" else dev,
                ),
                open(out / "metrics.json", "w"),
                indent=1,
            )
            if not a.smoke:
                push(out, c, name, a.seed, final=(s == int(a.seeds.split(",")[-1])))
        print("RUN DONE", name, "seeds", a.seeds, flush=True)


if __name__ == "__main__":
    main()
