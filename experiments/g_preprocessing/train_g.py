"""Rewrites every image with one method from methods.py, then runs the unchanged shared trainer (src/train.py).
Usage: python train_g.py --method clahe --config cfg.json --data DIR --out DIR --seed 0     Results go to exp_g/<name>/seed<k>."""

import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H.parents[1] / "src")]
import cv2, methods


def one(a):
    p, m = a
    cv2.imwrite(p, methods.M[m](cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))[..., ::-1])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--method")
    a.add_argument("--config")
    a.add_argument("--data")
    a, rest = a.parse_known_args()
    t = time.time()
    ps = sorted(map(str, (Path(a.data) / "skyclass-dataset/images").glob("*.png")))
    assert len(ps) == 1733, len(ps)
    if a.method != "raw":  # overwrites the images, so only ever on a disposable copy
        assert (Path(a.data) / "DISPOSABLE_COPY").exists(), "refusing to overwrite original images"
        with ProcessPoolExecutor(8) as ex:
            list(ex.map(one, [(p, a.method) for p in ps], chunksize=16))
    print("preprocessed", len(ps), "images with", a.method, round(time.time() - t), "s", flush=True)
    import train as T

    def push(out, c, seed):
        """Predictions of the newest fold go to the job log (the Hub limits commits per hour; the log does not)."""
        import base64, hashlib, io, numpy as np, pandas as pd

        k = json.load(open(out / "metrics.json"))["folds"][-1]["fold"]
        z = np.load(out / "preds.npz")
        va = np.where(pd.read_csv(Path(a.data) / "folds.csv").fold.values == k)[0]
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

    T.push = push
    T.faulthandler.dump_traceback_later = (
        lambda *a, **k: None
    )  # its periodic dump crashed one job (exit 139)
    c = json.load(open(a.config))
    c["name"] = f"g_{a.method}_" + c["name"]
    json.dump(c, open("/tmp/cfg.json", "w"))
    sys.argv = ["train.py", "--config", "/tmp/cfg.json", "--data", a.data] + rest
    T.main()
