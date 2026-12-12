"""Phase 0: cache all images at 448px (uint8 RGB) and extract frozen DINOv2 embeddings.

Outputs:
  data/cache/img448.npy   uint8 [N,448,448,3], row order = manifest order
  data/cache/dino_emb.npy float32 [N,1536] (CLS + mean patch token, avg of 4 flips/rotations)
"""

import os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, cv2, torch, timm

S = 448
os.makedirs("data/cache", exist_ok=True)
m = pd.read_csv("data/manifest.csv")


def load(p):
    a = cv2.imread("data/" + p, cv2.IMREAD_UNCHANGED)  # BGRA
    rgb = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2RGB)
    rgb[a[..., 3] == 0] = 0
    return cv2.resize(rgb, (S, S), interpolation=cv2.INTER_AREA)


t = time.time()
if os.path.exists("data/cache/img448.npy"):
    X = np.load("data/cache/img448.npy")
else:
    with ThreadPoolExecutor(12) as ex:
        X = np.stack(list(ex.map(load, m.path)))
    np.save("data/cache/img448.npy", X)
print("cache", X.shape, X.dtype, f"{time.time()-t:.1f}s")

dev = "cuda"
model = (
    timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=S)
    .to(dev)
    .eval()
)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255

t = time.time()
out = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for i in range(0, len(X), 64):
        x = torch.from_numpy(X[i : i + 64]).to(dev).permute(0, 3, 1, 2).float()
        x = (x - mean) / std
        f = 0
        for v in (x, x.flip(3), torch.rot90(x, 1, (2, 3)), torch.rot90(x, 2, (2, 3))):
            tok = model.forward_features(v).float()
            f = f + torch.cat([tok[:, 0], tok[:, 1:].mean(1)], 1)
        out.append((f / 4).cpu().numpy())
E = np.concatenate(out).astype(np.float32)
np.save("data/cache/dino_emb.npy", E)
print("emb", E.shape, f"{time.time()-t:.1f}s")

# near-duplicate statistics (un-augmented view would be stricter, this is a first look)
En = E / np.linalg.norm(E, axis=1, keepdims=True)
sim = En @ En.T
np.fill_diagonal(sim, -1)
nn = sim.max(1)
print(
    "NN cosine sim quantiles (1,10,25,50,75,90,99,max):",
    np.round(np.quantile(nn, [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1]), 4),
)
for th in (0.9, 0.95, 0.97, 0.98, 0.99, 0.995):
    print(f"th {th}: images with a neighbour above = {(nn > th).sum()}")
