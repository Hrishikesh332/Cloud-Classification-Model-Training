"""Automatic masks for the two suspected shortcuts: fixed site hardware and raindrops on the dome."""

from core import *


def hardware_mask(U):
    """Pixels that are fine structure in the MEDIAN image of all skies: clouds average out, the mast and building do not."""
    med = (
        np.median(U[np.random.default_rng(0).permutation(len(U))[:400]], 0)
        .astype(np.uint8)
        .max(2)
        .astype(np.float32)
    )
    er = cv2.erode(DISC.astype(np.uint8), np.ones((5, 5))) > 0
    n = lambda a, k: cv2.GaussianBlur(a, (0, 0), k)
    D = DISC.astype(np.float32)
    bg = n(med * D, 18) / np.maximum(n(D, 18), 1e-3)
    m = ((np.abs(med - bg) > 9) & er).astype(np.uint8)
    k, L, st, _ = cv2.connectedComponentsWithStats(m)
    m = np.isin(L, [i for i in range(1, k) if st[i, 4] >= 25]).astype(np.uint8)
    return cv2.dilate(m, np.ones((5, 5))) > 0, med


def drop_mask(u, hw):
    """Dark compact blobs (black-hat at raindrop scale) inside the dome, away from the hardware."""
    g = cv2.GaussianBlur(u, (0, 0), 1.5).min(2)
    bh = cv2.morphologyEx(
        g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    )
    X, Y = np.meshgrid(_a := (np.arange(R) + 0.5) / R * 2 - 1, _a)
    ok = (np.hypot(X, Y) < 0.93) & ~(cv2.dilate(hw.astype(np.uint8), np.ones((9, 9))) > 0)
    m = ((bh > 14) & ok).astype(np.uint8)
    k, L, st, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, k) if 20 <= st[i, 4] <= 1500]
    return cv2.dilate(np.isin(L, keep).astype(np.uint8), np.ones((5, 5))) > 0


def inpaint(u, m):
    return cv2.inpaint(u, m.astype(np.uint8), 5, cv2.INPAINT_TELEA) * DISC[..., None]
