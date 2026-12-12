"""Image-level preprocessing methods. Each takes an RGB uint8 square fisheye image (black outside the circle) and returns the
same format. Every method looks at ONE image only, so nothing can leak between folds. Raindrops are never blurred away."""

import cv2, numpy as np


def disc(r):
    ax = (np.arange(r) + 0.5) / r * 2 - 1
    return np.hypot(*np.meshgrid(ax, ax))


def fill(img, m):  # black corners would distort every local statistic at the horizon
    x = img.copy()
    x[~m] = img[m].mean(0).astype(img.dtype)
    return x


def mblur(z, m, s):  # Gaussian mean over the sky only
    w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)
    return cv2.GaussianBlur(z * m, (0, 0), s) / np.maximum(w, 1e-3)


def relight(img, Y, Y2, m):  # change brightness, keep colour ratios
    return np.where(
        m[..., None], np.clip(img * (Y2 / np.maximum(Y, 1))[..., None], 0, 255), 0
    ).astype(np.uint8)


lum = lambda x: x.astype(np.float32) @ np.float32([0.299, 0.587, 0.114])


def clahe(img, clip=3.0, tiles=8):
    """Strong local contrast on lightness; colour kept."""
    m = disc(len(img)) < 1
    lab = cv2.cvtColor(fill(img, m), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clip, (tiles, tiles)).apply(lab[..., 0])
    y = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    y[~m] = 0
    return y


def flat(img):
    """Homomorphic: divide out the smooth light field (sun glow, dark horizon), keep cloud texture."""
    m = disc(len(img)) < 0.985
    L = np.log(lum(img) + 4)
    base = mblur(L, m, len(img) * 0.12)
    mu = L[m].mean()
    return relight(img, lum(img), np.exp(mu + 0.35 * (base - mu) + 1.3 * (L - base)) - 4, m)


def expo(img):
    """Exposure normalisation: one gamma curve per image that brings the median sky brightness to the same level."""
    m = disc(len(img)) < 0.985
    Y = np.clip(lum(img), 1, 254)
    g = np.clip(np.log(0.45) / np.log(np.median(Y[m]) / 255), 0.4, 2.5)
    return relight(img, Y, 255 * (Y / 255) ** g, m)


def detail(img):
    """Multi-scale sharpening: fine (drops, ripples), middle (Ac/Cc cells) and broad (Cu, Sc) structure boosted."""
    m = disc(len(img)) < 0.985
    Y = lum(img)
    p = [Y] + [mblur(Y, m, len(img) * s) for s in (0.004, 0.015, 0.05)]
    return relight(
        img,
        Y,
        np.clip(p[3] + 1.8 * (p[0] - p[1]) + 1.8 * (p[1] - p[2]) + 1.5 * (p[2] - p[3]), 1, 255),
        m,
    )


def sky(img):
    """Drastic: replaces RGB by the three quantities sky imagers use. Red/blue ratio (cloud vs blue sky), brightness, local contrast."""
    m = disc(len(img)) < 0.985
    f = img.astype(np.float32)
    q = (f[..., 0] - f[..., 2]) / (f[..., 0] + f[..., 2] + 10)
    Y = lum(img)
    d = Y - mblur(Y, m, len(img) * 0.03)
    sd = np.sqrt(mblur(d * d, m, len(img) * 0.1)) + 4
    o = np.stack(
        [np.clip((q + 0.45) / 0.6, 0, 1) * 255, Y, np.clip(0.5 + d / sd * 0.18, 0, 1) * 255], -1
    )
    return np.where(m[..., None], o, 0).astype(np.uint8)


def zenith(img, p=1.45):
    """Geometry: magnifies the overhead sky and squeezes the horizon, without cutting anything off."""
    r = len(img)
    ax = ((np.arange(r) + 0.5) / r * 2 - 1).astype(np.float32)
    X, Y = np.meshgrid(ax, ax)
    R = np.hypot(X, Y)
    k = np.maximum(R, 1e-6) ** (p - 1)
    t = lambda a: ((a * k + 1) * r / 2 - 0.5).astype(np.float32)
    y = cv2.remap(img, t(X), t(Y), cv2.INTER_CUBIC)
    y[R >= 1] = 0
    return y


M = dict(clahe=clahe, flat=flat, expo=expo, detail=detail, sky=sky, zenith=zenith)
