"""Optional preprocessing, switched on with a "prep" block in a config. Nothing here uses labels or other images, so
it cannot leak between folds. Raindrops are kept on purpose (strong cue for class 1): no blur, inpainting or cleaning.

  clahe   Local contrast (CLAHE) on the L channel only, so colour is kept. Brings out thin cirrus and the cell
          structure that separates Sc/As from Stratus.
  rim     Radius kept, 1 = full circle. Below 1 hides the interpolated edge of the lens, not the horizon.
  p_clahe Train: chance that an image is mixed with its CLAHE version, by a random amount 0..1.
  tta     Test: CLAHE share used in the 4 flipped views. The 4 unflipped views stay raw, so both versions are averaged.
  gamma   Train: random exposure curve, exponent in exp(+-gamma). Imitates sun and auto-exposure changes.
  sat     Train: random saturation +-sat. Mild, because blue vs white vs grey carries label information.
"""

import cv2, numpy as np, torch


def circle(r, rim=1.0):
    ax = (np.arange(r) + 0.5) / r * 2 - 1
    return ax[None] ** 2 + ax[:, None] ** 2 < rim**2


def clahe_rgb(img, clip=2.0, tiles=8):
    """img: RGB uint8, black outside the circle. The outside is filled with the sky mean first, because black corners
    would otherwise distort the histograms of the tiles at the horizon."""
    m = circle(len(img))
    x = img.copy()
    x[~m] = img[m].mean(0).astype(np.uint8)
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clip, (tiles, tiles)).apply(lab[..., 0])
    y = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    y[~m] = 0
    return y


def colour(x, on, gamma, sat):
    """x: B,3,H,W in 0..1 on any device. `on` is the circle mask, kept at zero outside."""
    u = lambda a: (torch.rand(len(x), 1, 1, 1, device=x.device) * 2 - 1) * a
    x = x.clamp(1e-4, 1) ** torch.exp(u(gamma))
    g = (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
    return (g + (x - g) * (1 + u(sat))).clamp(0, 1) * on
