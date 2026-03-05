"""
Unsharp Masking Module
======================
Image sharpening via the unsharp mask technique, built with NumPy only.
PIL is used solely for loading/saving images.

Usage:
    from module_unsharp_mask import unsharp_mask
    from PIL import Image
    import numpy as np

    img    = np.array(Image.open("photo.jpg"))
    result = unsharp_mask(img, kernel_size=5, sigma=1.0, amount=1.5)
    Image.fromarray(result).save("sharpened.jpg")
"""

import numpy as np


# ── 1. Gaussian blur (helper) ──────────────────────────────────────────
def _gaussian_blur(image: np.ndarray, kernel_size: int, sigma: float) -> np.ndarray:
    """
    Blur an image with a separable 1-D Gaussian kernel.

    G(x) = exp(-x² / 2σ²),  normalised so weights sum to 1.
    Applied along rows then columns → O(k·N) instead of O(k²·N).
    Borders are handled with mirror (reflect) padding to avoid dark edges.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    ax = np.arange(kernel_size) - kernel_size // 2
    k  = np.exp(-ax**2 / (2 * sigma**2))
    k /= k.sum()

    def _pass(arr, axis):
        pad = len(k) // 2
        pw  = [(0, 0)] * arr.ndim
        pw[axis] = (pad, pad)
        p   = np.pad(arr.astype(np.float64), pw, mode='reflect')
        out = np.zeros_like(arr, dtype=np.float64)
        for i, w in enumerate(k):
            sl = [slice(None)] * arr.ndim
            sl[axis] = slice(i, i + arr.shape[axis])
            out += w * p[tuple(sl)]
        return out

    if image.ndim == 2:
        return np.clip(_pass(_pass(image, 0), 1), 0, 255).astype(np.uint8)
    channels = [_pass(_pass(image[:, :, c], 0), 1) for c in range(image.shape[2])]
    return np.clip(np.stack(channels, axis=-1), 0, 255).astype(np.uint8)


# ── 2. Unsharp mask ────────────────────────────────────────────────────
def unsharp_mask(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float     = 1.0,
    amount: float    = 1.5,
    threshold: int   = 0,
) -> np.ndarray:
    """
    Sharpen an image using the unsharp masking formula:

        mask      = original − blurred          (high-frequency detail)
        sharpened = original + amount × mask    (boost that detail)

    Parameters
    ----------
    image       : HxW or HxWx3  uint8 NumPy array
    kernel_size : Gaussian kernel size (default 5)
    sigma       : Gaussian standard deviation (default 1.0)
    amount      : Sharpening strength — 1.0 is subtle, 2.0+ is strong (default 1.5)
    threshold   : Min pixel difference to apply sharpening; suppresses noise (default 0)

    Returns
    -------
    uint8 NumPy array, same shape as input.
    """
    blurred = _gaussian_blur(image, kernel_size, sigma)
    mask    = image.astype(np.float64) - blurred.astype(np.float64)

    if threshold > 0:
        mask[np.abs(mask) < threshold] = 0

    sharpened = image.astype(np.float64) + amount * mask
    return np.clip(sharpened, 0, 255).astype(np.uint8)


# ── Demo ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from PIL import Image
    import os

    # Synthetic test image: soft gradient + noise (simulates a blurry photo)
    np.random.seed(0)
    h, w = 256, 256
    x, y = np.meshgrid(np.linspace(0, 255, w), np.linspace(0, 255, h))
    base  = np.clip(x * 0.6 + y * 0.4 + np.random.randn(h, w) * 8, 0, 255).astype(np.uint8)
    rgb   = np.stack([base, (base * 0.75).astype(np.uint8),
                            (base * 0.45).astype(np.uint8)], axis=-1)

    os.makedirs("demo_output", exist_ok=True)
    Image.fromarray(rgb).save("demo_output/original.png")

    # Show effect of varying 'amount'
    for amt in [0.5, 1.0, 1.5, 2.0]:
        result = unsharp_mask(rgb, kernel_size=5, sigma=1.0, amount=amt)
        Image.fromarray(result).save(f"demo_output/sharpened_amount_{amt}.png")
        print(f"Saved: sharpened_amount_{amt}.png")

    # Show effect of threshold (suppresses noise in flat areas)
    result_thresh = unsharp_mask(rgb, kernel_size=5, sigma=1.0, amount=1.5, threshold=10)
    Image.fromarray(result_thresh).save("demo_output/sharpened_threshold_10.png")
    print("Saved: sharpened_threshold_10.png")
