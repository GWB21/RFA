"""Evaluation preprocessing and the training augmentations of the final RFA model.

Evaluation: an image whose short side is below the crop is first enlarged with bicubic interpolation,
then the central crop x crop window is taken (no other resizing), and pixels are mapped to [-1, 1].

Training augmentations follow the paper (Appendix B) and keep the exact order of random draws of the
code that trained the released model, so that a given random state produces the same sample.
"""
import io
import random

import numpy as np
import torch
from PIL import Image

# ----------------------------------------------------------------------------- evaluation


def eval_preprocess(img, crop=224):
    """PIL image -> 3 x crop x crop float tensor in [-1, 1]."""
    im = img.convert("RGB")
    W, H = im.size
    if min(H, W) < crop:
        s = crop / min(H, W)
        im = im.resize((int(W * s) + 1, int(H * s) + 1), Image.BICUBIC)
        W, H = im.size
    a = np.asarray(im, np.float32)
    t, l = (H - crop) // 2, (W - crop) // 2
    a = np.ascontiguousarray(a[t:t + crop, l:l + crop]).transpose(2, 0, 1) / 127.5 - 1.0
    return torch.from_numpy(a).float()


# ----------------------------------------------------------------------------- training

# Final recipe (paper, Appendix B). Probabilities are per sample.
FINAL_AUG = dict(
    crop=224,
    betas=(-0.5, -0.25, 0.25, 0.5, 0.71, 1.25, 1.8),  # Residual Family Augmentation: x_beta = x + beta * (recon - x)
    beta_p=0.5,              # share of generated samples that receive a residual scale
    sharpen_real_p=0.3,      # unsharp mask on real photographs (label stays real)
    down_p=0.5,              # downsampling of every sample, factor U(0.5, 0.9)
    down_real_p=0.3,         # extra downsampling of real photographs
    down_range=(0.5, 0.9),
    up_p=0.2,                # crop a smaller window and enlarge it to the crop size, factor U(1.05, up_max)
    up_max=3.0,
    jpeg_p=0.3,              # JPEG re-encoding of every sample
    jpeg_low_p=0.5,          # within jpeg_p: quality U(40, 90) with random chroma subsampling, else quality U(60, 95)
    jpeg_double_p=0.2,       # a second JPEG pass, quality U(60, 95)
)


def _cv2():
    import cv2
    return cv2


def _downsample(a, crop, lo, hi):
    cv2 = _cv2()
    r = random.uniform(lo, hi)
    k = random.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4])
    H0, W0 = a.shape[:2]
    return cv2.resize(a, (max(crop, int(W0 * r)), max(crop, int(H0 * r))), interpolation=k)


def _jpeg_standard(a, qlo, qhi):
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=random.randint(qlo, qhi), subsampling=random.choice([0, 2]))
    b.seek(0)
    return np.asarray(Image.open(b).convert("RGB"), np.float32)


def _jpeg_default(a):
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=random.randint(60, 95))
    b.seek(0)
    return np.asarray(Image.open(b).convert("RGB"), np.float32)


def train_augment(a, fake, src=None, cfg=FINAL_AUG):
    """a: H x W x 3 float32 array in [0, 255] (real photograph or its reconstruction).
    fake: True for reconstructions. src: the real photograph of the same id, or a function that loads it
    (called only when the residual is scaled). Returns a 3 x crop x crop float tensor in [-1, 1]."""
    C = cfg["crop"]
    # 1. Residual Family Augmentation (generated samples only): scale the residual by a random beta
    if fake and cfg["betas"] and random.random() < cfg["beta_p"]:
        src = src() if callable(src) else src
        if src is not None and src.shape == a.shape:
            beta = cfg["betas"][random.randrange(len(cfg["betas"]))]
            a = np.clip(src + beta * (a - src), 0, 255)
    # 2. unsharp mask on real photographs: sharpening alone is not evidence of generation
    if not fake and cfg["sharpen_real_p"] > 0 and random.random() < cfg["sharpen_real_p"]:
        cv2 = _cv2()
        bl = cv2.GaussianBlur(a, (0, 0), random.uniform(1.0, 2.0))
        a = np.clip(a + random.uniform(0.5, 1.5) * (a - bl), 0, 255)
    # 3. downsampling of every sample (label unchanged)
    if cfg["down_p"] > 0 and random.random() < cfg["down_p"]:
        a = _downsample(a, C, *cfg["down_range"])
    # 4. extra downsampling of real photographs
    if not fake and cfg["down_real_p"] > 0 and random.random() < cfg["down_real_p"]:
        cv2 = _cv2()
        r = random.uniform(*cfg["down_range"])
        H0, W0 = a.shape[:2]
        a = cv2.resize(a, (max(C, int(W0 * r)), max(C, int(H0 * r))),
                       interpolation=random.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]))
    # 5. central crop, optionally a smaller window enlarged back to the crop size
    H, W = a.shape[:2]
    Ceff = C
    if cfg["up_p"] > 0 and random.random() < cfg["up_p"]:
        Ceff = min(H, W, max(16, int(round(C / random.uniform(1.05, cfg["up_max"])))))
    t, l = (H - Ceff) // 2, (W - Ceff) // 2
    a = a[t:t + Ceff, l:l + Ceff]
    if Ceff != C:
        cv2 = _cv2()
        a = cv2.resize(a, (C, C), interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]))
    # 6. JPEG re-encoding of every sample, then an optional second pass
    if cfg["jpeg_p"] > 0 and random.random() < cfg["jpeg_p"]:
        a = _jpeg_standard(a, 40, 90) if (cfg["jpeg_low_p"] > 0 and random.random() < cfg["jpeg_low_p"]) else _jpeg_default(a)
    if cfg["jpeg_double_p"] > 0 and random.random() < cfg["jpeg_double_p"]:
        a = _jpeg_standard(a, 60, 95)
    return torch.from_numpy(np.ascontiguousarray(a).transpose(2, 0, 1) / 127.5 - 1.0)
