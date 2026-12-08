"""
Turn one picture of you into many realistic variations.

With only ~200 photos, the classifier would otherwise learn the exact lighting
and distance of those photos.  Each augmentation mimics something the robot
will really see:

  partial body     close up, the 20 cm camera only sees hips to head
  box jitter       the detector's box is never exactly the same twice
  distance         far away you are only ~40 pixels tall: blocky and soft
  blur / motion    the robot is moving, you are moving
  light / colour   fluorescent bands, auto-exposure, white balance
  noise / JPEG     small sensor, indoor light
"""

import cv2
import numpy as np


def _motion_blur(img, rng):
    k = int(rng.integers(3, 9))
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    s = kernel.sum()
    return cv2.filter2D(img, -1, kernel / s) if s > 0 else img


def augment(crop, rng):
    img = crop.copy()
    h, w = img.shape[:2]

    # partial body (keep the top 55-100 %)
    if rng.random() < 0.45:
        img = img[: max(int(h * rng.uniform(0.55, 1.0)), 16)]

    # box jitter: trim or pad each side by up to 8 %
    h, w = img.shape[:2]
    t, b = int(h * rng.uniform(-0.04, 0.08)), int(h * rng.uniform(-0.04, 0.08))
    l, r = int(w * rng.uniform(-0.06, 0.10)), int(w * rng.uniform(-0.06, 0.10))
    img = cv2.copyMakeBorder(img, max(-t, 0), max(-b, 0), max(-l, 0), max(-r, 0),
                             cv2.BORDER_REPLICATE)
    h, w = img.shape[:2]
    img = img[max(t, 0): h - max(b, 0), max(l, 0): w - max(r, 0)]
    if img.size == 0:
        img = crop.copy()

    if rng.random() < 0.5:                                   # mirror
        img = img[:, ::-1]

    # simulate distance: shrink to 35-220 px tall, then scale back up
    if rng.random() < 0.6:
        h, w = img.shape[:2]
        nh = int(rng.uniform(35, 220))
        nw = max(int(w * nh / h), 8)
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

    if rng.random() < 0.35:
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.6, 1.8)))
    if rng.random() < 0.25:
        img = _motion_blur(img, rng)

    f = img.astype(np.float32)
    f *= rng.uniform(0.6, 1.4)                               # brightness
    f = (f - 128.0) * rng.uniform(0.7, 1.3) + 128.0          # contrast
    f *= rng.uniform(0.92, 1.08, size=3)[None, None, :]      # white balance
    f = 255.0 * np.clip(f / 255.0, 0, 1) ** rng.uniform(0.7, 1.4)   # gamma
    g = f.mean(axis=2, keepdims=True)
    f = g + (f - g) * rng.uniform(0.7, 1.3)                  # saturation
    if rng.random() < 0.5:
        f += rng.normal(0.0, rng.uniform(1.0, 8.0), f.shape)
    img = np.clip(f, 0, 255).astype(np.uint8)

    if rng.random() < 0.4:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 95))])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img
