#!/usr/bin/env python3
"""
End-to-end check that the whole chain runs, using two public sample photos
(Ultralytics' zidane.jpg and bus.jpg).  It is a LOGIC test, not an accuracy
test: the 'me' photos are made-up variations of one person in a sample photo.

    python tests/smoke_test.py

It: downloads the samples -> detects people -> builds a fake dataset ->
trains the identity model -> runs the full perception pipeline on a few frames
and checks that it locks on to the right person.
"""

import os
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# work in a scratch folder: this test must never touch your real crops/ or models/identity.npz
os.environ["PFML_SCRATCH"] = tempfile.mkdtemp(prefix="pfml_smoke_")

import cv2
import numpy as np

import config as C
from augment import augment
from detector import Detector

ASSETS = ROOT / "tests" / "assets"
URLS = {
    "zidane.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/zidane.jpg",
    "bus.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
}


def fetch():
    """The sample photos ship inside the `ultralytics` package; otherwise download."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    try:
        import ultralytics
        pkg = Path(ultralytics.__file__).parent / "assets"
    except ImportError:
        pkg = None
    for name, url in URLS.items():
        p = ASSETS / name
        if p.exists():
            continue
        if pkg is not None and (pkg / name).exists():
            shutil.copy(pkg / name, p)
        else:
            urllib.request.urlretrieve(url, p)
    return {n: cv2.imread(str(ASSETS / n)) for n in URLS}


def letterbox(img, W=C.STREAM_W, H=C.STREAM_H):
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    r = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = np.full((H, W, 3), 114, np.uint8)
    y0, x0 = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def main():
    imgs = fetch()
    det = Detector("onnx", conf=0.35)

    # ---- 1. detector sees the people
    z = letterbox(imgs["zidane.jpg"])
    b = letterbox(imgs["bus.jpg"])
    dz, db = det.detect(z), det.detect(b)
    print(f"zidane.jpg: {len(dz)} people (expected 2)   bus.jpg: {len(db)} people (expected 4-5)")
    assert len(dz) >= 2 and len(db) >= 3

    # ---- 2. fake dataset: person A = 'me', everybody else = 'others'
    me_dir, ot_dir = C.CROPS / "me", C.CROPS / "others"
    for d in (me_dir, ot_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    rng = np.random.default_rng(0)

    def crop(img, d):
        return img[int(d.y1):int(d.y2), int(d.x1):int(d.x2)]

    dz_sorted = sorted(dz, key=lambda d: d.x1)           # left to right in the photo
    me_crop = crop(z, dz_sorted[0])
    others = [crop(z, d) for d in dz_sorted[1:]] + [crop(b, d) for d in db]
    n_me = 0
    cv2.imwrite(str(me_dir / "orig_000.jpg"), me_crop)
    for i in range(1, 60):                               # 60 'photos' of me
        cv2.imwrite(str(me_dir / f"v_{i:03d}.jpg"), augment(me_crop, rng))
        n_me += 1
    for i, c in enumerate(others):
        cv2.imwrite(str(ot_dir / f"o{i}__0.jpg"), c)
    print(f"fake dataset: {n_me + 1} crops of 'me', {len(others)} crops of others")

    # ---- 3. train
    rc = os.system(f"{sys.executable} {ROOT / 'train_identity.py'} --aug 4 --aug-neg 12 --seed 0")
    assert rc == 0, "training failed"
    assert C.IDENTITY_MODEL.exists()
    print("(scratch model:", C.IDENTITY_MODEL, ")")

    # ---- 4. full pipeline, 6 frames of the same scene
    from pipeline import Perception
    perc = Perception("onnx")
    locked = None
    for k in range(6):
        out = perc.process(z, 0.1 * k)
        if out.state.tracked and locked is None:
            locked = k
    print(f"locked on after {locked + 1 if locked is not None else None} frames; "
          f"detect {out.t_detect_ms:.0f} ms, identify {out.t_identify_ms:.0f} ms (this PC)")
    me_box = dz_sorted[0]
    s = out.state
    tracked_p = min(out.people, key=lambda o: (o.x - s.x) ** 2 + (o.y - s.y) ** 2)
    cx = 0.5 * (tracked_p.box[0] + tracked_p.box[2])
    assert out.state.tracked, "did not lock on"
    assert abs(cx - 0.5 * (me_box.x1 + me_box.x2)) < 40, "locked on the WRONG person"
    print("people:", [(round(o.range_m, 1), round(o.p_me, 2)) for o in out.people])
    print("OK: locked on the right person")


if __name__ == "__main__":
    main()
