#!/usr/bin/env python3
"""
Cut a tight picture of the person out of every photo.

    python prepare_dataset.py                    # me/ and others/
    python prepare_dataset.py --download-others  # also fetch a public set of
                                                 # photos of other people

dataset/me/*.jpg      photos with ONLY you in them      -> crops/me/
dataset/others/*.jpg  photos with other people (anybody  -> crops/others/
                      but you): friends, colleagues,
                      the public sample set below

The "others" crops are what teach the classifier what a different person
looks like.  Without any, it can only measure "how similar to my photos",
which is much weaker (train_identity.py warns you).
"""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2

import config as C
from detector import Detector
from progress import progress

PENN_URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"


def crop_box(img, box, margin=0.03):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, x2 = int(max(x1 - mx, 0)), int(min(x2 + mx, w))
    y1, y2 = int(max(y1 - my, 0)), int(min(y2 + my, h))
    return img[y1:y2, x1:x2]


def fit_width(img, width=C.STREAM_W):
    """Photos are shrunk to the size the robot's camera produces, so the crops
    have the same resolution (and blur) as at run time."""
    h, w = img.shape[:2]
    if w == width:
        return img
    return cv2.resize(img, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def download_others(dest):
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "PennFudanPed.zip"
    print("downloading the Penn-Fudan pedestrian set (51 MB)...")
    urllib.request.urlretrieve(PENN_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".png") and "PNGImages" in n]
        for n in names:
            with z.open(n) as src, open(dest / ("penn_" + Path(n).name), "wb") as dst:
                shutil.copyfileobj(src, dst)
    zpath.unlink()
    print(f"  {len(names)} images -> {dest}")


def process(folder, out, det, only_largest, min_h, conf_min, label="photos"):
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    files = sorted(p for ext in ("*.jpg", "*.jpeg", "*.png") for p in folder.glob(ext))
    kept = skipped_none = skipped_small = multi = 0
    for p in progress(files, label):
        img = cv2.imread(str(p))
        if img is None:
            continue
        img = fit_width(img)
        dets = [d for d in det.detect(img) if d.conf >= conf_min]
        if not dets:
            skipped_none += 1
            continue
        if only_largest:
            if len(dets) > 1:
                multi += 1
            dets = dets[:1]                              # detector sorts by height
        for k, d in enumerate(dets):
            if d.h < min_h:
                skipped_small += 1
                continue
            cv2.imwrite(str(out / f"{p.stem}__{k}.jpg"), crop_box(img, d.box),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept += 1
    return len(files), kept, skipped_none, skipped_small, multi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="onnx")
    ap.add_argument("--download-others", action="store_true")
    ap.add_argument("--min-height", type=int, default=40, help="smallest crop to keep (px)")
    args = ap.parse_args()

    if args.download_others:
        download_others(C.DATASET / "others")

    det = Detector(args.backend, conf=0.35)

    me_dir, ot_dir = C.DATASET / "me", C.DATASET / "others"
    n, kept, none_, small, multi = process(me_dir, C.CROPS / "me", det, True,
                                           args.min_height, 0.40, "your photos")
    print(f"me:     {n} photos -> {kept} crops   (no person found: {none_}, too small: {small}, "
          f"more than one person: {multi})")
    if multi:
        print("        ! some 'me' photos contain several people: only the biggest was used.\n"
              "          If somebody else is the biggest, move that photo out of dataset/me/.")
    if kept < 120:
        print("        ! fewer than ~120 usable photos of you - add more (different distances, back views).")

    if any(ot_dir.glob("*")):
        n, kept, none_, small, _ = process(ot_dir, C.CROPS / "others", det, False,
                                           args.min_height, 0.40, "other people's photos")
        print(f"others: {n} photos -> {kept} crops   (no person found: {none_}, too small: {small})")
    else:
        print("others: none found in dataset/others/  (see --download-others)")
    print("Next:  python train_identity.py")


if __name__ == "__main__":
    main()
