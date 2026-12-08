#!/usr/bin/env python3
"""
Try the face check (after train_face.py).

    python tools/test_face.py                                   # robot camera, live window
    python tools/test_face.py --source video:clip.mp4           # a phone video (landscape)
    python tools/test_face.py --source folder:dataset/faces_others   # photos: prints a score each

Green box = recognised as you, red = somebody else. The number is the
similarity; the threshold train_face.py chose is shown at the top.
On the robot: crouch to the camera's height about 1 m away and look at it.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C          # noqa: E402
from face import FaceID     # noqa: E402

GREEN, RED, WHITE = (0, 200, 0), (0, 0, 230), (255, 255, 255)


def picamera_frames():
    """Camera Module 3 Wide, full field of view, 1280x720 (what the robot uses for faces)."""
    from picamera2 import Picamera2
    from libcamera import controls as lc
    cam = Picamera2()
    cfg = cam.create_video_configuration(
        main={"size": (C.FACE_FULL_W, C.FACE_FULL_H), "format": "RGB888"},
        sensor={"output_size": (2304, 1296), "bit_depth": 10},
        controls={"FrameDurationLimits": (100000, 100000), "AfMode": lc.AfModeEnum.Manual,
                  "LensPosition": float(C.LENS_POSITION)})
    cam.configure(cfg)
    cam.start()
    try:
        while True:
            yield "camera", cam.capture_array("main")
    finally:
        cam.stop()


def video_frames(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield path, frame


def folder_frames(path):
    for p in sorted(q for e in ("*.jpg", "*.jpeg", "*.png") for q in Path(path).glob(e)):
        img = cv2.imread(str(p))
        if img is not None:
            yield p.name, img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="picamera2", help="picamera2 | video:<file> | folder:<dir>")
    ap.add_argument("--no-show", action="store_true", help="print instead of drawing a window")
    args = ap.parse_args()

    fid = FaceID(need_ref=True)
    print(f"face threshold {fid.thr:.2f} (from train_face.py)")
    folder = args.source.startswith("folder:")
    if args.source == "picamera2":
        frames = picamera_frames()
    elif args.source.startswith("video:"):
        frames = video_frames(args.source[6:])
    elif folder:
        frames = folder_frames(args.source[7:])
    else:
        sys.exit("--source must be picamera2, video:<file> or folder:<dir>")
    show = not args.no_show and not folder and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    n_me = n_total = 0
    for name, img in frames:
        t0 = time.perf_counter()
        faces = fid.find(img, pad_retry=folder)          # photos may be tight close-ups
        sims = fid.similarity(fid.describe(img, faces)) if faces else []
        ms = 1000 * (time.perf_counter() - t0)
        if folder:
            verdicts = [f"{s:.2f} {'ME' if s >= fid.thr else 'other'}" for s in sims]
            print(f"{name:40s} {', '.join(verdicts) if verdicts else 'no face found'}")
            n_total += len(sims)
            n_me += sum(s >= fid.thr for s in sims)
            continue
        for f, s in zip(faces, sims):
            col = GREEN if s >= fid.thr else RED
            x, y, w, h = (int(v) for v in f[:4])
            cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
            cv2.putText(img, f"{s:.2f} ({w}px)", (x, max(y - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.putText(img, f"threshold {fid.thr:.2f}   {ms:.0f} ms   q = quit", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
        if show:
            cv2.imshow("face check", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            print(f"{len(faces)} faces " + " ".join(f"{s:.2f}" for s in sims) + f"  ({ms:.0f} ms)")
    if folder:
        print(f"\n{n_me} of {n_total} faces accepted as you (threshold {fid.thr:.2f})")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
