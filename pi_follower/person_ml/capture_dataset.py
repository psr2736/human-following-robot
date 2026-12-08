#!/usr/bin/env python3
"""
Take the ~200 photos of YOU with the robot's own camera.

    python capture_dataset.py                 # on the Pi (Camera Module 3 Wide)
    python capture_dataset.py --source opencv:0   # laptop webcam, for a dry run

Why the robot's own camera at the robot's own height: the lens distortion,
the 20 cm viewpoint (everybody looks like they're being photographed from
the floor) and the colours are exactly what it will see when it follows you.
Put the robot (or just the camera, at 20 cm, tilted up 25 deg) on the floor
and walk around it.

Most of the time the robot sees your BACK, so about half of the photos are
back views.  Only YOU should be in these photos.  (Photos with other people
go in dataset/others/ - see README.)
"""

import argparse
import time
from pathlib import Path

import cv2

import config as C
from camera import Camera

# (label, how many photos, what to do)
PLAN = [
    ("front_1p5m",    10, "Face the camera, 1.5 m away. Move a little between shots."),
    ("front_3m",      10, "Face the camera, 3 m away."),
    ("front_5m",       8, "Face the camera, 5 m away."),
    ("back_1p5m",     20, "BACK to the camera, 1.5 m away. Shift weight, turn the head."),
    ("back_3m",       20, "BACK to the camera, 3 m away."),
    ("back_5m",       14, "BACK to the camera, 5 m away."),
    ("left_side",     10, "Left side to the camera, 2-3 m."),
    ("right_side",    10, "Right side to the camera, 2-3 m."),
    ("walk_away",     20, "Walk AWAY from the camera slowly (shots are taken as you walk)."),
    ("walk_toward",   10, "Walk TOWARD the camera slowly."),
    ("turning",       12, "Turn around on the spot, slowly."),
    ("poses",         10, "Odd poses: hands up, bending, bag on / off, phone in hand."),
    ("lab_clutter",   16, "Stand in front of benches / equipment / cupboards, 2-4 m."),
    ("bright",        10, "Next to a window or under the brightest light."),
    ("dim",           10, "Under the dimmest light in the lab."),
    ("other_outfit",  10, "OPTIONAL: your other jacket/top, if you will wear it with the robot."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="picamera2")
    ap.add_argument("--out", default=str(C.DATASET / "me"))
    ap.add_argument("--delay", type=float, default=0.8, help="seconds between shots")
    ap.add_argument("--countdown", type=int, default=6)
    ap.add_argument("--skip-optional", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cam = Camera(args.source)
    total = sum(n for _, n, _ in PLAN)
    print(f"\n{total} photos planned -> {out}\n")
    n_saved = len(list(out.glob("*.jpg")))
    try:
        for label, n, text in PLAN:
            if args.skip_optional and label == "other_outfit":
                continue
            print(f"--- {label} ({n} photos): {text}")
            input("    get in position, then press Enter...")
            for s in range(args.countdown, 0, -1):
                print(f"    starting in {s}...", end="\r", flush=True)
                time.sleep(1.0)
                cam.read()                       # keep the camera buffer fresh
            for i in range(n):
                frame = None
                for _ in range(2):               # throw one frame away: fresher exposure
                    r = cam.read()
                    frame = r[1] if r else frame
                if frame is None:
                    print("    camera returned nothing, stopping")
                    return
                cv2.imwrite(str(out / f"{label}_{i:03d}.jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                n_saved += 1
                print(f"    {label} {i + 1}/{n}  (total {n_saved})", end="\r", flush=True)
                time.sleep(args.delay)
            print()
    finally:
        cam.close()
    print(f"\nDone: {n_saved} photos in {out}")
    print("Next:  python prepare_dataset.py")


if __name__ == "__main__":
    main()
