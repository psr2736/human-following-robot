#!/usr/bin/env python3
"""
First thing to run on the Pi: is the Camera Module 3 Wide working, and is the
picture what the rest of the code assumes?

    python tools/check_camera.py

Saves tools/camera_check.jpg - open it and look: the picture should be sharp,
not mirrored, and wide (about 102 degrees across).  Check also from a shell:

    rpicam-hello --list-cameras      # must list  imx708_wide
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

import config as C
from camera import Camera


def main():
    cam = Camera("picamera2")
    try:
        for _ in range(10):                    # let exposure settle
            cam.read()
        _, frame = cam.read()
    finally:
        cam.close()
    h, w = frame.shape[:2]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_check.jpg")
    cv2.imwrite(out, frame)
    print(f"frame {w}x{h}  (expected {C.STREAM_W}x{C.STREAM_H})")
    print(f"mean brightness {frame.mean():.0f}/255   (below ~40 = too dark, above ~220 = washed out)")
    sharp = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    print(f"sharpness score {sharp:.0f}     (below ~30 usually means out of focus: adjust LENS_POSITION in config.py)")
    r, g, b = frame[:, :, 2].mean(), frame[:, :, 1].mean(), frame[:, :, 0].mean()
    print(f"mean R,G,B = {r:.0f},{g:.0f},{b:.0f}   (a strong blue cast here means the colour order is wrong)")
    print("saved", out)


if __name__ == "__main__":
    main()
