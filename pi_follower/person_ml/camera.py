"""
Frame sources.

  picamera2          the Raspberry Pi Camera Module 3 Wide (the real robot)
  opencv:<index>     any USB webcam, for testing on a laptop
  folder:<path>      a folder of images played back one after another
  video:<file>       a video file

All return BGR frames of STREAM_W x STREAM_H.
"""

import glob
import os
import time

import cv2
import numpy as np

import config as C


class Camera:
    def __init__(self, source="picamera2"):
        self.source = source
        self.t0 = time.monotonic()
        self._frames = None
        self._i = 0
        if source == "picamera2":
            self._init_picamera2()
        elif source.startswith("opencv:"):
            self.cap = cv2.VideoCapture(int(source.split(":")[1]))
        elif source.startswith("video:"):
            self.cap = cv2.VideoCapture(source.split(":", 1)[1])
        elif source.startswith("folder:"):
            p = source.split(":", 1)[1]
            self._frames = sorted(
                f for ext in ("*.jpg", "*.jpeg", "*.png")
                for f in glob.glob(os.path.join(p, ext)))
            if not self._frames:
                raise FileNotFoundError(f"no images in {p}")
        else:
            raise ValueError(f"unknown source {source!r}")

    # ------------------------------------------------------------------
    def _init_picamera2(self):
        from picamera2 import Picamera2
        from libcamera import controls
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(
            main={"size": (C.STREAM_W, C.STREAM_H), "format": "RGB888"},
            # use the full-field-of-view 2x2 binned sensor mode (102 x 67 deg)
            sensor={"output_size": (2304, 1296), "bit_depth": 10},
            controls={
                "FrameDurationLimits": (int(1e6 / C.CAM_FPS), int(1e6 / C.CAM_FPS)),
                "AfMode": controls.AfModeEnum.Manual,    # no autofocus hunting
                "LensPosition": C.LENS_POSITION,
            },
            buffer_count=4,
        )
        self.cam.configure(cfg)
        self.cam.start()

    def read(self):
        """-> (timestamp_seconds, BGR frame) or None at the end of a source."""
        t = time.monotonic() - self.t0
        if self.source == "picamera2":
            # picamera2's "RGB888" is stored B,G,R in memory, i.e. already the
            # order OpenCV expects - do NOT convert it.
            return t, self.cam.capture_array("main")
        if self._frames is not None:
            if self._i >= len(self._frames):
                return None
            img = cv2.imread(self._frames[self._i])
            self._i += 1
            return t, _fit(img)
        ok, img = self.cap.read()
        return (t, _fit(img)) if ok else None

    def close(self):
        if self.source == "picamera2":
            self.cam.stop()
        elif hasattr(self, "cap"):
            self.cap.release()


def _fit(img):
    if img.shape[1] != C.STREAM_W or img.shape[0] != C.STREAM_H:
        img = cv2.resize(img, (C.STREAM_W, C.STREAM_H), interpolation=cv2.INTER_AREA)
    return img
