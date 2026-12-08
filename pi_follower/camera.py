"""Raspberry Pi camera via Picamera2, returning BGR frames with capture times.

Capture time comes from the sensor timestamp when it is on the same clock as
time.monotonic(); otherwise it falls back to "now minus 30 ms".
Person-detector version: the camera runs in the sensor's full-field-of-view
2x2-binned mode (2304x1296 on the Camera Module 3 Wide, 102 x 67 deg), scaled
to 640x360 by the ISP, at 10 fps with manual focus - the settings in
person_ml/config.py, which person_ml's camera geometry and dataset tools use.
White balance can still be frozen after lock_after_s seconds.
"""
import time

import cv2


class PiCamera:
    def __init__(self, width=640, height=360, fps=10, lock_after_s=2.0,
                 lock_awb=False, lock_exposure=False, sensor_size=(2304, 1296), lens_position=0.5,
                 full_size=None):
        """full_size, e.g. (1280, 720): grab frames that big (same field of view),
        hand out (width, height) copies, and keep the big one in self.last_full
        for the face check, which needs the extra pixels."""
        from picamera2 import Picamera2  # preinstalled on Raspberry Pi OS Bookworm
        self.picam2 = Picamera2()
        controls = {"FrameDurationLimits": (int(1e6 / fps), int(1e6 / fps))}
        if lens_position is not None:
            from libcamera import controls as lc
            controls.update(AfMode=lc.AfModeEnum.Manual, LensPosition=float(lens_position))
        kw = {}
        if sensor_size:                   # full field of view (the ML geometry assumes it)
            kw["sensor"] = {"output_size": tuple(sensor_size), "bit_depth": 10}
        self.size = (width, height)
        self.full_size = tuple(full_size) if full_size else None
        self.last_full = None
        config = self.picam2.create_video_configuration(
            main={"size": self.full_size or (width, height), "format": "RGB888"},  # BGR byte order, OpenCV-ready
            controls=controls, buffer_count=4, **kw,
        )
        self.picam2.configure(config)
        self.picam2.start()
        self.t_start = time.monotonic()
        self.lock_after = lock_after_s
        self.lock_awb = lock_awb
        self.lock_exposure = lock_exposure
        self.locked = not (lock_awb or lock_exposure)

    def read(self):
        req = self.picam2.capture_request()
        try:
            frame = req.make_array("main")
            md = req.get_metadata()
        finally:
            req.release()
        now = time.monotonic()
        ts = md.get("SensorTimestamp")
        t = ts * 1e-9 if ts and abs(ts * 1e-9 - now) < 0.5 else now - 0.03
        if not self.locked and now - self.t_start > self.lock_after:
            controls = {}
            if self.lock_awb and "ColourGains" in md:
                controls.update(AwbEnable=False, ColourGains=tuple(md["ColourGains"]))
            if self.lock_exposure and "ExposureTime" in md:
                controls.update(AeEnable=False, ExposureTime=int(md["ExposureTime"]),
                                AnalogueGain=float(md.get("AnalogueGain", 1.0)))
            if controls:
                self.picam2.set_controls(controls)
            self.locked = True
        if self.full_size:
            self.last_full = frame
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return frame, t

    def close(self):
        try:
            self.picam2.stop()
            self.picam2.close()
        except Exception:
            pass
