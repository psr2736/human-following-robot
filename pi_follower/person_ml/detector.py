"""
Person detector: YOLOv8n (COCO, class 0 = person) at 320x192.

Two back-ends:
  "onnx"  ONNX Runtime on the CPU.  Needs only numpy, opencv, onnxruntime.
          This is the default and what the tests use.
  "ncnn"  Ultralytics' NCNN export.  Usually the fastest on a Raspberry Pi,
          but needs the `ultralytics` and `ncnn` packages.  Run
          benchmark.py on the Pi and keep whichever is faster.
"""

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

import config as C


@dataclass
class Det:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def h(self):
        return self.y2 - self.y1


class Detector:
    def __init__(self, backend="onnx", model_path=None, threads=C.ORT_THREADS,
                 conf=C.DET_CONF, iou=C.DET_IOU):
        self.backend = backend
        self.conf = conf
        self.iou = iou
        self.iw, self.ih = C.DET_INPUT_W, C.DET_INPUT_H
        if backend == "onnx":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(
                str(model_path or C.DET_MODEL_ONNX), opts,
                providers=["CPUExecutionProvider"])
            self.inp = self.sess.get_inputs()[0].name
        elif backend == "ncnn":
            from ultralytics import YOLO
            self.model = YOLO(str(model_path or C.DET_MODEL_NCNN), task="detect")
        else:
            raise ValueError("backend must be 'onnx' or 'ncnn'")

    # ------------------------------------------------------------------
    def detect(self, frame_bgr) -> List[Det]:
        if self.backend == "ncnn":
            return self._detect_ncnn(frame_bgr)
        return self._detect_onnx(frame_bgr)

    def _letterbox(self, img):
        h, w = img.shape[:2]
        s = min(self.iw / w, self.ih / h)
        nw, nh = int(round(w * s)), int(round(h * s))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top = (self.ih - nh) // 2
        left = (self.iw - nw) // 2
        out = np.full((self.ih, self.iw, 3), 114, np.uint8)
        out[top:top + nh, left:left + nw] = resized
        return out, s, left, top

    def _detect_onnx(self, frame_bgr) -> List[Det]:
        img, s, left, top = self._letterbox(frame_bgr)
        x = img[:, :, ::-1].astype(np.float32) / 255.0           # BGR -> RGB
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        out = self.sess.run(None, {self.inp: x})[0]
        out = out[0]
        if out.shape[0] < out.shape[1]:                          # (84, N) -> (N, 84)
            out = out.T
        scores = out[:, 4]                                       # class 0 = person
        keep = scores > self.conf
        if not keep.any():
            return []
        out, scores = out[keep], scores[keep]
        cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        x1 = (cx - w / 2 - left) / s
        y1 = (cy - h / 2 - top) / s
        x2 = (cx + w / 2 - left) / s
        y2 = (cy + h / 2 - top) / s
        H, W = frame_bgr.shape[:2]
        x1, x2 = np.clip(x1, 0, W - 1), np.clip(x2, 0, W - 1)
        y1, y2 = np.clip(y1, 0, H - 1), np.clip(y2, 0, H - 1)
        boxes = [[float(a), float(b), float(c - a), float(d - b)]
                 for a, b, c, d in zip(x1, y1, x2, y2)]
        idx = cv2.dnn.NMSBoxes(boxes, scores.tolist(), self.conf, self.iou)
        dets = []
        for i in np.array(idx).flatten():
            d = Det(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]),
                    float(scores[i]))
            if d.h >= C.MIN_BOX_H_PX:
                dets.append(d)
        dets.sort(key=lambda d: -d.h)
        return dets[:C.DET_MAX_PEOPLE]

    def _detect_ncnn(self, frame_bgr) -> List[Det]:
        res = self.model.predict(frame_bgr, imgsz=self.iw, conf=self.conf,
                                 iou=self.iou, classes=[0], verbose=False)[0]
        dets = []
        for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            d = Det(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c))
            if d.h >= C.MIN_BOX_H_PX:
                dets.append(d)
        dets.sort(key=lambda d: -d.h)
        return dets[:C.DET_MAX_PEOPLE]
