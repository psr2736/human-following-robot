#!/usr/bin/env python3
"""
Create the two ONNX model files in models/ (run ONCE, on a PC or on the Pi).

    pip install ultralytics onnx onnxslim onnxscript
    python export_models.py            # detector + embedder (ONNX)
    python export_models.py --ncnn     # also the NCNN detector (often faster on a Pi)

The ready-made files are already in models/ if you got this folder as a zip,
in which case you do not need to run this at all.

  yolov8n_320x192.onnx                  person detector, COCO-trained
  embedder_yolov8n_cls_192x96.onnx      picture -> 1280 numbers (ImageNet-trained)
"""

import argparse
import shutil
from pathlib import Path

import config as C


def export_detector(ncnn):
    from ultralytics import YOLO
    m = YOLO("yolov8n.pt")                             # downloads the weights
    p = m.export(format="onnx", imgsz=[C.DET_INPUT_H, C.DET_INPUT_W],
                 simplify=True, opset=12, dynamic=False)
    C.MODELS.mkdir(exist_ok=True)
    shutil.move(p, C.DET_MODEL_ONNX)
    print("wrote", C.DET_MODEL_ONNX)
    if ncnn:
        m = YOLO("yolov8n.pt")
        p = Path(m.export(format="ncnn", imgsz=C.DET_INPUT_W))
        if C.DET_MODEL_NCNN.exists():
            shutil.rmtree(C.DET_MODEL_NCNN)
        shutil.move(str(p), C.DET_MODEL_NCNN)
        print("wrote", C.DET_MODEL_NCNN)


def export_embedder():
    import torch
    from ultralytics import YOLO

    net = YOLO("yolov8n-cls.pt").model.eval().float()
    head = net.model[-1]                                # the classification head

    class Features(torch.nn.Module):
        """Everything except the final 1000-way layer: image -> 1280 numbers."""
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Sequential(*list(net.model[:-1]))
            self.conv, self.pool = head.conv, head.pool

        def forward(self, x):
            return self.pool(self.conv(self.body(x))).flatten(1)

    f = Features().eval()
    x = torch.zeros(1, 3, C.EMBED_H, C.EMBED_W)
    with torch.no_grad():
        ref = f(x)
    print("embedding size:", tuple(ref.shape))
    kw = dict(opset_version=12, input_names=["images"], output_names=["features"],
              dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}})
    try:                                   # new PyTorch: use the classic exporter
        torch.onnx.export(f, x, str(C.EMBED_MODEL_ONNX), dynamo=False, **kw)
    except TypeError:                      # old PyTorch has no 'dynamo' argument
        torch.onnx.export(f, x, str(C.EMBED_MODEL_ONNX), **kw)
    print("wrote", C.EMBED_MODEL_ONNX)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncnn", action="store_true")
    args = ap.parse_args()
    export_detector(args.ncnn)
    export_embedder()
