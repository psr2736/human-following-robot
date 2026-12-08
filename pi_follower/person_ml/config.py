"""
Settings shared by every script.  Edit here, not in the scripts.

What the camera is used for in this robot (see README.md):
  1. find every person in view            (detector.py,  YOLOv8n)
  2. decide which one is YOU              (identity.py,  trained on your photos)
  3. measure where you are: range+bearing (geometry.py,  from the box size)
  4. feed a tracker that keeps following  (tracker.py,   Kalman filter)
It is NOT used to see furniture - the ultrasonic / IR sensors do that.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DATASET = ROOT / "dataset"
CROPS = ROOT / "crops"

# ---------------------------------------------------------------- camera
# Raspberry Pi Camera Module 3 Wide (IMX708): 120 deg diagonal =
# 102 deg horizontal x 67 deg vertical.
CAM_HFOV_DEG = 102.0
CAM_VFOV_DEG = 67.0
CAM_HEIGHT_M = 0.20          # lens height above the floor
CAM_TILT_DEG = 25.0          # lens points this far ABOVE the horizontal
CAM_FPS = 10                 # frames per second we ask the camera for

# The preview ("lores") stream is scaled by the camera's ISP hardware, so it
# costs the CPU nothing.  16:9 keeps the full 102 x 67 degree view.
STREAM_W = 640
STREAM_H = 360
# Manual focus: 1/distance in metres.  0.5 = sharp from ~1 m to far away and
# no autofocus "hunting" while the robot moves.
LENS_POSITION = 0.5

# ---------------------------------------------------------------- detector
DET_MODEL_ONNX = MODELS / "yolov8n_320x192.onnx"
DET_MODEL_NCNN = MODELS / "yolov8n_ncnn_model"      # optional (see README)
DET_INPUT_W = 320
DET_INPUT_H = 192            # 320x180 letterboxed up to a multiple of 32
DET_CONF = 0.30
DET_IOU = 0.50
DET_MAX_PEOPLE = 6
MIN_BOX_H_PX = 28            # ignore tiny boxes, they are mostly noise

# ---------------------------------------------------------------- identity
EMBED_MODEL_ONNX = MODELS / "embedder_yolov8n_cls_192x96.onnx"
EMBED_W = 96
EMBED_H = 192
IDENTITY_MODEL = MODELS / "identity.npz"
if os.environ.get("PFML_SCRATCH"):        # used by tests/smoke_test.py so it can
    CROPS = Path(os.environ["PFML_SCRATCH"]) / "crops"          # never overwrite
    IDENTITY_MODEL = Path(os.environ["PFML_SCRATCH"]) / "identity.npz"   # a real model
MAX_IDENTIFY_PER_FRAME = 4   # only the biggest few boxes get the "is it me?" test

# ---------------------------------------------------------------- face check
# Optional extra used only when locking on (face.py, train_face.py): you
# crouch about 1 m in front of the camera and look at it, and the face is
# compared with yours. While following, the robot sees your back, so the
# body model above does the work then.
FACE_DET_MODEL = MODELS / "face_detection_yunet_2023mar.onnx"     # YuNet (OpenCV), MIT
FACE_REC_MODEL = MODELS / "face_recognition_w600k_mbf.onnx"       # InsightFace MobileFaceNet,
                                                                  # non-commercial research use
FACE_REF = MODELS / "face_ref.npz"           # written by train_face.py
FACES_ME = DATASET / "faces_me"              # close-ups of your face (optional, any number)
FACES_OTHERS = DATASET / "faces_others"      # close-ups of other people's faces
FACE_MIN_PX = 40             # smaller faces are not worth recognising (eye distance too few px)
FACE_SIM_FLOOR = 0.35        # never accept a face below this similarity, whatever training says
FACE_FULL_W = 1280           # the robot grabs 1280x720 frames for the face check (2x the pixels)
FACE_FULL_H = 720
if os.environ.get("PFML_SCRATCH"):
    FACE_REF = Path(os.environ["PFML_SCRATCH"]) / "face_ref.npz"

# ---------------------------------------------------------------- you
USER_HEIGHT_M = 1.75         # used to turn box height into distance

# ---------------------------------------------------------------- tracker
CONFIRM_HITS = 3             # consistent "that's me" frames before we lock on
CONFIRM_WINDOW_S = 0.8
P_ACCEPT = 0.60              # fallback "is me" score for a single frame
P_ACCEPT_OVERRIDE = None     # set e.g. 0.5 to ignore the threshold train_identity.py chose
P_CONFIRM = 0.75             # average score needed to (re)lock
COAST_S = 1.0                # keep predicting this long after a missed frame
REINIT_AFTER_S = 1.5         # lost this long -> restart the track
GATE_BASE_M = 0.7            # how far a detection may be from the prediction
GATE_GROWTH_MPS = 1.2        # ... plus this per second without a detection
ACCEL_SIGMA = 0.6            # Kalman: how erratically a person may move (m/s^2)

# ---------------------------------------------------------------- runtime
ORT_THREADS = 3              # leave one Pi core for the controller
UDP_HOST = "127.0.0.1"
UDP_PORT = 5005              # perception -> controller messages
