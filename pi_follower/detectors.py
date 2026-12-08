"""Person detector for the robot: the person_ml package (YOLOv8n + "is it me?").

Each camera frame becomes a list of Detection objects, one per person:

  theta    bearing (rad, + = left), from the box centre and the camera tilt
  d        distance (m) from where the head (and feet) sit in the picture,
           or None when the box is cut off at both top and bottom (then the
           filter uses the bearing only)
  sigma_d  1-sigma error of d (m)
  p_me     "is it me?" score 0-1, or None while no identity model is trained
  face_sim face similarity to you (only while waiting to lock on, with the
           face check on; None when no face was seen)

behaviour.py and tracker.py use theta / d / sigma_d when they are set, so the
Kalman filter, gating, behaviour states and follow law are unchanged.

Until the dataset is added and person_ml/train_identity.py has written
person_ml/models/identity.npz, every person counts as a candidate: the robot
locks on to whoever is centred when ACQUIRE starts and you press g, and the
filter's gate keeps it on that person.
"""
import importlib.util
import math
import os
import sys
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.join(HERE, "person_ml")


@dataclass
class Detection:
    cx: float
    cy: float
    w: float
    h: float
    area: float
    touches_tb: bool              # distance not trustworthy (box cut off top and bottom)
    score: float = 1.0            # detector confidence
    theta: Optional[float] = None
    d: Optional[float] = None
    sigma_d: Optional[float] = None
    p_me: Optional[float] = None
    face_sim: Optional[float] = None
    face_box: Optional[tuple] = None    # (x, y, w, h) in this frame's pixels
    emb: Optional[object] = None        # 1280 appearance numbers (online body model)
    not_me: bool = False                # online body model: looks more like someone else seen this run


class OnlineReID:
    """The body model, learnt live during this run (body_model: online).

    The trained body model compares the robot's camera with phone photos, and
    on the robot's camera it scores you and strangers alike. The same network
    is very good at telling whether two pictures from the SAME camera, in the
    same room and clothes, are the same person. So once your face has picked
    you out, the robot keeps pictures of you (the person it is tracking) and of
    everybody else in view, and scores each person by which group they are
    closer to.

      s_me    how close a person is to your pictures (mean of the 3 closest)
      s_other how close they are to the other people's pictures
      p_me    sigmoid(gain x (s_me - max(s_other, base)))
      not_me  closer to someone else than to you (by a margin): never followed
    """

    def __init__(self, min_pos=4, max_pos=120, max_neg=240, base=0.70, gain=15.0, margin=0.05):
        self.min_pos, self.max_pos, self.max_neg = min_pos, max_pos, max_neg
        self.base, self.gain, self.margin = base, gain, margin
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.pos = np.zeros((0, 1280), np.float32)
            self.neg = np.zeros((0, 1280), np.float32)

    @property
    def ready(self):
        return len(self.pos) >= self.min_pos

    @staticmethod
    def _add(bank, e, cap, keep_first, novelty=0.995):
        e = np.asarray(e, np.float32).reshape(1, -1)
        if len(bank) and float((bank @ e.T).max()) >= novelty:
            return bank                                   # nearly the same picture: nothing new
        bank = np.concatenate([bank, e])
        if len(bank) > cap:                               # keep the first few (lock-on) and the newest
            bank = np.concatenate([bank[:keep_first], bank[keep_first + 1:]])
        return bank

    def add(self, me=None, others=()):
        with self.lock:
            if me is not None:
                self.pos = self._add(self.pos, me, self.max_pos, keep_first=10)
            for e in others:
                if e is not None:
                    self.neg = self._add(self.neg, e, self.max_neg, keep_first=0)

    def score(self, embs):
        """embs (N, 1280) -> list of (p_me, not_me), or None while too few pictures of you."""
        with self.lock:
            pos, neg = self.pos, self.neg
        if len(pos) < self.min_pos or len(embs) == 0:
            return None
        def top(G):
            s = embs @ G.T
            k = min(3, s.shape[1])
            return np.sort(s, axis=1)[:, -k:].mean(axis=1)
        s_me = top(pos)
        s_ot = top(neg) if len(neg) else np.full(len(embs), -1.0, np.float32)
        ref = np.maximum(s_ot, self.base)
        p = 1.0 / (1.0 + np.exp(-np.clip(self.gain * (s_me - ref), -30, 30)))
        not_me = (s_ot > s_me + self.margin) if len(neg) else np.zeros(len(embs), bool)
        return [(float(a), bool(b)) for a, b in zip(p, not_me)]


def _load(name):
    """Import person_ml/<name>.py under its own name. Its modules import each
    other as `import config` etc.; loading them by path keeps the robot's own
    tracker.py and camera.py (same names) from being picked up instead."""
    if name in sys.modules and getattr(sys.modules[name], "__file__", "").startswith(ML_DIR):
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(ML_DIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def ml_config():
    """person_ml/config.py: camera mode, field of view, mounting, model files.
    The robot program reads its camera settings from here too, so the dataset
    tools and the robot always use the same camera mode."""
    return _load("config")


class PersonDetector:
    def __init__(self, cfg):
        m = cfg.get("ml", {}) or {}
        self.C = C = ml_config()
        G = _load("geometry")
        det_mod = _load("detector")
        self.G = G
        self.det = det_mod.Detector(m.get("backend", "onnx"), threads=m.get("threads", C.ORT_THREADS))
        self.idm = self.emb = self.reid = None
        # body_model: online  = learnt live after your face locks on (default)
        #             trained = person_ml/models/identity.npz (scores everybody high on the robot's camera)
        #             off     = none: the filter's gate alone keeps the robot on you
        self.body_model = str(m.get("body_model", "online")).lower()
        if self.body_model == "trained" and not (C.IDENTITY_MODEL.exists() and m.get("use_identity", True)):
            self.body_model = "off"
        if self.body_model in ("online", "trained"):
            ident = _load("identity")
            self.emb = ident.Embedder(threads=m.get("threads", C.ORT_THREADS))
            if self.body_model == "trained":
                self.idm = ident.IdentityModel()
            else:
                r = m.get("online", {}) or {}
                self.reid = OnlineReID(min_pos=r.get("min_pictures", 4), base=r.get("base", 0.70),
                                       gain=r.get("gain", 15.0), margin=r.get("margin", 0.05))
        override = m.get("p_accept") or C.P_ACCEPT_OVERRIDE
        self.p_accept = (override or self.idm.thr) if self.idm is not None else None
        self.face_people = int(m.get("face_people", 4))   # how many people get the face check per frame
        self.face_det_score = float(m.get("face_det_score", 0.6))
        self.width, self.height = C.STREAM_W, C.STREAM_H
        # optional face check at lock-on (person_ml/face.py, train_face.py)
        self.face = None
        self.face_mode = "off"
        self.face_note = ""
        mode = str(m.get("face_check", "off")).lower()
        if mode in ("show", "require"):
            try:
                # a slightly lower detector score: faces seen from 20 cm off the floor score lower
                self.face = _load("face").FaceID(threads=1, need_ref=True, score_thr=self.face_det_score)
                self.face_mode = mode
            except Exception as e:                # not trained yet, or a model file missing
                self.face_note = f"face check off: {e}"
        self.face_wanted = False                 # set by robot_follower while waiting to lock on
        self.full_source = None                  # the camera: its last_full is the 1280x720 frame

    @property
    def status(self):
        if self.reid is not None:
            s = "body model: learnt live once your face locks on"
        elif self.idm is None:
            s = "no identity model yet: follows whoever is centred when you press g"
        else:
            s = f"identity model trained ({self.idm.mode}), accept p >= {self.p_accept:.2f}"
        if self.face is not None:
            s += f"; face check '{self.face_mode}' (threshold {self.face.thr:.2f})"
        elif self.face_note:
            s += f"; {self.face_note}"
        return s

    def detect(self, frame_bgr):
        C, G = self.C, self.G
        H, W = frame_bgr.shape[:2]
        boxes = self.det.detect(frame_bgr)                 # biggest first
        p = [None] * len(boxes)
        embs = [None] * len(boxes)
        not_me = [False] * len(boxes)
        if self.emb is not None and boxes:
            top = boxes[:C.MAX_IDENTIFY_PER_FRAME]
            crops = []
            for b in top:
                mx, my = 0.03 * (b.x2 - b.x1), 0.03 * (b.y2 - b.y1)
                crops.append(frame_bgr[int(max(b.y1 - my, 0)):int(min(b.y2 + my, H)),
                                       int(max(b.x1 - mx, 0)):int(min(b.x2 + mx, W))])
            e = self.emb.embed(crops)
            embs[:len(top)] = list(e)
            if self.idm is not None:
                scores = self.idm.score(e)
                p = [float(s) for s in scores] + [0.0] * (len(boxes) - len(top))   # too small to judge
            elif self.reid is not None:
                r = self.reid.score(e)
                if r is not None:                          # None until a few pictures of you are in
                    p[:len(top)] = [a for a, _ in r]
                    not_me[:len(top)] = [b for _, b in r]
        dets = []
        for b, pm, em, nm in zip(boxes, p, embs, not_me):
            polar = G.box_to_polar(b.box, W, H)
            size_only = polar.method == "size"             # head and feet both outside the frame
            w, h = b.x2 - b.x1, b.y2 - b.y1
            dets.append(Detection(
                cx=0.5 * (b.x1 + b.x2), cy=0.5 * (b.y1 + b.y2), w=w, h=h, area=w * h,
                touches_tb=size_only, score=b.conf, theta=polar.bearing,
                d=None if size_only else polar.range_m,
                sigma_d=None if size_only else max(polar.sigma_m, 0.05), p_me=pm, emb=em, not_me=nm))
        if self.face is not None and self.face_wanted and dets:
            self._check_faces(frame_bgr, dets, W, H)
        return dets

    def _check_faces(self, frame_bgr, dets, W, H):
        """Face similarity for the (up to) two people most likely to be you, on the
        1280x720 frame when the camera keeps one (twice the pixels per face)."""
        full = getattr(self.full_source, "last_full", None)
        img = full if full is not None and full.shape[1] > W else frame_bgr
        sx, sy = img.shape[1] / W, img.shape[0] / H
        boxes = {id(d): (sx * (d.cx - d.w / 2), sy * (d.cy - d.h / 2),
                         sx * (d.cx + d.w / 2), sy * (d.cy + d.h / 2)) for d in dets}
        # everybody in view (the biggest few), NOT just the best body scores: the body
        # score must not decide whose face gets looked at - the face decides who you are
        near = sorted(dets, key=lambda d: -d.area)[:self.face_people]
        for d in near:
            others = [b for k, b in boxes.items() if k != id(d)]
            r = self.face.check(img, boxes[id(d)], others)
            if r is not None:
                sim, (fx, fy, fw, fh) = r
                d.face_sim = sim
                d.face_box = (fx / sx, fy / sy, fw / sx, fh / sy)


class SimPersonDetector:
    """For --sim: the simulated camera knows where the person is, so this turns
    that into a person detection (YOLO cannot find a person in a drawn frame).
    Everything after the detector - filter, behaviour, control - is the real code."""

    def __init__(self, sim_camera, sigma_theta_deg=0.6, sigma_d_rel=0.06, seed=1):
        import random
        self.cam = sim_camera
        self.rng = random.Random(seed)
        self.s_th = math.radians(sigma_theta_deg)
        self.s_d = sigma_d_rel
        self.p_accept = None
        self.reid = None
        self.status = "simulated person detector"
        self.face, self.face_mode, self.face_wanted, self.full_source = None, "off", False, None

    def detect(self, frame_bgr):
        truth = self.cam.last_truth
        if truth is None:
            return []
        th, d, (cx, cy, w, h) = truth
        th += self.rng.gauss(0.0, self.s_th)
        d *= 1.0 + self.rng.gauss(0.0, self.s_d)
        return [Detection(cx=cx, cy=cy, w=w, h=h, area=w * h, touches_tb=False, score=0.9,
                          theta=th, d=d, sigma_d=max(self.s_d * d, 0.05), p_me=None)]


def make_detector(cfg, sim_camera=None):
    if sim_camera is not None:
        return SimPersonDetector(sim_camera)
    return PersonDetector(cfg)
