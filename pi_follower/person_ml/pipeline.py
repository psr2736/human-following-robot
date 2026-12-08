"""
One camera frame in -> where YOU are (and where everybody else is) out.

    frame --> detector --> [boxes of people]
                                |  the biggest few boxes
                                v
                       embedder + identity model --> "is it me?" score each
                                |
                    box height --> range + bearing (geometry)
                                |
                   robot pose --> world x, y
                                v
                          TargetTracker  --> TargetState
"""

import time
from dataclasses import dataclass, field
from typing import List

import cv2

import config as C
import geometry as G
from detector import Detector
from identity import Embedder, IdentityModel
from tracker import PersonObs, TargetState, TargetTracker


@dataclass
class Output:
    state: TargetState
    people: List[PersonObs] = field(default_factory=list)
    t_detect_ms: float = 0.0
    t_identify_ms: float = 0.0


class Perception:
    def __init__(self, backend="onnx", need_identity=True):
        self.det = Detector(backend)
        self.emb = Embedder()
        self.idm = None
        if C.IDENTITY_MODEL.exists():
            self.idm = IdentityModel()
        elif need_identity:
            raise FileNotFoundError(
                f"{C.IDENTITY_MODEL} not found - run train_identity.py first "
                "(or pass need_identity=False to only test detection).")
        thr = C.P_ACCEPT_OVERRIDE or (self.idm.thr if self.idm else C.P_ACCEPT)
        self.tracker = TargetTracker(p_accept=thr, p_confirm=min(thr + 0.15, 0.92))

    def process(self, frame, t, pose=(0.0, 0.0, 0.0)) -> Output:
        t0 = time.perf_counter()
        dets = self.det.detect(frame)
        t1 = time.perf_counter()

        # who is it?  only the biggest few boxes (smaller ones are too far to judge)
        top = dets[:C.MAX_IDENTIFY_PER_FRAME]
        crops = []
        H, W = frame.shape[:2]
        for d in top:
            mx, my = 0.03 * (d.x2 - d.x1), 0.03 * (d.y2 - d.y1)
            crops.append(frame[int(max(d.y1 - my, 0)):int(min(d.y2 + my, H)),
                               int(max(d.x1 - mx, 0)):int(min(d.x2 + mx, W))])
        if self.idm is not None and crops:
            p = self.idm.score(self.emb.embed(crops), crops)
        else:
            p = [0.0] * len(crops)
        t2 = time.perf_counter()

        people = []
        for i, d in enumerate(dets):
            polar = G.box_to_polar(d.box, W, H)
            x, y = G.polar_to_world(polar, pose)
            people.append(PersonObs(x=x, y=y, range_m=polar.range_m,
                                    bearing=polar.bearing, sigma=polar.sigma_m,
                                    p_me=float(p[i]) if i < len(p) else 0.0,
                                    box=d.box, conf=d.conf))
        state = self.tracker.step(t, people)
        return Output(state, people, (t1 - t0) * 1000, (t2 - t1) * 1000)

    def draw(self, frame, out: Output):
        thr = self.tracker.p_accept
        for o in out.people:
            x1, y1, x2, y2 = [int(v) for v in o.box]
            me = o.p_me >= thr
            col = (0, 255, 0) if me else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            cv2.putText(frame, f"p={o.p_me:.2f} {o.range_m:.1f}m", (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        s = out.state
        cv2.putText(frame, "TRACKING" if s.tracked else "LOST", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if s.tracked else (0, 0, 255), 2)
        return frame
