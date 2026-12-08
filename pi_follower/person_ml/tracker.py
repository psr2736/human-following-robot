"""
Keeps following the right person between camera frames.

  * A Kalman filter predicts where you are going to be (constant-velocity
    model) and corrects that guess with every new detection - noisy detections
    are smoothed, and a missed frame does not lose you.
  * Of all people in a frame, it picks the one that is most likely you AND
    close to where the filter expected you.  A person who merely looks a bit
    like you but appears far from the prediction is ignored.
  * After you were lost for a while, it only locks on again after several
    consistent "that's me" frames in a row, so one lucky false match cannot
    send the robot after a stranger.

Everything is in the robot's world frame (the same one its odometry uses).
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

import config as C


class Kalman:
    def __init__(self):
        self.x = np.zeros(4)                 # px, py, vx, vy
        self.P = np.eye(4)
        self.ready = False

    def reset(self, px, py, sigma):
        self.x = np.array([px, py, 0.0, 0.0])
        self.P = np.diag([sigma ** 2, sigma ** 2, 1.0, 1.0])
        self.ready = True

    def predict(self, dt, damp=1.0):
        if not self.ready or dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        a2 = C.ACCEL_SIGMA ** 2
        q = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * a2
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = q
        Q[np.ix_([1, 3], [1, 3])] = q
        self.x = F @ self.x
        self.x[2:] *= damp ** (dt / 0.02)    # fade the speed guess while blind
        self.P = F @ self.P @ F.T + Q

    def update(self, zx, zy, sigma):
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        R = np.eye(2) * sigma ** 2
        y = np.array([zx, zy]) - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P


@dataclass
class PersonObs:
    x: float                 # world position (m)
    y: float
    range_m: float
    bearing: float
    sigma: float             # position error (m)
    p_me: float              # 0..1 "this is the user"
    box: tuple = (0, 0, 0, 0)
    conf: float = 0.0


@dataclass
class TargetState:
    tracked: bool = False
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    since_det: float = 99.0              # seconds since the last matched frame
    last_seen: Optional[tuple] = None    # (x, y) when we last had a real match
    p_me: float = 0.0
    others: List[tuple] = field(default_factory=list)   # (x, y) of other people


class TargetTracker:
    def __init__(self, p_accept=C.P_ACCEPT, p_confirm=C.P_CONFIRM):
        self.p_accept = p_accept             # single-frame "is me" score needed
        self.p_confirm = p_confirm           # average score needed to (re)lock
        self.kf = Kalman()
        self.since_det = 99.0
        self.last_seen = None
        self.cand = None                     # candidate lock awaiting confirmation
        self.t_prev = None
        self.p_me = 0.0

    # ------------------------------------------------------------------
    def _gate(self):
        return min(C.GATE_BASE_M + C.GATE_GROWTH_MPS * self.since_det, 4.0)

    def _associate(self, obs):
        pred = self.kf.x[:2]
        gate = self._gate()
        best, best_score = None, -1e9
        for o in obs:
            if o.p_me < self.p_accept:
                continue
            d = math.hypot(o.x - pred[0], o.y - pred[1])
            if d > gate:
                continue
            score = o.p_me - 0.5 * d / gate
            if score > best_score:
                best, best_score = o, score
        return best

    def _acquire(self, obs, t):
        """Lock on only after several consistent, confident matches."""
        use_gate = self.kf.ready and self.since_det <= 5.0
        pred, gate = self.kf.x[:2], self._gate()
        best = None
        for o in obs:
            if o.p_me < self.p_accept:
                continue
            if use_gate and math.hypot(o.x - pred[0], o.y - pred[1]) > gate:
                continue
            if best is None or o.p_me > best.p_me:
                best = o
        c = self.cand
        if best is None:
            if c is not None and t - c["t"] > C.CONFIRM_WINDOW_S:
                self.cand = None
            return None
        if (c is not None and t - c["t"] <= C.CONFIRM_WINDOW_S
                and math.hypot(best.x - c["x"], best.y - c["y"]) < 0.8):
            c["hits"] += 1
            c["psum"] += best.p_me
        else:
            c = self.cand = dict(hits=1, psum=best.p_me)
        c["x"], c["y"], c["t"] = best.x, best.y, t
        if c["hits"] >= C.CONFIRM_HITS and c["psum"] / c["hits"] >= self.p_confirm:
            self.cand = None
            return best
        return None

    # ------------------------------------------------------------------
    def step(self, t, obs: List[PersonObs]) -> TargetState:
        dt = 0.0 if self.t_prev is None else max(t - self.t_prev, 0.0)
        self.t_prev = t
        self.kf.predict(dt, damp=1.0 if self.since_det < 0.25 else 0.97)

        if self.kf.ready and self.since_det <= C.REINIT_AFTER_S:
            match = self._associate(obs)
        else:
            match = self._acquire(obs, t)

        if match is not None:
            sigma = max(match.sigma, 0.05)
            if (not self.kf.ready) or self.since_det > C.REINIT_AFTER_S:
                self.kf.reset(match.x, match.y, sigma)
            else:
                self.kf.update(match.x, match.y, sigma)
            self.since_det = 0.0
            self.p_me = match.p_me
            self.last_seen = (float(self.kf.x[0]), float(self.kf.x[1]))
        else:
            self.since_det += dt

        tracked = self.kf.ready and self.since_det <= C.COAST_S
        others = [(o.x, o.y) for o in obs if o is not match]
        return TargetState(
            tracked=tracked,
            x=float(self.kf.x[0]), y=float(self.kf.x[1]),
            vx=float(self.kf.x[2]), vy=float(self.kf.x[3]),
            since_det=self.since_det, last_seen=self.last_seen,
            p_me=self.p_me, others=others)
