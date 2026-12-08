"""Kalman tracker on bearing and distance (methodology section 4).

Person-detector version: bearing and distance come from person_ml's camera
geometry (detectors.py) instead of the pixel column and k / h.

State x = [theta, omega_p, d, v_p]:
  theta    bearing to the target (rad, positive = left)
  omega_p  bearing rate caused by the target's own motion (rad/s)
  d        distance (m)
  v_p      range rate caused by the target's own motion (m/s)

The robot's own motion enters as a known input from the wheel odometry
(ds = distance driven, dpsi = heading change), so the constant-velocity
model describes the person, not the robot-person pair.

Measurements: the camera gives bearing and distance (or bearing only); the
ESP32's front ultrasonic gives a second, more precise distance whenever the
target is straight ahead (update_distance), fused at the camera frame's time.

The filter state is held at the time of the last processed measurement.
Control asks for a copy predicted to "now" with the odometry since then,
which is the predict-to-now scheme of section 4.7.
"""
import math

import numpy as np

CHI2_2DOF_99 = 9.21
CHI2_1DOF_99 = 6.63
WARMUP_UPDATES = 10   # no gating until the rates have settled after a (re)start
RECOVERY_NIS = 100.0  # a detection this close (about 10 sigma) may still be the target
RECOVERY_MISSES = 3   # gate misses in a row before the covariance is widened

F_TEMPLATE = np.eye(4)
G = np.array([[1.0, 0.0],
              [0.0, 0.0],
              [0.0, 1.0],
              [0.0, 0.0]])
H_BEARING_DIST = np.array([[1.0, 0.0, 0.0, 0.0],
                           [0.0, 0.0, 1.0, 0.0]])
H_BEARING = np.array([[1.0, 0.0, 0.0, 0.0]])
H_DIST = np.array([[0.0, 0.0, 1.0, 0.0]])        # the front ultrasonic: distance only


class CameraModel:
    """Pixels to bearing and distance (methodology section 3.3)."""

    def __init__(self, width, height, hfov_deg, k, b=0.0, sigma_u_px=3.0, sigma_h_px=4.0):
        self.width = width
        self.height = height
        self.cx = width / 2.0
        self.hfov = math.radians(hfov_deg)
        self.fx = (width / 2.0) / math.tan(self.hfov / 2.0)
        self.k = k
        self.b = b
        self.sigma_u = sigma_u_px
        self.sigma_h = sigma_h_px

    def bearing(self, u_px):
        return math.atan((self.cx - u_px) / self.fx)

    def distance(self, h_px):
        if h_px <= 1:
            return None
        return self.k / h_px + self.b

    @property
    def sigma_theta(self):
        return self.sigma_u / self.fx

    def sigma_d(self, d_pred):
        return max(0.02, (max(d_pred, 0.2) ** 2 / max(self.k, 1e-6)) * self.sigma_h)


def det_bearing(cam, det):
    """Bearing of a detection: the person detector measures it itself (with
    the camera tilt); otherwise it comes from the pixel column."""
    th = getattr(det, "theta", None)
    return th if th is not None else cam.bearing(det.cx)


def det_distance(cam, det):
    """Distance of a detection, or None when only the bearing is usable."""
    if hasattr(det, "theta") and getattr(det, "theta", None) is not None:
        return det.d                       # person detector: None when the box is cut off
    return None if det.touches_tb else cam.distance(det.h)


class Tracker:
    def __init__(self, sigma_lat=2.0, sigma_a=1.0, gate_2d=CHI2_2DOF_99,
                 gate_1d=CHI2_1DOF_99,
                 odom_rel_noise=0.05, odom_sigma_s=0.003, odom_sigma_psi=0.03, d_min=0.2):
        self.sigma_lat = sigma_lat
        self.sigma_a = sigma_a
        self.gate_2d = gate_2d
        self.gate_1d = gate_1d
        self.odom_rel_noise = odom_rel_noise
        self.odom_sigma_s = odom_sigma_s       # residual travel error per update (m)
        self.odom_sigma_psi = odom_sigma_psi   # residual heading error per update (rad)
        self.d_min = d_min
        self.x = None
        self.P = None
        self.t = None
        self.last_nis = float("nan")
        self.n_updates = 0

    @property
    def initialised(self):
        return self.x is not None

    def reset(self):
        self.x = self.P = self.t = None
        self.n_updates = 0

    def init(self, t, theta, d, sigma_theta, sigma_d, sigma_omega=0.5, sigma_v=1.0):
        self.x = np.array([theta, 0.0, d, 0.0])
        self.P = np.diag([sigma_theta ** 2, sigma_omega ** 2, sigma_d ** 2, sigma_v ** 2])
        self.t = t
        self.n_updates = 0

    # ---------- prediction ----------
    def _predict(self, x, P, dt, ds, dpsi):
        dt = max(dt, 0.0)
        F = F_TEMPLATE.copy()
        F[0, 1] = dt
        F[2, 3] = dt
        theta, d = x[0], max(x[2], self.d_min)
        u = np.array([-dpsi + ds * math.sin(theta) / d, -ds * math.cos(theta)])
        x = F @ x + G @ u
        x[2] = max(x[2], self.d_min)
        blk = np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0],
                        [dt ** 3 / 2.0, dt ** 2]])
        Q = np.zeros((4, 4))
        Q[0:2, 0:2] = (self.sigma_lat / d) ** 2 * blk     # sideways accel -> bearing
        Q[2:4, 2:4] = self.sigma_a ** 2 * blk
        moving = abs(ds) + abs(dpsi) > 1e-4
        s_psi = self.odom_rel_noise * abs(dpsi) + (self.odom_sigma_psi if moving else 1e-4)
        s_s = self.odom_rel_noise * abs(ds) + (self.odom_sigma_s if moving else 1e-4)
        Su = np.diag([s_psi ** 2, s_s ** 2])
        P = F @ P @ F.T + Q + G @ Su @ G.T
        return x, P

    def prior_at(self, t, odom):
        """Copy of the state predicted to time t using odometry since self.t."""
        if self.x is None:
            return None, None
        if t <= self.t:
            return self.x.copy(), self.P.copy()
        ds, dpsi = odom.delta(self.t, t) if odom is not None else (0.0, 0.0)
        return self._predict(self.x.copy(), self.P.copy(), t - self.t, ds, dpsi)

    # ---------- measurement ----------
    @staticmethod
    def nis(x, P, z, H, R):
        y = z - H @ x
        if H.shape[0] >= 1 and H[0, 0] == 1.0:
            y[0] = (y[0] + math.pi) % (2 * math.pi) - math.pi
        S = H @ P @ H.T + R
        return float(y @ np.linalg.solve(S, y)), y, S

    def camera_measurement(self, cam: CameraModel, det, d_pred):
        """z, H, R and gate for one detection. Bearing-only when the box
        touches the top or bottom edge (its height is then not trustworthy).
        For the first WARMUP_UPDATES updates after a (re)start the gate is
        open: right after a start the rate estimates are still unsettled, and
        one noisy frame could swing them so far that every later frame fails
        the gate and the filter locks itself out."""
        open_gate = self.n_updates < WARMUP_UPDATES
        theta_m, d_m = det_bearing(cam, det), det_distance(cam, det)
        st = cam.sigma_theta
        if d_m is None:
            gate = float("inf") if open_gate else self.gate_1d
            return np.array([theta_m]), H_BEARING, np.array([[st ** 2]]), gate, theta_m, None
        sd = det.sigma_d if getattr(det, "sigma_d", None) is not None else cam.sigma_d(d_pred)
        return (np.array([theta_m, d_m]), H_BEARING_DIST, np.diag([st ** 2, sd ** 2]),
                float("inf") if open_gate else self.gate_2d, theta_m, d_m)

    def commit(self, t, x_prior, P_prior, z=None, H=None, R=None):
        """Advance to time t with the given prior, then apply z if given
        (Joseph-form covariance update)."""
        self.t = t
        if z is None:
            self.x, self.P = x_prior, P_prior
            return
        nis, y, S = self.nis(x_prior, P_prior, z, H, R)
        K = P_prior @ H.T @ np.linalg.inv(S)
        x = x_prior + K @ y
        I_KH = np.eye(4) - K @ H
        P = I_KH @ P_prior @ I_KH.T + K @ R @ K.T
        x[2] = max(x[2], self.d_min)
        self.x, self.P = x, 0.5 * (P + P.T)
        self.last_nis = nis
        self.n_updates += 1

    def update_distance(self, d, sigma, gate=CHI2_1DOF_99):
        """A second distance sensor - the ESP32's front ultrasonic - applied at
        the filter's current time (right after a camera frame's update).
        Returns (nis, used). A reading far from the prediction (a chair in the
        beam, an echo off a wall) fails the 99 % chi-square gate and is ignored."""
        z = np.array([d])
        R = np.array([[sigma ** 2]])
        nis = float(self.nis(self.x, self.P, z, H_DIST, R)[0])
        if nis > gate:
            return nis, False
        self.commit(self.t, self.x, self.P, z, H_DIST, R)
        return nis, True

    def inflate(self, factor=10.0):
        """Widen the covariance so the next frames can pull the estimate back.
        Used when the target is still plainly there but has moved in a way the
        constant-velocity model did not expect (for example, starting to walk
        sideways), so every frame fails the gate and nothing corrects the rates."""
        if self.P is not None:
            self.P = self.P * factor
