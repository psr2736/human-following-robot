"""Simulator for testing the Pi code on any computer, no hardware needed.

SimLink  behaves like ESP32Link: takes velocity commands, drives a unicycle
         robot with acceleration limits, produces encoder counts, ultrasonic
         and telemetry at 20 Hz.
SimCamera renders frames of the ML camera's size (640x360) with a person shape
         where the simulated person is, and keeps the true bearing and
         distance for detectors.SimPersonDetector (YOLO cannot see a
         drawn shape, so --sim tests everything after the detector).
The person stands, walks away, turns left, is hidden for 1 s, then stops.
"""
import math
import threading
import time
from collections import deque

import cv2
import numpy as np

from esp32_link import FLAG_HOLD, FLAG_US_STOP, Odometry, Telemetry


def _person_velocity(t):
    """Stand 4 s, walk away at 0.4 m/s, turn left over 1 s, walk sideways, stop."""
    if t < 4.0 or t >= 15.0:
        return 0.0, 0.0
    if t < 9.5:
        return 0.4, 0.0
    if t < 10.5:
        a = t - 9.5
        return 0.4 * (1 - a), 0.35 * a
    return 0.0, 0.35


_DT = 0.005
_PATH = [(1.6, 0.0)]
for _i in range(int(30 / _DT)):
    _vx, _vy = _person_velocity(_i * _DT)
    _x, _y = _PATH[-1]
    _PATH.append((_x + _vx * _DT, _y + _vy * _DT))


def person_path(t):
    """Person position (x, y) in metres at time t, and whether visible."""
    i = min(max(int(t / _DT), 0), len(_PATH) - 1)
    x, y = _PATH[i]
    visible = not (12.0 <= t < 13.0)          # 1 s occlusion
    return x, y, visible


class SimWorld:
    def __init__(self, wheelbase=0.14, m_per_count=0.0102, a_max=0.5, alpha_max=2.0):
        self.b = wheelbase
        self.mpc = m_per_count
        self.a_max = a_max
        self.alpha_max = alpha_max
        self.x = self.y = self.psi = 0.0
        self.v = self.w = 0.0
        self.s_l = self.s_r = 0.0
        self.t0 = time.monotonic()
        self.lock = threading.Lock()
        self.poses = deque(maxlen=300)           # (t, x, y, psi) for rendering past frames

    def t(self):
        return time.monotonic() - self.t0

    def step(self, dt, v_cmd, w_cmd):
        with self.lock:
            self.v += max(-self.a_max * dt, min(self.a_max * dt, v_cmd - self.v))
            self.w += max(-self.alpha_max * dt, min(self.alpha_max * dt, w_cmd - self.w))
            self.x += self.v * math.cos(self.psi) * dt
            self.y += self.v * math.sin(self.psi) * dt
            self.psi += self.w * dt
            self.s_l += (self.v - self.w * self.b / 2) * dt
            self.s_r += (self.v + self.w * self.b / 2) * dt
            self.poses.append((self.t(), self.x, self.y, self.psi))

    def relative(self, t):
        px, py, vis = person_path(t)
        with self.lock:
            rx, ry, rpsi = self.x, self.y, self.psi
            for tp, x, y, p in reversed(self.poses):   # robot pose at time t
                if tp <= t:
                    rx, ry, rpsi = x, y, p
                    break
        dx, dy = px - rx, py - ry
        c, s = math.cos(rpsi), math.sin(rpsi)
        xr, yr = c * dx + s * dy, -s * dx + c * dy
        return math.atan2(yr, xr), math.hypot(xr, yr), xr, vis


class SimLink:
    def __init__(self, cfg):
        r = cfg["robot"]
        mpc = math.pi * r["wheel_diameter_m"] / r["encoder_slots"]
        self.world = SimWorld(r["wheelbase_m"], mpc)
        self.odom = Odometry(r["wheelbase_m"])
        self.telem = Telemetry()
        self.telem_hist = deque(maxlen=200)
        self.v_cmd = self.w_cmd = 0.0
        self.last_cmd = 0.0
        self.seq = 0
        self.obst = cfg["esp32"].get("OBST", 0.35)
        self.port = "sim"
        self.boot_count = 0
        self.bad_lines = 0
        self.replies = deque(maxlen=50)
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        while self.telem.t_rx == 0.0:      # like ESP32Link: wait for the first telemetry
            time.sleep(0.01)

    def _run(self):
        last = time.monotonic()
        next_tel = last
        hold_until = 0.0
        while self.running:
            time.sleep(0.01)
            now = time.monotonic()
            dt = now - last
            last = now
            th, d, xr, _ = self.world.relative(self.world.t())
            # three 30-degree beams at +30 (left), 0 (front), -30 (right) degrees
            # (measured to the person's front, ~10 cm nearer than their middle, +-1 cm)
            us3 = [d - 0.10 + float(np.random.normal(0.0, 0.01)) if (abs(th - a) < math.radians(15) and d < 4.0)
                   else -1.0 for a in (math.radians(30), 0.0, math.radians(-30))]
            flags = 0
            if 0 < us3[1] < self.obst:
                flags |= FLAG_US_STOP
                hold_until = now + 0.5
            timeout = now - self.last_cmd > 0.3
            if now < hold_until:
                flags |= FLAG_HOLD
                self.world.v = self.world.w = 0.0
                self.world.step(dt, 0.0, 0.0)
            else:
                self.world.step(dt, 0.0 if timeout else self.v_cmd, 0.0 if timeout else self.w_cmd)
            if timeout:
                flags |= 8
            if now >= next_tel:
                next_tel = now + 0.05
                cl = int(self.world.s_l / self.world.mpc)
                cr = int(self.world.s_r / self.world.mpc)
                # the ESP32 interpolates between pulses; model what is left as +-2 mm
                sl = self.world.s_l + float(np.random.uniform(-0.002, 0.002))
                sr = self.world.s_r + float(np.random.uniform(-0.002, 0.002))
                tel = Telemetry(t_rx=now, esp_ms=int((now - self.world.t0) * 1000), seq=self.seq,
                                flags=flags, cnt_l=cl, cnt_r=cr, s_l=sl, s_r=sr,
                                v_l=self.world.v - self.world.w * self.world.b / 2,
                                v_r=self.world.v + self.world.w * self.world.b / 2,
                                us_l=us3[0], us_f=us3[1], us_r=us3[2], batt=11.8)
                self.telem = tel
                self.telem_hist.append(tel)
                self.odom.add(now, sl, sr)

    def velocity(self, v, w):
        self.seq += 1
        self.v_cmd, self.w_cmd = v, w
        self.last_cmd = time.monotonic()
        return self.seq

    def mode(self, m):
        return self.velocity(0.0, 0.0)

    def leds(self, status, sync=0):
        self.last_cmd = time.monotonic()

    def set_param(self, name, value):
        pass

    def push_params(self, params, tries=1, wait=0.0):
        return []

    def reset_counts(self):
        pass

    def stop(self):
        self.velocity(0.0, 0.0)

    def telemetry_age(self):
        return time.monotonic() - self.telem.t_rx if self.telem.t_rx else math.inf

    def close(self):
        self.running = False


class SimCamera:
    def __init__(self, cfg, world: SimWorld, width=640, height=360, fps=10, hfov_deg=102.0,
                 user_height_m=1.75, latency=0.08):
        self.W, self.H = width, height
        self.fps = fps
        self.fx = (self.W / 2) / math.tan(math.radians(hfov_deg) / 2)
        self.user_h = user_height_m
        self.world = world
        self.latency = latency
        self.last_truth = None                   # (bearing, distance, box) of the last frame
        self.next_t = time.monotonic()

    def read(self):
        now = time.monotonic()
        if now < self.next_t:
            time.sleep(self.next_t - now)
        self.next_t = max(self.next_t + 1.0 / self.fps, time.monotonic())
        t_cap = time.monotonic() - self.latency
        frame = np.full((self.H, self.W, 3), (90, 90, 90), np.uint8)
        th, d, xr, vis = self.world.relative(self.world.t() - self.latency)
        self.last_truth = None
        if vis and xr > 0.3 and abs(th) < math.atan((self.W / 2) / self.fx):
            u = self.W / 2 - self.fx * math.tan(th)
            h = min(self.fx * self.user_h / max(d, 0.1), self.H - 4)
            w = 0.35 * h
            y1 = self.H / 2 + 0.25 * h
            y0 = y1 - h
            cv2.rectangle(frame, (int(u - w / 2), int(y0 + 0.2 * h)), (int(u + w / 2), int(y1)),
                          (160, 120, 60), -1)                        # body
            cv2.circle(frame, (int(u), int(y0 + 0.1 * h)), max(int(0.1 * h), 2), (150, 170, 200), -1)
            self.last_truth = (th, d, (u, (y0 + y1) / 2, w, h))
        return frame, t_cap

    def close(self):
        pass


class NoRobotLink:
    """--camera-only: stands in for the ESP32 when it is not plugged in.

    Nothing moves: the wheels report no travel, the sensors see nothing and
    the battery reads full. The camera, the body model, the face check and
    the behaviour states run exactly as on the robot, so the lock-on can be
    practised at a desk."""

    def __init__(self, cfg):
        self.odom = Odometry(cfg["robot"]["wheelbase_m"])
        self.port = "none (camera only)"
        self.world = None
        self.t0 = time.monotonic()
        self._last = 0.0
        self._telem = Telemetry()
        self.seq = 0

    @property
    def telem(self):
        now = time.monotonic()
        if now - self._last >= 0.05:          # fresh "telemetry" 20 times a second, like the ESP32
            self._last = now
            self._telem = Telemetry(t_rx=now, esp_ms=int((now - self.t0) * 1000), seq=self.seq, batt=12.0)
            self.odom.add(now, 0.0, 0.0)
        return self._telem

    def velocity(self, v, w):
        self.seq += 1
        return self.seq

    def mode(self, m):
        return self.velocity(0.0, 0.0)

    def leds(self, status, sync=0):
        pass

    def set_param(self, name, value):
        pass

    def push_params(self, params, tries=1, wait=0.0):
        return []

    def reset_counts(self):
        pass

    def stop(self):
        pass

    def telemetry_age(self):
        _ = self.telem
        return 0.0

    def close(self):
        pass
