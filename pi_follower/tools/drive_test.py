#!/usr/bin/env python3
"""Closed-loop drive tests on the floor (velocity mode, safety on).

  straight  drive until odometry says --dist metres; you measure the real
            distance and it corrects robot.wheel_diameter_m
  spin      turn in place until odometry says --turns turns; you measure the
            real angle and it corrects robot.wheelbase_m
  square    UMBmark: drive a --side metre square (run once with --cw and once
            without); mark start and end on the floor and measure the gap
  step      drive at --v for --secs and log wheel speeds to step_<v>.csv,
            to tune KP and KI

  python3 tools/drive_test.py straight --dist 1.0
  python3 tools/drive_test.py spin --turns 1
  python3 tools/drive_test.py square --side 1.0 [--cw]
  python3 tools/drive_test.py step --v 0.25
"""
import argparse
import csv
import math
import os
import re
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from esp32_link import ESP32Link  # noqa: E402
from robot_follower import esp_params  # noqa: E402

CFG = os.path.join(ROOT, "config.yaml")


def drive_until(link, v, w, done, timeout=20.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        link.velocity(v, w)
        time.sleep(0.05)
        if done():
            break
    for _ in range(20):                       # ramp down
        link.velocity(0.0, 0.0)
        time.sleep(0.05)


def travel(link):
    t = link.telem
    return 0.5 * (t.s_l + t.s_r), (t.s_r - t.s_l)


def write_cfg(key, value):
    text = open(CFG).read()
    text = re.sub(rf"({key}: )[-0-9.]+", rf"\g<1>{value}", text, count=1)
    open(CFG, "w").write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["straight", "spin", "square", "step"])
    ap.add_argument("--dist", type=float, default=1.0)
    ap.add_argument("--speed", type=float, default=0.2)
    ap.add_argument("--turns", type=float, default=1.0)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--side", type=float, default=1.0)
    ap.add_argument("--cw", action="store_true")
    ap.add_argument("--v", type=float, default=0.25)
    ap.add_argument("--secs", type=float, default=3.0)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CFG))
    r = cfg["robot"]
    b = r["wheelbase_m"]
    link = ESP32Link(cfg["serial"]["port"], cfg["serial"]["baud"], b)
    link.push_params(esp_params(cfg))
    link.mode(0)
    time.sleep(0.3)
    try:
        if a.test == "straight":
            s0, _ = travel(link)
            drive_until(link, a.speed, 0.0, lambda: travel(link)[0] - s0 >= a.dist)
            time.sleep(0.5)
            odo = travel(link)[0] - s0
            real = float(input(f"Odometry: {odo:.3f} m. Measured distance (m): "))
            wd = r["wheel_diameter_m"] * real / odo
            print(f"wheel_diameter_m: {wd:.4f} (was {r['wheel_diameter_m']})")
            if a.write:
                write_cfg("wheel_diameter_m", f"{wd:.4f}")
        elif a.test == "spin":
            _, d0 = travel(link)
            target = 2 * math.pi * a.turns
            drive_until(link, 0.0, a.w, lambda: (travel(link)[1] - d0) / b >= target)
            time.sleep(0.5)
            odo = (travel(link)[1] - d0) / b
            real = math.radians(float(input(f"Odometry: {math.degrees(odo):.0f} deg. Measured angle (deg): ")))
            nb = b * odo / real
            print(f"wheelbase_m: {nb:.4f} (was {b})")
            if a.write:
                write_cfg("wheelbase_m", f"{nb:.4f}")
        elif a.test == "square":
            sign = -1.0 if a.cw else 1.0
            for i in range(4):
                s0, _ = travel(link)
                drive_until(link, a.speed, 0.0, lambda: travel(link)[0] - s0 >= a.side)
                _, d0 = travel(link)
                drive_until(link, 0.0, sign * a.w, lambda: abs(travel(link)[1] - d0) / b >= math.pi / 2)
            print("Done. Measure the gap between the start and end marks (x and y).")
        elif a.test == "step":
            path = os.path.join(os.getcwd(), f"step_{a.v:.2f}.csv")
            with open(path, "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["t", "target", "v_l", "v_r", "duty_l", "duty_r"])
                t0 = time.monotonic()
                while time.monotonic() - t0 < a.secs + 1.5:
                    tgt = a.v if time.monotonic() - t0 < a.secs else 0.0
                    link.velocity(tgt, 0.0)
                    t = link.telem
                    wr.writerow([f"{time.monotonic() - t0:.3f}", tgt, t.v_l, t.v_r, t.duty_l, t.duty_r])
                    time.sleep(0.05)
            print(f"Saved {path}. Plot v_l and v_r against target: aim for <0.5 s rise, little overshoot.")
    finally:
        link.stop()
        time.sleep(0.1)
        link.close()


if __name__ == "__main__":
    main()
