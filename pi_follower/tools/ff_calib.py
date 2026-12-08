#!/usr/bin/env python3
"""Measure the speed-to-duty curve for the feed-forward (methodology 6.3).

WHEELS OFF THE GROUND (robot on a box). Steps the duty up, waits for each
wheel to settle, and fits duty = FFO + FFG * speed for each wheel.

  python3 tools/ff_calib.py [--write]

Off the ground the wheels spin a little faster than under load; the PI
integral makes up the difference. Copy FFO/FFG into config.yaml (--write does it).
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from esp32_link import ESP32Link  # noqa: E402

CFG = os.path.join(ROOT, "config.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=30)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--settle", type=float, default=1.2)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CFG))
    r = cfg["robot"]
    max_duty = int(cfg["esp32"]["MAXD"])

    link = ESP32Link(cfg["serial"]["port"], cfg["serial"]["baud"], r["wheelbase_m"])
    link.push_params({"WD": r["wheel_diameter_m"], "SLOTS": r["encoder_slots"], "MAXD": max_duty, "SAFE": 0})
    link.mode(2)
    input("Wheels off the ground? Press Enter to start (Ctrl+C to abort).")
    rows = []
    try:
        for duty in range(a.start, max_duty + 1, a.step):
            t_end = time.monotonic() + a.settle
            samples = []
            while time.monotonic() < t_end:
                link.raw(duty, duty)
                time.sleep(0.05)
                if time.monotonic() > t_end - 0.6:
                    samples.append((link.telem.v_l, link.telem.v_r))
            vl = float(np.mean([s[0] for s in samples]))
            vr = float(np.mean([s[1] for s in samples]))
            rows.append((duty, vl, vr))
            print(f"duty {duty:3d}: left {vl:.3f} m/s, right {vr:.3f} m/s")
    finally:
        link.raw(0, 0)
        link.mode(0)
        link.set_param("SAFE", 1)
        time.sleep(0.1)
        link.close()

    fits = {}
    for i, name in ((1, "left"), (2, "right")):
        pts = [(r_[0], r_[i]) for r_ in rows if r_[i] > 0.05]
        start = next((r_[0] for r_ in rows if r_[i] > 0.03), None)
        if len(pts) < 3:
            print(f"{name}: not enough movement. Check the encoder and that the wheel turns forward.")
            continue
        duty = np.array([p[0] for p in pts], float)
        v = np.array([p[1] for p in pts], float)
        ffg, ffo = np.polyfit(v, duty, 1)
        fits[name] = (ffo, ffg)
        print(f"{name}: starts moving at duty {start}, FFO = {ffo:.0f}, FFG = {ffg:.0f} duty per m/s, "
              f"top speed {v.max():.2f} m/s")
    if len(fits) == 2:
        ffo = np.mean([f[0] for f in fits.values()])
        ffg = np.mean([f[1] for f in fits.values()])
        print(f"\nUse FFO = {ffo:.0f}, FFG = {ffg:.0f}")
        top = min(max(r_[1] for r_ in rows), max(r_[2] for r_ in rows))
        print(f"Set control.v_max to about {0.7 * top:.2f} m/s or less (70% of the slower wheel's top speed).")
        if a.write:
            text = open(CFG).read()
            text = re.sub(r"(\n  FFO: )[-0-9.]+", rf"\g<1>{ffo:.0f}", text, count=1)
            text = re.sub(r"(\n  FFG: )[-0-9.]+", rf"\g<1>{ffg:.0f}", text, count=1)
            open(CFG, "w").write(text)
            print("Written to config.yaml")
        if abs(fits["left"][1] - fits["right"][1]) > 0.25 * ffg:
            print("Note: the wheels differ by more than 25%. Check that both discs and sensors are aligned.")


if __name__ == "__main__":
    main()
