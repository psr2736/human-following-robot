#!/usr/bin/env python3
"""Bring-up check for the ESP32 link.

  python3 tools/test_link.py               # print telemetry for 10 s
  python3 tools/test_link.py --params      # dump the ESP32 parameters
  python3 tools/test_link.py --spin 120 3  # WHEELS OFF THE GROUND: both wheels forward at duty 120 for 3 s
  python3 tools/test_link.py --leds        # blink status and sync LEDs

Push wheels by hand while it prints: counts and travel must rise when a
wheel turns forward. Hold a hand in front of each ultrasonic in turn
(-1 means nothing in range) and in front of each IR module.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from esp32_link import ESP32Link  # noqa: E402


def show(t):
    print(f"esp {t.esp_ms:8d}ms mode {t.mode} flags {t.flags:3d} | cnt L {t.cnt_l:6d} R {t.cnt_r:6d} "
          f"| travel L {t.s_l:7.3f} R {t.s_r:7.3f} m | v L {t.v_l:+.2f} R {t.v_r:+.2f} m/s "
          f"| us L/F/R {t.us_l:5.2f} {t.us_f:5.2f} {t.us_r:5.2f} m | IR back L/R {t.ir_b & 1}/{(t.ir_b >> 1) & 1} | batt {t.batt:5.2f} V | duty {t.duty_l:4d} {t.duty_r:4d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="auto")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--params", action="store_true")
    ap.add_argument("--spin", nargs=2, type=float, metavar=("DUTY", "SECONDS"))
    ap.add_argument("--leds", action="store_true")
    a = ap.parse_args()

    link = ESP32Link(a.port)
    print(f"Port {link.port}")
    time.sleep(0.5)
    if link.telemetry_age() > 1:
        print("No telemetry. Check the cable, the baud rate (115200) and that the firmware is flashed.")
        link.close()
        return

    if a.params:
        link.query()
        time.sleep(0.5)
        for _, f in list(link.replies):
            if f[0] == "P":
                print(f"{f[1]:7s} {f[2]}")
    elif a.spin:
        duty, secs = a.spin
        print(f"Raw mode: duty {duty:.0f} for {secs:.1f} s. Wheels must be off the ground.")
        link.set_param("SAFE", 0)
        link.mode(2)
        t_end = time.monotonic() + secs
        while time.monotonic() < t_end:
            link.raw(duty, duty)
            time.sleep(0.05)
            show(link.telem)
        link.raw(0, 0)
        link.mode(0)
        link.set_param("SAFE", 1)
    elif a.leds:
        for i in range(6):
            link.leds(2 if i % 2 == 0 else 0, i % 2)
            time.sleep(0.5)
        link.leds(1, 0)
    else:
        t_end = time.monotonic() + a.seconds
        while time.monotonic() < t_end:
            link.leds(1, 0)              # keeps the command heartbeat alive
            show(link.telem)
            time.sleep(0.25)
    print(f"Bad lines received: {link.bad_lines}")
    link.close()


if __name__ == "__main__":
    main()
