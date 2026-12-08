#!/usr/bin/env python3
"""
The program that runs on the robot: camera -> "where is he?" -> controller.

    python perception_node.py                      # Raspberry Pi camera
    python perception_node.py --source opencv:0 --show      # laptop webcam
    python perception_node.py --source folder:dataset/me --show

It sends one JSON message per frame by UDP to the controller
(config.UDP_HOST : config.UDP_PORT):

  {"t": 12.3, "tracked": true, "x": 2.1, "y": -0.4, "vx": 0.5, "vy": 0.0,
   "since_det": 0.0, "p_me": 0.93, "last_seen": [2.1, -0.4],
   "others": [[3.0, 1.2]], "latency_ms": 71}

x, y are in the robot's own odometry frame (the same frame as the pose you
feed in).  If the controller sends its pose as JSON {"x":..,"y":..,"yaw":..}
to UDP port --pose-port, it is used; otherwise the pose is (0, 0, 0) and x, y
are simply relative to the robot's start.
"""

import argparse
import json
import socket
import time

import cv2

import config as C
from camera import Camera
from pipeline import Perception


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="picamera2")
    ap.add_argument("--backend", default="onnx", choices=["onnx", "ncnn"])
    ap.add_argument("--show", action="store_true", help="draw boxes in a window")
    ap.add_argument("--pose-port", type=int, default=0, help="UDP port the controller sends its pose to")
    ap.add_argument("--no-udp", action="store_true")
    ap.add_argument("--max-fps", type=float, default=C.CAM_FPS)
    args = ap.parse_args()

    cam = Camera(args.source)
    perc = Perception(args.backend)
    tx = None if args.no_udp else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx = None
    if args.pose_port:
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx.bind(("127.0.0.1", args.pose_port))
        rx.setblocking(False)
    pose = (0.0, 0.0, 0.0)

    period = 1.0 / args.max_fps
    n, t_report, lat_sum = 0, time.monotonic(), 0.0
    try:
        while True:
            t_loop = time.monotonic()
            got = cam.read()
            if got is None:
                break
            t, frame = got

            if rx is not None:                    # newest pose from the controller
                try:
                    while True:
                        m = json.loads(rx.recv(512))
                        pose = (m["x"], m["y"], m["yaw"])
                except BlockingIOError:
                    pass

            out = perc.process(frame, t, pose)
            s = out.state
            latency = out.t_detect_ms + out.t_identify_ms
            msg = {"t": round(t, 3), "tracked": s.tracked,
                   "x": round(s.x, 3), "y": round(s.y, 3),
                   "vx": round(s.vx, 3), "vy": round(s.vy, 3),
                   "since_det": round(s.since_det, 2), "p_me": round(s.p_me, 3),
                   "last_seen": s.last_seen, "others": s.others,
                   "latency_ms": round(latency, 1)}
            if tx is not None:
                tx.sendto(json.dumps(msg).encode(), (C.UDP_HOST, C.UDP_PORT))

            n += 1
            lat_sum += latency
            if time.monotonic() - t_report >= 2.0:
                dt = time.monotonic() - t_report
                print(f"{n / dt:4.1f} fps  latency {lat_sum / n:5.1f} ms  "
                      f"{'TRACKING' if s.tracked else 'lost    '}  people in view: {len(out.people)}")
                n, t_report, lat_sum = 0, time.monotonic(), 0.0

            if args.show:
                cv2.imshow("perception", perc.draw(frame, out))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            sleep = period - (time.monotonic() - t_loop)
            if sleep > 0 and args.source != "picamera2":
                time.sleep(sleep)               # the Pi camera already paces itself
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()


if __name__ == "__main__":
    main()
