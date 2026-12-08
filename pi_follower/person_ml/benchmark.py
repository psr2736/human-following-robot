#!/usr/bin/env python3
"""
Will it keep up?  Run this ON THE PI before trusting anything else.

    python benchmark.py                 # ONNX Runtime
    python benchmark.py --backend ncnn  # NCNN (needs ultralytics + ncnn)
    python benchmark.py --image some_photo_with_people.jpg

It times the two expensive steps exactly as perception_node.py runs them and
tells you whether 10 frames per second is realistic.  It also prints the
memory the process is using.
"""

import argparse
import resource
import time

import cv2
import numpy as np

import config as C
from detector import Detector
from identity import Embedder


def stats(xs):
    xs = np.array(xs)
    return f"mean {xs.mean():6.1f} ms   p95 {np.percentile(xs, 95):6.1f} ms   max {xs.max():6.1f} ms"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="onnx", choices=["onnx", "ncnn"])
    ap.add_argument("--image", default=None)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--threads", type=int, default=C.ORT_THREADS)
    args = ap.parse_args()

    if args.image:
        img = cv2.imread(args.image)
        img = cv2.resize(img, (C.STREAM_W, C.STREAM_H))
    else:
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, (C.STREAM_H, C.STREAM_W, 3), dtype=np.uint8)
        print("(no --image given: timing on noise; a real photo with people is more honest)")

    det = Detector(args.backend, threads=args.threads)
    emb = Embedder(threads=args.threads)
    crop = img[40:340, 200:400]

    for _ in range(5):                                   # warm-up
        det.detect(img)
        emb.embed([crop])

    td, te1, te4 = [], [], []
    for _ in range(args.n):
        t = time.perf_counter(); d = det.detect(img); td.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); emb.embed([crop]); te1.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); emb.embed([crop] * 4); te4.append((time.perf_counter() - t) * 1000)

    print(f"\nbackend={args.backend}  threads={args.threads}  people found in the test frame: {len(d)}")
    print(f"  detector (320x192)        {stats(td)}")
    print(f"  identity, 1 person        {stats(te1)}")
    print(f"  identity, 4 people        {stats(te4)}")
    worst = np.mean(td) + np.mean(te4)
    best = np.mean(td) + np.mean(te1)
    print(f"\n  frame time: {best:.0f} ms with 1 person in view, {worst:.0f} ms with 4")
    print(f"  => about {1000 / worst:.1f} to {1000 / best:.1f} frames per second")
    mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"  memory used by this process: {mb:.0f} MB")
    need = 1000.0 / C.CAM_FPS
    if worst <= need:
        print(f"  OK: fast enough for {C.CAM_FPS} fps even with 4 people in view.")
    elif best <= need:
        print(f"  BORDERLINE: fine with one person in view, but with 4 it falls below {C.CAM_FPS} fps. "
              "Lower MAX_IDENTIFY_PER_FRAME in config.py or reduce --threads contention.")
    else:
        print(f"  TOO SLOW for {C.CAM_FPS} fps. Try --backend ncnn, or lower CAM_FPS to 5 in config.py.")


if __name__ == "__main__":
    main()
