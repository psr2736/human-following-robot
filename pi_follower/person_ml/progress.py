"""A terminal progress bar with elapsed time and time left (no extra packages).

    for p in progress(files, "faces in me/"):
        ...

Shows:  faces in me/         [############..........]  80/171   12s  ~14s left
"""

import sys
import time


def progress(items, label, total=None, width=24):
    items = list(items) if total is None else items
    total = len(items) if total is None else total
    if total == 0:
        return
    tty = sys.stderr.isatty()
    t0 = last = time.monotonic()
    for i, x in enumerate(items, 1):
        yield x                                   # the caller's work happens here
        now = time.monotonic()
        if tty and (now - last >= 0.2 or i == total):
            last = now
            done = i / total
            el = now - t0
            left = el / done - el
            n = int(width * done)
            sys.stderr.write(f"\r{label:22s} [{'#' * n}{'.' * (width - n)}] {i:4d}/{total:<4d} "
                             f"{el:4.0f}s  ~{left:3.0f}s left ")
            sys.stderr.flush()
    el = time.monotonic() - t0
    if tty:
        sys.stderr.write(f"\r{label:22s} [{'#' * width}] {total:4d}/{total:<4d} {el:4.0f}s"
                         + " " * 14 + "\n")
    else:                                         # piped into a file: one line at the end
        sys.stderr.write(f"{label}: {total} done in {el:.0f}s\n")
    sys.stderr.flush()
