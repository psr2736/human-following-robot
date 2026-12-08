"""Checks that pixels <-> metres round-trip, and that range estimates are sane.
Run:  python -m pytest tests -q      (or just:  python tests/test_geometry.py)"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
import geometry as G

W, H = C.STREAM_W, C.STREAM_H


def person_box(x, y, height=C.USER_HEIGHT_M, half_w=0.22):
    """Pixel box of a person standing at (x forward, y left) on the floor."""
    head = G.project(x, y, height, W, H)
    foot = G.project(x, y, 0.0, W, H)
    left = G.project(x, y + half_w, height * 0.6, W, H)
    right = G.project(x, y - half_w, height * 0.6, W, H)
    return (min(left[0], right[0]), head[1], max(left[0], right[0]), foot[1])


def test_round_trip():
    for x, y, z in [(2.0, 0.0, 1.0), (3.0, 0.8, 0.5), (1.5, -0.5, 1.6)]:
        u, v = G.project(x, y, z, W, H)
        dx, dy, dz = G.pixel_ray(u, v, W, H)
        t = (z - C.CAM_HEIGHT_M) / dz
        assert abs(t * dx - x) < 1e-6 and abs(t * dy - y) < 1e-6


def test_range_head_and_feet():
    for r in (1.5, 2.0, 3.0, 4.0, 6.0):
        box = person_box(r, 0.0)
        if box[3] > H - 3:                       # feet out of frame at this distance
            continue
        p = G.box_to_polar(box, W, H)
        assert abs(p.range_m - r) / r < 0.03, (r, p)
        assert abs(p.bearing) < 0.02


def test_bearing_sign_left_is_positive():
    p = G.box_to_polar(person_box(3.0, 1.0), W, H)
    assert p.bearing > 0.2
    p = G.box_to_polar(person_box(3.0, -1.0), W, H)
    assert p.bearing < -0.2


def test_close_person_uses_head_only():
    box = person_box(1.2, 0.0)
    box = (box[0], box[1], box[2], H - 1)         # feet cut off by the frame
    p = G.box_to_polar(box, W, H)
    assert p.method == "head"
    assert abs(p.range_m - 1.2) < 0.1


def test_visible_fraction_drops_when_close():
    assert G.visible_fraction(1.0) > 0.95
    assert G.visible_fraction(0.4) < 0.4


def test_world_conversion():
    p = G.Polar(2.0, math.radians(30), 0.1, "x")
    x, y = G.polar_to_world(p, (1.0, 2.0, math.pi / 2), cam_forward=0.0)
    # facing +y, target 30 deg to the left (towards -x)
    assert abs(x - (1.0 - 2.0 * math.sin(math.radians(30)))) < 1e-6
    assert abs(y - (2.0 + 2.0 * math.cos(math.radians(30)))) < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
