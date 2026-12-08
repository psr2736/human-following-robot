"""Tracker logic: lock-on, ignoring look-alikes, coasting through a missed frame.
Run:  python tests/test_tracker.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
from tracker import PersonObs, TargetTracker


def obs(x, y, p, sigma=0.1):
    return PersonObs(x=x, y=y, range_m=(x * x + y * y) ** 0.5, bearing=0.0, sigma=sigma, p_me=p)


def test_needs_consecutive_matches_before_locking():
    tr = TargetTracker(p_accept=0.6, p_confirm=0.75)
    s = tr.step(0.0, [obs(2.0, 0.0, 0.9)])
    assert not s.tracked                              # one frame is not enough
    s = tr.step(0.1, [obs(2.05, 0.0, 0.9)])
    assert not s.tracked
    s = tr.step(0.2, [obs(2.1, 0.0, 0.9)])
    assert s.tracked and abs(s.x - 2.1) < 0.2


def test_single_lucky_false_match_does_not_lock():
    tr = TargetTracker(p_accept=0.6, p_confirm=0.75)
    tr.step(0.0, [obs(3.0, 1.0, 0.95)])               # a stranger scores high once...
    for k in range(1, 6):
        s = tr.step(0.1 * k, [obs(3.0, 1.0, 0.1)])    # ...and never again
    assert not s.tracked


def test_ignores_lookalike_far_from_prediction():
    tr = TargetTracker(p_accept=0.6, p_confirm=0.75)
    for k in range(4):
        tr.step(0.1 * k, [obs(2.0 + 0.05 * k, 0.0, 0.9)])
    # target and a look-alike (score 0.8 but 3 m away) are both in view
    s = tr.step(0.4, [obs(2.2, 0.0, 0.85), obs(2.0, 3.0, 0.8)])
    assert s.tracked and abs(s.y) < 0.3
    assert (2.0, 3.0) in s.others


def test_coasts_through_missed_frames_then_gives_up():
    tr = TargetTracker(p_accept=0.6, p_confirm=0.75)
    for k in range(10):
        tr.step(0.1 * k, [obs(2.0 + 0.06 * k, 0.0, 0.9)])    # walking away at 0.6 m/s
    s = tr.step(1.0, [])
    s = tr.step(1.3, [])
    assert s.tracked and s.x > 2.6                    # still predicting forward
    s = tr.step(2.5, [])
    assert not s.tracked and s.last_seen is not None  # gave up, remembers where


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
