"""
Camera geometry: turn a person's bounding box into (range, bearing).

Frames
  image : u to the right, v down, origin top-left (pixels)
  robot : x forward, y LEFT, z up (metres), origin on the floor under the robot
  bearing is positive to the LEFT (counter-clockwise), like the simulation.

The camera sits CAM_HEIGHT_M above the floor and is tilted up by CAM_TILT_DEG.
A pixel row therefore maps to a ray that rises or falls; where that ray meets
the height of your head (known: USER_HEIGHT_M) or the floor (z = 0) gives the
distance.  With the lens only 20 cm up, the floor estimate is very sensitive
to pixel error, so both estimates are weighted by how much error they carry.
"""

import math
from dataclasses import dataclass

import config as C


def focal_px(width_px=C.STREAM_W, hfov_deg=C.CAM_HFOV_DEG):
    """Pinhole focal length in pixels for a given image width."""
    return (width_px / 2.0) / math.tan(math.radians(hfov_deg / 2.0))


def pixel_ray(u, v, W, H, tilt_deg=C.CAM_TILT_DEG):
    """Direction (dx, dy, dz) in the ROBOT frame of the ray through pixel
    (u, v).  Not normalised."""
    f = focal_px(W)
    cx, cy = W / 2.0, H / 2.0
    th = math.radians(tilt_deg)
    dx = f * math.cos(th) + (v - cy) * math.sin(th)
    dy = -(u - cx)
    dz = f * math.sin(th) - (v - cy) * math.cos(th)
    return dx, dy, dz


def project(x, y, z, W, H, cam_h=C.CAM_HEIGHT_M, tilt_deg=C.CAM_TILT_DEG):
    """Inverse of pixel_ray: robot-frame point -> pixel (u, v).  Used by the
    tests to check the maths round-trips."""
    f = focal_px(W)
    th = math.radians(tilt_deg)
    px, py, pz = x, y, z - cam_h
    zc = px * math.cos(th) + pz * math.sin(th)          # along the optical axis
    xc = -py                                           # to the right
    yc = px * math.sin(th) - pz * math.cos(th)          # downward
    return W / 2.0 + f * xc / zc, H / 2.0 + f * yc / zc


@dataclass
class Polar:
    range_m: float      # horizontal distance from the camera
    bearing: float      # radians, + = left
    sigma_m: float      # 1-sigma position error estimate
    method: str


def _range_at_row(u, v, W, H, z_target, cam_h, tilt_deg):
    """Horizontal range at which the ray through (u, v) is at height z_target.
    Returns None if the ray never gets there (wrong side of the horizon)."""
    dx, dy, dz = pixel_ray(u, v, W, H, tilt_deg)
    dh = math.hypot(dx, dy)
    if abs(dz) < 1e-6:
        return None
    t = (z_target - cam_h) / dz
    if t <= 0:
        return None
    return t * dh


def box_to_polar(box, W=C.STREAM_W, H=C.STREAM_H, height_m=C.USER_HEIGHT_M,
                 cam_h=C.CAM_HEIGHT_M, tilt_deg=C.CAM_TILT_DEG,
                 px_err=3.0, height_err=0.06):
    """
    box = (x1, y1, x2, y2) in stream pixels.
    Uses the head-top row if the head is inside the frame, the foot row if the
    feet are, and combines them by their error.  Falls back to the box height
    if the box is cut off at both ends.
    """
    x1, y1, x2, y2 = box
    u = 0.5 * (x1 + x2)
    f = focal_px(W)
    head_ok = y1 > 2.0
    feet_ok = y2 < H - 3.0

    est = []                                   # (range, sigma, name)
    if head_ok:
        r = _range_at_row(u, y1, W, H, height_m, cam_h, tilt_deg)
        if r is not None and 0.3 < r < 15.0:
            dr_dv = (_range_at_row(u, y1 + 1.0, W, H, height_m, cam_h, tilt_deg) or r) - r
            dr_dh = ((_range_at_row(u, y1, W, H, height_m + 0.05, cam_h, tilt_deg) or r) - r) / 0.05
            est.append((r, math.hypot(dr_dv * px_err, dr_dh * height_err), "head"))
    if feet_ok:
        r = _range_at_row(u, y2, W, H, 0.0, cam_h, tilt_deg)
        if r is not None and 0.3 < r < 15.0:
            dr_dv = (_range_at_row(u, y2 + 1.0, W, H, 0.0, cam_h, tilt_deg) or r) - r
            est.append((r, abs(dr_dv) * px_err * 1.5, "feet"))   # feet edges are fuzzier

    if est:
        w = [1.0 / max(s, 0.03) ** 2 for _, s, _ in est]
        r = sum(wi * ri for wi, (ri, _, _) in zip(w, est)) / sum(w)
        sigma = math.sqrt(1.0 / sum(w))
        method = "+".join(n for _, _, n in est)
    else:
        h_px = max(y2 - y1, 1.0)
        r = f * height_m / h_px                  # cut off top and bottom
        sigma = 0.25 * r
        method = "size"

    dx, dy, _ = pixel_ray(u, 0.5 * (y1 + y2), W, H, tilt_deg)
    bearing = math.atan2(dy, dx)
    # a little extra position error from the bearing (about 1.5 degrees)
    sigma = math.hypot(sigma, r * math.radians(1.5))
    return Polar(r, bearing, sigma, method)


def polar_to_world(p, pose, cam_forward=0.105):
    """(range, bearing) seen from the camera -> world x, y, given the robot's
    pose (x, y, yaw)."""
    x, y, yaw = pose
    cx = x + cam_forward * math.cos(yaw)
    cy = y + cam_forward * math.sin(yaw)
    a = yaw + p.bearing
    return cx + p.range_m * math.cos(a), cy + p.range_m * math.sin(a)


def visible_fraction(range_m, height_m=C.USER_HEIGHT_M,
                     cam_h=C.CAM_HEIGHT_M, tilt_deg=C.CAM_TILT_DEG,
                     vfov_deg=C.CAM_VFOV_DEG):
    """How much of 'hips to head' the camera sees at this distance (1 = all).
    Below ~0.5 the detector starts to struggle."""
    th = math.radians(tilt_deg)
    lo = math.atan2(0.45 * height_m - cam_h, range_m) - th
    hi = math.atan2(0.93 * height_m - cam_h, range_m) - th
    half = math.radians(vfov_deg / 2.0)
    vis = min(hi, half) - max(lo, -half)
    return max(0.0, vis) / max(hi - lo, 1e-6)
