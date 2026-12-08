"""Behaviours, data association and the follow law (person detector).

States (methodology section 5):
  IDLE    stopped, watching; you in 5 of 6 frames -> ACQUIRE. With an identity
          model: the best-scoring person anywhere in view. Without one: the
          biggest person inside the centre band (standing in front = "follow me").
  ACQUIRE stopped, tracker running; operator confirms -> FOLLOW
          (with the face check set to "require": only once your face has been
          recognised - crouch ~1 m in front and look at the camera - in the
          last 10 s, in the direction of the tracked person)
  FOLLOW  full follow law
  COAST   no match for 0.5 s (or 2 missed frames): follow the prediction at half speed
  SEARCH  no match for 1.5 s: turn in place toward the last predicted bearing
  LOST    nothing found for 5 s in SEARCH: stopped, but still looking. When the
          person is recognised again - their face in 3 frames within 2 s from
          one direction, or a body score of at least 0.80 in 3 of 4 frames - it
          follows again (lost_recovery: follow), or waits in ACQUIRE for g
          (lost_recovery: acquire). r also starts again.
The ESP32 safety stop overrides every state.
"""
import math
from collections import deque

from tracker import RECOVERY_MISSES, RECOVERY_NIS, CameraModel, Tracker, det_bearing, det_distance

IDLE, ACQUIRE, FOLLOW, COAST, SEARCH, LOST = "IDLE", "ACQUIRE", "FOLLOW", "COAST", "SEARCH", "LOST"
STATUS_LED = {IDLE: 1, ACQUIRE: 1, FOLLOW: 2, COAST: 3, SEARCH: 3, LOST: 0}


def clip(x, lo, hi):
    return max(lo, min(hi, x))


class FollowerCore:
    def __init__(self, cfg, cam: CameraModel, odom):
        t, c, b = cfg["tracker"], cfg["control"], cfg["behaviour"]
        self.cam = cam
        self.odom = odom
        self.tracker = Tracker(t["sigma_lat"], t["sigma_a"], t["gate_2d"], t["gate_1d"],
                               odom_sigma_s=t.get("odom_sigma_s", 0.003),
                               odom_sigma_psi=t.get("odom_sigma_psi", 0.03))
        # control
        self.d_star = c["d_star"]
        self.k_theta = c["k_theta"]
        self.k_d = c["k_d"]
        self.v_max = c["v_max"]
        self.w_max = c["w_max"]
        self.theta_max = math.radians(c.get("theta_max_deg") or math.degrees(cam.hfov / 2.0))
        self.deadband = c["deadband_m"]
        self.a_max = c["a_max"]
        self.alpha_max = c["alpha_max"]
        self.search_w = c["search_w"]
        # behaviour
        self.acquire_n = b["acquire_n"]
        self.central = math.radians(b["central_deg"])
        self.acquire_anywhere = b.get("acquire_anywhere", True)
        self.coast_s = b["coast_after_s"]
        self.search_s = b["search_after_s"]
        self.lost_s = b["lost_after_s"]
        self.auto_confirm = b.get("auto_confirm", False)
        self.strict_area = b.get("strict_area_px", 1500)
        self.p_accept = None        # set from the identity model: needed to PICK you (IDLE)
        # once locked on, the filter's gate keeps it on you, so a person only has to
        # score this much to stay followed (it still rejects clearly-not-you people)
        self.p_track = cfg.get("ml", {}).get("p_track", 0.25)
        # the ESP32's front ultrasonic as a second distance sensor for the filter
        u = cfg.get("ultrasonic", {}) or {}
        self.us_on = bool(u.get("fuse", True))
        self.us_beam = math.radians(u.get("beam_deg", 12.0))
        self.us_offset = u.get("offset_m", 0.10)
        self.us_sigma = u.get("sigma_m", 0.05)
        self.us_min, self.us_max = u.get("min_m", 0.25), u.get("max_m", 3.0)
        self.us_lookup = None           # set by robot_follower: t -> ultrasonic reading (m) at t, or None
        self.p_strict = b.get("strict_p_me")      # None: 0.80 (or the trained threshold, if higher)
        self.lost_recovery = b.get("lost_recovery", "follow")   # follow | acquire | off
        self.lost_window = deque(maxlen=4)        # body route: 3 of the last 4 frames
        self.refind_faces = deque(maxlen=12)      # face route: (t, bearing) of matching faces
        # face check at lock-on (set by robot_follower from the detector)
        self.face_mode = "off"          # off | show | require
        self.face_thr = None
        self.face_frames = b.get("face_frames", 3)
        self.face_valid_s = b.get("face_valid_s", 10.0)
        self.face_hits = deque(maxlen=12)  # (t, bearing, similarity) of matching faces
        self.face_ok_t = None
        self.face_bearing = None
        self.face_last = None           # last similarity seen (for the window)
        # online body model (detectors.OnlineReID), set by robot_follower; None = not used
        self.reid = None
        self.learn_every = 0.25         # s between pictures added to it
        self.last_learn_t = -1e9
        self.frame_all = []             # every person in the current frame (before any filtering)
        self.acquire_timeout = b.get("acquire_timeout_s", 3.0)   # ACQUIRE gives up after this long unseen
        self.acquire_reassoc = math.radians(b.get("acquire_reassoc_deg", 10.0))
        self.face_match_deg = b.get("face_match_deg", 8.0)    # face and tracked person: same direction
        self.acquire_by = str(b.get("acquire_by", "face")).lower()   # face | face_or_centre
        # centre-band fallback: the centred person only counts if their face scored at least
        # fallback_face_min in the last fallback_window_s (or, once learnt, body >= fallback_p_min)
        self.fb_face_min = b.get("fallback_face_min", 0.35)
        self.fb_window = b.get("fallback_window_s", 3.0)
        self.fb_p_min = b.get("fallback_p_min", 0.5)
        self.fb_faces = deque(maxlen=60)    # (t, bearing, face score) of every face seen in IDLE
        on = (cfg.get("ml", {}) or {}).get("online", {}) or {}
        self.keep_min = on.get("keep_min", 0.5)       # below this body score a person is "unsure"
        self.keep_gap_s = on.get("keep_gap_s", 0.35)  # unsure people may only continue an unbroken track
        self.alone_s = on.get("alone_s", 1.0)         # ... and, if they look like someone else, only
        self.last_crowded_t = -1e9                    #     when nobody else came near you for this long
        self.alone_deg = math.radians(on.get("alone_deg", 15.0))  # "near you": within this angle

        self.state = IDLE
        self.state_since = 0.0
        self.acq_window = deque(maxlen=6)
        self.strict_window = deque(maxlen=4)      # body route in SEARCH: 3 of the last 4 frames
        self.last_match_t = None
        self.search_since = None
        self.search_dir = 1.0
        self.det_interval = 0.1
        self.last_frame_t = None
        self.v_prev = 0.0
        self.w_prev = 0.0
        self.t_prev = None
        self.gate_misses = 0
        self.events = []
        self.last_meas = {}

    # ---------- helpers ----------
    def _set(self, t, state, why=""):
        if state != self.state:
            self.events.append((t, f"{self.state}->{state} {why}".strip()))
            self.state = state
            self.state_since = t

    def picks_anywhere(self):
        """True when IDLE picks you anywhere in view (identity model trained)."""
        return self.acquire_anywhere and self.p_accept is not None

    def _pick(self, dets):
        """IDLE: who to lock on to. Only people scoring >= p_accept get here when
        an identity model exists, so the best of them is you, wherever you stand.
        Without a model, standing inside the centre band is how you pick yourself."""
        if self.picks_anywhere():
            cands = dets
        else:
            cands = [d for d in dets if abs(det_bearing(self.cam, d)) <= self.central]
        if not cands:
            return None
        return max(cands, key=lambda d: (d.p_me or 0.0, d.area))

    def _sigma_d0(self, det, d0):
        """Starting distance uncertainty: the detector's own figure when it has
        one; a bearing-only start gets a wide 0.5 m."""
        if getattr(det, "sigma_d", None) is not None and det_distance(self.cam, det) is not None:
            return det.sigma_d
        return 0.5 if det_distance(self.cam, det) is None else self.cam.sigma_d(d0)

    def _face_match(self, det):
        """This person's face was recognised in this frame."""
        sim = getattr(det, "face_sim", None)
        return sim is not None and self.face_thr is not None and sim >= self.face_thr

    def _strict(self, det):
        """The body route back to the person without the filter's gate (SEARCH
        and LOST): a body score of at least 0.80 (or strict_p_me, or the trained
        threshold if higher). Without an identity model: a big, near box."""
        if self.p_accept is None and self.reid is not None and det.p_me is not None:
            floor = 0.80 if self.p_strict is None else self.p_strict
            return det.p_me >= floor and not getattr(det, "not_me", False)
        if self.p_accept is not None and det.p_me is not None:
            floor = 0.80 if self.p_strict is None else self.p_strict
            return det.p_me >= max(floor, self.p_accept)
        return det.area >= self.strict_area

    def _face_refound(self, t, dets):
        """The face route back: a recognised face in 3 frames within 2 s, all from
        about the same direction (a single noisy frame is not enough). Returns
        the person in this frame whose face it is, or None."""
        faces = [d for d in dets if self._face_match(d)]
        if not faces:
            return None
        best = max(faces, key=lambda d: d.face_sim)
        th = det_bearing(self.cam, best)
        self.refind_faces.append((t, th))
        same = [h for h in self.refind_faces if t - h[0] <= 2.0 and abs(h[1] - th) <= math.radians(8)]
        return best if len(same) >= self.face_frames else None

    # ---------- operator ----------
    def face_confirmed(self, t):
        """Your face was recognised in the last face_valid_s seconds, in the
        direction of the person being tracked."""
        if self.face_ok_t is None or t - self.face_ok_t > self.face_valid_s:
            return False
        if self.tracker.initialised:            # 15 deg let a neighbour's face confirm the wrong person
            return abs(self.tracker.x[0] - self.face_bearing) <= math.radians(self.face_match_deg)
        return True

    def face_status(self, t):
        if self.face_mode == "off":
            return ""
        if self.face_confirmed(t):
            return f"face: recognised ({t - self.face_ok_t:.0f} s ago) - press g"
        recent = [h for h in self.face_hits if t - h[0] <= 2.0]
        seen = f", last {self.face_last:.2f}" if self.face_last is not None else ""
        return (f"face: {len(recent)}/{self.face_frames} - crouch ~1 m in front, look at the camera"
                f" (need {self.face_thr:.2f}{seen})")

    def confirm(self, t, force=False):
        """g: start following. Returns False if refused (face not confirmed)."""
        if self.state != ACQUIRE:
            return False
        if self.face_mode == "require" and not force and not self.face_confirmed(t):
            self.events.append((t, "g refused: face not recognised yet"))
            return False
        self.v_prev = self.w_prev = 0.0
        self.last_match_t = self.last_match_t or t
        self._set(t, FOLLOW, "operator confirmed" + (" (face check skipped)" if force else ""))
        return True

    def stop(self, t):
        self.tracker.reset()
        self.acq_window.clear()
        self.face_ok_t = None
        self.face_hits.clear()
        if self.reid is not None:
            self.reid.reset()
        self._set(t, IDLE, "operator stop")

    def reselect(self, t):
        if self.state == LOST:
            self.tracker.reset()
            self.acq_window.clear()
            self.face_ok_t = None
            self.face_hits.clear()
            if self.reid is not None:
                self.reid.reset()
            self._set(t, IDLE, "operator re-select")

    # ---------- detections ----------
    def process(self, t, dets):
        """Handle one camera frame's people, captured at time t."""
        if self.last_frame_t is not None and t > self.last_frame_t:
            self.det_interval = 0.8 * self.det_interval + 0.2 * (t - self.last_frame_t)
        self.last_frame_t = t
        self.last_meas = {"n_det": len(dets)}
        self.frame_all = list(dets)
        if self.face_mode != "off" and self.state in (IDLE, ACQUIRE):
            self._faces(t, dets)              # before the identity filter: crouching looks unusual
            fdet = self._face_person_now(t, dets)
            if fdet is not None:
                # your face was just recognised: lock on to THAT person, whoever was
                # picked before (the body score must not choose who gets followed)
                tracked = None                   # the person the filter is on now, if any
                if self.state == ACQUIRE and self.tracker.initialised:
                    tracked = min(dets, key=lambda d: abs(det_bearing(self.cam, d) - self.tracker.x[0]))
                if tracked is not fdet:
                    self._start_acquire(t, fdet, "your face recognised")
                    return
        # online body model: who may be followed is decided in _camera_step (scores + track continuity)
        if self.p_accept is not None:        # identity: strict to pick you, loose while locked on
            thr = self.p_accept if self.state == IDLE else min(self.p_track, self.p_accept)
            # while searching, a recognised face counts whatever the body score (e.g. other clothes)
            searching = self.state in (SEARCH, LOST)
            dets = [d for d in dets if (d.p_me is not None and d.p_me >= thr) or (searching and self._face_match(d))]

        if self.state == LOST:
            self._lost_step(t, dets)
            return

        if self.state == IDLE:
            if self.face_mode != "off" and self.acquire_by == "face":
                return                       # only your face starts ACQUIRE (above), never the centre band
            for d in dets:
                if getattr(d, "face_sim", None) is not None:
                    self.fb_faces.append((t, det_bearing(self.cam, d), d.face_sim))
            c = self._pick(dets)
            if c is not None and not self._fallback_ok(t, c):
                c = None                     # centred, but nothing says it is you
            self.acq_window.append(c)
            hits = [h for h in self.acq_window if h is not None]
            if c is not None and len(hits) >= self.acquire_n:
                self._start_acquire(t, c)
            return

        if self.tracker.initialised and t <= self.tracker.t:
            return                                   # out-of-order frame

        x_p, P_p = self.tracker.prior_at(t, self.odom)
        cands = []
        for det in dets:
            z, H, R, gate, th, dm = self.tracker.camera_measurement(self.cam, det, x_p[2])
            nis = Tracker.nis(x_p, P_p, z, H, R)[0]
            cands.append((nis, det, z, H, R, gate, th, dm))

        if self.state in (ACQUIRE, FOLLOW, COAST):
            self._camera_step(t, x_p, P_p, cands)
            self._fuse_ultrasonic(t)
        elif self.state == SEARCH:
            self._search_step(t, x_p, P_p, cands)

    def _camera_step(self, t, x_p, P_p, cands):
        ok = [c for c in cands if c[0] <= c[5]]
        trusted = False
        if self.reid is not None and self.p_accept is None:
            # someone else near you (within alone_deg of your direction): a swap is possible for a while
            if len([c for c in cands if abs(c[6] - x_p[0]) <= self.alone_deg]) > 1:
                self.last_crowded_t = t
            if ok:
                # SURE = scores >= keep_min and does not look like someone else seen this run.
                # Anyone else (e.g. a stranger not seen before, ~0.2-0.3) can never take over;
                # they are accepted only to CONTINUE an unbroken track with nobody else in the
                # gate - that is you turning round, before your back has been learnt (and then
                # it is learnt). Looking like someone else additionally needs nobody near you
                # for alone_s, so a person passing in front of you cannot take over.
                sure = [c for c in ok if not getattr(c[1], "not_me", False)
                        and (c[1].p_me is None or c[1].p_me >= self.keep_min)]
                recent = self.last_match_t is not None and t - self.last_match_t <= self.keep_gap_s
                if sure:
                    ok = sure
                elif recent and len(ok) == 1 and (not getattr(ok[0][1], "not_me", False)
                                                  or t - self.last_crowded_t > self.alone_s):
                    trusted = True
                else:
                    ok = []
        if ok:
            nis, det, z, H, R, gate, th, dm = min(ok, key=lambda c: c[0])
            self.tracker.commit(t, x_p, P_p, z, H, R)
            self._after_match(t, th, dm, nis)
            self._learn(t, det, trusted=trusted)
            self.gate_misses = 0
            if self.state == COAST:
                self._set(t, FOLLOW, "gated match")
        elif self.state == ACQUIRE and cands and self._acquire_reassociate(t, x_p, cands):
            pass                     # standing up after the face check: same direction, new box
        else:
            self.tracker.commit(t, x_p, P_p)
            if cands:
                best = min(c[0] for c in cands)
                self.last_meas.update(gated_out=True, nis=best)
                # the target is still there but moved unexpectedly: widen the
                # covariance after a few misses so the filter can re-lock
                self.gate_misses = self.gate_misses + 1 if best < RECOVERY_NIS else 0
                if self.gate_misses >= RECOVERY_MISSES:
                    self.tracker.inflate()
                    self.gate_misses = 0
                    self.last_meas.update(inflated=True)

    def _lost_step(self, t, dets):
        """LOST: the robot is stopped, but keeps looking for the person. Their
        face in one frame, or their body score in 2 of 3 frames, finds them
        again; the filter restarts on them, since its old estimate is stale."""
        if self.lost_recovery == "off":
            return
        face_det = self._face_refound(t, dets)
        rec = [d for d in dets if self._strict(d)]
        self.lost_window.append(bool(rec))
        if face_det is None and not (rec and sum(self.lost_window) >= 3):
            return
        det = face_det if face_det is not None else max(rec, key=lambda d: (d.p_me or 0.0, d.area))
        th, d0 = det_bearing(self.cam, det), det_distance(self.cam, det) or self.d_star
        self.tracker.init(t, th, d0, self.cam.sigma_theta, self._sigma_d0(det, d0), sigma_omega=1.0, sigma_v=1.5)
        self._after_match(t, th, det_distance(self.cam, det), 0.0)
        self.lost_window.clear()
        self.v_prev = self.w_prev = 0.0
        how = "face" if det is face_det else "body"
        if self.lost_recovery == "acquire":
            self.acq_window.clear()
            self._set(t, ACQUIRE, f"found again ({how}); press g")
        else:
            self._set(t, FOLLOW, f"found again ({how})")

    def _search_step(self, t, x_p, P_p, cands):
        face_det = self._face_refound(t, [c[1] for c in cands])
        strict = [c for c in cands if self._strict(c[1])]
        self.strict_window.append(bool(strict))
        if face_det is not None or (strict and sum(self.strict_window) >= 3):
            strict = [c for c in cands if c[1] is face_det] or strict
            nis, det, z, H, R, gate, th, dm = min(strict, key=lambda c: c[0])
            if nis <= gate:
                self.tracker.commit(t, x_p, P_p, z, H, R)
            else:                                # outside the gate: re-initialise
                d0 = dm if dm is not None else x_p[2]
                self.tracker.init(t, th, d0, self.cam.sigma_theta, self._sigma_d0(det, d0),
                                  sigma_omega=1.0, sigma_v=1.5)
            self._after_match(t, th, dm, nis)
            self.strict_window.clear()
            self._set(t, FOLLOW, "re-acquired")
        else:
            self.tracker.commit(t, x_p, P_p)

    def _fuse_ultrasonic(self, t):
        """The front ultrasonic, as a second distance measurement at the frame's
        time - only when the filter puts the person inside its beam. It measures
        to your front, the camera to your middle, hence the offset."""
        if not self.us_on or self.us_lookup is None or not self.tracker.initialised:
            return
        if abs(self.tracker.x[0]) > self.us_beam:
            return
        r = self.us_lookup(t)
        if r is None or not (self.us_min <= r <= self.us_max):
            return
        nis, used = self.tracker.update_distance(r + self.us_offset, self.us_sigma)
        self.last_meas.update(us_d=r + self.us_offset, us_nis=nis, us_used=used)

    def _faces(self, t, dets):
        """Count frames where a face near the centre matches yours; enough of
        them within 2 s confirm you, in that direction."""
        seen = [d for d in dets if getattr(d, "face_sim", None) is not None]
        if seen:
            best = max(seen, key=lambda d: d.face_sim)
            self.face_last = best.face_sim
            if self.face_thr is not None and best.face_sim >= self.face_thr:
                self.face_hits.append((t, det_bearing(self.cam, best), best.face_sim))
        recent = [h for h in self.face_hits if t - h[0] <= 2.0]
        if len(recent) >= self.face_frames:
            self.face_ok_t = t
            self.face_bearing = sorted(h[1] for h in recent)[len(recent) // 2]

    def _after_match(self, t, th, dm, nis):
        self.last_match_t = t
        self.last_meas.update(theta_m=th, d_m=dm, nis=nis)

    def _start_acquire(self, t, det, why=None):
        th = det_bearing(self.cam, det)
        d0 = det_distance(self.cam, det) or self.d_star
        self.tracker.init(t, th, d0, self.cam.sigma_theta, self._sigma_d0(det, d0))
        self.last_match_t = t
        if self.reid is not None:            # a new lock-on: learn this person from scratch
            self.reid.reset()
            self._learn(t, det, force=True)
        if why is None:
            why = "you, in 5 of 6 frames" if self.picks_anywhere() else "central target in 5 of 6 frames"
        if self.state == ACQUIRE:
            self.events.append((t, f"ACQUIRE: switched to {why}"))
        self._set(t, ACQUIRE, why)

    def _fallback_ok(self, t, det):
        """Centre-band fallback: may this centred person be locked on to? Their face
        scored >= fallback_face_min in the last fallback_window_s, in their direction
        (or their learnt body score is >= fallback_p_min). Without a face model: yes."""
        if self.face_mode == "off" or self.face_thr is None:
            return True
        if (self.reid is not None and det.p_me is not None and det.p_me >= self.fb_p_min
                and not getattr(det, "not_me", False)):
            return True
        th = det_bearing(self.cam, det)
        return any(t - ft <= self.fb_window and abs(fb - th) <= math.radians(8) and sim >= self.fb_face_min
                   for ft, fb, sim in self.fb_faces)

    def _face_person_now(self, t, dets):
        """The person whose face confirmed you in THIS frame (3 matching frames
        within 2 s, same direction), or None."""
        if self.face_ok_t != t or self.face_bearing is None:
            return None
        faces = [d for d in dets if self._face_match(d)
                 and abs(det_bearing(self.cam, d) - self.face_bearing) <= math.radians(15)]
        return max(faces, key=lambda d: d.face_sim) if faces else None

    @staticmethod
    def _overlap(a, b):
        """Two boxes share enough width that one picture would show both people."""
        ov = min(a.cx + a.w / 2, b.cx + b.w / 2) - max(a.cx - a.w / 2, b.cx - b.w / 2)
        return ov > 0.15 * min(a.w, b.w)

    def _learn(self, t, det, force=False, trusted=False):
        """Online body model: the tracked person is you, everybody else in the
        frame is not. Pictures where two people overlap are skipped."""
        if self.reid is None or getattr(det, "emb", None) is None:
            return
        if not force and t - self.last_learn_t < self.learn_every:
            return
        others = [d for d in self.frame_all if d is not det]
        clean = not any(self._overlap(det, o) for o in others)
        me = det.emb if clean and (force or trusted or not getattr(det, "not_me", False)) else None
        negs = [o.emb for o in others if getattr(o, "emb", None) is not None and not self._overlap(det, o)]
        self.reid.add(me, negs)
        self.last_learn_t = t

    def _acquire_reassociate(self, t, x_p, cands):
        """ACQUIRE, robot standing still: no box passed the gate (you stood up
        after the face check, so the box and the distance jumped). Take the
        person in the same direction, if exactly one is there."""
        near = [c for c in cands if abs(c[6] - x_p[0]) <= self.acquire_reassoc
                and not getattr(c[1], "not_me", False)]
        if len(near) != 1:
            return False
        nis, det, z, H, R, gate, th, dm = near[0]
        d0 = dm if dm is not None else x_p[2]
        self.tracker.init(t, th, d0, self.cam.sigma_theta, self._sigma_d0(det, d0))
        self._after_match(t, th, dm, nis)
        self._learn(t, det)
        self.last_meas.update(reassociated=True)
        return True

    # ---------- timeouts ----------
    def tick(self, t):
        if self.state in (ACQUIRE, FOLLOW, COAST) and self.last_match_t is not None:
            since = t - self.last_match_t
            coast_after = max(self.coast_s, 2.0 * self.det_interval)
            if self.state == ACQUIRE and since > self.acquire_timeout:
                self.tracker.reset()
                self.acq_window.clear()
                self._set(t, IDLE, "lost before confirm")
            elif self.state == FOLLOW and since > coast_after:
                self._set(t, COAST, f"no match {since:.2f}s")
            elif self.state == COAST and since > self.search_s:
                x, _ = self.tracker.prior_at(t, self.odom)
                th, wp = (x[0], x[1]) if x is not None else (0.0, 0.0)
                self.search_dir = math.copysign(1.0, th if abs(th) > 0.05 else (wp or 1.0))
                self.search_since = t
                self.strict_window.clear()
                self.refind_faces.clear()
                self._set(t, SEARCH, f"no match {since:.2f}s")
        if self.state == SEARCH and t - self.search_since > self.lost_s:
            self.lost_window.clear()
            self.refind_faces.clear()
            self._set(t, LOST, "nothing found")
        if (self.state == ACQUIRE and self.auto_confirm and t - self.state_since > 1.0
                and (self.face_mode != "require" or self.face_confirmed(t))):
            self.confirm(t)

    # ---------- control ----------
    def control(self, t, safety_stop=False, v_meas=None):
        """Return (v, w) to send now, plus the state estimate used.
        v_meas: the robot's actual speed from the ESP32's wheel encoders (None:
        no fresh telemetry - the commanded speed is used instead)."""
        dt = 0.05 if self.t_prev is None else clip(t - self.t_prev, 0.0, 0.2)
        self.t_prev = t
        v_t, w_t, x = 0.0, 0.0, None
        if self.state in (FOLLOW, COAST, SEARCH) and self.tracker.initialised:
            x, _ = self.tracker.prior_at(t, self.odom)
            if self.state == SEARCH:
                w_t = self.search_w * self.search_dir
            else:
                scale = 0.5 if self.state == COAST else 1.0
                v_t, w_t = self.follow_law(x, self.v_prev if v_meas is None else v_meas, scale)
        if safety_stop:
            self.v_prev = self.w_prev = 0.0
            return 0.0, 0.0, x
        v = self.v_prev + clip(v_t - self.v_prev, -self.a_max * dt, self.a_max * dt)
        w = self.w_prev + clip(w_t - self.w_prev, -self.alpha_max * dt, self.alpha_max * dt)
        self.v_prev, self.w_prev = v, w
        return v, w, x

    def follow_law(self, x, v_now, scale=1.0):
        theta, omega_p, d, v_p = x
        d = max(d, 0.2)
        w_max, v_max = self.w_max * scale, self.v_max * scale
        w = clip(omega_p + v_now * math.sin(theta) / d + self.k_theta * theta, -w_max, w_max)
        e = d - self.d_star
        e_db = math.copysign(max(0.0, abs(e) - self.deadband), e)
        g = max(0.0, 1.0 - abs(theta) / self.theta_max)
        v = clip((v_p + self.k_d * e_db) * g, 0.0, v_max)
        if d < self.d_star:              # closer than the set distance: stop, keep facing
            v = 0.0
        return v, w
