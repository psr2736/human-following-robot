#!/usr/bin/env python3
"""Person-following robot: follows one specific person, recognised by the ML models trained on them.

Camera on the Pi 5, motors on the ESP32. Each frame, person_ml (detectors.py)
finds every person with YOLOv8n, scores each with the "is it me?" body model,
and gives their bearing and distance from the camera geometry. The Kalman
filter (tracker.py) tracks the chosen person, using the ESP32's wheel odometry
for the robot's own motion and its front ultrasonic as a second distance
sensor. The behaviour states and the follow law (behaviour.py) decide the
speed and turn; the ESP32 (esp32_follower firmware) drives the two motors
through the L298N with its own encoder speed loop and obstacle stop.

Until person_ml/models/identity.npz exists (see README: dataset -> train),
every person is a candidate: the robot locks on to whoever is centred when
ACQUIRE starts and you press g, and the filter's gate keeps it on them.

  python3 robot_follower.py                # on the Pi: window on the monitor, or browser view over Wi-Fi
  python3 robot_follower.py --dry-run      # everything runs, the motors get zero
  python3 robot_follower.py --sim          # no hardware: simulated robot and camera
  python3 robot_follower.py --port /dev/ttyUSB0

Keys (in the window: just the key; in the browser page: the buttons; in the
terminal: the letter, then Enter):
  g  start following (from ACQUIRE); with the face check on, only once your
     face was recognised: crouch ~1 m in front and look at the camera first
  f  start following without the face check
  s  stop, back to IDLE
  r  re-select after LOST
  b  the ESP32's ultrasonic-only follower, on/off
  q  quit
Each person gets a box: green = the one being followed, with its "is it me?"
score p (once trained) and its distance.

Turn the motor switch on only after the ESP32 is running: two of its motor
pins (GPIO 5 and 16) are not driven while it boots.
"""
import argparse
import csv
import json
import math
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

from behaviour import ACQUIRE, COAST, FOLLOW, IDLE, LOST, SEARCH, STATUS_LED, FollowerCore  # noqa: E402
from detectors import make_detector, ml_config  # noqa: E402
from esp32_link import FLAG_HOLD, FLAG_LOW_BATT, find_port  # noqa: E402
from tracker import CameraModel, det_bearing  # noqa: E402

WIN = "Robot follower"
PANEL_H = 222
ESP32_USB_VIDS = {0x10C4, 0x1A86, 0x0403, 0x303A}   # CP210x, CH340, FTDI, Espressif native USB
GREY, WHITE = (150, 150, 150), (235, 235, 235)
GREEN, RED, YELLOW, CYAN = (60, 210, 60), (60, 60, 235), (0, 215, 255), (235, 205, 0)
BLUE, MAGENTA, ORANGE = (255, 130, 50), (220, 80, 220), (0, 140, 255)
STATE_COLOUR = {IDLE: BLUE, ACQUIRE: CYAN, FOLLOW: GREEN, COAST: YELLOW, SEARCH: MAGENTA, LOST: RED}

LOG_FIELDS = ["t", "state", "n_det", "theta_m", "d_m", "p_me", "nis", "us_d", "us_used", "theta_hat", "omega_p", "d_hat",
              "v_p", "gated_out", "v_cmd", "w_cmd", "esp_ms", "flags", "cnt_l", "cnt_r", "v_l", "v_r", "us_l",
              "us_f", "us_r", "ir_f", "ir_b", "batt", "duty_l", "duty_r", "det_latency", "event"]


# ---------------------------------------------------------------- small helpers
def clip(x, lo, hi):
    return max(lo, min(hi, x))


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def fmt(x, nd=3):
    if x is None:
        return ""
    if isinstance(x, float):
        return "" if math.isnan(x) else f"{x:.{nd}f}"
    return str(x)


def fmt_us(d):
    return f"{d:4.2f}" if d > 0 else "  - "


STOP_LIMITS = {"centre": 0.35, "side": 0.25}   # set from config.yaml (esp32: OBST, OBSTS) in main()


def rear_ir(t):
    """Rear IRs: the ESP32 sends 1 = left, 2 = right, 3 = both."""
    return t.ir_b & 1, (t.ir_b >> 1) & 1


def us_hot(t):
    """Which ultrasonics are under their stop distance: (left, centre, right)."""
    return (0 < t.us_l < STOP_LIMITS["side"], 0 < t.us_f < STOP_LIMITS["centre"],
            0 < t.us_r < STOP_LIMITS["side"])


def stop_reason(t):
    """What is holding the robot, e.g. "right 0.21 m" (empty while it clears)."""
    why = [f"{n} {d:.2f} m" for n, d, hot in zip(("left", "centre", "right"), (t.us_l, t.us_f, t.us_r),
                                                  us_hot(t)) if hot]
    if t.ir_f:
        why.append("front IR")
    rl, rr = rear_ir(t)
    if rl or rr:
        why.append("rear IR " + ("left+right" if rl and rr else "left" if rl else "right"))
    return ", ".join(why)


def esp_params(cfg):
    """Everything pushed to the ESP32 at start-up ($S,NAME,value)."""
    p = dict(cfg["esp32"])
    p["WD"] = cfg["robot"]["wheel_diameter_m"]
    p["SLOTS"] = cfg["robot"]["encoder_slots"]
    p["TRACK"] = cfg["robot"]["wheelbase_m"]
    return p


def put(img, text, org, colour=WHITE, scale=0.5, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def find_esp32_port():
    """Serial port of the ESP32, or None."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return find_port()
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid in ESP32_USB_VIDS:
            return p.device
    for p in ports:
        if "usb" in (p.description or "").lower() or "usb" in p.device.lower():
            return p.device
    return find_port()


def keyboard(cmd_q):
    for line in sys.stdin:
        cmd_q.put(line.strip().lower())


def display_available():
    """False on Linux without a desktop (e.g. over SSH), where a window would abort."""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def lan_address():
    """This machine's address on the local network (no packet is sent)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


# ---------------------------------------------------------------- Pi supply
class PowerMonitor(threading.Thread):
    """Reads the Pi's undervoltage flags and 5 V input every 5 s with vcgencmd."""

    def __init__(self, period=5.0):
        super().__init__(daemon=True)
        self.period = period
        self.available = shutil.which("vcgencmd") is not None
        self.volts = None
        self.under_now = False
        self.under_seen = False
        self.running = True

    @staticmethod
    def _vc(*args):
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=2).stdout

    def run(self):
        while self.running and self.available:
            try:
                bits = int(self._vc("get_throttled").strip().split("=")[1], 16)
                self.under_now = bool(bits & 0x1)
                self.under_seen = self.under_seen or bool(bits & 0x10000)
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                pass
            try:
                m = re.search(r"=\s*([0-9.]+)\s*V", self._vc("pmic_read_adc", "EXT5V_V"))
                self.volts = float(m.group(1)) if m else None
            except (OSError, ValueError, subprocess.SubprocessError):
                self.volts = None
            time.sleep(self.period)

    def text(self):
        if not self.available:
            return ""
        v = f"Pi 5V {self.volts:.2f} V" if self.volts else "Pi 5V -"
        return v + (" LOW" if self.under_now else "")


# ---------------------------------------------------------------- detection
class DetectionThread(threading.Thread):
    """Grabs frames and finds the people in them. Queues (t_capture, people,
    t_done, frame); the frame is only for the window."""

    def __init__(self, cam, detector, out_q, clock):
        super().__init__(daemon=True)
        self.cam, self.detector, self.out_q, self.clock = cam, detector, out_q, clock
        self.running = True
        self.fps = 0.0
        self.error = None

    def run(self):
        n, t0 = 0, time.monotonic()
        while self.running:
            try:
                frame, t_cap = self.cam.read()
                dets = self.detector.detect(frame)
                self.error = None
            except Exception as e:                    # the control loop will coast, then stop
                self.error = repr(e)
                time.sleep(0.1)
                continue
            try:
                self.out_q.put_nowait((t_cap, dets, self.clock(), frame))
            except queue.Full:
                pass
            n += 1
            if time.monotonic() - t0 >= 2.0:
                self.fps = n / (time.monotonic() - t0)
                n, t0 = 0, time.monotonic()


# ---------------------------------------------------------------- window
class RobotView:
    """Camera picture with the tracker drawn on it, and a panel underneath with
    the robot seen from above: each wheel's measured speed as a bar, the
    commanded speed as a white mark, and the front and rear sensors."""

    def __init__(self, window=True):
        self.window = window
        if window:
            cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(WIN, self._mouse)
        self.click = None
        self.frame_h = 0
        self.msg, self.msg_until = "", 0.0
        self.vis_ok = False
        self.closed = False

    def _mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and y < self.frame_h:   # clicks on the panel only select the window
            self.click = (x, y)

    def say(self, text, now, secs=4.0):
        print(text)
        self.msg, self.msg_until = text, now + secs

    def poll_keys(self):
        if not self.window:
            return []
        k = cv2.waitKey(1) & 0xFF
        vis = cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE)
        if vis >= 1:
            self.vis_ok = True
        elif self.vis_ok:                             # closed with the window's X button
            self.closed = True
        return [chr(k).lower()] if k != 255 else []

    def show(self, now, view, cam, core, x, v, w, tel, baseline, link_name, det_fps, id_text, d_star,
             det_error, power, wheelbase, v_full, batt_warn):
        frame, dets, matched, meas = view
        img = frame.copy()
        H, W = img.shape[:2]
        self.frame_h = H
        if not core.picks_anywhere() and (core.face_mode == "off" or getattr(core, "acquire_by", "") != "face"):  # centre band
            du = cam.fx * math.tan(core.central)
            for u in (cam.cx - du, cam.cx + du):
                for y in range(0, H, 12):
                    cv2.line(img, (int(u), y), (int(u), y + 6), (200, 200, 200), 1)
        for d in dets:
            p0 = (int(d.cx - d.w / 2), int(d.cy - d.h / 2))
            p1 = (int(d.cx + d.w / 2), int(d.cy + d.h / 2))
            if core.p_accept is not None:
                ok = d.p_me is not None and d.p_me >= core.p_accept
            else:                                     # online body model: red = looks like someone else
                ok = not getattr(d, "not_me", False)
            col = GREEN if d is matched else (WHITE if ok else RED)
            if (ok and d is not matched and core.p_accept is None and d.p_me is not None
                    and d.p_me < getattr(core, "keep_min", 0.0)):
                col = YELLOW                          # unsure: low score, cannot take over the track
            cv2.rectangle(img, p0, p1, col, 2 if d is matched else 1)
            label = (f"p {d.p_me:.2f}  " if d.p_me is not None else "") + \
                    (f"{d.d:.1f} m" if d.d is not None else "cut off")
            put(img, label, (p0[0], max(p0[1] - 5, 12)), col, 0.45)
            if getattr(d, "face_box", None) is not None:
                fx, fy, fw, fh = (int(v) for v in d.face_box)
                fcol = GREEN if core.face_thr is not None and d.face_sim >= core.face_thr else RED
                cv2.rectangle(img, (fx, fy), (fx + fw, fy + fh), fcol, 2)
                put(img, f"face {d.face_sim:.2f}", (fx, fy + fh + 14), fcol, 0.45)
        if core.state in ("IDLE", "ACQUIRE"):
            face_txt = core.face_status(now)
        elif core.state in ("SEARCH", "LOST"):
            face_txt = "looking for you: face the camera from 1-2 m (r = start over)"
        else:
            face_txt = ""
        if face_txt:
            put(img, face_txt, (10, H - 36), GREEN if core.face_confirmed(now) else YELLOW, 0.45)
        if x is not None and abs(x[0]) < cam.hfov / 2:   # the filter's estimate: bearing and distance
            u = int(cam.cx - cam.fx * math.tan(x[0]))
            for y in range(0, H, 10):
                cv2.line(img, (u, y), (u, y + 5), YELLOW, 2)
            put(img, f"{x[2]:.2f} m", (u + 6, H - 50), YELLOW, 0.5)
        state_txt = "BASELINE" if baseline else core.state
        put(img, state_txt, (10, 28), WHITE if baseline else STATE_COLOUR.get(core.state, WHITE), 0.8, 2)
        if tel.flags & FLAG_HOLD:
            why = stop_reason(tel)
            put(img, "OBSTACLE STOP" + (f" ({why})" if why else ""), (W - 410, 28), RED, 0.6, 2)
        if tel.flags & FLAG_LOW_BATT:
            put(img, "LOW BATTERY", (W - 200, 56), RED, 0.7, 2)
        if meas.get("gated_out"):
            put(img, f"gated out (NIS {meas.get('nis', float('nan')):.1f})", (10, 54), RED)
        if det_error:
            put(img, f"camera: {det_error[:60]}", (10, H - 40), RED)
        if power is not None and power.under_now:
            put(img, "PI UNDERVOLTAGE: check the Pi's 5 V supply", (10, 80), RED, 0.6, 2)
        if now < self.msg_until:
            put(img, self.msg, (10, H - 14), YELLOW)

        # ---- panel: the robot from above ----
        q = np.full((PANEL_H, W, 3), 28, np.uint8)
        cx, cy = 110, 100
        cv2.rectangle(q, (cx - 40, cy - 55), (cx + 40, cy + 55), (70, 70, 70), -1)      # chassis
        cv2.rectangle(q, (cx - 10, cy - 64), (cx + 10, cy - 55), (120, 120, 120), -1)   # camera
        scale = 50.0 / max(v_full, 0.05)                                                 # px per m/s
        targets = (v - w * wheelbase / 2.0, v + w * wheelbase / 2.0)                     # before the ESP32's ramps
        for sd, meas_v, tgt in ((-1, tel.v_l, targets[0]), (1, tel.v_r, targets[1])):
            wx = cx + sd * 55
            cv2.rectangle(q, (wx - 7, cy - 22), (wx + 7, cy + 22), (20, 20, 20), -1)      # wheel
            bx = cx + sd * 82
            cv2.line(q, (bx - 9, cy), (bx + 9, cy), (90, 90, 90), 1)                    # zero line
            length = int(clip(meas_v * scale, -60, 60))
            if length:
                cv2.rectangle(q, (bx - 6, cy), (bx + 6, cy - length), GREEN if length > 0 else ORANGE, -1)
            ty = cy - int(clip(tgt * scale, -60, 60))
            cv2.line(q, (bx - 10, ty), (bx + 10, ty), WHITE, 2)                          # commanded
        # sensors on the robot: three ultrasonics at the front, two IRs at the back (red = triggered)
        for (dx, dy), hot in zip(((-40, -64), (0, -72), (40, -64)), us_hot(tel)):
            cv2.circle(q, (cx + dx, cy + dy), 6, RED if hot else (90, 90, 90), -1)
        for dx, hot in zip((-24, 24), rear_ir(tel)):
            cv2.circle(q, (cx + dx, cy + 62), 6, RED if hot else (90, 90, 90), -1)
        put(q, "L", (cx - 92, cy + 76), GREY, 0.5)
        put(q, "R", (cx + 78, cy + 76), GREY, 0.5)

        tx = 222
        put(q, state_txt, (tx, 24), WHITE if baseline else STATE_COLOUR.get(core.state, WHITE), 0.6, 2)
        put(q, f"ESP32: {link_name}", (tx + 120, 24), GREY, 0.45)
        if x is not None:
            put(q, f"bearing {math.degrees(x[0]):+6.1f} deg   rate {math.degrees(x[1]):+6.1f} deg/s", (tx, 48))
            put(q, f"dist {x[2]:5.2f} m (set {d_star:.2f})   rate {x[3]:+5.2f} m/s", (tx, 70))
        else:
            put(q, "no track", (tx, 48), GREY)
        put(q, f"cmd  v {v:4.2f} m/s   w {w:+5.2f} rad/s", (tx, 92))
        put(q, f"wheels L {tel.v_l:+5.2f} ({targets[0]:+5.2f})   R {tel.v_r:+5.2f} ({targets[1]:+5.2f}) m/s",
            (tx, 114))
        rl, rr = rear_ir(tel)
        sens = (f"us L {fmt_us(tel.us_l)} F {fmt_us(tel.us_f)}{'*' if meas.get('us_used') else ''}"
                f" R {fmt_us(tel.us_r)}  IR back {rl}/{rr}")
        put(q, sens, (tx, 136), RED if tel.flags & FLAG_HOLD else WHITE, 0.45)
        bcol = RED if 3.0 < tel.batt < batt_warn else GREY
        put(q, f"battery {tel.batt:5.2f} V   duty L {tel.duty_l:+4d} R {tel.duty_r:+4d}", (tx, 158), bcol)
        nis = meas.get("nis")
        nis_txt = f"NIS {nis:4.1f}" if isinstance(nis, float) and not math.isnan(nis) else "NIS  -  "
        extra = power.text() if power is not None and power.available else ""
        put(q, f"{nis_txt}  det {det_fps:4.1f} fps  {extra}", (tx, 180), GREY, 0.45)
        put(q, "g go  s stop  r re-select  b baseline  q quit", (10, 200), GREY, 0.42)
        put(q, id_text, (10, 216), GREY, 0.42)
        out = np.vstack([img, q])
        if self.window:
            cv2.imshow(WIN, out)
        return out


# ---------------------------------------------------------------- browser view
PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Robot follower</title>
<style>body{background:#111;color:#ccc;font:15px sans-serif;margin:8px}
#bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:6px}
#st{font:bold 22px sans-serif;padding:6px 14px;border-radius:8px;background:#333;color:#000}
#face{color:#fc0}#stop{color:#f66;font-weight:bold}
#btns{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:6px 0}
button{font:bold 20px sans-serif;padding:16px 8px;border-radius:10px;border:3px solid #444;
background:#2a2a2a;color:#ddd;transition:background .15s}
button.on{background:#1f9d3a;border-color:#5f5;color:#fff}
button.ready{border-color:#fc0;animation:pulse 1s infinite}
button.press{background:#777}
@keyframes pulse{50%{border-color:#640}}
#msg{min-height:22px;color:#fc0;margin:4px 0 8px}
img{max-width:100%;display:block}</style>
</head><body>
<div id="bar"><span id="st">connecting...</span><span id="face"></span><span id="stop"></span></div>
<div id="cam" style="color:#888;font-size:13px"></div>
<div id="btns">
<button id="b_g" onclick="k('g',this)">GO</button>
<button id="b_s" onclick="k('s',this)">STOP</button>
<button id="b_f" onclick="k('f',this)">GO without face</button>
<button id="b_r" onclick="k('r',this)">RE-SELECT</button>
<button id="b_b" onclick="k('b',this)" style="grid-column:span 2">BASELINE (ultrasonic only)</button>
</div>
<div id="msg"></div>
<img id="v" alt="waiting for the camera">
<p>Lock on: crouch ~1 m in front and look at the camera (or stand centred) until the state is ACQUIRE,
then GO. GO stays green until you press STOP (an obstacle only pauses it: red text at the top);
yellow outline = press this now.</p>
<script>
const COL={IDLE:'#58f',ACQUIRE:'#0dd',FOLLOW:'#3d3',COAST:'#ed0',SEARCH:'#d5d',LOST:'#e44',BASELINE:'#aaa'};
const $=id=>document.getElementById(id);
function msg(t){$('msg').textContent=t}
function k(c,b){b.classList.add('press');setTimeout(()=>b.classList.remove('press'),300);
 fetch('/key?k='+c).then(r=>{if(!r.ok)msg('the robot did not take that key')}).catch(()=>msg('no connection to the robot'))}
document.addEventListener('keydown',e=>{if(e.key.length==1&&'gsrbf'.includes(e.key))k(e.key,$('b_'+e.key))});
function frame(){const i=new Image();
 i.onload=()=>{$('v').src=i.src;setTimeout(frame,60)};
 i.onerror=()=>setTimeout(frame,500);
 i.src='/frame.jpg?t='+Date.now()}
frame();
function set(id,on,ready){$(id).classList.toggle('on',!!on);$(id).classList.toggle('ready',!!ready&&!on)}
function poll(){fetch('/state').then(r=>r.json()).then(s=>{
 const st=s.state||'?',fol=['FOLLOW','COAST','SEARCH'].includes(st);
 $('st').textContent=st;$('st').style.background=COL[st]||'#888';
 $('face').textContent=s.face||'';$('stop').textContent=s.stop?('OBSTACLE STOP '+s.stop):'';
 $('cam').textContent=s.cam||'';$('cam').style.color=(s.cam||'').startsWith('camera ok')?'#888':'#f66';
 set('b_g',s.go&&!s.skipped,s.ready&&!s.go);set('b_f',s.go&&s.skipped,st=='ACQUIRE'&&!s.ready&&!s.go);
 set('b_s',!s.go&&!s.baseline,false);set('b_r',false,st=='LOST');set('b_b',s.baseline,false);
 if(s.msg)msg(s.msg);
}).catch(()=>{$('st').textContent='NO CONNECTION';$('st').style.background='#888'}).finally(()=>setTimeout(poll,400))}
poll();
</script></body></html>"""


class WebView:
    """Serves the window's image as an MJPEG stream on the local network and
    passes the page's keys back. Needed once the robot drives off
    and the monitor cable cannot follow it."""

    def __init__(self, port, cmd_q, view):
        self.cmd_q, self.view = cmd_q, view
        self.jpg = None
        self.cond = threading.Condition()
        self.clients = 0
        self.running = True
        self.status = {}                 # state for the page's buttons (set by the main loop)
        self.last_poll = 0.0             # last /frame.jpg request (the page polls pictures)
        web = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, code, body=b"", ctype="text/plain"):
                self.send_response(code)
                if body:
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_GET(self):
                url = urlparse(self.path)
                q = parse_qs(url.query)
                if url.path == "/":
                    self._reply(200, PAGE.encode(), "text/html; charset=utf-8")
                elif url.path == "/stream":
                    web._stream(self)
                elif url.path == "/frame.jpg":
                    web.last_poll = time.monotonic()
                    with web.cond:
                        jpg = web.jpg
                    if jpg is None:
                        self._reply(503, b"no picture yet")
                    else:
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(jpg)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(jpg)
                elif url.path == "/state":
                    self._reply(200, json.dumps(web.status).encode(), "application/json")
                elif url.path == "/key":
                    key = q.get("k", [""])[0][:1].lower()
                    if key and key in "gsrbf":
                        web.cmd_q.put(key)
                    self._reply(204)
                else:
                    self._reply(404, b"not found")

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _stream(self, h):
        h.send_response(200)
        h.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        h.send_header("Cache-Control", "no-cache, private")
        h.end_headers()
        with self.cond:
            self.clients += 1
        last = None
        try:
            while self.running:
                with self.cond:
                    self.cond.wait(timeout=1.0)
                    jpg = self.jpg
                if jpg is None or jpg is last:
                    continue
                last = jpg
                h.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                              + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except OSError:
            pass
        finally:
            with self.cond:
                self.clients -= 1

    def update(self, img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.cond:
                self.jpg = buf.tobytes()
                self.cond.notify_all()

    def close(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        self.server.shutdown()
        self.server.server_close()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--port", help="ESP32 serial port, e.g. /dev/ttyUSB0")
    ap.add_argument("--sim", action="store_true", help="simulated robot and camera, no hardware")
    ap.add_argument("--dry-run", action="store_true", help="everything runs, the motors get zero")
    ap.add_argument("--camera-only", action="store_true",
                    help="the real Pi camera without the ESP32: nothing moves (practise the lock-on)")
    ap.add_argument("--no-preview", action="store_true", help="no window")
    ap.add_argument("--web", nargs="?", const=8080, type=int, metavar="PORT",
                    help="serve the view to a browser on the network (port 8080 if not given). "
                         "On by default when there is no display; --web 0 turns it off")
    ap.add_argument("--auto-confirm", action="store_true", help="start following without pressing g")
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = run until q)")
    ap.add_argument("--no-keys", action="store_true", help="do not read the terminal")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.auto_confirm:
        cfg["behaviour"]["auto_confirm"] = True
    wheelbase = cfg["robot"]["wheelbase_m"]
    d_star = cfg["control"]["d_star"]
    safety = cfg["safety"]
    clock = time.monotonic                            # the Pi camera stamps frames on this clock

    # ---- ESP32 first: opening the port may reset it, which then needs a moment ----
    params = esp_params(cfg)
    if args.sim:
        from sim import SimCamera, SimLink
        link = SimLink(cfg)
        link.port = "simulated"
    elif args.camera_only:
        from sim import NoRobotLink
        link = NoRobotLink(cfg)
        args.dry_run = True
    else:
        from esp32_link import ESP32Link
        port = args.port or cfg["serial"].get("port", "auto")
        if port in (None, "", "auto"):
            port = find_esp32_port()
        if port is None:
            print("No ESP32 serial port found. Is the USB cable in? Or give --port /dev/ttyUSB0.")
            return 1
        try:
            link = ESP32Link(port, cfg["serial"]["baud"], wheelbase)
        except Exception as e:
            print(f"Could not open {port}: {e}. Close the Arduino Serial Monitor if it is open.")
            return 1
        if hasattr(link, "wait_ready"):
            link.wait_ready()
        if link.telemetry_age() > 1.0:
            print("No telemetry from the ESP32. Check the cable and that esp32_follower is flashed.")
            link.close()
            return 1
    missing = link.push_params(params) or []
    if {"KP", "FFO", "WD"} & set(missing):
        print("The ESP32 did not accept the motor settings: it is probably still running the LED "
              "firmware. Flash esp32_follower.")
        link.close()
        return 1
    if missing:
        print(f"The ESP32 did not confirm {', '.join(missing)}.")
    link.mode(0)
    link.reset_counts()
    boots_seen = getattr(link, "boot_count", 0)
    if args.camera_only:
        print("ESP32: not used (--camera-only). Nothing moves; the window shows what the robot would do.")
    else:
        print(f"ESP32 (motors): {link.port}. The motor switch can go on now.")

    # ---- camera: mode and geometry from person_ml/config.py ----
    c, dist = cfg["camera"], cfg["distance"]
    ML = ml_config()
    W, H, fps, hfov = ML.STREAM_W, ML.STREAM_H, ML.CAM_FPS, ML.CAM_HFOV_DEG
    try:
        if args.sim:
            cam = SimCamera(cfg, link.world, W, H, fps, hfov, ML.USER_HEIGHT_M)
        else:
            from camera import PiCamera
            face_on = (str(cfg.get("ml", {}).get("face_check", "off")).lower() in ("show", "require")
                       and ML.FACE_REF.exists())
            cam = PiCamera(W, H, fps, c["lock_after_s"], c["lock_awb"], c["lock_exposure"],
                           sensor_size=(2304, 1296), lens_position=ML.LENS_POSITION,
                           full_size=(ML.FACE_FULL_W, ML.FACE_FULL_H) if face_on else None)
    except Exception as e:
        print(f"Camera: {e}")
        link.close()
        return 1
    print(f"Camera {W}x{H} at {fps} fps, HFOV {hfov:g} deg, {ML.CAM_HEIGHT_M:.2f} m up, "
          f"tilted {ML.CAM_TILT_DEG:g} deg up; your height {ML.USER_HEIGHT_M:.2f} m (person_ml/config.py)")

    fx = (W / 2.0) / math.tan(math.radians(hfov) / 2.0)
    # k: a standing person's box height times distance, only used for drawing
    camera_model = CameraModel(W, H, hfov, fx * ML.USER_HEIGHT_M, 0.0, dist["sigma_u_px"], 4.0)
    try:
        detector = make_detector(cfg, cam if args.sim else None)
    except ImportError as e:
        print(f"Person detector: {e}. Install it once with:  "
              "python3 -m pip install --user --break-system-packages onnxruntime")
        cam.close()
        link.close()
        return 1
    except Exception as e:
        print(f"Person detector: {e}")
        cam.close()
        link.close()
        return 1
    print(f"Person detector: {detector.status}")
    core = FollowerCore(cfg, camera_model, link.odom)  # wheel odometry now goes into the filter
    core.p_accept = detector.p_accept                  # None unless body_model: trained
    core.reid = getattr(detector, "reid", None)        # body_model: online (learnt after your face locks on)
    # the ESP32's front ultrasonic, kept for a few seconds so each camera frame
    # can be paired with the reading taken at the same moment
    us_hist = deque(maxlen=60)                         # (time of the echo, metres or None)
    us_latency = (cfg.get("ultrasonic", {}) or {}).get("latency_s", 0.03)

    def us_lookup(t):
        best = min(us_hist, key=lambda r: abs(r[0] - t), default=None)
        return best[1] if best is not None and abs(best[0] - t) <= 0.1 else None
    core.us_lookup = us_lookup
    last_tel_rx = None
    detector.full_source = cam                         # 1280x720 frames for the face check
    core.face_mode = detector.face_mode                # off unless trained and switched on
    core.face_thr = float(cfg["ml"].get("face_min_thr", detector.face.thr)) if detector.face is not None else None
    if core.reid is not None:
        id_text = "identity: your face picks you; your body is then learnt live (red box = someone else)"
    elif core.p_accept is not None:
        id_text = (f"identity: picks you at p >= {core.p_accept:.2f}, "
                   f"keeps following at p >= {min(core.p_track, core.p_accept):.2f}")
    elif args.sim:
        id_text = "simulated person detector"
    else:
        id_text = "no identity model yet: follows whoever is centred when you press g"

    log_dir = cfg["logging"]["dir"]
    if not os.path.isabs(log_dir):
        log_dir = os.path.join(HERE, log_dir)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"robot_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(LOG_FIELDS)
    print(f"Logging to {log_path}")

    det_q = queue.Queue(maxsize=10)
    det_thread = DetectionThread(cam, detector, det_q, clock)
    det_thread.start()
    power = PowerMonitor()
    power.start()
    cmd_q = queue.Queue()
    if not args.no_keys:
        threading.Thread(target=keyboard, args=(cmd_q,), daemon=True).start()

    view_ui = web = None
    if not args.no_preview and display_available():
        try:
            view_ui = RobotView(window=True)
        except cv2.error:
            print("No window support in this OpenCV build: sudo apt install python3-opencv.")
    web_port = args.web
    if web_port is None and not display_available():
        web_port = 8080
    if web_port:
        if view_ui is None:
            view_ui = RobotView(window=False)
        try:
            web = WebView(web_port, cmd_q, view_ui)
            ip, host = lan_address(), socket.gethostname()
            print("=" * 60)
            print(f"Camera view: open  http://{ip or host}:{web_port}  in the laptop's browser")
            print("=" * 60)
        except OSError as e:
            print(f"Could not serve the view on port {web_port}: {e}")

    period = 1.0 / cfg["control"]["rate_hz"]
    v_full = cfg["esp32"].get("VMAX", 0.6)
    STOP_LIMITS["centre"] = float(cfg["esp32"].get("OBST", 0.35))
    STOP_LIMITS["side"] = float(cfg["esp32"].get("OBSTS", 0.25))
    t_start = clock()
    next_t = t_start
    last_print = 0.0
    events_logged = 0
    last_status, last_status_t = None, -1.0
    baseline = False
    view = None
    batt_warned = False
    low_since = None
    shutdown_requested = False
    v = w = 0.0
    forced = False                       # following was started with f (face check skipped)
    go_latched = False                   # GO pressed and not stopped since (the page keeps GO green)
    web_reply, web_reply_t = "", -1e9    # the last answer to a key, for the browser page
    print("Running. Keys: g=go f=go without face check s=stop r=reselect b=baseline q=quit")
    if core.face_mode != "off":
        print("Crouch about 1 m in front of the camera and look at it until it says 'face: recognised'"
              " (it locks on to you: ACQUIRE), stand up, then press g.")
    elif core.picks_anywhere():
        print("Stand anywhere the camera sees you, 1.5-3 m away; when the state turns ACQUIRE, press g.")
    else:
        print("No identity model: stand centred 1.5-3 m in front of the camera; at ACQUIRE, press g.")

    try:
        while True:
            now = clock()
            if now < next_t:
                time.sleep(next_t - now)
            elif now - next_t > period:               # fell behind: do not try to catch up
                next_t = now
            next_t += period
            now = clock()
            if args.duration and now - t_start > args.duration:
                break

            event = ""
            keys = []
            while not cmd_q.empty():
                keys.append(cmd_q.get())
            if view_ui is not None:
                keys += view_ui.poll_keys()
                if view_ui.closed:
                    break
            say = view_ui.say if view_ui is not None else (lambda text, t: print(text))
            if "q" in keys:
                break
            following = core.state in ("FOLLOW", "COAST", "SEARCH")
            for key in keys:
                reply = ""
                if key in ("g", "f") and baseline:
                    reply = "Baseline (ultrasonic) follower is on: press BASELINE to switch it off first"
                elif key in ("g", "f") and following:
                    reply = "Already following"
                elif key in ("g", "f") and core.state == "IDLE":
                    reply = ("Not locked on yet: crouch ~1 m in front and look at the camera"
                             " (or stand centred) until the state is ACQUIRE")
                elif key in ("g", "f") and core.state == "LOST":
                    reply = "Lost you: show your face to the camera, or press RE-SELECT"
                elif key == "g":
                    if core.confirm(now):
                        reply, forced, go_latched = "GO: following you", False, True
                    else:
                        reply = ("Face not recognised yet: crouch ~1 m in front and look at the camera "
                                 "(or GO without face)")
                elif key == "f":
                    if core.confirm(now, force=True):
                        reply, forced, go_latched = "GO: following (face check skipped)", True, True
                elif key == "s":
                    core.stop(now)
                    reply, forced, go_latched = "STOP: stopped", False, False
                elif key == "r":
                    if core.state == "LOST":
                        core.reselect(now)
                        reply = "Re-select: looking for you from the start"
                    else:
                        reply = "RE-SELECT only works when the robot has LOST you"
                if reply:
                    say(reply, now)
                    web_reply, web_reply_t = reply, now
                if key == "b":
                    baseline = not baseline
                    link.mode(1 if baseline else 0)
                    core.stop(now)
                    event = "baseline_on" if baseline else "baseline_off"
                    say("ESP32 ultrasonic follower on" if baseline else "ESP32 ultrasonic follower off", now)
                    web_reply = "BASELINE on: ESP32 ultrasonic follower" if baseline else "BASELINE off"
                    web_reply_t, forced, go_latched = now, False, False

            # ---- ESP32 restarted (USB glitch or brown-out) ----
            boots = getattr(link, "boot_count", 0)
            if boots != boots_seen:
                boots_seen = boots
                print("ESP32 restarted: re-sending its settings.")
                link.push_params(params)
                link.mode(1 if baseline else 0)
                core.stop(now)
                go_latched = False
                web_reply, web_reply_t = "ESP32 restarted: stopped. Lock on again and press GO", now
                event = "esp32_restart"

            # ---- ultrasonic history (median of 3 echoes, about 30 ms old on arrival) ----
            tel_u = link.telem
            if tel_u.t_rx != last_tel_rx:
                last_tel_rx = tel_u.t_rx
                us_hist.append((tel_u.t_rx - us_latency, tel_u.us_f if tel_u.us_f > 0 else None))

            # ---- camera frames, oldest first ----
            det_latency = None
            while not det_q.empty():
                t_cap, dets, t_done, frame = det_q.get_nowait()
                det_latency = t_done - t_cap
                if not baseline:
                    core.process(t_cap, dets)
                m = core.last_meas
                matched = None
                if "theta_m" in m:
                    matched = next((d for d in dets if det_bearing(camera_model, d) == m["theta_m"]), None)
                    if matched is not None and matched.p_me is not None:
                        m["p_me"] = matched.p_me
                        core.last_meas["p_me"] = matched.p_me
                view = (frame, dets, matched, dict(m))
            core.tick(now)

            # ---- battery: the pack has no protection circuit ----
            tel = link.telem
            if tel.batt > 3.0:
                if tel.batt < safety["battery_stop_v"] and core.state not in (IDLE, LOST):
                    core.stop(now)
                    go_latched = False
                    event = event or "battery_stop"
                    say(f"Battery {tel.batt:.2f} V: stopped. Charge the cells.", now)
                elif tel.batt < safety["battery_warn_v"] and not batt_warned:
                    batt_warned = True
                    say(f"Battery low: {tel.batt:.2f} V", now)
                if safety.get("shutdown_on_low_battery") and not (args.sim or args.camera_only):
                    if tel.batt < safety["shutdown_below_v"]:
                        low_since = low_since or now
                        if now - low_since > 10.0:
                            print(f"Battery {tel.batt:.2f} V for 10 s: shutting the Pi down. "
                                  "Switch the robot off and charge the cells.")
                            shutdown_requested = True
                            break
                    else:
                        low_since = None

            # ---- control: the ESP32's obstacle stop overrides everything ----
            # faces: while locking on (until confirmed), and while searching for the person again
            detector.face_wanted = core.face_mode != "off" and (
                (core.state in ("IDLE", "ACQUIRE") and not core.face_confirmed(now))
                or core.state in ("SEARCH", "LOST"))
            safety_stop = bool(tel.flags & (FLAG_HOLD | FLAG_LOW_BATT))
            fresh = link.telemetry_age() < 0.2                # the wheels' real speed, if the ESP32 is talking
            v, w, x = core.control(now, safety_stop, 0.5 * (tel.v_l + tel.v_r) if fresh else None)
            if baseline:
                link.leds(2, 0)                       # keeps the ESP32's 0.3 s command timeout from firing
            else:
                link.velocity(0.0 if args.dry_run else v, 0.0 if args.dry_run else w)
                status = STATUS_LED[core.state]       # the board's own LED: slow blink, solid or fast blink
                if status != last_status or now - last_status_t >= 0.5:
                    link.leds(status, 0)
                    last_status, last_status_t = status, now

            while events_logged < len(core.events):
                te, text = core.events[events_logged]
                events_logged += 1
                print(f"[{te - t_start:7.2f}] {text}")
                event = (event + "; " if event else "") + text

            m = core.last_meas
            xs = list(x) if x is not None else [None] * 4
            log.writerow([fmt(now - t_start), core.state, m.get("n_det", ""), fmt(m.get("theta_m")),
                          fmt(m.get("d_m")), fmt(m.get("p_me"), 2), fmt(m.get("nis"), 2), fmt(m.get("us_d")),
                          int(bool(m.get("us_used"))) if "us_d" in m else "", fmt(xs[0]), fmt(xs[1]), fmt(xs[2]),
                          fmt(xs[3]), int(bool(m.get("gated_out"))), fmt(v), fmt(w), tel.esp_ms, tel.flags,
                          tel.cnt_l, tel.cnt_r, fmt(tel.v_l), fmt(tel.v_r), fmt(tel.us_l), fmt(tel.us_f),
                          fmt(tel.us_r), tel.ir_f, tel.ir_b, fmt(tel.batt, 2), tel.duty_l, tel.duty_r,
                          fmt(det_latency), event])
            core.last_meas = {}

            if web is not None:                       # the page's state badge and button colours
                if det_thread.error:
                    cam_txt = f"CAMERA ERROR: {det_thread.error}"
                elif det_thread.fps < 1.0 and now - t_start > 5.0:
                    cam_txt = "CAMERA: no pictures (is another program using the camera?)"
                else:
                    cam_txt = f"camera ok, {det_thread.fps:.0f} fps"
                web.status = {
                    "go": go_latched, "cam": cam_txt,
                    "state": "BASELINE" if baseline else core.state,
                    "ready": core.state == "ACQUIRE" and (core.face_mode != "require" or core.face_confirmed(now)),
                    "skipped": forced, "baseline": baseline,
                    "face": core.face_status(now) if core.state in ("IDLE", "ACQUIRE") else "",
                    "stop": stop_reason(tel) if tel.flags & FLAG_HOLD else "",
                    "msg": web_reply if now - web_reply_t < 6.0 else "",
                }
            watched = view_ui is not None and (view_ui.window or (web is not None and (
                web.clients > 0 or time.monotonic() - web.last_poll < 3.0)))
            if watched and view is not None:          # skip the drawing when nobody is looking
                img = view_ui.show(now, view, camera_model, core, x, v, w, tel, baseline, link.port,
                                   det_thread.fps, id_text, d_star, det_thread.error, power, wheelbase,
                                   v_full, safety["battery_warn_v"])
                if web is not None:
                    web.update(img)

            if now - last_print > 1.0:
                last_print = now
                d_txt = f"d={xs[2]:.2f}m th={math.degrees(xs[0]):+.0f}deg" if x is not None else "no track"
                err = f" CAMERA ERROR {det_thread.error}" if det_thread.error else ""
                st = "BASELINE" if baseline else core.state
                why = stop_reason(tel)
                hold = (" OBSTACLE STOP" + (f" ({why})" if why else "")) if tel.flags & FLAG_HOLD else ""
                rl, rr = rear_ir(tel)
                print(f"{st:7s} {d_txt} v={v:.2f} w={w:+.2f} | wheels L {tel.v_l:+.2f} R {tel.v_r:+.2f} m/s "
                      f"| us L/F/R {fmt_us(tel.us_l)} {fmt_us(tel.us_f)} {fmt_us(tel.us_r)} | IR back L/R {rl}/{rr} "
                      f"| batt {tel.batt:.1f} V "
                      f"| det {det_thread.fps:4.1f} fps{hold}{err}")
    except KeyboardInterrupt:
        pass
    finally:
        print("Stopping...")
        det_thread.running = False
        power.running = False
        if baseline:
            link.mode(0)
        link.stop()
        link.leds(0, 0)
        time.sleep(0.1)
        link.close()
        cam.close()
        log_file.close()
        if web is not None:
            web.close()
        if view_ui is not None and view_ui.window:
            cv2.destroyAllWindows()
        print(f"Log saved: {log_path}")
        if shutdown_requested:
            os.system("sudo shutdown -h now")
    return 0


if __name__ == "__main__":
    sys.exit(main())
