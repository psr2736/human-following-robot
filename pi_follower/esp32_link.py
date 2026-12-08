"""Serial link to the ESP32: sends commands, parses telemetry, keeps odometry.

Line format: $BODY*CS where CS is the XOR of the BODY characters as two hex
digits. See the header of esp32_follower.ino for every message.
"""
import glob
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

try:
    import serial  # python3-serial
except ImportError:  # sim mode does not need pyserial
    serial = None


FLAG_US_STOP = 1
FLAG_IR_FRONT = 2
FLAG_IR_REAR = 4
FLAG_TIMEOUT = 8
FLAG_LOW_BATT = 16
FLAG_SAFE_OFF = 32
FLAG_HOLD = 64


def checksum(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"{cs:02X}"


def frame(body: str) -> bytes:
    return f"${body}*{checksum(body)}\n".encode("ascii")


def parse(line: str):
    """Return the comma-separated fields of a valid line, or None."""
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return None
    body, _, cs = line[1:].rpartition("*")
    if len(cs) < 2 or checksum(body) != cs[:2].upper():
        return None
    return body.split(",")


@dataclass
class Telemetry:
    t_rx: float = 0.0        # Pi monotonic time when the line arrived
    esp_ms: int = 0
    seq: int = 0
    mode: int = 0
    flags: int = 0
    cnt_l: int = 0
    cnt_r: int = 0
    s_l: float = 0.0         # interpolated wheel travel (m)
    s_r: float = 0.0
    v_l: float = 0.0
    v_r: float = 0.0
    us_l: float = -1.0       # ultrasonics left (+30 deg), front, right (-30 deg);
    us_f: float = -1.0       # metres, -1 when nothing is in range
    us_r: float = -1.0
    ir_f: int = 0            # front IR, 1 = obstacle
    ir_b: int = 0            # rear IRs: 1 = left sees something, 2 = right, 3 = both
    batt: float = 0.0
    duty_l: int = 0
    duty_r: int = 0

    @classmethod
    def from_fields(cls, f, t_rx):
        return cls(t_rx=t_rx, esp_ms=int(f[1]), seq=int(f[2]), mode=int(f[3]), flags=int(f[4]),
                   cnt_l=int(f[5]), cnt_r=int(f[6]), s_l=float(f[7]) / 1000.0, s_r=float(f[8]) / 1000.0,
                   v_l=float(f[9]), v_r=float(f[10]), us_l=float(f[11]), us_f=float(f[12]),
                   us_r=float(f[13]), ir_f=int(f[14]), ir_b=int(f[15]), batt=float(f[16]),
                   duty_l=int(f[17]), duty_r=int(f[18]))

    @property
    def us(self):
        """(left, front, right) in metres, None where nothing is in range."""
        return tuple(u if u > 0 else None for u in (self.us_l, self.us_f, self.us_r))


class Odometry:
    """Wheel travel over time.

    Travel is cumulative on the ESP32, so a dropped telemetry line loses
    nothing. delta(t0, t1) interpolates the distance driven ds and the heading
    change dpsi between two Pi timestamps.
    """

    def __init__(self, wheelbase: float, keep_s: float = 5.0):
        self.b = wheelbase
        self.keep_s = keep_s
        self.buf = deque()       # (t, s_left, s_right) in metres
        self.lock = threading.Lock()

    def add(self, t, s_l, s_r):
        with self.lock:
            self.buf.append((t, s_l, s_r))
            while self.buf and t - self.buf[0][0] > self.keep_s:
                self.buf.popleft()

    def _at(self, t):
        b = self.buf
        if not b:
            return 0.0, 0.0
        if t <= b[0][0]:
            return b[0][1], b[0][2]
        if t >= b[-1][0]:
            return b[-1][1], b[-1][2]
        lo, hi = 0, len(b) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if b[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        t0, l0, r0 = b[lo]
        t1, l1, r1 = b[hi]
        a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        return l0 + a * (l1 - l0), r0 + a * (r1 - r0)

    def delta(self, t0, t1):
        with self.lock:
            l0, r0 = self._at(t0)
            l1, r1 = self._at(t1)
        dl, dr = l1 - l0, r1 - r0
        return 0.5 * (dl + dr), (dr - dl) / self.b

    def speed(self, window=0.2):
        """Recent forward speed v and yaw rate w from the counts."""
        with self.lock:
            if len(self.buf) < 2:
                return 0.0, 0.0
            t1 = self.buf[-1][0]
        ds, dpsi = self.delta(t1 - window, t1)
        return ds / window, dpsi / window


def find_port():
    for pattern in ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*"):
        ports = sorted(glob.glob(pattern))
        if ports:
            return ports[0]
    return None


class ESP32Link:
    def __init__(self, port="auto", baud=115200, wheelbase=0.14, on_line=None):
        if serial is None:
            raise RuntimeError("pyserial missing: sudo apt install python3-serial")
        if port in (None, "", "auto"):
            port = find_port()
            if port is None:
                raise RuntimeError("No ESP32 serial port found. Is the USB cable plugged in?")
        self.port = port
        # Most ESP32 DevKits reset when DTR/RTS toggle on open. Keep both
        # released, then wait for the board to talk before sending anything.
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, baud, 0.05
        try:
            self.ser.dtr = False
            self.ser.rts = False
        except Exception:
            pass
        self.ser.open()
        self.ser.reset_input_buffer()
        self.seq = 0
        self.boot_count = 0          # $I banners seen: the ESP32 (re)started
        self.wlock = threading.Lock()
        self.telem = Telemetry()
        self.telem_hist = deque(maxlen=200)
        self.odom = Odometry(wheelbase)
        self.replies = deque(maxlen=200)
        self.on_line = on_line
        self.bad_lines = 0
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        self.wait_ready()

    def wait_ready(self, timeout=4.0):
        """Block until telemetry flows (the ESP32 has finished booting)."""
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if self.telemetry_age() < 0.2:
                time.sleep(0.1)
                return True
            time.sleep(0.05)
        return False

    # ---------- sending ----------
    def _send(self, body_wo_seq: str, *fields):
        with self.wlock:
            self.seq += 1
            parts = [body_wo_seq, str(self.seq)] + [str(x) for x in fields]
            self.ser.write(frame(",".join(parts)))
            return self.seq

    def velocity(self, v, w):
        return self._send("V", f"{v:.3f}", f"{w:.3f}")

    def mode(self, m):
        return self._send("M", int(m))

    def raw(self, duty_l, duty_r):
        return self._send("W", int(duty_l), int(duty_r))

    def set_param(self, name, value):
        return self._send("S", name, f"{float(value):.5f}")

    def query(self):
        return self._send("Q")

    def reset_counts(self):
        return self._send("Z")

    def leds(self, status, sync=0):
        return self._send("L", int(status), int(sync))

    def push_params(self, params: dict, tries=3, wait=0.3):
        """Send every parameter and confirm each one with its $A reply.
        Returns the names the ESP32 never confirmed."""
        missing = []
        for name, value in params.items():
            ok = False
            for _ in range(tries):
                seq = self.set_param(name, value)
                t_end = time.monotonic() + wait
                while time.monotonic() < t_end and not ok:
                    ok = any(f[0] == "A" and len(f) >= 3 and f[1] == str(seq) and f[2] == name
                             for _, f in list(self.replies))
                    time.sleep(0.005)
                if ok:
                    break
            if not ok:
                missing.append(name)
        return missing

    def stop(self):
        try:
            self.velocity(0.0, 0.0)
        except Exception:
            pass

    # ---------- receiving ----------
    def _reader(self):
        buf = b""
        while self.running:
            try:
                chunk = self.ser.read(256)
            except Exception:
                time.sleep(0.05)
                continue
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                t_rx = time.monotonic()
                try:
                    line = raw.decode("ascii", errors="replace")
                except Exception:
                    continue
                f = parse(line)
                if f is None:
                    if line.strip():
                        self.bad_lines += 1
                    continue
                if f[0] == "T" and len(f) >= 19:
                    try:
                        tel = Telemetry.from_fields(f, t_rx)
                    except ValueError:
                        self.bad_lines += 1
                        continue
                    self.telem = tel
                    self.telem_hist.append(tel)
                    self.odom.add(t_rx, tel.s_l, tel.s_r)
                else:
                    if f[0] == "I":
                        self.boot_count += 1
                    self.replies.append((t_rx, f))
                if self.on_line:
                    self.on_line(f)

    def telemetry_age(self):
        return time.monotonic() - self.telem.t_rx if self.telem.t_rx else math.inf

    def close(self):
        self.stop()
        time.sleep(0.05)
        self.running = False
        try:
            self.ser.close()
        except Exception:
            pass
