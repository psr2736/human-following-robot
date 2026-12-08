// =====================================================================
//  Human-following robot - ESP32 low-level controller (person-following robot)
//  Board: "ESP32 Dev Module" (WROOM-32). Tested on ESP32 core 3.0.7; core 2.x supported.
//
//  The Pi sends forward speed v (m/s) and turn rate w (rad/s) at 20 Hz.
//  This firmware turns them into wheel speeds, holds each wheel with a
//  PI loop at 50 Hz on the slot-encoder pulse timing, reads the
//  ultrasonic, IR and battery, stops the robot on its own for
//  obstacles, low battery or 300 ms without commands, and streams
//  telemetry back at 20 Hz.
//
//  Protocol (ASCII lines, NMEA-style checksum = XOR of the characters
//  between '$' and '*', as two hex digits):
//    Pi -> ESP32
//      $V,seq,v,w*CS          velocity command (m/s, rad/s, + = left turn)
//      $M,seq,mode*CS         0 = velocity, 1 = baseline follower, 2 = raw PWM test
//      $W,seq,dutyL,dutyR*CS  raw duty -255..255 (mode 2 only)
//      $S,seq,NAME,value*CS   set a parameter (see PTABLE), replies $A
//      $Q,seq*CS              dump parameters as $P lines
//      $Z,seq*CS              reset encoder counts
//      $L,seq,status,sync*CS  status LED pattern 0-3, sync LED 0/1
//    ESP32 -> Pi
//      $T,ms,seq,mode,flags,cntL,cntR,sL,sR,vL,vR,usL,usF,usR,irF,irB,batt,dutyL,dutyR*CS
//      sL, sR: wheel travel in mm, interpolated between pulses
//      irB: rear IRs, 1 = left sees something, 2 = right, 3 = both
//      flags: 1 ultrasonic stop, 2 front IR, 4 rear IR, 8 command timeout,
//             16 low battery, 32 safety off, 64 holding after obstacle
// =====================================================================
#include <Arduino.h>

// ---------------- Pins (see the pin map in the guide) ----------------
// Motor driver (L298N)
// L298N, as wired on this robot: channel A drives the RIGHT wheel, channel B
// the LEFT wheel. Each wheel: EN = speed (PWM), FWD pin HIGH = forward,
// REV pin HIGH = backward (both LOW = coast).
//   forward : IN1 LOW,  IN2 HIGH, IN3 HIGH, IN4 LOW
//   backward: IN1 HIGH, IN2 LOW,  IN3 LOW,  IN4 HIGH
#define PIN_ENA         5    // channel A: right wheel speed (PWM, ENA jumper removed). Strapping pin:
                             // keep the motor switch off while the ESP32 boots
#define PIN_IN1        18
#define PIN_IN2        19
#define PIN_IN3        21
#define PIN_IN4        22
#define PIN_ENB        23    // channel B: left wheel speed (PWM, ENB jumper removed)
#define PIN_L_EN       PIN_ENB
#define PIN_L_FWD      PIN_IN3
#define PIN_L_REV      PIN_IN4
#define PIN_R_EN       PIN_ENA
#define PIN_R_FWD      PIN_IN2
#define PIN_R_REV      PIN_IN1
// Wheel speed sensors (encoders): -1 = not fitted. Without them the motors run on
// feed-forward duty alone (no speed loop) and wheel travel is estimated from the
// commanded speed. If you fit them, put their DO pins here.
#define PIN_ENC_L      -1
#define PIN_ENC_R      -1
#define HAS_ENCODERS   (PIN_ENC_L >= 0 && PIN_ENC_R >= 0)
// Three HC-SR04 across the front: left (+30 deg), centre (0), right (-30 deg).
// Trig is driven straight from 3.3 V; each Echo is 5 V and goes through a
// 1k/2k divider (or the level converter). -1 = not fitted.
// Left Echo on GPIO 32 (not 12: GPIO 12 is a boot pin that must be LOW at reset).
#define PIN_TRIG_L     13
#define PIN_ECHO_L     32
#define PIN_TRIG_F     27
#define PIN_ECHO_F     14
#define PIN_TRIG_R     33
#define PIN_ECHO_R     25
// IR obstacle sensors, LOW on obstacle. No front IR on this robot (the three
// ultrasonics cover the front); two at the back, either one blocks reversing.
#define PIN_IR_FRONT   -1
#define PIN_IR_REAR_L  17
#define PIN_IR_REAR_R  16
#define PIN_BATT       -1    // battery-sense divider: -1 = not fitted (no low-battery stop). If fitted: 39
#define PIN_LED_STATUS  2    // the LED already on the DevKit board
#define PIN_LED_SYNC   -1    // not fitted

// ---------------- Pin checks: a wrong pin map fails to compile ----------------
// GPIO 12 sets the flash voltage at reset (HIGH there stops the boot), GPIO 6-11
// belong to the flash chip, and GPIO 34-39 are input-only (they cannot drive anything).
#define PIN_INPUT_ONLY(p) ((p) >= 34 && (p) <= 39)
#define PIN_FLASH(p)      ((p) >= 6 && (p) <= 11)
#define PIN_BAD_OUT(p)    (PIN_INPUT_ONLY(p) || PIN_FLASH(p) || (p) == 12)
static_assert(PIN_IR_FRONT != 12 && PIN_IR_REAR_L != 12 && PIN_IR_REAR_R != 12,
              "IR on GPIO 12 stops the ESP32 booting (its output is HIGH when nothing is there)");
static_assert(!PIN_FLASH(PIN_IR_FRONT) && !PIN_FLASH(PIN_IR_REAR_L) && !PIN_FLASH(PIN_IR_REAR_R),
              "IR pin on a flash pin (6-11)");
static_assert(!PIN_BAD_OUT(PIN_ENA) && !PIN_BAD_OUT(PIN_IN1) && !PIN_BAD_OUT(PIN_IN2) &&
              !PIN_BAD_OUT(PIN_IN3) && !PIN_BAD_OUT(PIN_IN4) && !PIN_BAD_OUT(PIN_ENB),
              "an L298N pin is input-only (34-39), a flash pin (6-11) or GPIO 12");
static_assert(!PIN_BAD_OUT(PIN_TRIG_L) && !PIN_BAD_OUT(PIN_TRIG_F) && !PIN_BAD_OUT(PIN_TRIG_R) &&
              !PIN_BAD_OUT(PIN_LED_STATUS),
              "ultrasonic Trig or status LED on an input-only, flash or boot pin");
static_assert(!PIN_FLASH(PIN_ENC_L) && !PIN_FLASH(PIN_ENC_R) && !PIN_FLASH(PIN_ECHO_L) &&
              !PIN_FLASH(PIN_ECHO_F) && !PIN_FLASH(PIN_ECHO_R),
              "an input is on a flash pin (6-11)");
static_assert(PIN_BATT < 0 || PIN_INPUT_ONLY(PIN_BATT) || PIN_BATT == 32 || PIN_BATT == 33,
              "battery sense must be on an ADC1 pin (32-39)");

// ---------------- Wiring polarity ----------------
// Set to true if a wheel turns backwards on a forward command
// (or swap its FWD/REV pins above).
#define MOTOR_L_INVERT false
#define MOTOR_R_INVERT false
#define IR_ACTIVE_LOW  true      // FC-51 style modules pull OUT low on obstacle

// ---------------- Timing ----------------
#define CONTROL_HZ        50
#define US_SLOT_MS        30    // one ultrasonic fires per 30 ms slot: each updates every 90 ms
#define US_SIMUL_MS       60    // USSIM 1: all three fire together every 60 ms
#define TELEM_HZ          20
#define PWM_FREQ        1000
#define PWM_BITS           8
#define PWM_CH_L           0     // only used on core 2.x
#define PWM_CH_R           1
#define ENC_MIN_PULSE_US  2000   // debounce: ignore edges closer than 2 ms
#define ENC_STALL_US    250000   // no pulse for 250 ms -> wheel stopped
#define ENC_WINDOW_US   150000   // average pulse gaps over the last 150 ms
#define ENC_HIST           5

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  #define PWM_ATTACH(pin, ch)      ledcAttach((pin), PWM_FREQ, PWM_BITS)
  #define PWM_WRITE(pin, ch, duty) ledcWrite((pin), (duty))
#else
  #define PWM_ATTACH(pin, ch)      do { ledcSetup((ch), PWM_FREQ, PWM_BITS); ledcAttachPin((pin), (ch)); } while (0)
  #define PWM_WRITE(pin, ch, duty) ledcWrite((ch), (duty))
#endif

// ---------------- Parameters (all settable from the Pi with $S) ----------------
struct Params {
  float wheel_d   = 0.065f;  // WD     wheel diameter (m)
  float slots     = 20.0f;   // SLOTS  pulses per wheel turn
  float track     = 0.14f;   // TRACK  wheelbase b, wheel centre to wheel centre (m)
  float kp        = 150.0f;  // KP     duty per (m/s) of speed error
  float ki        = 400.0f;  // KI     duty per (m) of integrated error
  float ffo       = 60.0f;   // FFO    feed-forward duty offset (motor deadband)
  float ffg       = 180.0f;  // FFG    feed-forward duty per m/s
  float max_duty  = 170.0f;  // MAXD   duty cap, 0-255 (keeps BO motors near 7 V on 3S)
  float v_wheel   = 0.6f;    // VMAX   max wheel speed (m/s)
  float a_max     = 0.5f;    // AMAX   forward acceleration limit (m/s^2)
  float alpha_max = 2.0f;    // ALPHA  turn acceleration limit (rad/s^2)
  float obst_m    = 0.35f;   // OBST   front ultrasonic stop distance (m)
  float obst_side = 0.25f;   // OBSTS  left/right ultrasonic stop distance (m)
  float us_simul  = 0.0f;    // USSIM  0 = one ultrasonic at a time (no crosstalk), 1 = all three together
  float resume_s  = 0.5f;    // RESUME clear time before moving again (s)
  float timeout_s = 0.3f;    // TOUT   command timeout (s)
  float batt_div  = 5.0f;    // BDIV   battery divider ratio (5 x 220 ohm -> 5.0)
  float batt_low  = 9.6f;    // BLOW   low-battery stop (V), 3.2 V per cell
  float safe      = 1.0f;    // SAFE   1 = obstacle stops on, 0 = off (bench tests only)
  float wb        = 1.0f;    // WB     baseline turn rate (rad/s)
  float db_max    = 1.5f;    // DBMAX  baseline: farthest ultrasonic range it follows (m)
  float db_star   = 0.5f;    // DBSTAR baseline set distance (m)
  float kb        = 1.0f;    // KB     baseline distance gain (1/s)
  float b_vmax    = 0.4f;    // BVMAX  baseline max speed (m/s)
  float ltrim     = 1.0f;    // LTRIM  left wheel PWM multiplier (balance a weaker motor)
  float rtrim     = 1.0f;    // RTRIM  right wheel PWM multiplier
  float swap_lr   = 0.0f;    // SWAPLR 1 = the L298N channels are the other way round (left <-> right)
  float turn_min  = 0.0f;    // TMIN   minimum duty for each wheel while spinning on the spot (0 = off)
  float rear_stop = 1.0f;    // REARSTOP 1 = a rear IR stops the robot like a front obstacle,
                             //          0 = a rear IR only stops wheels from turning backwards
} P;

struct PEntry { const char *name; float *ptr; };
PEntry PTABLE[] = {
  {"WD", &P.wheel_d}, {"SLOTS", &P.slots}, {"TRACK", &P.track}, {"KP", &P.kp},
  {"KI", &P.ki}, {"FFO", &P.ffo}, {"FFG", &P.ffg}, {"MAXD", &P.max_duty},
  {"VMAX", &P.v_wheel}, {"AMAX", &P.a_max}, {"ALPHA", &P.alpha_max},
  {"OBST", &P.obst_m}, {"OBSTS", &P.obst_side}, {"USSIM", &P.us_simul}, {"RESUME", &P.resume_s}, {"TOUT", &P.timeout_s},
  {"BDIV", &P.batt_div}, {"BLOW", &P.batt_low}, {"SAFE", &P.safe},
  {"WB", &P.wb}, {"DBMAX", &P.db_max}, {"DBSTAR", &P.db_star},
  {"KB", &P.kb}, {"BVMAX", &P.b_vmax}, {"REARSTOP", &P.rear_stop},
  {"LTRIM", &P.ltrim}, {"RTRIM", &P.rtrim}, {"SWAPLR", &P.swap_lr}, {"TMIN", &P.turn_min},
};
const int N_PARAMS = sizeof(PTABLE) / sizeof(PTABLE[0]);

// ---------------- State ----------------
enum Mode { MODE_VEL = 0, MODE_BASE = 1, MODE_RAW = 2 };
int mode = MODE_VEL;

float cmdV = 0, cmdW = 0;        // latest command from the Pi
float vRef = 0, wRef = 0;        // ramped references
float rawL = 0, rawR = 0;        // raw duties (mode 2)
uint32_t lastCmdMs = 0;
bool everCmd = false;
uint32_t lastSeq = 0;
uint32_t badLines = 0;

uint8_t flags = 0;
uint32_t lastObstacleMs = 0;
bool haveObstacleTime = false;

int statusPattern = 1;           // 0 off, 1 slow blink, 2 solid, 3 fast blink
int syncLed = 0;

// ---------------- Encoders (interrupt timing) ----------------
struct Enc {
  volatile int32_t count = 0;
  volatile uint32_t last_us = 0;
  volatile uint32_t t[ENC_HIST] = {0};
  volatile uint8_t head = 0;
  volatile uint8_t n = 0;
  volatile int8_t dir = 1;       // direction of the last motor command (+1 forward)
};
Enc encL, encR;
portMUX_TYPE encMux = portMUX_INITIALIZER_UNLOCKED;

struct WheelPI { float integ = 0, duty = 0, meas = 0, target = 0; };
WheelPI wL, wR;

void IRAM_ATTR encPulse(Enc &e) {
  uint32_t now = micros();
  portENTER_CRITICAL_ISR(&encMux);
  uint32_t gap = now - e.last_us;
  if (e.n > 0 && gap < ENC_MIN_PULSE_US) { portEXIT_CRITICAL_ISR(&encMux); return; }
  if (gap > ENC_STALL_US) e.n = 0;            // restart after a stop
  e.count = e.count + e.dir;
  e.last_us = now;
  e.t[e.head] = now;
  e.head = (e.head + 1) % ENC_HIST;
  if (e.n < ENC_HIST) e.n = e.n + 1;
  portEXIT_CRITICAL_ISR(&encMux);
}
void IRAM_ATTR isrEncL() { encPulse(encL); }
void IRAM_ATTR isrEncR() { encPulse(encR); }

float metersPerCount() { return PI * P.wheel_d / max(P.slots, 1.0f); }

// Speed from the time between pulses; falls toward 0 as pulses stop coming.
float wheelSpeed(Enc &e) {
  uint32_t ts[ENC_HIST];
  uint8_t n, head; uint32_t last; int8_t dir;
  portENTER_CRITICAL(&encMux);
  n = e.n; head = e.head; last = e.last_us; dir = e.dir;
  for (int i = 0; i < ENC_HIST; i++) ts[i] = e.t[i];
  portEXIT_CRITICAL(&encMux);
  uint32_t now = micros();
  if (n < 2 || (now - last) > ENC_STALL_US) return 0.0f;
  int newest = (head + ENC_HIST - 1) % ENC_HIST;
  int k = 0; uint32_t oldest = ts[newest];
  for (int i = 1; i < n; i++) {
    int idx = (newest - i + ENC_HIST) % ENC_HIST;
    if ((ts[newest] - ts[idx]) > ENC_WINDOW_US && k >= 1) break;
    oldest = ts[idx]; k = i;
  }
  if (k == 0) return 0.0f;
  float period = (float)(ts[newest] - oldest) / (float)k;   // us per pulse
  float since = (float)(now - last);
  if (since > period) period = since;                       // slowing down
  return dir * metersPerCount() * 1e6f / period;
}

// Wheel travel (m): whole pulses plus the part of the next slot covered
// since the last pulse at the current speed. Cuts the 10 mm step of a
// 20-slot disc to a few mm, which matters for heading (1 count = ~4 deg).
float wheelTravel(Enc &e, float v_est) {
  int32_t c; uint32_t last; int8_t dir;
  portENTER_CRITICAL(&encMux);
  c = e.count; last = e.last_us; dir = e.dir;
  portEXIT_CRITICAL(&encMux);
  float mpc = metersPerCount();
  float frac = 0.0f;
  if (fabsf(v_est) > 0.01f && last != 0) {
    float dt = (micros() - last) * 1e-6f;
    frac = min(fabsf(v_est) * dt, 0.95f * mpc);
  }
  return c * mpc + dir * frac;
}

// ---------------- Motors ----------------
void setMotor(bool left, float duty) {
  bool ch = (P.swap_lr > 0.5f) ? !left : left;   // which L298N channel drives this wheel
  bool inv = ch ? MOTOR_L_INVERT : MOTOR_R_INVERT;
  int fwd = ch ? PIN_L_FWD : PIN_R_FWD;
  int rev = ch ? PIN_L_REV : PIN_R_REV;
  float cap = constrain(P.max_duty, 0.0f, 255.0f);
  int mag = (int)min(fabsf(duty), cap);
  float d = inv ? -duty : duty;
  if (mag > 0 && d > 0)      { digitalWrite(fwd, HIGH); digitalWrite(rev, LOW); }
  else if (mag > 0 && d < 0) { digitalWrite(fwd, LOW);  digitalWrite(rev, HIGH); }
  else                       { digitalWrite(fwd, LOW);  digitalWrite(rev, LOW); mag = 0; }
  if (ch) PWM_WRITE(PIN_L_EN, PWM_CH_L, mag);
  else    PWM_WRITE(PIN_R_EN, PWM_CH_R, mag);
  Enc &e = left ? encL : encR;
  if (mag > 0) e.dir = (duty > 0) ? 1 : -1;   // counts follow the commanded direction
}

// ---------------- Wheel PI with feed-forward ----------------

float piStep(WheelPI &w, float target, float meas, float dt) {
#if !HAS_ENCODERS
  meas = target;                          // no speed sensor: assume the wheel does what it is told
#endif
  w.target = target; w.meas = meas;
  if (fabsf(target) < 0.005f) { w.integ = 0; w.duty = 0; return 0; }
  float sgn = target > 0 ? 1.0f : -1.0f;
#if !HAS_ENCODERS
  {                                       // feed-forward only (FFO + FFG x speed): no speed loop
    w.integ = 0;
    float u0 = constrain(sgn * (P.ffo + P.ffg * fabsf(target)), -P.max_duty, P.max_duty);
    w.duty = u0;
    return u0;
  }
#endif
  float e = target - meas;
  float ff = sgn * (P.ffo + P.ffg * fabsf(target));
  float u = ff + P.kp * e + P.ki * w.integ;
  bool saturated = fabsf(u) >= P.max_duty;
  if (!(saturated && e * u > 0)) w.integ += e * dt;          // anti-windup
  float ilim = (P.ki > 1e-6f) ? P.max_duty / P.ki : 0.0f;
  w.integ = constrain(w.integ, -ilim, ilim);
  u = ff + P.kp * e + P.ki * w.integ;
  if (u * sgn < 0) u = 0;                // never push against the commanded direction
  u = constrain(u, -P.max_duty, P.max_duty);
  w.duty = u;
  return u;
}

float travelL = 0, travelR = 0;          // no encoders: wheel travel estimated from the command (m)

void resetControl() {
  vRef = wRef = 0;
  wL.integ = wR.integ = 0;
  wL.duty = wR.duty = 0;
}

// ---------------- Sensors ----------------
// Ultrasonics. Only the fitted ones (pins >= 0) are fired, one at a time so
// they never hear each other's pings (all HC-SR04s use 40 kHz). Each sensor
// waits at least 60 ms between its own pings, the HC-SR04's minimum cycle.
// USSIM 1 fires all fitted sensors together every 60 ms instead.
// Index 0 = left, 1 = front, 2 = right.
#define US_N 3
volatile uint32_t echoRise[US_N] = {0, 0, 0};
volatile uint32_t echoWidth[US_N] = {0, 0, 0};
volatile bool echoNew[US_N] = {false, false, false};
#define ECHO_ISR(name, idx, pin) \
  void IRAM_ATTR name() { \
    uint32_t t = micros(); \
    if (digitalRead(pin)) echoRise[idx] = t; \
    else { echoWidth[idx] = t - echoRise[idx]; echoNew[idx] = true; } \
  }
#if PIN_ECHO_L >= 0
ECHO_ISR(isrEchoL, 0, PIN_ECHO_L)
#endif
#if PIN_ECHO_F >= 0
ECHO_ISR(isrEchoF, 1, PIN_ECHO_F)
#endif
#if PIN_ECHO_R >= 0
ECHO_ISR(isrEchoR, 2, PIN_ECHO_R)
#endif
const int TRIG_PIN[US_N] = {PIN_TRIG_L, PIN_TRIG_F, PIN_TRIG_R};
const int ECHO_PIN[US_N] = {PIN_ECHO_L, PIN_ECHO_F, PIN_ECHO_R};

float usHist[US_N][3] = {{99, 99, 99}, {99, 99, 99}, {99, 99, 99}};
int usIdx[US_N] = {0, 0, 0};
float usDist[US_N] = {99, 99, 99};   // median of the last 3 readings, 99 = nothing in range
bool usValid[US_N] = {false, false, false};
int usList[US_N];                    // indices of the fitted sensors
int usCount = 0;
int usPos = 0;                       // one-at-a-time mode: position in usList fired last

bool usTogether() { return P.us_simul > 0.5f; }
uint32_t usPeriodUs() {
  if (usTogether() || usCount <= 1) return US_SIMUL_MS * 1000UL;
  uint32_t slot = 60 / usCount;                         // each sensor every >= 60 ms
  return (slot > US_SLOT_MS ? slot : US_SLOT_MS) * 1000UL;
}

void fire(int i) {
  digitalWrite(TRIG_PIN[i], HIGH); delayMicroseconds(10); digitalWrite(TRIG_PIN[i], LOW);
}

// Takes the echo of sensor i since it was last fired into its median filter.
void usRead(int i) {
  float d = 99.0f;
  noInterrupts();
  bool got = echoNew[i]; uint32_t w = echoWidth[i];
  interrupts();
  if (got) {
    float m = w * 0.0001715f;                // 343 m/s, there and back
    if (m > 0.02f && m < 4.0f) d = m;
  }
  usHist[i][usIdx[i]] = d; usIdx[i] = (usIdx[i] + 1) % 3;
  float a = usHist[i][0], b = usHist[i][1], c = usHist[i][2];
  usDist[i] = max(min(a, b), min(max(a, b), c));
  usValid[i] = usDist[i] < 4.0f;
}

void ultrasonicStep() {
  if (usCount == 0) return;
  if (usTogether()) {
    for (int n = 0; n < usCount; n++) usRead(usList[n]);
    noInterrupts();
    for (int n = 0; n < usCount; n++) echoNew[usList[n]] = false;
    interrupts();
    for (int n = 0; n < usCount; n++) digitalWrite(TRIG_PIN[usList[n]], HIGH);
    delayMicroseconds(10);
    for (int n = 0; n < usCount; n++) digitalWrite(TRIG_PIN[usList[n]], LOW);
  } else {
    usRead(usList[usPos]);
    usPos = (usPos + 1) % usCount;
    int i = usList[usPos];
    noInterrupts(); echoNew[i] = false; interrupts();
    fire(i);
  }
}

int irCntF = 0, irCntBL = 0, irCntBR = 0;
bool irFront = false, irRear = false, irRearL = false, irRearR = false;
bool irActive(int pin) {                // a fitted IR sensor sees something
  return pin >= 0 && digitalRead(pin) == (IR_ACTIVE_LOW ? LOW : HIGH);
}
void irStep() {
  bool rf = irActive(PIN_IR_FRONT);
  irCntF = rf ? min(irCntF + 1, 10) : 0;
  irCntBL = irActive(PIN_IR_REAR_L) ? min(irCntBL + 1, 10) : 0;
  irCntBR = irActive(PIN_IR_REAR_R) ? min(irCntBR + 1, 10) : 0;
  irFront = irCntF >= 2;      // two reads in a row at 50 Hz
  irRearL = irCntBL >= 2;
  irRearR = irCntBR >= 2;
  irRear = irRearL || irRearR;
}

float battV = 0;
bool lowBatt = false;
uint32_t battBadSince = 0, battGoodSince = 0;
void batteryStep() {
#if PIN_BATT < 0
  battV = 0; lowBatt = false; return;     // not fitted: the Pi ignores readings under 3 V
#else
  float v = analogReadMilliVolts(PIN_BATT) / 1000.0f * P.batt_div;
  battV = (battV <= 0.1f) ? v : 0.9f * battV + 0.1f * v;
  uint32_t now = millis();
  if (battV < 3.0f) { lowBatt = false; return; }     // divider not fitted
  if (battV < P.batt_low) {
    battGoodSince = 0;
    if (!battBadSince) battBadSince = now;
    if (now - battBadSince > 2000) lowBatt = true;
  } else if (battV > P.batt_low + 0.4f) {
    battBadSince = 0;
    if (!battGoodSince) battGoodSince = now;
    if (now - battGoodSince > 2000) lowBatt = false;
  }
#endif
}

// ---------------- Baseline follower (ultrasonic only) ----------------
// The person is whatever the three ultrasonics see nearest within DBMAX:
// on the left -> turn left, on the right -> turn right, in front -> drive
// to hold DBSTAR. Front closer than OBST -> stop.
void baselineCommand(float &v, float &w) {
  v = 0; w = 0;
  float l = usValid[0] ? usDist[0] : 99.0f;
  float f = usValid[1] ? usDist[1] : 99.0f;
  float r = usValid[2] ? usDist[2] : 99.0f;
  if (f < P.obst_m) return;                                  // too close: stop
  float nearest = min(f, min(l, r));
  if (nearest > P.db_max) return;                            // nobody in range: stay stopped
  if (l == nearest && l < f - 0.10f) { w = +P.wb; return; }  // person on the left
  if (r == nearest && r < f - 0.10f) { w = -P.wb; return; }  // person on the right
  v = constrain(P.kb * (f - P.db_star), 0.0f, P.b_vmax);
}

// ---------------- Control step ----------------
void controlStep(float dt) {
  uint32_t nowMs = millis();
  irStep();

  bool timeout = !everCmd || (nowMs - lastCmdMs) > (uint32_t)(P.timeout_s * 1000.0f);
  bool safetyOn = P.safe > 0.5f;
  bool usStop = (usValid[1] && usDist[1] < P.obst_m) ||
                (usValid[0] && usDist[0] < P.obst_side) ||
                (usValid[2] && usDist[2] < P.obst_side);
  bool rearStop = irRear && P.rear_stop > 0.5f;              // REARSTOP 1: rear IR = full stop
  bool irStop = irFront || rearStop;
  bool obstacle = safetyOn && (usStop || irStop);
  if (obstacle) { lastObstacleMs = nowMs; haveObstacleTime = true; }
  bool holding = haveObstacleTime && (nowMs - lastObstacleMs) < (uint32_t)(P.resume_s * 1000.0f);

  flags = 0;
  if (usStop) flags |= 1;
  if (irFront) flags |= 2;
  if (irRear) flags |= 4;
  if (timeout) flags |= 8;
  if (lowBatt) flags |= 16;
  if (!safetyOn) flags |= 32;
  if (holding) flags |= 64;

  if (holding || lowBatt) {                                  // hard stop
    resetControl();
    rawL = rawR = 0;
    wL.meas = wheelSpeed(encL); wR.meas = wheelSpeed(encR);
    wL.target = wR.target = 0;
    setMotor(true, 0); setMotor(false, 0);
    return;
  }

  if (mode == MODE_RAW) {
    float dl = timeout ? 0 : rawL, dr = timeout ? 0 : rawR;
    if (irRear) { dl = max(dl, 0.0f); dr = max(dr, 0.0f); } // something behind: no wheel turns backwards
    wL.meas = wheelSpeed(encL); wR.meas = wheelSpeed(encR);
    wL.duty = constrain(dl * P.ltrim, -P.max_duty, P.max_duty);   // trims apply here too, so
    wR.duty = constrain(dr * P.rtrim, -P.max_duty, P.max_duty);   // test_link.py --spin shows the balance
    setMotor(true, wL.duty); setMotor(false, wR.duty);
    return;
  }

  float vc = 0, wc = 0;
  if (mode == MODE_VEL) { vc = cmdV; wc = cmdW; }
  else baselineCommand(vc, wc);
  if (timeout) { vc = 0; wc = 0; }                           // ramps down
  if (irRear && vc < 0) vc = 0;                              // something behind: no reversing

  vRef += constrain(vc - vRef, -P.a_max * dt, P.a_max * dt);
  wRef += constrain(wc - wRef, -P.alpha_max * dt, P.alpha_max * dt);

  float vl = vRef - wRef * P.track / 2.0f;
  float vr = vRef + wRef * P.track / 2.0f;
  float big = max(fabsf(vl), fabsf(vr));
  if (big > P.v_wheel && big > 1e-6f) {                      // keep the path curvature
    vl *= P.v_wheel / big; vr *= P.v_wheel / big;
  }
  if (irRear) {                    // something behind: no wheel turns backwards, so a spin
    vl = max(vl, 0.0f);            // in place (SEARCH) becomes a pivot on the stopped wheel
    vr = max(vr, 0.0f);            // and the back of the robot never swings into it
  }
  float ml = wheelSpeed(encL), mr = wheelSpeed(encR);
  float dL = piStep(wL, vl, ml, dt) * P.ltrim;               // per-wheel trim: a weaker motor
  float dR = piStep(wR, vr, mr, dt) * P.rtrim;               // gets proportionally more PWM
  if (P.turn_min > 0 && vl * vr < 0) {                       // spinning on the spot: the tyres scrub,
    if (fabsf(dL) > 0 && fabsf(dL) < P.turn_min) dL = copysignf(P.turn_min, dL);   // so each wheel
    if (fabsf(dR) > 0 && fabsf(dR) < P.turn_min) dR = copysignf(P.turn_min, dR);   // needs real torque
  }
  wL.duty = constrain(dL, -P.max_duty, P.max_duty);
  wR.duty = constrain(dR, -P.max_duty, P.max_duty);
  setMotor(true, wL.duty);
  setMotor(false, wR.duty);
#if !HAS_ENCODERS
  travelL += wL.meas * dt;                // dead reckoning from the commanded speed
  travelR += wR.meas * dt;
#endif
}

// ---------------- LEDs ----------------
void ledStep() {
  uint32_t t = millis();
  bool on;
  int pat = statusPattern;
  if (flags & (64 | 16)) pat = 3;                            // safety stop: fast blink
  else if (flags & 8) pat = 1;                               // no commands: slow blink
  switch (pat) {
    case 0: on = false; break;
    case 2: on = true; break;
    case 3: on = (t / 100) % 2; break;
    default: on = (t / 500) % 2; break;
  }
  digitalWrite(PIN_LED_STATUS, on ? HIGH : LOW);
#if PIN_LED_SYNC >= 0
  digitalWrite(PIN_LED_SYNC, syncLed ? HIGH : LOW);
#endif
}

// ---------------- Serial protocol ----------------
void sendLine(const char *body) {
  uint8_t cs = 0;
  for (const char *p = body; *p; p++) cs ^= (uint8_t)*p;
  Serial.printf("$%s*%02X\n", body, cs);
}

bool checkLine(char *line, char **payload) {
  if (line[0] != '$') return false;
  char *star = strrchr(line, '*');
  if (!star || strlen(star) < 3) return false;
  uint8_t cs = 0;
  for (char *p = line + 1; p < star; p++) cs ^= (uint8_t)*p;
  uint8_t got = (uint8_t)strtoul(star + 1, NULL, 16);
  if (cs != got) return false;
  *star = 0;
  *payload = line + 1;
  return true;
}

void handleLine(char *line) {
  char *pl;
  if (!checkLine(line, &pl)) { badLines++; return; }
  char *tok[8]; int nt = 0; char *save = NULL;
  for (char *t = strtok_r(pl, ",", &save); t && nt < 8; t = strtok_r(NULL, ",", &save)) tok[nt++] = t;
  if (nt < 2) { badLines++; return; }
  char type = tok[0][0];
  uint32_t seq = strtoul(tok[1], NULL, 10);
  char out[96];

  switch (type) {
    case 'V':
      if (nt < 4) { badLines++; return; }
      cmdV = constrain(strtof(tok[2], NULL), -P.v_wheel, P.v_wheel);
      cmdW = constrain(strtof(tok[3], NULL), -4.0f, 4.0f);
      break;
    case 'M': {
      if (nt < 3) { badLines++; return; }
      int m = atoi(tok[2]);
      if (m < 0 || m > 2) { badLines++; return; }
      if (m != mode) { mode = m; resetControl(); rawL = rawR = 0; cmdV = cmdW = 0; }
      snprintf(out, sizeof(out), "A,%lu,MODE,%d", (unsigned long)seq, mode); sendLine(out);
      break;
    }
    case 'W':
      if (nt < 4) { badLines++; return; }
      rawL = constrain(strtof(tok[2], NULL), -255.0f, 255.0f);
      rawR = constrain(strtof(tok[3], NULL), -255.0f, 255.0f);
      break;
    case 'S': {
      if (nt < 4) { badLines++; return; }
      bool found = false;
      for (int i = 0; i < N_PARAMS; i++) {
        if (strcmp(tok[2], PTABLE[i].name) == 0) {
          *PTABLE[i].ptr = strtof(tok[3], NULL);
          if (PTABLE[i].ptr == &P.max_duty) P.max_duty = constrain(P.max_duty, 0.0f, 255.0f);
          snprintf(out, sizeof(out), "A,%lu,%s,%.4f", (unsigned long)seq, PTABLE[i].name, *PTABLE[i].ptr);
          sendLine(out);
          found = true;
          break;
        }
      }
      if (!found) { snprintf(out, sizeof(out), "E,%lu,unknown %s", (unsigned long)seq, tok[2]); sendLine(out); }
      break;
    }
    case 'Q':
      for (int i = 0; i < N_PARAMS; i++) {
        snprintf(out, sizeof(out), "P,%s,%.4f", PTABLE[i].name, *PTABLE[i].ptr); sendLine(out);
      }
      break;
    case 'Z':
      portENTER_CRITICAL(&encMux); encL.count = 0; encR.count = 0; portEXIT_CRITICAL(&encMux);
      break;
    case 'L':
      if (nt >= 3) statusPattern = constrain(atoi(tok[2]), 0, 3);
      if (nt >= 4) syncLed = atoi(tok[3]) ? 1 : 0;
      break;
    default:
      badLines++;
      return;
  }
  lastSeq = seq;
  lastCmdMs = millis();
  everCmd = true;
}

char rxBuf[128];
size_t rxLen = 0;
void pollSerial() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (rxLen) { rxBuf[rxLen] = 0; handleLine(rxBuf); rxLen = 0; }
    } else if (rxLen < sizeof(rxBuf) - 1) {
      rxBuf[rxLen++] = c;
    } else {
      rxLen = 0;                 // overlong line: drop it
      badLines++;
    }
  }
}

void sendTelemetry() {
  int32_t cl, cr;
#if HAS_ENCODERS
  portENTER_CRITICAL(&encMux); cl = encL.count; cr = encR.count; portEXIT_CRITICAL(&encMux);
  float sl = wheelTravel(encL, wL.meas) * 1000.0f;
  float sr = wheelTravel(encR, wR.meas) * 1000.0f;
#else
  cl = (int32_t)(travelL / metersPerCount()); cr = (int32_t)(travelR / metersPerCount());
  float sl = travelL * 1000.0f, sr = travelR * 1000.0f;
#endif
  char out[220];
  snprintf(out, sizeof(out), "T,%lu,%lu,%d,%u,%ld,%ld,%.1f,%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%.2f,%d,%d",
           (unsigned long)millis(), (unsigned long)lastSeq, mode, (unsigned)flags,
           (long)cl, (long)cr, sl, sr, wL.meas, wR.meas,
           usValid[0] ? usDist[0] : -1.0f, usValid[1] ? usDist[1] : -1.0f, usValid[2] ? usDist[2] : -1.0f,
           irFront ? 1 : 0, (irRearL ? 1 : 0) | (irRearR ? 2 : 0), battV, (int)wL.duty, (int)wR.duty);
  sendLine(out);
}

// ---------------- Setup and loop ----------------
uint32_t tCtrl, tUs, tTel, tBatt;

void setup() {
  // Motor driver first, so the wheels are held still as early as possible.
  pinMode(PIN_IN1, OUTPUT); pinMode(PIN_IN2, OUTPUT);
  pinMode(PIN_IN3, OUTPUT); pinMode(PIN_IN4, OUTPUT);
  digitalWrite(PIN_IN1, LOW); digitalWrite(PIN_IN2, LOW);
  digitalWrite(PIN_IN3, LOW); digitalWrite(PIN_IN4, LOW);
  PWM_ATTACH(PIN_L_EN, PWM_CH_L);
  PWM_ATTACH(PIN_R_EN, PWM_CH_R);
  PWM_WRITE(PIN_L_EN, PWM_CH_L, 0);
  PWM_WRITE(PIN_R_EN, PWM_CH_R, 0);

  Serial.setTxBufferSize(512);
  Serial.begin(115200);

#if HAS_ENCODERS
  pinMode(PIN_ENC_L, INPUT_PULLUP);
  pinMode(PIN_ENC_R, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_L), isrEncL, RISING);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_R), isrEncR, RISING);
#endif

  usCount = 0;
  for (int i = 0; i < US_N; i++) {
    if (TRIG_PIN[i] < 0 || ECHO_PIN[i] < 0) continue;
    pinMode(TRIG_PIN[i], OUTPUT); digitalWrite(TRIG_PIN[i], LOW);
    pinMode(ECHO_PIN[i], INPUT);
    usList[usCount++] = i;
  }
#if PIN_ECHO_L >= 0 && PIN_TRIG_L >= 0
  attachInterrupt(digitalPinToInterrupt(PIN_ECHO_L), isrEchoL, CHANGE);
#endif
#if PIN_ECHO_F >= 0 && PIN_TRIG_F >= 0
  attachInterrupt(digitalPinToInterrupt(PIN_ECHO_F), isrEchoF, CHANGE);
#endif
#if PIN_ECHO_R >= 0 && PIN_TRIG_R >= 0
  attachInterrupt(digitalPinToInterrupt(PIN_ECHO_R), isrEchoR, CHANGE);
#endif

  // the IR modules drive the line themselves
  if (PIN_IR_FRONT >= 0) pinMode(PIN_IR_FRONT, INPUT);
  if (PIN_IR_REAR_L >= 0) pinMode(PIN_IR_REAR_L, INPUT);
  if (PIN_IR_REAR_R >= 0) pinMode(PIN_IR_REAR_R, INPUT);
  if (PIN_BATT >= 0) pinMode(PIN_BATT, INPUT);

  pinMode(PIN_LED_STATUS, OUTPUT);
#if PIN_LED_SYNC >= 0
  pinMode(PIN_LED_SYNC, OUTPUT);
#endif

  uint32_t now = micros();
  tCtrl = tUs = tTel = tBatt = now;
  sendLine("I,esp32_follower,4");
}

void loop() {
  pollSerial();
  uint32_t now = micros();
  if (now - tCtrl >= 1000000UL / CONTROL_HZ) {
    float dt = (now - tCtrl) * 1e-6f;
    tCtrl = now;
    controlStep(min(dt, 0.1f));
  }
  if (now - tUs >= usPeriodUs()) { tUs = now; ultrasonicStep(); }
  if (now - tTel >= 1000000UL / TELEM_HZ) { tTel = now; sendTelemetry(); }
  if (now - tBatt >= 100000UL) { tBatt = now; batteryStep(); }
  ledStep();
}
