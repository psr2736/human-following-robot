// =====================================================================
//  Motor + sensor bench test for the ESP32 (person-following robot pin map)
//  Board: "ESP32 Dev Module". Serial Monitor: 115200 baud, "Newline".
//
//  Type a letter and press Enter:
//    f forward   b backward   l spin left   r spin right   s stop
//    1 left wheel only        2 right wheel only
//    + faster    - slower     t automatic wheel test (wheels in the air)
//    o obstacle stop on/off   h help
//  Every move stops by itself after 2 s. Forward moves stop for an obstacle
//  (any of the three front ultrasonics under 25 cm); backward moves stop if
//  either rear IR sees something. Turn the motor switch on only after the help
//  text appears: GPIO 5 (ENA) is not driven while the ESP32 boots.
// =====================================================================
#include <Arduino.h>

// ---------------- L298N (your wiring) ----------------
const int ENA = 5;    // PWM, channel A = RIGHT wheel  (ENA jumper removed)
const int IN1 = 18;
const int IN2 = 19;
const int IN3 = 21;
const int IN4 = 22;
const int ENB = 23;   // PWM, channel B = LEFT wheel   (ENB jumper removed)

// Directions as on this robot (from the team's working motor sketch):
//   forward : IN1 LOW,  IN2 HIGH  (right)   IN3 HIGH, IN4 LOW  (left)
//   backward: IN1 HIGH, IN2 LOW   (right)   IN3 LOW,  IN4 HIGH (left)
//   left    : right wheel forward, left wheel backward
//   right   : left wheel forward, right wheel backward
// So the left wheel is channel B with IN3 as its "forward" pin, and the
// right wheel is channel A with IN2 as its "forward" pin.
const int L_EN = ENB, L_FWD = IN3, L_REV = IN4, L_CH = 1;
const int R_EN = ENA, R_FWD = IN2, R_REV = IN1, R_CH = 0;

// ---------------- Sensors ----------------
// Three HC-SR04 across the front: Trig straight from the ESP32, each Echo
// through the level converter (or a 1k/2k divider). Left Echo on GPIO 32.
const int US_N = 3;
const int US_TRIG[US_N] = {13, 27, 33};
const int US_ECHO[US_N] = {32, 14, 25};
const char *US_NAME[US_N] = {"L", "F", "R"};
// Two IR modules at the back (no front IR), module output LOW = obstacle
const int IR_REAR_L = 17;
const int IR_REAR_R = 16;

// ---------------- Settings ----------------
const int PWM_FREQ = 1000;          // Hz; the L298N switches slowly, keep it low
const int PWM_BITS = 8;             // duty 0-255
const int MAX_DUTY = 200;           // cap so BO motors are not over-driven on 3S
const int DUTY_STEP = 20;
const unsigned long MOVE_MS = 2000; // every move stops by itself after this
const float STOP_CM = 25.0;         // forward moves stop if the front reads closer

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  #define PWM_ATTACH(pin, ch)      ledcAttach((pin), PWM_FREQ, PWM_BITS)
  #define PWM_WRITE(pin, ch, duty) ledcWrite((pin), (duty))
#else
  #define PWM_ATTACH(pin, ch)      do { ledcSetup((ch), PWM_FREQ, PWM_BITS); ledcAttachPin((pin), (ch)); } while (0)
  #define PWM_WRITE(pin, ch, duty) ledcWrite((ch), (duty))
#endif

int duty = 140;
bool obstacleStop = true;
int leftCmd = 0, rightCmd = 0;      // -1 backward, 0 stop, +1 forward
const char *moveName = "STOP";
unsigned long moveStart = 0;
unsigned long lastCheck = 0, lastPrint = 0;
float usCm[US_N] = {-1};
bool irFront = false, irRear = false;

// ---------------- L298N ----------------
// One wheel: EN = speed (PWM); fwd/rev = its forward and reverse direction pins.
//   forward: fwd HIGH, rev LOW    backward: fwd LOW, rev HIGH    stop: both LOW
void motor(int en, int ch, int fwd, int rev, int dir) {
  if (dir > 0)      { digitalWrite(fwd, HIGH); digitalWrite(rev, LOW); }
  else if (dir < 0) { digitalWrite(fwd, LOW);  digitalWrite(rev, HIGH); }
  else              { digitalWrite(fwd, LOW);  digitalWrite(rev, LOW); }
  PWM_WRITE(en, ch, dir == 0 ? 0 : min(duty, MAX_DUTY));
}

void drive(int left, int right, const char *name) {
  leftCmd = left;
  rightCmd = right;
  moveName = name;
  moveStart = millis();
  motor(L_EN, L_CH, L_FWD, L_REV, left);
  motor(R_EN, R_CH, R_FWD, R_REV, right);
}

void stopMotors(const char *why) {
  bool wasMoving = leftCmd != 0 || rightCmd != 0;
  drive(0, 0, "STOP");
  if (wasMoving && why) { Serial.print("Stopped: "); Serial.println(why); }
}

// ---------------- Sensors ----------------
float readUltrasonicCm(int i) {
  digitalWrite(US_TRIG[i], LOW);
  delayMicroseconds(2);
  digitalWrite(US_TRIG[i], HIGH);
  delayMicroseconds(10);
  digitalWrite(US_TRIG[i], LOW);
  unsigned long us = pulseIn(US_ECHO[i], HIGH, 25000UL);   // 25 ms = about 4 m
  if (us == 0) return -1;                                  // nothing in range
  return us / 58.0f;
}

// One sensor at a time, with a pause so the next one does not hear old echoes.
void readSensors() {
  for (int i = 0; i < US_N; i++) {
    usCm[i] = readUltrasonicCm(i);
    delay(5);
  }
  irFront = false;                                       // no front IR on this robot
  irRear = digitalRead(IR_REAR_L) == LOW || digitalRead(IR_REAR_R) == LOW;
}

bool closer(int i, float cm) { return usCm[i] > 0 && usCm[i] < cm; }

bool obstacleAhead() {
  return closer(0, STOP_CM) || closer(1, STOP_CM) || closer(2, STOP_CM) || irFront;
}

void printStatus() {
  Serial.print("Ultrasonic");
  for (int i = 0; i < US_N; i++) {
    Serial.print(" "); Serial.print(US_NAME[i]); Serial.print(": ");
    if (usCm[i] < 0) Serial.print("  --   ");
    else { Serial.print(usCm[i], 1); Serial.print(" cm"); }
  }
  Serial.print(" | IR rear (either): ");
  Serial.print(irRear ? "OBSTACLE" : "clear   ");
  Serial.print(" | motors: ");
  Serial.print(moveName);
  Serial.print(", duty ");
  Serial.println(duty);
}

void printHelp() {
  Serial.println();
  Serial.println("L298N + sensor test. Type a letter and press Enter:");
  Serial.println("  f forward  b backward  l spin left  r spin right  s stop");
  Serial.println("  1 left wheel only  2 right wheel only");
  Serial.println("  + faster  - slower  t wheel test (wheels in the air)");
  Serial.println("  o obstacle stop on/off  h help");
  Serial.print("Each move stops after "); Serial.print(MOVE_MS / 1000.0, 1);
  Serial.print(" s. Obstacle stop is "); Serial.println(obstacleStop ? "ON." : "OFF.");
}

// Runs one step of the wheel test; any key aborts. Returns false if aborted.
bool testStep(int left, int right, const char *name, const char *check) {
  Serial.print("  "); Serial.print(name); Serial.print(": "); Serial.println(check);
  drive(left, right, name);
  unsigned long t0 = millis();
  while (millis() - t0 < 1500) {
    if (Serial.available()) { stopMotors("test aborted"); while (Serial.available()) Serial.read(); return false; }
    delay(10);
  }
  stopMotors(nullptr);
  delay(700);
  return true;
}

void wheelTest() {
  Serial.println("Wheel test - robot on a box, wheels in the air. Press any key to abort.");
  if (!testStep(1, 0, "LEFT FWD", "left wheel turns forward")) return;
  if (!testStep(-1, 0, "LEFT BACK", "left wheel turns backward")) return;
  if (!testStep(0, 1, "RIGHT FWD", "right wheel turns forward")) return;
  if (!testStep(0, -1, "RIGHT BACK", "right wheel turns backward")) return;
  if (!testStep(1, 1, "BOTH FWD", "both forward, same speed")) return;
  Serial.println("Done. A wheel going the wrong way: swap its fwd/rev pins (L_FWD/L_REV or R_FWD/R_REV).");
  Serial.println("A wheel not moving: check its EN pin wire, its IN pins and the motor switch.");
}

void handleCommand(char c) {
  switch (c) {
    case 'f':
      readSensors();
      if (obstacleStop && obstacleAhead()) { Serial.println("Obstacle ahead: not moving forward."); break; }
      drive(1, 1, "FORWARD"); break;
    case 'b':
      readSensors();
      if (obstacleStop && irRear) { Serial.println("Something behind: not moving backward."); break; }
      drive(-1, -1, "BACKWARD"); break;
    case 'l': drive(-1, 1, "SPIN LEFT"); break;
    case 'r': drive(1, -1, "SPIN RIGHT"); break;
    case '1': drive(1, 0, "LEFT ONLY"); break;
    case '2': drive(0, 1, "RIGHT ONLY"); break;
    case 's': stopMotors("stop command"); break;
    case '+': duty = min(duty + DUTY_STEP, MAX_DUTY); Serial.print("Duty "); Serial.println(duty); break;
    case '-': duty = max(duty - DUTY_STEP, 0);        Serial.print("Duty "); Serial.println(duty); break;
    case 't': wheelTest(); break;
    case 'o':
      obstacleStop = !obstacleStop;
      Serial.print("Obstacle stop "); Serial.println(obstacleStop ? "ON" : "OFF");
      break;
    case 'h': printHelp(); break;
    default: return;
  }
  if (leftCmd != 0 || rightCmd != 0) {      // apply a changed duty to a running move
    motor(L_EN, L_CH, L_FWD, L_REV, leftCmd);
    motor(R_EN, R_CH, R_FWD, R_REV, rightCmd);
  }
}

// ---------------- Setup and loop ----------------
void setup() {
  // Direction pins LOW and PWM at 0 first, so the motors stay still.
  pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT);
  digitalWrite(IN1, LOW); digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW); digitalWrite(IN4, LOW);
  PWM_ATTACH(R_EN, R_CH);
  PWM_ATTACH(L_EN, L_CH);
  PWM_WRITE(R_EN, R_CH, 0);
  PWM_WRITE(L_EN, L_CH, 0);

  for (int i = 0; i < US_N; i++) {
    pinMode(US_TRIG[i], OUTPUT);
    digitalWrite(US_TRIG[i], LOW);
    pinMode(US_ECHO[i], INPUT);
  }
  pinMode(IR_REAR_L, INPUT);     // the IR modules drive the line themselves
  pinMode(IR_REAR_R, INPUT);

  Serial.begin(115200);
  delay(300);
  printHelp();
}

void loop() {
  while (Serial.available()) {
    char c = (char)tolower(Serial.read());
    if (c != '\n' && c != '\r' && c != ' ') handleCommand(c);
  }

  unsigned long now = millis();
  if (now - lastCheck >= 100) {               // safety checks at 10 Hz
    lastCheck = now;
    readSensors();
    bool movingForward = leftCmd > 0 && rightCmd > 0;
    bool movingBackward = leftCmd < 0 && rightCmd < 0;
    if (obstacleStop && movingForward && obstacleAhead()) stopMotors("obstacle ahead");
    if (obstacleStop && movingBackward && irRear) stopMotors("something behind");
    if ((leftCmd != 0 || rightCmd != 0) && now - moveStart > MOVE_MS) stopMotors("time limit");
  }
  if (now - lastPrint >= 400) {               // readings 2.5 times a second
    lastPrint = now;
    printStatus();
  }
}
