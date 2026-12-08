# Human-following robot: follows one specific person

A Raspberry Pi 5 with the Camera Module 3 Wide recognises **one particular
person** - the one its models were trained on - among everybody in view,
tracks them with a Kalman filter, and steers a two-wheeled robot after them.
An ESP32 drives the motors through an L298N, measures the wheels with slot
encoders, and watches a front ultrasonic and two IR sensors. Nobody has to
wear a particular colour: recognition comes from machine-learning models.

```
camera ──► YOLOv8n ──► "is it this person?" ──► bearing + distance ──► Kalman filter ──► behaviour ──► ESP32
640x360    every        body model; face        camera geometry        + wheel odometry     + follow     L298N, encoders,
10 fps     person       check at lock-on        (head row, tilt)       + front ultrasonic   law          obstacle stop
```

## Recognising the person

1. **Find everybody.** YOLOv8n (Ultralytics, "nano": 3.2 M parameters, COCO
   class "person"), exported to ONNX at 320x192 and run by ONNX Runtime on the
   Pi's CPU, boxes every person in each frame.
2. **"Is it this person?" (body model).** Each box becomes 1,280 numbers
   describing how the person looks (a pretrained YOLOv8n-cls network), and a
   small classifier trained on photos of the person scores it from 0 to 1. A
   score of at least the threshold training chose (about 0.83) is needed to
   **pick** the person; once the robot is following, about 0.25 is enough to
   **keep** them, because the Kalman filter's gate does the rest.
3. **Face check at lock-on.** Before the robot starts following, the person's
   face must be recognised (YuNet face detector + a MobileFaceNet recogniser,
   compared with the face photos it was trained on). While following, the
   robot sees the person's back, so this is used only to lock on.
4. **Bearing and distance** of each person come from the camera geometry:
   the box's column gives the bearing, and where the head sits in the picture
   (with the camera's height and tilt) gives the distance.

## How the robot tracks the target

The tracking model is the Kalman filter from the maths doc. Its state is the person's
**bearing, bearing rate, distance and range rate**, in Chatfield's linear growth
form, and it runs on every camera frame:

1. **Predict.** The prediction uses the person's own motion (constant velocity, with
   random acceleration) **plus the robot's own motion**, measured by the wheel
   encoders on the ESP32: distance driven and heading change since the last
   frame.
2. **Update with the camera.** The camera gives the person's bearing and distance (or
   the bearing only, when their box is cut off at top and bottom). Boxes too far
   from the prediction fail a 99 % chi-square gate and are ignored.
3. **Update with the front ultrasonic.** When the filter puts the person within 12 deg
   of straight ahead, the ultrasonic reading taken at the same moment is used as
   a second, more precise distance. Readings that don't fit (a chair in the
   beam, an echo) fail the gate. In simulation this cut the distance error from
   about 6 cm to about 2 cm.
4. **Predict to now.** Control uses the estimate predicted to the present with
   the latest odometry, which removes the camera's delay.

The behaviour states and the follow law turn that estimate into a speed and a
turn rate. The ESP32 turns those into wheel speeds and holds them with its own
speed loop, using the encoders.

| ESP32 feedback | What the Pi does with it |
|---|---|
| wheel travel (encoders) | the filter's prediction: the robot's own motion |
| measured wheel speeds | the follow law: the turn that cancels the robot's own driving uses the real speed, not the commanded one |
| front ultrasonic | second distance sensor in the filter; the ESP32's own obstacle stop |
| front / rear IR | the ESP32 stops forward / reverse motion itself; shown in the window |
| obstacle-stop flag | the robot holds at zero until it clears |
| battery voltage | warning, stop, and safe shutdown below the set voltages |
| restart counter | settings are re-sent if the ESP32 resets |

The `ultrasonic:` section of `config.yaml` tunes the fusion (`fuse: false` turns
it off). The log in `pi_follower/logs/` records each reading and whether it was
used (`us_d`, `us_used`).

## Lock-on and following

| State | What it means | Window |
|---|---|---|
| IDLE | waiting; picks the person (best score, anywhere in view) in 5 of 6 frames | blue |
| ACQUIRE | tracking the picked person, not moving; waits for the face check and `g` | cyan |
| FOLLOW | following | green |
| COAST | person not seen for 0.5 s: keeps going on the prediction at half speed | yellow |
| SEARCH | not seen for 1.5 s: turns towards where they were; re-finds them by their face (one frame) or body score (2 of 3 frames) | magenta |
| LOST | nothing for 5 s: stops, but keeps looking; when it recognises the person again (face or body) it follows again. `r` starts over | red |

Keys (in the window, or the letter + Enter in the terminal): `g` start
following, `f` start without the face check, `s` stop, `r` re-select after LOST,
`b` the ESP32's ultrasonic-only follower (a baseline for comparison), `q` quit.
The robot keeps 1.4 m: closer than about 0.7 m the camera sees only the chest.

## Pins (ESP32)

| GPIO | Part |
|---|---|
| 5 / 18 / 19 | L298N ENA / IN1 / IN2: channel A = RIGHT wheel (forward: IN2 HIGH, IN1 LOW) |
| 23 / 21 / 22 | L298N ENB / IN3 / IN4: channel B = LEFT wheel (forward: IN3 HIGH, IN4 LOW) |
| 13 / 32 | left ultrasonic (+30 deg) Trig / Echo |
| 27 / 14 | centre ultrasonic Trig / Echo |
| 33 / 25 | right ultrasonic (-30 deg) Trig / Echo |
| 17 / 16 | left / right rear IR OUT (no front IR) |
| 2 | on-board LED: status |

Each ultrasonic Echo goes through a 1k/2k divider (or the level converter).
**No wheel encoders and no
battery sense are fitted**: the firmware then drives the motors on feed-forward
alone (`FFO` + `FFG` x speed, no speed loop), estimates wheel travel from the
commanded speed, and skips the low-battery stop. If you fit them, set
`PIN_ENC_L` / `PIN_ENC_R` / `PIN_BATT` in `esp32_follower/firmware.cpp`.

## Setting up

1. **Bench test** (`motor_sensor_test`): wheels in the air, Serial Monitor at
   115200 with "Newline", type `t`.
2. **Flash the firmware** (`esp32_follower`). This board needs **Flash Mode DIO**
   (with the default QIO it crashes at start-up). From the Pi:
   ```
   export PATH=$HOME/.local/bin:$PATH
   URL=https://espressif.github.io/arduino-esp32/package_esp32_index.json
   arduino-cli compile --upload -p /dev/ttyUSB0 --fqbn esp32:esp32:esp32:FlashMode=dio --additional-urls $URL esp32_follower
   ```
   (use `motor_sensor_test` instead of `esp32_follower` for step 1).
3. **Pi software:** `bash pi_follower/setup_pi.sh`, log out and in, then
   `cd pi_follower/person_ml && python3 benchmark.py` - it should say OK (10 fps).
4. **Motor check** (wheels off the ground): `python3 tools/test_link.py --spin 120 3`
   drives both wheels forward at duty 120 for 3 s. A wheel turning backwards:
   set `MOTOR_L_INVERT` / `MOTOR_R_INVERT` to true in firmware.cpp and flash again.
   Without encoders, `ff_calib.py` and `drive_test.py` cannot measure anything;
   set the feed-forward by hand instead: on the floor, run `--spin 120 3`, measure
   how far it went (d metres), and set `FFG = (120 - FFO) / (d / 3)` under `esp32:`
   in config.yaml (FFO is the duty at which the wheels just start to turn, about 60).
5. **Camera geometry** (below), checked with `python3 robot_follower.py --dry-run`.

Turn the motor switch on only after the ESP32 is running. `s` stops the robot
at any time; the motor switch is the hard stop.

### Camera geometry

Distance comes from where your head sits in the picture, so it is only right if
`pi_follower/person_ml/config.py` matches the robot:

* `CAM_HEIGHT_M`: lens height above the floor (default 0.20 m),
* `CAM_TILT_DEG`: how far the camera points above horizontal (default 25 deg),
* `USER_HEIGHT_M`: your height (default 1.75 m),
* `CAM_HFOV_DEG = 102`: the Camera Module 3 Wide in its full-field-of-view mode.

Check it with `python3 robot_follower.py --dry-run` (the motors get zero): each
person's box shows its distance. Stand at taped distances of 1, 1.5 and 2 m. If
the numbers read consistently high or low, adjust the height or tilt.

## Training the models

Photos go in `pi_follower/person_ml/dataset/`:

| Folder | What |
|---|---|
| `me/` | the person to follow, whole body: 150+ photos, mostly from behind, 1-4 m, in the clothes they will wear. `python3 capture_dataset.py` takes them with the robot's own camera (best); phone photos help too |
| `others/` | other people, whole body (downloaded automatically if empty; add lab-mates) |
| `faces_me/` | close-ups of the person's face (optional: body photos with a clear face are used too) |
| `faces_others/` | close-ups of other people's faces (face-only photos go here, not in `others/`) |

Then one command trains everything, with progress bars:

```
cd pi_follower/person_ml
bash train_all.sh
```

Good results: the body model recognises the person in at least 95 % of the
held-back photos and accepts at most 3 % of strangers; the face check accepts
none of the other faces. Re-run it after adding photos; the face step only
processes new ones. `perception_node.py --show --no-udp` and
`tools/test_face.py` try each model on its own with the camera.

### Face check at lock-on

With `face_check: require` under `ml:` in config.yaml (the default) and a trained
face model, `g` only starts following once your face has been recognised:

1. When the robot is waiting (IDLE or ACQUIRE), crouch about 1 m in front of it
   and look at the camera for a second. It needs 3 matching frames; a green
   box round your face and "face: recognised" at the bottom of the window
   show it worked.
2. Stand up, wait for ACQUIRE, and press `g` within 10 s.

`f` starts following without the face check. Someone else standing in front
gets a red face box, and `g` is refused for them.

**Why only at lock-on:** while following, the robot sees your back. Beyond
about 1.5 m a face is too few pixels wide, and from 20 cm off the floor a
standing person's face is seen from far below - hence the crouch. Following
itself uses the body model.

**Training** (in `pi_follower/person_ml`, takes under a minute):

* `dataset/faces_me/`: close-ups of your face. Selfies are fine; 20 or more, in
  different light, some at the robot's angle. Body photos in `dataset/me/`
  with your face visible are used too.
* `dataset/faces_others/`: close-ups of other people. **Face-only photos of
  lab-mates go here, not in `dataset/others/`**: the body model needs whole
  people, and a head-and-shoulders crop teaches it nothing useful.

```
python3 train_face.py                                      # prints how well it separates you
python3 tools/test_face.py --source folder:dataset/faces_others    # all should say "other"
python3 tools/test_face.py                                 # live: green box = you
```

Until `models/face_ref.npz` exists the face check is off by itself, and
`face_check: off` switches it off for good.

## Running

```
cd pi_follower
python3 robot_follower.py --dry-run       # everything runs, the motors get zero
python3 robot_follower.py                 # follows
python3 robot_follower.py --camera-only   # no ESP32 plugged in: practise the lock-on
```

The window shows each person's box (green = followed, white = could be the
person, red = not them) with its score and distance, the filter's estimate, the
state, the wheel speeds and the sensors; `-> filter` marks an ultrasonic reading
being used. Every run is logged to `pi_follower/logs/` (CSV, one row per control
step). Add `--web 8080` to watch from a laptop's browser.

### Camera only (no ESP32)

```
python3 pi_follower/robot_follower.py --camera-only
```

The real Pi camera, the body model, the face check and the behaviour states,
with a stand-in for the ESP32: nothing has to be plugged in and nothing
moves. The window shows the whole lock-on - IDLE, ACQUIRE, face recognised,
`g`, FOLLOW - and the speed and turn the robot would drive with.

## Without hardware

```
pip install numpy opencv-python pyyaml onnxruntime
python3 pi_follower/robot_follower.py --sim --auto-confirm --duration 22
cd pi_follower/person_ml && python3 -m pytest tests -q && python3 tests/smoke_test.py
```

`--sim` simulates the robot, its sensors and a person walking about; YOLO cannot
find a person in a drawn picture, so the simulated person's position goes in as
the detection, and everything after it is the real code. The smoke test runs
the real detector and body model on sample photos.

## Files

```
motor_sensor_test/       bench test: motors, front ultrasonic, front/rear IR
esp32_follower/          ESP32 firmware (firmware.cpp): wheel speed loop, sensors, obstacle stop
pi_follower/
  robot_follower.py      the program: window / browser view, keys, logging, drives the robot
  config.yaml            robot, filter, ultrasonic, control and ESP32 settings
  detectors.py           person_ml -> one detection per person (bearing, distance, scores)
  tracker.py             Kalman filter: camera + ultrasonic updates, wheel odometry
  behaviour.py           IDLE ... LOST, gating, lock-on, follow law
  camera.py              Picamera2, full field of view, timestamps
  esp32_link.py          serial protocol, telemetry, odometry
  sim.py                 simulated robot, camera and ESP32 (--sim, --camera-only)
  setup_pi.sh            one-time Pi setup
  tools/                 test_link.py, ff_calib.py, drive_test.py
  person_ml/             recognition: detector, body model, face check, training
    config.py            camera mode, field of view, camera height and tilt, person's height
    train_all.sh         trains everything from dataset/
    models/              YOLOv8n, embedder, face models (+ trained identity.npz, face_ref.npz)
```

## Licences

YOLOv8n and the Ultralytics export: AGPL-3.0 (fine for coursework; publishing
the project means publishing its source under the AGPL too). YuNet face
detector: MIT. InsightFace `w600k_mbf` face recogniser: non-commercial research
use only.
