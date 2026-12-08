# Person-following perception for the Raspberry Pi 5

> **Inside the robot** (this folder is `pi_follower/person_ml`): the robot program
> `../robot_follower.py` uses `detector.py`, `identity.py`, `geometry.py`, `face.py`
> and `config.py` through `../detectors.py`, and tracks the chosen person with the
> robot's own Kalman filter (`../tracker.py`). `perception_node.py`, `pipeline.py`
> and `tracker.py` here are this package's stand-alone viewer: not needed to drive
> the robot, but `python3 perception_node.py --show --no-udp` is a handy check of
> the body model on its own. On the robot, `../setup_pi.sh` installs what is
> needed; the virtual environment in section 3 is optional.
>
> **Face check at lock-on:** `face.py`, `train_face.py` and `tools/test_face.py`
> add an optional check that the face in front of the robot is the target's before it
> starts following. Close-ups go in `dataset/faces_me/` and
> `dataset/faces_others/`; see SETUP.md at the top of the repo.

The camera program for the follow-me robot: it finds people, decides which one
is **the target**, measures where the target is, and keeps tracking the target between frames.
It runs on the Pi 5 (4 GB) with ONNX Runtime on the CPU, no GPU needed.

```
camera ──► YOLOv8n ──► boxes ──► "is it the ──► range + bearing ──► tracker ──► controller
 10 fps    person       of every   target?"         from box size       Kalman     (UDP, JSON)
           detector     person     embedder +       + camera geometry   filter
                                   classifier
                                   (target's photos)
```

---------------------------------------------------------------------------

## 1. What the camera is used for (double-checked against the simulation)

| Job | How | File |
|---|---|---|
| **Find every person** in view | YOLOv8n, COCO-trained, class "person", 320×192 input | `detector.py` |
| **Tell which one is the target** | image → 1280 numbers (pretrained net), then a classifier trained on the target's photos | `identity.py` |
| **Measure where the target is** | the row of the top of the target's head (and feet, when visible) → distance, with the camera's height and tilt; the box's column → bearing | `geometry.py` |
| **Keep following the target** | Kalman filter + "same place as predicted" gating + several consistent matches before locking on | `tracker.py` |

It is **not** used to see furniture or walls: the 3 ultrasonic and 2 IR sensors do
that. The camera also does not measure depth directly: the distance comes from
where the target's head sits in the picture, so it carries about 6 % error (the same
number the simulation uses).

Camera facts the code relies on (Camera Module 3 Wide, IMX708):

* field of view **102° horizontal × 67° vertical** (the "120°" on the box is the *diagonal*),
* mounted **20 cm** above the floor, tilted **25° upward** → set in `config.py`,
* the code asks for the camera's full-field-of-view 2×2-binned mode and the ISP
  scales it to **640×360** for free, at **10 fps**, with **manual focus**
  (`LENS_POSITION = 0.5` ≈ sharp from 1 m outward, and no focus hunting while moving),
* at the 1.4 m follow distance the lens sees 84–100 % of the target's "hips to head"; closer than
  ~0.7 m it only sees the target's chest, which is why the robot does not stand closer than that,
* the Pi 5 has the small 22-pin camera connector, so a 15→22-pin ribbon is the right fix.

## 2. Why this design (and why 200 photos of only the target are not enough on their own)

* **Detector: no training.** A pretrained YOLOv8n already finds people. Training it on
  200 photos of one person would make it call *every* person the target.
* **"Is it the target?": trained on the target's photos.** A pretrained image network turns a person's
  picture into a list of numbers; pictures of the same person give nearby lists. A tiny
  classifier is trained on the target's photos to say "target" or "not target".
* **A classifier needs examples of "not target".** With photos of the target only, the best it can
  do is "how similar is this to the target's photos?" (one-class mode), which is much weaker.
  So the project also takes **photos of other people** (`dataset/others/`):
  ideally 100+ crops of lab-mates, or the public Penn-Fudan set that
  `prepare_dataset.py --download-others` fetches. `train_identity.py` reports which
  mode it ended up in.
* The 200 photos are stretched into ~1600 by `augment.py` (farther away, blurrier,
  darker, partly out of frame, colour casts) so the classifier does not memorise the
  lighting of one afternoon.

## 3. Set up the Pi 5

Raspberry Pi OS **Bookworm 64-bit**.

```bash
sudo apt update
sudo apt install -y python3-picamera2 python3-opencv --no-install-recommends
python3 -m venv --system-site-packages ~/pf && source ~/pf/bin/activate
pip install numpy onnxruntime
cd person_follow_ml
python tools/check_camera.py          # saves tools/camera_check.jpg - look at it
```

`rpicam-hello --list-cameras` must list `imx708_wide`. The two model files are already in
`models/`; PyTorch and Ultralytics are **not** needed on the Pi.
(To rebuild them on a PC: `pip install ultralytics onnx onnxslim onnxscript` then
`python export_models.py`.)

## 4. Step by step

```bash
# 1. Photos of the TARGET, with the robot's own camera on the floor (about 15 min)
python capture_dataset.py
#    16 guided poses, 200 photos. Half are BACK views because that is what the
#    robot sees while following. Only the TARGET in these photos.

# 2. Photos of OTHER people (any of these)
python prepare_dataset.py --download-others     # public Penn-Fudan set (needs internet)
#    and/or copy photos of other people taken with the same camera into dataset/others/
#    (anybody except the target; several people, front and back views, in the lab)

# 3. Cut the people out of the photos
python prepare_dataset.py
#    prints how many usable crops; aim for 150+ of the target

# 4. Train (about a minute on the Pi)
python train_identity.py
#    prints: target recognised ___ %, strangers wrongly accepted ___ %, AUC ___

# 5. Will it keep up?
python benchmark.py --image dataset/me/back_3m_000.jpg

# 6. Run it
python perception_node.py --show        # window with boxes; q to quit
python perception_node.py               # on the robot: sends UDP to the controller
```

Good numbers from step 4: *target recognised* ≥ 95 % and *strangers wrongly accepted*
≤ 3 %. If strangers are accepted too often, add more photos of other people, or of the
people the target actually works with.

## 5. Will it run on the Pi 5 (4 GB)?

Measured on a 2-core 2.1 GHz x86 server (not on a Pi):

| Step | 1 thread | 2 threads |
|---|---|---|
| detector, 320×192 | 15 ms | 20 ms |
| "is it the target?", 1 person | – | 4 ms |
| "is it the target?", 4 people | 10 ms | 13 ms |
| **whole frame, 4 people** | **25 ms** | **33 ms** |
| memory | 135 MB | |

The Pi 5's cores are slower per thread than that server, so **expect roughly 2×**:
about 40–80 ms per frame, i.e. 12–25 fps against the 10 fps needed. That is a comfortable
margin, but it is an estimate: **run `benchmark.py` on the Pi first**; it prints OK /
BORDERLINE / TOO SLOW. If it is slow:

1. `python benchmark.py --backend ncnn` (needs `pip install ultralytics ncnn`, and
   `python export_models.py --ncnn` once) - NCNN is usually faster on a Pi;
2. lower `MAX_IDENTIFY_PER_FRAME` in `config.py` (identity is per person in view);
3. lower `CAM_FPS` to 5.

Memory is no issue (4 GB, ~150–300 MB used). Give the program 3 cores
(`ORT_THREADS = 3`) and leave one for the controller. A heat-sink fan and a proper 5 V / 5 A
supply matter more than anything else: a Pi 5 that throttles will drop frames.

## 6. How well will "is it the target?" work, and where it breaks

* **It mostly recognises clothes, build and shape.** Same-day following is its job. If the
  target changes jacket, re-run `capture_dataset.py` (or just the `other_outfit` pose) and
  `train_identity.py`. Two people in similar jackets can be confused; the tracker's
  "stay near the prediction" rule and the several-frames-to-lock rule limit the damage.
* **Distance:** the detector is dependable out to ~3–4 m with a 320 px input, rather
  hit-and-miss beyond ~5 m (a person is then under ~45 px tall). The same numbers are in the
  simulation (`YOLO_HALF_PX`...). To see farther, set `DET_INPUT_W/H` to 416×256 or 480×288
  and re-export - at the cost of speed.
* **Close up (< 0.7 m)** the camera only sees part of the target. Keep the follow distance at 1.4 m.
* **Lab lighting:** the augmentation covers brightness/colour changes; photograph the target
  under the brightest and dimmest lights anyway (the capture plan asks for this).
* The accuracy numbers `train_identity.py` prints come from photos it never trained on,
  held back in blocks of consecutive shots, so they are honest for the target's data. Treat
  them as the truth, not anything in this README.

## 7. Files

| File | What it does |
|---|---|
| `config.py` | every setting: camera, sizes, thresholds |
| `camera.py` | Pi camera / webcam / folder / video frame source |
| `detector.py` | YOLOv8n person detector (ONNX or NCNN) |
| `identity.py` | embedder + "is it the target?" classifier |
| `geometry.py` | box → range & bearing; pixel ↔ metres |
| `tracker.py` | Kalman filter, gating, lock-on logic |
| `pipeline.py` | one frame in → target state out |
| `perception_node.py` | stand-alone viewer: detection + identity + this package's tracker |
| `capture_dataset.py` | guided photo session |
| `prepare_dataset.py` | crops people out of the photos |
| `augment.py` | makes the 200 photos behave like 1600 |
| `train_identity.py` | trains and calibrates the classifier |
| `export_models.py` | rebuilds the ONNX files (PC only) |
| `benchmark.py` | speed + memory check, run on the Pi |
| `tools/check_camera.py` | first-run camera check |
| `tests/` | `python -m pytest tests -q` (geometry, tracker) and `python tests/smoke_test.py` (whole chain on sample photos; works in a scratch folder, never touches the real model) |

## 8. Message to the controller

`perception_node.py` (stand-alone use only) sends one JSON per frame by UDP to `127.0.0.1:5005`:

```json
{"t": 12.3, "tracked": true, "x": 2.1, "y": -0.4, "vx": 0.5, "vy": 0.0,
 "since_det": 0.0, "p_me": 0.93, "last_seen": [2.1, -0.4],
 "others": [[3.0, 1.2]], "latency_ms": 71}
```

`x, y` are the target's position in the robot's odometry frame (send `{"x":..,"y":..,"yaw":..}` to the
`--pose-port` UDP port each control step so they are world positions; otherwise they are
relative to where the program started). `p_me` is the probability that the person is the target.
`others` are the other people in view: feed them to
the obstacle logic as "keep clear". `tracked: false` with a `last_seen` means "go there and
search", exactly the behaviour in the simulation.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| Picture is blue/orange tinted | do not convert picamera2's `RGB888` (it is already BGR) - `camera.py` is right; check `tools/check_camera.py` |
| Picture soft | change `LENS_POSITION` (0.3–1.0) in `config.py` |
| Boxes jitter / flicker | normal at 320 px; the tracker smooths them. Fluorescent flicker bands: set the camera's exposure to a multiple of 1/100 s (50 Hz mains) |
| `identity.npz not found` | run `train_identity.py` first |
| "strangers wrongly accepted" high | more photos in `dataset/others/`, then `prepare_dataset.py` + `train_identity.py` again |
| Robot locks on a wrong person | raise `CONFIRM_HITS` or set `P_ACCEPT_OVERRIDE = 0.8` in `config.py` (slower to lock, safer) |
| Never locks on | set `P_ACCEPT_OVERRIDE = 0.5` in `config.py`; check `perception_node.py --show` shows green boxes on the target |
