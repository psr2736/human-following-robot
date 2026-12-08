#!/usr/bin/env bash
# Train everything the robot needs to recognise the person it follows.
#
#   dataset/me/            photos of the person to follow, whole body (150 or more)
#   dataset/others/        photos of other people, whole body (downloaded if empty)
#   dataset/faces_me/      close-ups of the person's face (optional: body photos
#                          with a clear face are used too)
#   dataset/faces_others/  close-ups of other people's faces
#
# Usage:   bash train_all.sh          (safe to re-run after adding photos)
set -e
cd "$(dirname "$0")"
n() { ls "$1" 2>/dev/null | wc -l; }
echo "photos: person to follow $(n dataset/me), others $(n dataset/others), " \
     "their face $(n dataset/faces_me), other faces $(n dataset/faces_others)"
[ "$(n dataset/me)" -gt 0 ] || { echo "STOP: put photos of the person in dataset/me/ (or run capture_dataset.py)"; exit 1; }
if [ "$(n dataset/others)" -lt 20 ]; then
  echo "downloading photos of other people (Penn-Fudan pedestrians, 51 MB)..."
  (cd dataset/others && wget -c -q --show-progress https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip \
     && unzip -j -o -q PennFudanPed.zip "PennFudanPed/PNGImages/*" -d . && rm PennFudanPed.zip)
fi
echo; echo "==== 1/3 cutting people out of the photos"
python3 prepare_dataset.py
echo; echo "==== 2/3 body model: is it this person?"
python3 train_identity.py
echo; echo "==== 3/3 face check (used when locking on)"
if python3 train_face.py; then
  if [ "$(n dataset/faces_others)" -gt 0 ]; then
    echo "other people's faces accepted as the person (should be 0):"
    python3 tools/test_face.py --source folder:dataset/faces_others | tail -1
  fi
else
  echo "(face check not trained: it stays off until it is)"
fi
echo; echo "Done. Trained models:"; ls models
