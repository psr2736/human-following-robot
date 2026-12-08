#!/usr/bin/env bash
# One-time setup on the Raspberry Pi 5 (Raspberry Pi OS Bookworm 64-bit).
#   bash setup_pi.sh
set -e
cd "$(dirname "$0")"

sudo apt update
sudo apt install -y python3-picamera2 python3-opencv python3-numpy python3-yaml python3-serial python3-pip
sudo usermod -aG dialout "$USER"     # serial port access (takes effect after re-login)

# ONNX Runtime runs YOLOv8n and the "is it me?" embedder on the CPU (no PyTorch needed).
# --user keeps it out of the system packages.
python3 -m pip install --user --break-system-packages onnxruntime

echo "Camera check:"
rpicam-hello --list-cameras || echo "No camera found: check the 22-pin cable and its orientation."
python3 -c "import onnxruntime; print('onnxruntime', onnxruntime.__version__, 'OK')"

echo "Done. Log out and back in once so the serial permission applies."
echo "Then check the detector's speed:  cd person_ml && python3 benchmark.py"
