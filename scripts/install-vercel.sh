#!/usr/bin/env bash
set -euo pipefail

# Install the repository's pinned application dependencies.
python -m pip install --upgrade pip
python -m pip install --no-cache-dir -r requirements.txt

# MediaPipe declares the GUI-enabled OpenCV wheel as a dependency. Vercel's
# serverless Linux runtime does not provide libGL, and WatchLine never opens
# native OpenCV windows. Replace it with the equivalent contrib/headless wheel.
python -m pip uninstall -y opencv-contrib-python
python -m pip install --no-cache-dir --no-deps opencv-contrib-python-headless==4.10.0.84

# Fail the build if the runtime selected the wrong wheel or the Tasks API cannot
# be imported. Do not read or print any environment variables or credentials.
python - <<'PY'
import cv2
import mediapipe
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

build = cv2.getBuildInformation()
if "GUI:                           NONE" not in build and "GUI: NONE" not in build:
    raise RuntimeError("OpenCV did not load a headless build")

print("OpenCV headless import and MediaPipe Tasks imports succeeded.")
PY
