#!/usr/bin/env bash
set -euo pipefail

# MediaPipe depends on the GUI-enabled OpenCV wheel, which needs libGL.so.1.
# WatchLine never opens a native window, so on a headless Linux host replace
# that wheel with the equivalent headless build after the normal install.

python -m pip install --no-cache-dir -r requirements.txt

# Remove every OpenCV wheel variant first. A plain uninstall can delete shared
# cv2 files, so the headless wheel is then force-reinstalled and verified.
python -m pip uninstall -y \
  opencv-contrib-python \
  opencv-contrib-python-headless \
  opencv-python \
  opencv-python-headless
python -m pip install --no-cache-dir --force-reinstall --no-deps \
  opencv-contrib-python-headless==4.10.0.84

python - <<'PY'
import cv2
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision  # noqa: F401

build = cv2.getBuildInformation()
if "GUI:                           NONE" not in build and "GUI: NONE" not in build:
    raise RuntimeError("OpenCV did not load a headless build")
print("Headless OpenCV and MediaPipe Tasks are ready.")
PY
