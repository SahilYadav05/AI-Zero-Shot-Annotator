#!/usr/bin/env bash
# Linux / macOS setup:   bash setup.sh          (add --cuda on Linux with an NVIDIA GPU)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if [ "$(uname)" = "Linux" ] && [ "${1:-}" != "--cuda" ]; then
  # CPU-only PyTorch is much smaller than the default CUDA build.
  .venv/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/python -m pip install -r requirements.txt
# Microphone support needs PortAudio on Linux:  sudo apt install libportaudio2   (macOS: brew install portaudio)
.venv/bin/python voice_annotator.py prepare
.venv/bin/python -m unittest discover -s tests
echo
echo "Ready. Web app:        .venv/bin/python app.py"
echo "Terminal image demo:   .venv/bin/python voice_annotator.py demo --image demo_images/aquarium_colorful.jpg"
