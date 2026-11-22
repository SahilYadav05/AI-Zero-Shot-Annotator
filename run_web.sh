#!/usr/bin/env bash
# Start the web app, then open http://127.0.0.1:7860
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then exec .venv/bin/python app.py "$@"; else exec python3 app.py "$@"; fi
