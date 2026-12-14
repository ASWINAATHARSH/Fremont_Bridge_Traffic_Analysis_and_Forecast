#!/usr/bin/env bash
# One command for Linux / macOS:   bash run.sh
# Creates a private Python environment, installs everything, runs both tasks, starts the application.
set -e
cd "$(dirname "$0")"

PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.9+ is not installed. Install it first:"
  echo "  Ubuntu/Debian: sudo apt install -y python3 python3-venv python3-pip"
  echo "  macOS:         brew install python   (or https://www.python.org/downloads/)"
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "[1/3] Creating Python environment (.venv) ..."
  rm -rf .venv
  if ! "$PY" -m venv .venv 2>/dev/null; then
    rm -rf .venv
    echo "      built-in venv unavailable, trying virtualenv ..."
    "$PY" -m pip install --user --quiet virtualenv 2>/dev/null \
      || "$PY" -m pip install --user --quiet --break-system-packages virtualenv 2>/dev/null || true
    if ! "$PY" -m virtualenv .venv >/dev/null 2>&1; then
      echo "Could not create a Python environment. On Ubuntu/Debian run:"
      echo "  sudo apt install -y python3-venv python3-pip"
      echo "then run:  bash run.sh"
      exit 1
    fi
  fi
fi

echo "[2/3] Installing packages (first run takes a few minutes) ..."
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt

echo "[3/3] Running the analysis and starting the application ..."
.venv/bin/python main.py "$@"
