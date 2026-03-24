#!/usr/bin/env sh
# Create a local virtual environment in .venv and install deps
set -e
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
VENV_DIR="$ROOT_DIR/.venv"

if [ -d "$VENV_DIR" ]; then
  echo "Using existing virtualenv at $VENV_DIR"
else
  echo "Creating virtualenv at $VENV_DIR"
  python3 -m venv "$VENV_DIR"
fi

# Ensure pip is available and up to date
"$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel

# Install requirements
if [ -f "$ROOT_DIR/requirements.txt" ]; then
  "$VENV_DIR/bin/pip" install -r "$ROOT_DIR/requirements.txt"
else
  echo "No requirements.txt found in $ROOT_DIR"
fi

echo "Virtualenv setup complete. Activate with: . $VENV_DIR/bin/activate"
