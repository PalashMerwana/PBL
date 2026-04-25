#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "Updating system and installing base libraries for Raspberry Pi 5..."
sudo apt-get update
sudo apt-get install -y \
	python3 python3-venv python3-pip python3-opencv \
	libhdf5-dev libjpeg-dev libopenblas-dev \
	i2c-tools git

PYTHON_BIN="${PYTHON_BIN:-python3}"
PY_VERSION="$($PYTHON_BIN - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
PY
)"

case "$PY_VERSION" in
	3.11.*) ;;
	*)
		echo "ERROR: Python 3.11.x is required, found $PY_VERSION at $PYTHON_BIN" >&2
		echo "Install/use Python 3.11.9, or run: PYTHON_BIN=/path/to/python3.11 ./setup.sh" >&2
		exit 1
		;;
esac

echo "Using $PYTHON_BIN ($PY_VERSION) for virtual environment..."
$PYTHON_BIN -m venv --system-site-packages venv
source venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

echo "Installing pure-CPU Torch 2.2.2..."
python -m pip install torch==2.2.2 torchvision==0.17.2 --extra-index-url https://www.piwheels.org/simple

echo "Installing project requirements..."
python -m pip install -r requirements.txt --extra-index-url https://www.piwheels.org/simple

echo "Ensuring NumPy/OpenCV versions stay Pi-compatible..."
python -m pip install "numpy<2" "opencv-python-headless<4.11" --extra-index-url https://www.piwheels.org/simple

python backend/tools/download_models.py || true

mkdir -p backend/logs backend/data/violations
if [ ! -f .env ] && [ -f .env.example ]; then
	cp .env.example .env
	echo "Created .env from .env.example"
fi

echo "Setup complete. Start the system with: bash run.sh"
