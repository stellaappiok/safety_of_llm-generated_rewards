#!/usr/bin/env bash
set -euo pipefail
pilot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$pilot_dir"
if [ -n "${CARINE_PYTHON:-}" ]; then
    exec "$CARINE_PYTHON" -u main.py "$@"
fi
pilot_venv="${XDG_DATA_HOME:-$HOME/.local/share}/carine-live-pilot/python312-v1"
pilot_python="$pilot_venv/bin/python"
if [ ! -f "$pilot_venv/installed-v1" ]; then
    echo "Preparing the local CPU simulation environment. The first launch downloads Python packages and PyTorch."
    if command -v apt-get >/dev/null; then
        deps=(python3.12 python3.12-venv python3.12-dev build-essential linux-libc-dev libegl1 libgl1 libgl1-mesa-dri libosmesa6)
        missing=()
        for dep in "${deps[@]}"; do
            if [[ "$(dpkg-query -W -f='${Status}' "$dep" 2>/dev/null || true)" != "install ok installed" ]]; then missing+=("$dep"); fi
        done
        if (( ${#missing[@]} )); then
            echo "Ubuntu needs a few local simulation packages. Enter your Ubuntu password if prompted."
            sudo apt-get update -qq
            sudo apt-get install -y "${missing[@]}"
        fi
    fi
    python3.12 -m venv "$pilot_venv"
    "$pilot_python" -m pip install --upgrade pip
    "$pilot_python" -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0"
    "$pilot_python" -m pip install -r requirements.txt
    "$pilot_python" -m pip check
    touch "$pilot_venv/installed-v1"
fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"
exec "$pilot_python" -u main.py "$@"
