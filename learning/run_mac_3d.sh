#!/usr/bin/env bash
# Open the native 60 FPS Apple Silicon GPU 3D MuJoCo viewer synced live to Docker ROS 2!
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export DYLD_FALLBACK_LIBRARY_PATH="$HOME/.local/share/uv/python/cpython-3.12.12-macos-aarch64-none/lib"
exec "$ROOT_DIR/.venv/bin/mjpython" "$ROOT_DIR/learning/mac_3d_mirror.py"
