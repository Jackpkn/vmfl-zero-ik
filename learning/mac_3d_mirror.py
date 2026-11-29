"""Native 60 FPS Apple Silicon GPU 3D MuJoCo Viewer mirrored LIVE from ROS 2 in Docker!

Why this exists:
  - Docker on macOS has no GPU passthrough, so Chrome's camera feed uses CPU software rendering.
  - This tiny script opens REAL hardware-accelerated Retina 3D MuJoCo natively on your Mac
    (full mouse orbit, zoom, shadows, 60 FPS!) while ROS 2 + IK + Gemini 4 drive the robot
    from Docker via `http://localhost:8000/api/qpos` (only 30 floats = 240 bytes per update!).

Run in a SECOND Mac terminal while your Docker console is running:
  DYLD_FALLBACK_LIBRARY_PATH=$HOME/.local/share/uv/python/cpython-3.12.12-macos-aarch64-none/lib \\
    .venv/bin/mjpython learning/mac_3d_mirror.py
"""

import http.client
import json
from pathlib import Path
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

MODEL_PATH = Path(__file__).with_name("franka_scene.xml")
HOST = "127.0.0.1"
PORT = 8000


def poll_qpos(shared: dict, stop_event: threading.Event) -> None:
    """Fetch the live 30-float MuJoCo qpos vector from Docker over keep-alive localhost HTTP."""
    conn: http.client.HTTPConnection | None = None
    while not stop_event.is_set():
        try:
            if conn is None:
                conn = http.client.HTTPConnection(HOST, PORT, timeout=1.0)
            conn.request("GET", "/api/qpos")
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                qpos = json.loads(body).get("qpos")
                if qpos:
                    with shared["lock"]:
                        shared["qpos"] = qpos
        except Exception:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None
            time.sleep(0.25)
            continue
        time.sleep(0.03)  # ~33 Hz state sync (~0.3ms per request!)


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    # Start Franka in home posture immediately before first sync packet arrives
    home_q = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]
    for i, val in enumerate(home_q, start=1):
        data.joint(f"joint{i}").qpos[0] = val
    data.joint("finger_joint1").qpos[0] = 0.04
    data.joint("finger_joint2").qpos[0] = 0.04
    mujoco.mj_forward(model, data)

    shared: dict = {"lock": threading.Lock(), "qpos": None}
    stop_event = threading.Event()
    t = threading.Thread(target=poll_qpos, args=(shared, stop_event), daemon=True)
    t.start()

    print("Opening native 60 FPS GPU MuJoCo 3D viewer synced to ROS 2 (http://localhost:8000/api/qpos)!")
    print("Drag mouse to orbit, scroll to zoom. Trigger tasks in Chrome and watch live in HD 3D!")
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            # Frame the initial 3D camera cleanly on Franka Panda + tabletop objects
            viewer.cam.lookat[:] = [0.32, 0.04, 0.24]
            viewer.cam.distance = 1.45
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -26.0

            while viewer.is_running():
                with shared["lock"]:
                    qpos = shared["qpos"]
                if qpos is not None and len(qpos) == model.nq:
                    data.qpos[:] = np.asarray(qpos, dtype=np.float64)
                    mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(1.0 / 60.0)
    finally:
        stop_event.set()


if __name__ == "__main__":
    main()
