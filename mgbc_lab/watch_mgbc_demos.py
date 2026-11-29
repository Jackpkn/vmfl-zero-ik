"""Live 3D MuJoCo Viewer for Standalone MGBC Demos (Cloth Folding, Gauss Cable Untangling, Bumped-Cam Panda!).

Run directly with ``.venv/bin/python`` (auto-trampolines into macOS ``mjpython``!):
  .venv/bin/python mgbc_lab/watch_mgbc_demos.py --demo 1   # Deformable 5x5 Towel Isometric Fold (unseen 1.4x heavy!)
  .venv/bin/python mgbc_lab/watch_mgbc_demos.py --demo 2   # 16-Link Cable Untangling via Gauss Linking Integral (-grad L^2)
  .venv/bin/python mgbc_lab/watch_mgbc_demos.py --demo 3   # 7-DoF Panda +110deg Bumped Camera Online Broyden Recovery!
  .venv/bin/python mgbc_lab/watch_mgbc_demos.py --demo 4   # Snagged Cloth Corner Tension/Metric Yield Guard (Zero Rip!)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import importlib.util
from pathlib import Path
import platform
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from mgbc_lab.algo1_material_gauge_cloth import ClothFoldConfig, run_cloth_fold_episode
from mgbc_lab.algo2_gauss_braid_cable import CableUntangleConfig, run_cable_untangle_episode
from mgbc_lab.algo3_broyden_wasserstein_vis import BumpedCamConfig, run_bumped_cam_servoing


def _ensure_macos_mjpython_trampoline() -> None:
    if platform.system() != "Darwin" or os.environ.get("MGBC_IN_MJPYTHON") == "1":
        return
    spec = importlib.util.find_spec("mujoco")
    if spec is None or spec.origin is None:
        return
    mj_bin = os.path.join(os.path.dirname(spec.origin), "MuJoCo_(mjpython).app", "Contents", "MacOS", "mjpython")
    if not os.path.isfile(mj_bin):
        return
    real_py = os.path.realpath(sys.executable)
    real_lib_dir = os.path.realpath(os.path.join(os.path.dirname(real_py), "..", "lib"))
    dylib = os.path.join(real_lib_dir, f"libpython{sys.version_info.major}.{sys.version_info.minor}.dylib")

    env = dict(os.environ)
    env["MGBC_IN_MJPYTHON"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["MJPYTHON_BIN"] = mj_bin
    env["MJPYTHON_LIBPYTHON"] = dylib if os.path.isfile(dylib) else real_py
    old_dyld = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
    env["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join([real_lib_dir] + (old_dyld.split(":") if old_dyld else ["/usr/local/lib", "/usr/lib"]))
    os.execve(mj_bin, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 3D MuJoCo Viewer for Standalone MGBC Lab")
    parser.add_argument("--demo", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--baseline", action="store_true", help="Watch naive baseline fail instead of MGBC!")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    _ensure_macos_mjpython_trampoline()
    import mujoco.viewer

    viewer_box: dict = {"v": None, "last_t": time.perf_counter(), "last_ph": ""}
    stride = 14
    frame_dt = (stride * 0.001) / max(args.speed, 0.1)

    def _cb(model, data, k, phase):
        if viewer_box["v"] is None:
            v = mujoco.viewer.launch_passive(model, data)
            v.cam.azimuth = 135.0 if args.demo != 3 else 170.0
            v.cam.elevation = -34.0
            v.cam.distance = 0.65 if args.demo in (1, 4) else (0.78 if args.demo == 2 else 1.25)
            v.cam.lookat[:] = np.array([0.48, 0.02, 0.10] if args.demo == 3 else [-0.05, 0.0, 0.04])
            v.sync()
            viewer_box["v"] = v
            time.sleep(0.35)
        if phase != viewer_box["last_ph"]:
            viewer_box["last_ph"] = phase
            print(f"  [{k*0.001:5.2f}s] {phase}", flush=True)
        if k % stride == 0 and viewer_box["v"].is_running():
            viewer_box["v"].sync()
            now = time.perf_counter()
            slp = frame_dt - (now - viewer_box["last_t"])
            if slp > 0:
                time.sleep(slp)
            viewer_box["last_t"] = time.perf_counter()

    try:
        if args.demo == 1:
            print("=== MGBC DEMO 1: Unseen 1.4x Heavy Deformable 5x5 Towel Fold ===", flush=True)
            res = run_cloth_fold_episode(ClothFoldConfig(cloth_size_m=0.28, node_mass=0.022), use_mgbc=not args.baseline, step_callback=_cb)
        elif args.demo == 2:
            print("=== MGBC DEMO 2: 16-Link Tangled Cable Untangling via Gauss Linking Integral ===", flush=True)
            res = run_cable_untangle_episode(CableUntangleConfig(wrap_sign=+1, goal_xy=(-0.34, 0.16)), use_mgbc=not args.baseline, step_callback=_cb)
        elif args.demo == 3:
            print("=== MGBC DEMO 3: 7-DoF Panda Extreme +110deg Bumped Camera Broyden Recovery ===", flush=True)
            method = "static_calibrated" if args.baseline else "fixed_mgbc_broyden"
            res = run_bumped_cam_servoing(BumpedCamConfig(cam_bump_yaw_deg=110.0), method=method, step_callback=_cb)
        else:
            print("=== MGBC DEMO 4: Snagged Cloth Corner Tear-Prevention Tension Guard ===", flush=True)
            res = run_cloth_fold_episode(ClothFoldConfig(snag_left_corner=True), use_mgbc=not args.baseline, step_callback=_cb)
        print("\n[RESULT]", res, flush=True)
        if viewer_box["v"] is not None:
            print("[Viewer] Close 3D window to exit.", flush=True)
            while viewer_box["v"].is_running():
                viewer_box["v"].sync()
                time.sleep(0.03)
    finally:
        if viewer_box["v"] is not None:
            viewer_box["v"].close()


if __name__ == "__main__":
    main()
