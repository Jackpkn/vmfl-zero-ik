"""Automated Kaggle T4 GPU Deploy & Weight Sync for VMFL v2 128-Scene SE(3) 3D Voxel PDE-Net."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_se3_voxel_kaggle.py"
_OUT_DIR = _REPO_ROOT / "vmfl_v2" / "kaggle_outputs"


def _load_dotenv() -> dict[str, str]:
    env = dict(os.environ)
    env_file = _REPO_ROOT / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            k, v = s.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v:
                env.setdefault(k, v)
                os.environ.setdefault(k, v)
    return env


def _kaggle_bin() -> str:
    vk = _REPO_ROOT / ".venv" / "bin" / "kaggle"
    return str(vk) if vk.is_file() else (shutil.which("kaggle") or "kaggle")


def _username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"].strip()
    kj = Path.home() / ".kaggle" / "kaggle.json"
    if kj.is_file():
        d = json.loads(kj.read_text(encoding="utf-8"))
        if d.get("username"):
            return str(d["username"]).strip()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return str(api.get_config_value("username") or "jackpkb").strip()


def deploy_and_sync(
    slug: str = "vmfl-v2-se3-voxel-pde-t4-gpu",
    *,
    pull_only: bool = False,
) -> Path:
    env = _load_dotenv()
    kbin = _kaggle_bin()
    user = _username()
    kernel_ref = f"{user}/{slug}"
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not pull_only:
        with tempfile.TemporaryDirectory(prefix="vmfl_v2_kaggle_") as tmp:
            td = Path(tmp)
            shutil.copy2(_TRAIN_SCRIPT, td / "train_se3_voxel_kaggle.py")
            meta = {
                "id": kernel_ref,
                "title": "VMFL v2 SE3 Voxel PDE T4 GPU",
                "code_file": "train_se3_voxel_kaggle.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "machine_shape": "NvidiaTeslaT4",
                "docker_image_pinning_type": "latest",
                "enable_tpu": False,
                "enable_internet": False,
                "dataset_sources": [],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            }
            (td / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"[Kaggle v2] Pushing {kernel_ref} to Free T4 GPU...", flush=True)
            subprocess.run([kbin, "kernels", "push", "-p", str(td)], env=env, check=True)

    # Poll until COMPLETE
    for poll in range(60):
        time.sleep(10)
        res = subprocess.run([kbin, "kernels", "status", kernel_ref], env=env, capture_output=True, text=True)
        out = (res.stdout + " " + res.stderr).strip()
        print(f"  [Poll {poll+1}] {out}", flush=True)
        low = out.lower()
        if "complete" in low:
            break
        if "error" in low or "cancel" in low:
            raise RuntimeError(f"Kaggle kernel failed: {out}")

    print(f"[Kaggle v2] Downloading outputs to {_OUT_DIR}...", flush=True)
    subprocess.run([kbin, "kernels", "output", kernel_ref, "-p", str(_OUT_DIR)], env=env, check=True)
    weights_path = _OUT_DIR / "se3_voxel_weights_v2.npz"
    assert weights_path.is_file(), f"Expected weights at {weights_path}"
    print(f"[Kaggle v2] Synced real GPU weights: {weights_path}", flush=True)
    return weights_path


if __name__ == "__main__":
    import sys

    deploy_and_sync(pull_only=("--pull-only" in sys.argv))
