"""Automated Kaggle Dataset + GPU Kernel Deploy, Monitor & Weight-Sync CLI.

Packages ``vmfl_stack/``, ``mihc_lab/algo1_weak_momentum.py``, and the Franka
Panda mesh assets into a Kaggle Dataset, pushes the PyTorch 3D VMFL + Open-Source
Qwen2.5-VL GPU kernel to Free Kaggle T4, polls status until completion, and
downloads the trained ``.pt`` / ``.npz`` weights and ``kaggle_eval_summary.json``
back into ``vmfl_stack/kaggle_outputs/``.

Requires Kaggle credentials at ``~/.kaggle/kaggle.json`` (or ``KAGGLE_USERNAME``
+ ``KAGGLE_KEY`` / ``KAGGLE_API_TOKEN``) and the ``kaggle`` CLI installed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_KERNEL_SCRIPT = Path(__file__).resolve().parent / "train_and_eval_vmfl_kaggle.py"
_OUT_DIR = _REPO_ROOT / "vmfl_stack" / "kaggle_outputs"


def _load_dotenv_into_env() -> dict[str, str]:
    """Load workspace .env safely into subprocess environment without logging secrets."""
    env = dict(os.environ)
    env_file = _REPO_ROOT / ".env"
    if env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            s = raw_line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v:
                env.setdefault(k, v)
                os.environ.setdefault(k, v)
    return env


def _find_kaggle_bin() -> str:
    venv_k = _REPO_ROOT / ".venv" / "bin" / "kaggle"
    if venv_k.is_file():
        return str(venv_k)
    found = shutil.which("kaggle")
    if found:
        return found
    raise RuntimeError(
        "Kaggle CLI not found. Install it with: uv pip install --python .venv/bin/python kaggle six"
    )


def _detect_kaggle_username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"].strip()
    kjson = Path.home() / ".kaggle" / "kaggle.json"
    if kjson.is_file():
        data = json.loads(kjson.read_text(encoding="utf-8"))
        if data.get("username"):
            return str(data["username"]).strip()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    user = api.get_config_value("username")
    if user:
        return str(user).strip()
    raise RuntimeError("Could not determine Kaggle username from KAGGLE_API_TOKEN or kaggle.json.")


def _stage_dataset_bundle(stage_dir: Path, username: str, dataset_slug: str) -> None:
    """Pack standalone vmfl_stack + mihc_lab + Panda meshes into a single clean vmfl_bundle.zip."""
    zip_path = stage_dir / "vmfl_bundle.zip"
    skip_dirs = {"__pycache__", "kaggle_outputs", ".pytest_cache"}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. vmfl_stack/
        for f in (_REPO_ROOT / "vmfl_stack").rglob("*"):
            if f.is_file() and not any(p in skip_dirs for p in f.parts) and f.suffix not in (".pyc", ".html"):
                zf.write(f, f.relative_to(_REPO_ROOT))
        # 2. mihc_lab/ minimal dependency
        for fname in ("__init__.py", "algo1_weak_momentum.py"):
            f = _REPO_ROOT / "mihc_lab" / fname
            zf.write(f, f.relative_to(_REPO_ROOT))
        # 3. Franka Panda visual & collision meshes
        src_meshes = _REPO_ROOT / "learning" / "assets" / "franka_emika_panda" / "assets"
        for f in src_meshes.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(_REPO_ROOT))

    meta = {
        "title": "VMFL 3D Stack Bundle (Panda + MIHC + RPFC)",
        "id": f"{username}/{dataset_slug}",
        "licenses": [{"name": "MIT"}],
    }
    (stage_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _stage_kernel_dir(kernel_dir: Path, username: str, dataset_slug: str, kernel_slug: str) -> None:
    shutil.copy2(_KERNEL_SCRIPT, kernel_dir / "train_and_eval_vmfl_kaggle.py")
    title = " ".join(w.upper() if w in ("vmfl", "3d", "pde", "gpu", "dof") else w.capitalize() for w in kernel_slug.split("-"))
    meta = {
        "id": f"{username}/{kernel_slug}",
        "title": title,
        "code_file": "train_and_eval_vmfl_kaggle.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "docker_image_pinning_type": "latest",
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [f"{username}/{dataset_slug}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": ["qwen-lm/qwen-3-vl/transformers/4b-instruct/1"],
    }
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def deploy_and_run(
    *,
    dataset_slug: str = "vmfl-stack-bundle",
    kernel_slug: str = "vmfl-3d-voxel-pde-qwen3-vl-t4-gpu",
    skip_dataset: bool = False,
    poll_interval_sec: int = 20,
    max_wait_sec: int = 1800,
) -> Path:
    env = _load_dotenv_into_env()
    kaggle_bin = _find_kaggle_bin()
    username = _detect_kaggle_username()
    dataset_ref = f"{username}/{dataset_slug}"
    kernel_ref = f"{username}/{kernel_slug}"
    print(f"[Kaggle Deploy] Authenticated as '{username}'", flush=True)

    with tempfile.TemporaryDirectory(prefix="vmfl_kaggle_") as tmp:
        tmp_path = Path(tmp)
        ds_dir = tmp_path / "dataset"
        kn_dir = tmp_path / "kernel"
        ds_dir.mkdir()
        kn_dir.mkdir()

        if not skip_dataset:
            print(f"[1/4] Packing code + Franka Panda meshes into vmfl_bundle.zip for '{dataset_ref}'...", flush=True)
            _stage_dataset_bundle(ds_dir, username, dataset_slug)
            zip_mb = (ds_dir / "vmfl_bundle.zip").stat().st_size / (1024 * 1024)
            print(f"      Bundle size: {zip_mb:.2f} MB", flush=True)

            check = subprocess.run(
                [kaggle_bin, "datasets", "status", dataset_ref],
                capture_output=True,
                text=True,
                env=env,
            )
            if check.returncode == 0 and "ready" in check.stdout.lower():
                print(f"[2/4] Updating existing Kaggle dataset '{dataset_ref}'...", flush=True)
                subprocess.check_call(
                    [kaggle_bin, "datasets", "version", "-p", str(ds_dir), "-m", "Update vmfl_stack bundle"],
                    env=env,
                )
            else:
                print(f"[2/4] Creating private Kaggle dataset '{dataset_ref}'...", flush=True)
                subprocess.check_call(
                    [kaggle_bin, "datasets", "create", "-p", str(ds_dir)],
                    env=env,
                )

            for _ in range(18):
                st = subprocess.run(
                    [kaggle_bin, "datasets", "status", dataset_ref],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                if st.returncode == 0 and "ready" in st.stdout.lower():
                    break
                time.sleep(5.0)
        else:
            print(f"[1-2/4] Reusing already-uploaded Kaggle dataset '{dataset_ref}'", flush=True)

        print(f"[3/4] Pushing Free Kaggle GPU kernel '{kernel_ref}' (GPU=True, Offline + Qwen2.5-VL-3B mounted)...", flush=True)
        _stage_kernel_dir(kn_dir, username, dataset_slug, kernel_slug)
        subprocess.check_call([kaggle_bin, "kernels", "push", "-p", str(kn_dir)], env=env)

        print(f"[4/4] Polling Kaggle GPU kernel '{kernel_ref}'...", flush=True)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < max_wait_sec:
            try:
                out = subprocess.check_output([kaggle_bin, "kernels", "status", kernel_ref], text=True, env=env)
            except subprocess.CalledProcessError:
                print(f"  [{int(time.perf_counter()-t0):4d}s] transient network hiccup; retrying...", flush=True)
                time.sleep(poll_interval_sec)
                continue
            line = out.strip()
            print(f"  [{int(time.perf_counter()-t0):4d}s] {line}", flush=True)
            low = line.lower()
            if "complete" in low:
                break
            if "error" in low or "cancel" in low:
                _OUT_DIR.mkdir(parents=True, exist_ok=True)
                subprocess.run([kaggle_bin, "kernels", "output", kernel_ref, "-p", str(_OUT_DIR)], check=False, env=env)
                raise RuntimeError(f"Kaggle kernel failed: {line}. Logs downloaded to {_OUT_DIR}")
            time.sleep(poll_interval_sec)

        _OUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[Done] Downloading trained GPU weights & eval report to {_OUT_DIR}...", flush=True)
        subprocess.check_call([kaggle_bin, "kernels", "output", kernel_ref, "-p", str(_OUT_DIR)], env=env)
        return _OUT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy & run VMFL 3D + Qwen2.5-VL on Kaggle GPU")
    parser.add_argument("--dataset-slug", default="vmfl-stack-bundle")
    parser.add_argument("--kernel-slug", default="vmfl-3d-voxel-pde-qwen3-vl-t4-gpu")
    parser.add_argument("--skip-dataset", action="store_true")
    args = parser.parse_args()
    deploy_and_run(
        dataset_slug=args.dataset_slug,
        kernel_slug=args.kernel_slug,
        skip_dataset=args.skip_dataset,
    )


if __name__ == "__main__":
    main()
