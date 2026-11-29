"""Standalone Hardware Abstraction Layer (HAL) + RealSense Depth Deprojection + Zero-Dependency TCP Bridge.

Lets the ``vmfl_v2`` SE(3)-VMFL-MIHC brain drive ANY robot backend identically:
  1. ``MuJoCoKitchenHAL`` — Local 1 kHz torque-controlled MuJoCo 6-DoF kitchen workcell.
  2. ``TCPBridgeHAL`` / ``TCPBridgeServer`` — Cross-machine / macOS-to-Docker low-latency
     binary length-prefixed socket transport (zero ``rclpy`` required on macOS!).
  3. ``deproject_realsense_depth`` — Exact pinhole RealSense D435i aligned RGB-D (uint16 mm)
     -> calibrated metric world-space ``RGBDFrameV2`` point cloud!
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import socket
import struct
import threading
import time

import numpy as np

from vmfl_v2.kitchen_env import RGBDFrameV2, SE3KitchenEnv


@dataclass(frozen=True)
class RobotStateSnapshot:
    q: np.ndarray              # (7,) rad
    qdot: np.ndarray           # (7,) rad/s
    finger_width_m: float      # total jaw opening (m)
    timestamp_s: float


@dataclass(frozen=True)
class RobotTorqueCommand:
    tau_arm: np.ndarray        # (7,) N*m (or joint position target if mode == "position")
    gripper_half_m: float      # [0.0, 0.04] m
    mode: str = "torque"       # "torque" | "position"


def deproject_realsense_depth(
    rgb: np.ndarray,
    depth_mm: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    T_world_cam: np.ndarray,
    camera_name: str = "realsense_d435",
    min_depth_m: float = 0.08,
    max_depth_m: float = 2.50,
) -> RGBDFrameV2:
    """Convert standard Intel RealSense aligned RGB + uint16 millimeter depth into ``RGBDFrameV2``.

    Camera convention follows standard optical frame (REP-103: +X right, +Y down, +Z forward).
    ``T_world_cam`` is the 4x4 homogeneous transform mapping camera optical points into robot base/world frame.
    """
    rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = depth_mm.shape[:2]
    z_m = np.asarray(depth_mm, dtype=np.float64) * 1e-3
    valid = (z_m >= min_depth_m) & (z_m <= max_depth_m) & np.isfinite(z_m)

    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x_c = (u - cx) * z_m / fx
    y_c = (v - cy) * z_m / fy
    pts_cam = np.stack([x_c, y_c, z_m], axis=-1).reshape(-1, 3)

    T = np.asarray(T_world_cam, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    pts_w = (pts_cam @ R.T + t[None, :]).reshape(h, w, 3)
    pts_w = np.where(valid[:, :, None], pts_w, 0.0)
    fovy_deg = float(np.rad2deg(2.0 * np.arctan(h / (2.0 * fy))))
    return RGBDFrameV2(
        rgb=rgb_u8,
        depth=z_m,
        points_world=pts_w,
        valid_mask=valid,
        geom_ids=np.full((h, w), -1, dtype=np.int32),
        cam_pos=t.copy(),
        cam_mat=R.copy(),
        fovy_deg=fovy_deg,
        camera_name=camera_name,
    )


class RobotHAL(ABC):
    """Transport-agnostic 7-DoF Robot Hardware Abstraction Layer."""

    @abstractmethod
    def get_state(self) -> RobotStateSnapshot:
        ...

    @abstractmethod
    def send_command(self, cmd: RobotTorqueCommand) -> dict[str, bool]:
        ...

    @abstractmethod
    def capture_rgbd(self, camera_name: str = "overhead_cam", width: int = 240, height: int = 180) -> RGBDFrameV2:
        ...

    def close(self) -> None:
        return None


class MuJoCoKitchenHAL(RobotHAL):
    """Local 1 kHz torque-controlled MuJoCo backend implementing ``RobotHAL``."""

    def __init__(self, env: SE3KitchenEnv) -> None:
        self.env = env

    def get_state(self) -> RobotStateSnapshot:
        return RobotStateSnapshot(
            q=self.env.q,
            qdot=self.env.qdot,
            finger_width_m=self.env.finger_width_m,
            timestamp_s=float(self.env.data.time),
        )

    def send_command(self, cmd: RobotTorqueCommand) -> dict[str, bool]:
        return self.env.step(cmd.tau_arm, cmd.gripper_half_m)

    def capture_rgbd(self, camera_name: str = "overhead_cam", width: int = 240, height: int = 180) -> RGBDFrameV2:
        if camera_name == "overhead_cam":
            return self.env.capture_rgbd("overhead_cam", width=width, height=height, u_crop=(0.24, 0.78), v_crop=(0.22, 0.76))
        return self.env.capture_rgbd(camera_name, width=width, height=height)


# ---------------------------------------------------------------------------
# Low-Latency Framed TCP Bridge (macOS <-> ROS 2 Container / Real Robot PC)
# ---------------------------------------------------------------------------

def _send_framed(sock: socket.socket, header: dict, blobs: list[bytes] = ()) -> None:
    meta = json.dumps({**header, "_blob_sizes": [len(b) for b in blobs]}).encode("utf-8")
    sock.sendall(struct.pack("!I", len(meta)) + meta + b"".join(blobs))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("TCP bridge connection closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_framed(sock: socket.socket) -> tuple[dict, list[bytes]]:
    (meta_len,) = struct.unpack("!I", _recv_exact(sock, 4))
    meta = json.loads(_recv_exact(sock, meta_len).decode("utf-8"))
    blobs = [_recv_exact(sock, sz) for sz in meta.get("_blob_sizes", [])]
    return meta, blobs


class TCPBridgeServer:
    """Exposes any ``RobotHAL`` (MuJoCo sim or real ROS 2 robot) over a fast framed TCP socket."""

    def __init__(self, hal: RobotHAL, host: str = "127.0.0.1", port: int = 0) -> None:
        self.hal = hal
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self.host, self.port = self._sock.getsockname()
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def _serve_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            while not self._stop.is_set():
                try:
                    req, _ = _recv_framed(conn)
                except (ConnectionError, OSError):
                    break
                op = req.get("op")
                if op == "get_state":
                    st = self.hal.get_state()
                    _send_framed(
                        conn,
                        {
                            "ok": True,
                            "q": st.q.tolist(),
                            "qdot": st.qdot.tolist(),
                            "finger_width_m": st.finger_width_m,
                            "timestamp_s": st.timestamp_s,
                        },
                    )
                elif op == "send_command":
                    info = self.hal.send_command(
                        RobotTorqueCommand(
                            tau_arm=np.asarray(req["tau_arm"], dtype=np.float64),
                            gripper_half_m=float(req["gripper_half_m"]),
                            mode=str(req.get("mode", "torque")),
                        )
                    )
                    _send_framed(conn, {"ok": True, "info": info})
                elif op == "capture_rgbd":
                    fr = self.hal.capture_rgbd(
                        camera_name=str(req.get("camera_name", "overhead_cam")),
                        width=int(req.get("width", 160)),
                        height=int(req.get("height", 120)),
                    )
                    h, w = fr.rgb.shape[:2]
                    _send_framed(
                        conn,
                        {
                            "ok": True,
                            "h": h,
                            "w": w,
                            "cam_pos": fr.cam_pos.tolist(),
                            "cam_mat": fr.cam_mat.tolist(),
                            "fovy_deg": fr.fovy_deg,
                            "camera_name": fr.camera_name,
                        },
                        blobs=[
                            np.ascontiguousarray(fr.rgb, dtype=np.uint8).tobytes(),
                            np.ascontiguousarray(fr.depth, dtype=np.float32).tobytes(),
                            np.ascontiguousarray(fr.points_world, dtype=np.float32).tobytes(),
                            np.ascontiguousarray(fr.valid_mask, dtype=np.uint8).tobytes(),
                        ],
                    )
                else:
                    _send_framed(conn, {"ok": False, "error": f"Unknown op {op!r}"})

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)


class TCPBridgeHAL(RobotHAL):
    """Client HAL connecting to any remote ``TCPBridgeServer`` (or standalone ROS 2 bridge node)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18888,
        timeout_s: float = 5.0,
        *,
        sock: socket.socket | None = None,
    ) -> None:
        if sock is not None:
            self._sock = sock
        else:
            self._sock = socket.create_connection((host, port), timeout=timeout_s)
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def get_state(self) -> RobotStateSnapshot:
        _send_framed(self._sock, {"op": "get_state"})
        rep, _ = _recv_framed(self._sock)
        return RobotStateSnapshot(
            q=np.asarray(rep["q"], dtype=np.float64),
            qdot=np.asarray(rep["qdot"], dtype=np.float64),
            finger_width_m=float(rep["finger_width_m"]),
            timestamp_s=float(rep["timestamp_s"]),
        )

    def send_command(self, cmd: RobotTorqueCommand) -> dict[str, bool]:
        _send_framed(
            self._sock,
            {
                "op": "send_command",
                "tau_arm": np.asarray(cmd.tau_arm, dtype=np.float64).tolist(),
                "gripper_half_m": float(cmd.gripper_half_m),
                "mode": cmd.mode,
            },
        )
        rep, _ = _recv_framed(self._sock)
        return dict(rep.get("info", {}))

    def capture_rgbd(self, camera_name: str = "overhead_cam", width: int = 160, height: int = 120) -> RGBDFrameV2:
        _send_framed(self._sock, {"op": "capture_rgbd", "camera_name": camera_name, "width": width, "height": height})
        rep, blobs = _recv_framed(self._sock)
        h, w = int(rep["h"]), int(rep["w"])
        rgb = np.frombuffer(blobs[0], dtype=np.uint8).reshape(h, w, 3).copy()
        depth = np.frombuffer(blobs[1], dtype=np.float32).reshape(h, w).astype(np.float64)
        pts = np.frombuffer(blobs[2], dtype=np.float32).reshape(h, w, 3).astype(np.float64)
        valid = np.frombuffer(blobs[3], dtype=np.uint8).reshape(h, w).astype(bool)
        return RGBDFrameV2(
            rgb=rgb,
            depth=depth,
            points_world=pts,
            valid_mask=valid,
            geom_ids=np.full((h, w), -1, dtype=np.int32),
            cam_pos=np.asarray(rep["cam_pos"], dtype=np.float64),
            cam_mat=np.asarray(rep["cam_mat"], dtype=np.float64),
            fovy_deg=float(rep["fovy_deg"]),
            camera_name=str(rep["camera_name"]),
        )

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
