"""Persistent 3D Geometric Scene Memory (Zero Simulator Ground Truth).

Tracks raw RGB-D foreground objects across turns so the VLM maintains true
object permanence even when objects are placed inside a closed drawer, hidden
behind tall clutter, or carried across multiple consecutive user prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from vmfl_v2.som_overlay import SoMDetection


@dataclass
class TrackedObjectRecord:
    """One persistent 3D object tracked purely from sanitized RGB-D observations."""

    mem_id: str
    last_center_xyz: np.ndarray
    extent_xyz: np.ndarray
    mean_rgb: tuple[int, int, int]
    status: str  # "visible" | "held" | "occluded_or_contained"
    last_seen_turn: int
    som_id: int | None = None
    note: str = ""

    def to_prompt_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mem_id": self.mem_id,
            "status": self.status,
            "last_xyz_m": [round(float(v), 3) for v in self.last_center_xyz],
            "size_cm": [round(float(v) * 100.0, 1) for v in self.extent_xyz],
        }
        if self.som_id is not None:
            out["som_id"] = int(self.som_id)
        if self.note:
            out["note"] = self.note
        return out


class PersistentSceneMemory:
    """Zero-hardcode 3D object-permanence graph updated every closed-loop turn."""

    def __init__(self, *, match_dist_m: float = 0.085) -> None:
        self.match_dist_m = float(match_dist_m)
        self._records: dict[str, TrackedObjectRecord] = {}
        self._next_id = 1
        self._held_mem_id: str | None = None

    def reset(self) -> None:
        self._records.clear()
        self._next_id = 1
        self._held_mem_id = None

    @property
    def records(self) -> list[TrackedObjectRecord]:
        return list(self._records.values())

    def update_from_detections(
        self,
        turn: int,
        detections: Sequence[SoMDetection],
        *,
        holding_likely: bool,
        ee_pos: np.ndarray,
    ) -> None:
        """Associate current turn's 3D Set-of-Mark clusters with tracked memory records."""
        unmatched_recs = set(self._records.keys())
        matched_det_indices: set[int] = set()

        # Greedy nearest-neighbor matching weighted by 3D proximity + shape/appearance consistency
        pairs: list[tuple[float, str, int]] = []
        for mid, rec in self._records.items():
            for di, det in enumerate(detections):
                dist = float(np.linalg.norm(det.center_xyz - rec.last_center_xyz))
                size_diff = float(np.linalg.norm(det.extent_xyz - rec.extent_xyz))
                rgb_diff = float(
                    np.linalg.norm(
                        np.array(det.mean_rgb, dtype=np.float64) - np.array(rec.mean_rgb, dtype=np.float64)
                    )
                ) / 255.0
                max_d = self.match_dist_m if rec.status == "visible" else (self.match_dist_m + 0.035)
                if dist <= max_d and size_diff <= 0.12:
                    cost = dist + 0.25 * size_diff + 0.04 * rgb_diff
                    pairs.append((cost, mid, di))
        pairs.sort(key=lambda item: item[0])

        for _, mid, di in pairs:
            if mid not in unmatched_recs or di in matched_det_indices:
                continue
            unmatched_recs.remove(mid)
            matched_det_indices.add(di)
            rec = self._records[mid]
            det = detections[di]
            rec.last_center_xyz = det.center_xyz.copy()
            rec.extent_xyz = det.extent_xyz.copy()
            rec.mean_rgb = det.mean_rgb
            rec.status = "visible"
            rec.last_seen_turn = int(turn)
            rec.som_id = int(det.mark_id)
            if self._held_mem_id == mid and not holding_likely:
                self._held_mem_id = None

        # Create new memory entries for genuinely unseen foreground clusters
        for di, det in enumerate(detections):
            if di in matched_det_indices:
                continue
            mid = f"M{self._next_id}"
            self._next_id += 1
            self._records[mid] = TrackedObjectRecord(
                mem_id=mid,
                last_center_xyz=det.center_xyz.copy(),
                extent_xyz=det.extent_xyz.copy(),
                mean_rgb=det.mean_rgb,
                status="visible",
                last_seen_turn=int(turn),
                som_id=int(det.mark_id),
            )

        # Update disappeared records: either currently held or occluded/contained
        ee_p = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        for mid in unmatched_recs:
            rec = self._records[mid]
            rec.som_id = None
            if holding_likely and (self._held_mem_id == mid or float(np.linalg.norm(rec.last_center_xyz - ee_p)) < 0.09):
                rec.status = "held"
                rec.last_center_xyz = ee_p.copy()
                self._held_mem_id = mid
            elif rec.status == "visible" or rec.status == "held":
                rec.status = "occluded_or_contained"
                if self._held_mem_id == mid and not holding_likely:
                    self._held_mem_id = None

    def record_grasp(self, turn: int, grasp_xyz: np.ndarray) -> str | None:
        """Mark the tracked object closest to ``grasp_xyz`` as currently held."""
        g = np.asarray(grasp_xyz, dtype=np.float64).reshape(3)
        best_mid: str | None = None
        best_d = 0.11
        for mid, rec in self._records.items():
            d = float(np.linalg.norm(rec.last_center_xyz - g))
            if d < best_d:
                best_d = d
                best_mid = mid
        if best_mid is not None:
            rec = self._records[best_mid]
            rec.status = "held"
            rec.som_id = None
            rec.note = f"grasped on turn {turn}"
            self._held_mem_id = best_mid
        return best_mid

    def record_placement(self, turn: int, place_xyz: np.ndarray, *, context: str = "") -> str | None:
        """Update the held object's last known 3D pose after guarded placement."""
        p = np.asarray(place_xyz, dtype=np.float64).reshape(3)
        mid = self._held_mem_id
        if mid is None:
            return None
        rec = self._records.get(mid)
        if rec is None:
            self._held_mem_id = None
            return None
        rec.last_center_xyz = p.copy()
        rec.status = "visible"
        rec.last_seen_turn = int(turn)
        loc_str = [round(float(v), 3) for v in p]
        rec.note = f"placed at {loc_str} on turn {turn}" + (f" ({context})" if context else "")
        self._held_mem_id = None
        return mid

    def summarize_for_prompt(self, *, max_items: int = 8) -> list[dict[str, Any]]:
        """Return compact object-permanence entries (held, occluded/contained, or moved objects)."""
        interesting = [
            rec
            for rec in self._records.values()
            if rec.status in ("held", "occluded_or_contained") or bool(rec.note)
        ]
        interesting.sort(key=lambda r: (0 if r.status != "visible" else 1, -r.last_seen_turn))
        return [rec.to_prompt_dict() for rec in interesting[: int(max_items)]]
