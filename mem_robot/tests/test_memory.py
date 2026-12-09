from pathlib import Path
import subprocess
import time
import numpy as np
from PIL import Image
import pytest

from mem_robot.memory.episodic_store import EpisodicStore
from mem_robot.memory.filmstrip import compose_filmstrips
from mem_robot.memory.frame_buffer import KeyframeBuffer
from mem_robot.memory.video_prompt import load_frames_into_buffer, load_video_prompt_into_buffer


def test_keyframe_buffer_1000_frames_compression_and_swap_peak_retention():
    buf = KeyframeBuffer(change_threshold=0.04, max_gap_s=10.0)
    base = np.full((120, 160, 3), 40, dtype=np.uint8)
    t0 = time.perf_counter()
    for i in range(1000):
        img = base.copy()
        if i in (250, 500, 750):
            img[20:100, 40:120] = [230, 60, 40]  # brief high-change swap peak
        buf.ingest(timestamp_s=i * 0.5, rgb=img, zone_id="table", source="live")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert buf.raw_count == 1000
    assert buf.keyframe_count < 120
    selected = buf.select_keyframes(max_frames=16, source="live")
    assert len(selected) <= 16
    selected_ts = {round(f.timestamp_s, 1) for f in selected}
    assert {125.0, 250.0, 375.0}.issubset(selected_ts)
    assert elapsed_ms < 500.0  # well within laptop CPU budget


def test_frames_in_window_handles_inverted_and_out_of_range_bounds():
    buf = KeyframeBuffer()
    for i in range(10):
        img = np.full((60, 80, 3), i * 20, dtype=np.uint8)
        buf.ingest(timestamp_s=float(i), rgb=img)
    assert len(buf.frames_in_window(7.0, 3.0)) == 5  # auto-swaps inverted bounds
    assert buf.frames_in_window(50.0, 60.0) == []


def test_filmstrip_composition_labels_and_sheet_budget():
    buf = KeyframeBuffer(change_threshold=0.01)
    for i in range(20):
        img = np.full((96, 128, 3), (i * 12) % 255, dtype=np.uint8)
        buf.ingest(timestamp_s=i * 0.5, rgb=img, zone_id="station_a", source="live")
    batch = compose_filmstrips(buf.select_keyframes(max_frames=20), cols=4, rows=3, max_sheets=2)
    assert len(batch.images_png) == 2
    assert len(batch.frame_refs) == 20
    assert batch.frame_refs[0]["timestamp_s"] == 0.0
    assert batch.frame_refs[0]["zone_id"] == "station_a"


def test_episodic_store_updates_and_roundtrip_json():
    store = EpisodicStore()
    store.apply_updates(
        {
            "events": [{"t_start_s": 2.0, "t_end_s": 4.0, "zone_id": "table", "summary": "red cube taken from left drawer"}],
            "entities": [{"label": "red_cube", "origin_zone": "table", "origin_container": "left_drawer", "observation_count": 3}],
            "rules": [{"rule_text": "warm colors -> left bin", "source_demo_id": "demo_0", "confidence": 0.95}],
        },
        current_t_s=12.0,
    )
    restored = EpisodicStore.from_json(store.to_json())
    prompt_dict = restored.to_prompt_dict()
    assert prompt_dict["entities"][0]["observation_count"] == 3
    assert prompt_dict["rules"][0]["rule_text"] == "warm colors -> left bin"


def test_video_prompt_loader_real_mp4_and_error_handling(tmp_path: Path):
    # Create a real 2-second synthetic MP4 using ffmpeg
    frames_dir = tmp_path / "src_frames"
    frames_dir.mkdir()
    for i in range(6):
        arr = np.full((96, 128, 3), (i * 40, 80, 200 - i * 25), dtype=np.uint8)
        Image.fromarray(arr).save(frames_dir / f"f_{i:03d}.png")
    mp4_path = tmp_path / "demo.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "3", "-i", str(frames_dir / "f_%03d.png"), "-pix_fmt", "yuv420p", str(mp4_path)],
        check=True,
        capture_output=True,
    )
    buf = KeyframeBuffer(change_threshold=0.01)
    loaded = load_video_prompt_into_buffer(mp4_path, buf, fps=2.0, max_frames=16)
    assert 2 <= len(loaded) <= 16
    assert all(f.source == "video_prompt" for f in loaded)

    with pytest.raises(FileNotFoundError):
        load_video_prompt_into_buffer(tmp_path / "missing.mp4", buf)

    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"not a real video")
    with pytest.raises(ValueError):
        load_video_prompt_into_buffer(bad_mp4, buf)

    # Frame folder & in-memory sequence loader
    buf2 = KeyframeBuffer(change_threshold=0.01)
    mem_loaded = load_frames_into_buffer([(0.0, np.zeros((48, 64, 3), dtype=np.uint8))], buf2)
    assert len(mem_loaded) == 1


def test_keyframe_buffer_zones_pins_window_subsampling_and_clear():
    buf = KeyframeBuffer(change_threshold=0.05, max_gap_s=2.0)
    for i in range(10):
        img = np.full((60, 80, 3), 20, dtype=np.uint8)
        zone = "station_a" if i < 5 else "station_b"
        buf.ingest(timestamp_s=float(i), rgb=img, zone_id=zone, source="live")

    only_a = buf.select_keyframes(max_frames=10, source="live", query_zones=["station_a"])
    assert only_a and all(f.zone_id == "station_a" for f in only_a)

    pinned = buf.select_keyframes(max_frames=3, source="live", pinned_timestamps=[4.0])
    assert len(pinned) == 3
    assert any(abs(f.timestamp_s - 4.0) < 1e-6 for f in pinned)

    subsampled = buf.frames_in_window(0.0, 9.0, max_frames=4, source="live")
    assert len(subsampled) == 4
    assert subsampled[0].timestamp_s == 0.0
    assert subsampled[-1].timestamp_s == 9.0

    buf.clear()
    assert buf.raw_count == 0
    assert buf.keyframe_count == 0


def test_filmstrip_handles_empty_cap_and_renders_valid_png():
    from io import BytesIO

    empty = compose_filmstrips([])
    assert empty.images_png == []
    assert empty.frame_refs == []

    buf = KeyframeBuffer(change_threshold=0.01)
    for i in range(30):
        img = np.full((64, 80, 3), (i * 8) % 255, dtype=np.uint8)
        buf.ingest(timestamp_s=i * 0.5, rgb=img, zone_id="demo", source="video_prompt")

    batch = compose_filmstrips(
        buf.select_keyframes(max_frames=30, source="video_prompt"),
        cols=4,
        rows=3,
        max_sheets=2,
        tag_prefix="ZOOM",
    )
    assert len(batch.images_png) == 2
    assert len(batch.frame_refs) == 24
    assert "[ZOOM #01" in batch.frame_refs[0]["label"]
    with Image.open(BytesIO(batch.images_png[0])) as sheet:
        assert sheet.size == (1024, 576)


def test_episodic_store_deduplicates_upserts_and_tolerates_malformed_fields():
    store = EpisodicStore()
    store.apply_updates(
        {
            "events": [
                {"t_start_s": 5.0, "t_end_s": 3.0, "zone_id": "table", "summary": "picked cube", "frame_ids": [2]},
                {"t_start_s": 3.0, "t_end_s": 5.0, "zone_id": "table", "summary": "picked cube", "frame_ids": [4]},
            ],
            "entities": [
                {"label": "Red_Cube", "origin_zone": "station_a", "origin_container": "left_drawer", "observation_count": 2},
                {"label": "red_cube", "notes": "placed on pad", "observation_count": "not_a_number"},
            ],
            "rules": [
                {"rule_text": "Warm -> Left", "source_demo_id": "d1", "confidence": 1.5},
                {"rule_text": "warm -> left", "confidence": 0.8},
            ],
        },
        current_t_s=6.0,
    )
    prompt = store.to_prompt_dict()
    assert len(prompt["events"]) == 1
    assert prompt["events"][0]["frame_ids"] == [2, 4]
    assert prompt["events"][0]["t_start_s"] == 3.0
    assert len(prompt["entities"]) == 1
    assert prompt["entities"][0]["origin_container"] == "left_drawer"
    assert prompt["entities"][0]["notes"] == "placed on pad"
    assert prompt["entities"][0]["observation_count"] == 2
    assert len(prompt["rules"]) == 1
    assert prompt["rules"][0]["confidence"] == 0.8


def test_video_prompt_folder_empty_file_and_budget_capping(tmp_path: Path):
    frames_dir = tmp_path / "img_folder"
    frames_dir.mkdir()
    for i in range(10):
        arr = np.full((48, 64, 3), i * 25, dtype=np.uint8)
        Image.fromarray(arr).save(frames_dir / f"frame_{i:02d}.png")

    buf = KeyframeBuffer(change_threshold=0.01)
    loaded = load_video_prompt_into_buffer(frames_dir, buf, fps=2.0, max_frames=4)
    assert len(loaded) == 4
    assert loaded[0].timestamp_s == 0.0
    assert loaded[-1].timestamp_s == pytest.approx(4.5)

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        load_video_prompt_into_buffer(empty_dir, buf)

    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(ValueError):
        load_video_prompt_into_buffer(empty_mp4, buf)

    with pytest.raises(ValueError):
        load_video_prompt_into_buffer(frames_dir, buf, fps=0.0)


def test_select_keyframes_uniform_fill_covers_full_timeline():
    buf = KeyframeBuffer(change_threshold=0.04, max_gap_s=10.0)
    base = np.full((120, 160, 3), 40, dtype=np.uint8)
    for i in range(1000):
        img = base.copy()
        if i in (250, 500, 750):
            img[20:100, 40:120] = [230, 60, 40]
        buf.ingest(timestamp_s=i * 0.5, rgb=img, zone_id="table", source="live")

    selected = buf.select_keyframes(max_frames=16, source="live")
    ts = [f.timestamp_s for f in selected]
    max_gap = max(b - a for a, b in zip(ts, ts[1:]))
    assert max_gap < 85.0, f"Unexpected blind gap {max_gap}s in selected timestamps {ts}"
    assert any(375.5 < t < 495.5 for t in ts), f"Expected uniform-fill frame in late tail, got {ts}"


