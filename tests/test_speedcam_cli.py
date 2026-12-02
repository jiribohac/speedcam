"""
End-to-end CLI tests for speedcam.py
"""

import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np


def create_synthetic_car_video(path: Path, num_frames=30, fps=10.0):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (400, 400))

    # Car moves vertically down from y=20 to y=350
    for i in range(num_frames):
        frame = np.ones((400, 400, 3), dtype=np.uint8) * 100
        # Background textures
        cv2.rectangle(frame, (10, 10), (30, 30), (0, 0, 0), -1)
        cv2.rectangle(frame, (350, 350), (380, 380), (255, 255, 255), -1)

        # Moving car blob (large enough for detector min_area=1000)
        y = int(20 + (330 / num_frames) * i)
        cv2.rectangle(frame, (160, y), (240, y + 60), (20, 20, 20), -1)
        writer.write(frame)

    writer.release()


def test_speedcam_stage_one(tmp_path: Path):
    video_file = tmp_path / "test_synth.mp4"
    create_synthetic_car_video(video_file, num_frames=15)

    # Run Stage 1
    result = subprocess.run(
        [sys.executable, "speedcam.py", str(video_file)],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent,
    )
    assert result.returncode == 0
    assert "STAGE 1: CALIBRATION SETUP REQUIRED" in result.stdout

    # Verify generated files
    jpg_file = tmp_path / "test_synth.jpg"
    html_file = tmp_path / "test_synth.html"
    assert jpg_file.exists()
    assert html_file.exists()


def test_speedcam_stage_two(tmp_path: Path):
    video_file = tmp_path / "test_synth.mp4"
    create_synthetic_car_video(video_file, num_frames=30, fps=10.0)

    # Line 1 at y=100, Line 2 at y=250. Distance = 15.0 meters.
    calib_data = {
        "distance_meters": 15.0,
        "line1": [[100, 100], [300, 100]],
        "line2": [[100, 250], [300, 250]],
    }
    json_file = tmp_path / "test_synth.json"
    json_file.write_text(json.dumps(calib_data), encoding="utf-8")

    out_dir = tmp_path / "results"
    out_dir.mkdir()

    # Run Stage 2
    result = subprocess.run(
        [
            sys.executable,
            "speedcam.py",
            str(video_file),
            "--output-dir",
            str(out_dir),
            "--min-area",
            "1000",
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent,
    )
    assert result.returncode == 0
    assert "STAGE 2: VIDEO ANALYSIS & SPEED ESTIMATION" in result.stdout
    assert "ANALYSIS COMPLETE" in result.stdout
    assert "50%\n" in result.stdout
    assert "100%\n" in result.stdout

    # Verify output images exist and contain 4-digit leading zeros and 3 decimal places
    output_images = list(out_dir.glob("*.jpg"))
    assert len(output_images) == 2
    for img in output_images:
        assert img.name.startswith("test_synth-0001-")
        # Check time and speed have 3 decimals: e.g. -0001-0001.000-0036.000.jpg
        parts = img.stem.split("-")
        assert len(parts) == 4
        assert len(parts[1]) == 4  # vehicle 0001
        assert len(parts[2].split(".")[0]) == 4  # seconds: 0001
        assert len(parts[2].split(".")[1]) == 3  # millis: 000
        assert len(parts[3].split(".")[0]) == 4  # speed whole: 0036
        assert len(parts[3].split(".")[1]) == 3  # speed decimals: 000
