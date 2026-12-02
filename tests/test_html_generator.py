"""
Unit tests for HTML generator and calibration tool creation.
"""

from pathlib import Path
import numpy as np
from html_generator import generate_calibration_html, create_calibration_files


def test_generate_calibration_html():
    image_name = "test_vid.jpg"
    txt_name = "test_vid.txt"
    html = generate_calibration_html(image_name, txt_name)

    assert "<!DOCTYPE html>" in html
    assert image_name in html
    assert txt_name in html
    assert "saveConfiguration" in html
    assert "Speed Camera Calibration" in html
    assert "LINE1=" in html
    assert "DISTANCE=" in html


def test_create_calibration_files(tmp_path: Path):
    video_path = tmp_path / "camera_run.mp4"
    video_path.touch()

    # Synthetic reference frame (100x100 3-channel black image)
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)

    img_path, html_path = create_calibration_files(video_path, dummy_frame)

    assert img_path.exists()
    assert img_path.name == "camera_run.jpg"
    assert html_path.exists()
    assert html_path.name == "camera_run.html"

    content = html_path.read_text(encoding="utf-8")
    assert "camera_run.jpg" in content
    assert "camera_run.txt" in content
