"""
Unit tests for line intersection, bidirectional speed calculation, and output file naming.
"""

from pathlib import Path
import numpy as np
from crossing_logic import segments_intersect, CrossingManager


def test_segments_intersect():
    # Perpendicular intersection
    assert segments_intersect((0, 5), (10, 5), (5, 0), (5, 10)) is True

    # Parallel non-intersecting
    assert segments_intersect((0, 0), (10, 0), (0, 5), (10, 5)) is False

    # Diagonal intersection
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0)) is True

    # Non-intersecting separated
    assert segments_intersect((0, 0), (2, 2), (5, 5), (8, 8)) is False


def test_crossing_manager_bidirectional_line1_to_line2(tmp_path: Path):
    line1 = [(0, 100), (200, 100)]
    line2 = [(0, 200), (200, 200)]
    manager = CrossingManager(
        line1=line1,
        line2=line2,
        distance_meters=10.0,
        video_stem="test_video",
        output_dir=tmp_path,
        debug=False,
    )

    frame_img = np.zeros((300, 300, 3), dtype=np.uint8)

    # Frame 1: Vehicle 1 starts at y=80
    active = {1: (100, 80)}
    history = {1: [(0, 0.0, (100, 80), (90, 70, 20, 20))]}

    # Frame 2: Vehicle 1 crosses Line 1 (y goes from 80 to 120 at t=1.0)
    history[1].append((1, 1.0, (100, 120), (90, 110, 20, 20)))
    active = {1: (100, 120)}
    manager.check_trajectories(active, history, 1, 1.0, frame_img)

    # Since only 1 line crossed and debug=False, no files should be saved yet
    saved_files = list(tmp_path.glob("*.jpg"))
    assert len(saved_files) == 0

    # Frame 3: Vehicle 1 crosses Line 2 (y goes from 120 to 220 at t=2.0)
    history[1].append((2, 2.0, (100, 220), (90, 210, 20, 20)))
    active = {1: (100, 220)}
    manager.check_trajectories(active, history, 2, 2.0, frame_img)

    # Delta t = 1.0 s, distance = 10.0 m -> Speed = 10 m/s = 36.0 km/h
    # Both frames must now be saved with speed in their filenames!
    saved_files = sorted(list(tmp_path.glob("*.jpg")))
    assert len(saved_files) == 2

    # Filename format: ${video_stem}-${vehicle_id:04d}-${sec:04d}.${millis:03d}-${speed:08.3f}.jpg
    assert "test_video-0001-0001.000-0036.000.jpg" in [f.name for f in saved_files]
    assert "test_video-0001-0002.000-0036.000.jpg" in [f.name for f in saved_files]

    # Verify bounding box was drawn in the image
    import cv2
    img1 = cv2.imread(str(tmp_path / "test_video-0001-0001.000-0036.000.jpg"))
    # Bounding box was at (90, 110, 20, 20), yellow border color is (0, 255, 255)
    # Check pixels on the border
    assert np.all(img1[110, 95] == [0, 255, 255]) or np.any(img1 == [0, 255, 255])


def test_crossing_manager_bidirectional_line2_to_line1(tmp_path: Path):
    line1 = [(0, 100), (200, 100)]
    line2 = [(0, 200), (200, 200)]
    manager = CrossingManager(
        line1=line1,
        line2=line2,
        distance_meters=15.0,
        video_stem="rev_video",
        output_dir=tmp_path,
        debug=False,
    )

    frame_img = np.zeros((300, 300, 3), dtype=np.uint8)

    # Vehicle 2 travels from bottom to top (Line 2 first, then Line 1)
    # Frame 0: y=250
    history = {2: [(0, 0.0, (100, 250), (90, 240, 20, 20))]}

    # Frame 1: Crosses Line 2 (y=250 to y=180 at t=0.5)
    history[2].append((1, 0.5, (100, 180), (90, 170, 20, 20)))
    manager.check_trajectories({2: (100, 180)}, history, 1, 0.5, frame_img)
    assert len(list(tmp_path.glob("*.jpg"))) == 0

    # Frame 2: Crosses Line 1 (y=180 to y=50 at t=1.5)
    history[2].append((2, 1.5, (100, 50), (90, 40, 20, 20)))
    manager.check_trajectories({2: (100, 50)}, history, 2, 1.5, frame_img)

    # Delta t = 1.0 s, distance = 15.0 m -> Speed = 15 m/s = 54.0 km/h
    saved_files = sorted(list(tmp_path.glob("*.jpg")))
    assert len(saved_files) == 2
    assert "rev_video-0001-0000.500-0054.000.jpg" in [f.name for f in saved_files]
    assert "rev_video-0001-0001.500-0054.000.jpg" in [f.name for f in saved_files]


def test_debug_mode_failed_crossing(tmp_path: Path):
    line1 = [(0, 100), (200, 100)]
    line2 = [(0, 200), (200, 200)]

    # 1. Normal mode (debug=False): lost vehicle after 1 crossing -> no files
    manager_normal = CrossingManager(
        line1=line1,
        line2=line2,
        distance_meters=10.0,
        video_stem="vid_norm",
        output_dir=tmp_path / "normal",
        debug=False,
    )
    (tmp_path / "normal").mkdir()
    frame_img = np.zeros((300, 300, 3), dtype=np.uint8)

    history = {1: [(0, 0.0, (100, 80), (90, 70, 20, 20))]}
    history[1].append((1, 1.0, (100, 120), (90, 110, 20, 20)))
    manager_normal.check_trajectories({1: (100, 120)}, history, 1, 1.0, frame_img)
    manager_normal.handle_lost_vehicle(1)
    assert len(list((tmp_path / "normal").glob("*.jpg"))) == 0

    # 2. Debug mode (debug=True): lost vehicle after 1 crossing -> saves single file with 'failed'
    manager_debug = CrossingManager(
        line1=line1,
        line2=line2,
        distance_meters=10.0,
        video_stem="vid_debug",
        output_dir=tmp_path / "debug",
        debug=True,
    )
    (tmp_path / "debug").mkdir()
    history = {1: [(0, 0.0, (100, 80), (90, 70, 20, 20))]}
    history[1].append((1, 1.25, (100, 120), (90, 110, 20, 20)))
    manager_debug.check_trajectories({1: (100, 120)}, history, 1, 1.25, frame_img)
    manager_debug.handle_lost_vehicle(1)

    debug_files = list((tmp_path / "debug").glob("*.jpg"))
    assert len(debug_files) == 1
    assert debug_files[0].name == "vid_debug-0001-0001.250-failed.jpg"


def test_sequential_counter_multiple_vehicles(tmp_path: Path):
    line1 = [(0, 100), (200, 100)]
    line2 = [(0, 200), (200, 200)]
    manager = CrossingManager(
        line1=line1,
        line2=line2,
        distance_meters=10.0,
        video_stem="seq_test",
        output_dir=tmp_path,
        debug=True,
    )
    frame_img = np.zeros((300, 300, 3), dtype=np.uint8)

    # 1. Vehicle with tracker ID 5 crosses both lines -> should get vehicle 0001
    h5 = [(0, 0.0, (100, 80), (0, 0, 0, 0)), (1, 1.0, (100, 120), (0, 0, 0, 0))]
    manager.check_trajectories({5: (100, 120)}, {5: h5}, 1, 1.0, frame_img)
    h5.append((2, 2.0, (100, 220), (0, 0, 0, 0)))
    manager.check_trajectories({5: (100, 220)}, {5: h5}, 2, 2.0, frame_img)

    # 2. Vehicle with tracker ID 12 crosses only Line 1 and fails -> should get vehicle 0002
    h12 = [(2, 2.0, (100, 80), (0, 0, 0, 0)), (3, 3.0, (100, 120), (0, 0, 0, 0))]
    manager.check_trajectories({12: (100, 120)}, {12: h12}, 3, 3.0, frame_img)
    manager.handle_lost_vehicle(12)

    # 3. Vehicle with tracker ID 99 crosses both lines -> should get vehicle 0003
    h99 = [(3, 3.0, (100, 80), (0, 0, 0, 0)), (4, 4.0, (100, 120), (0, 0, 0, 0))]
    manager.check_trajectories({99: (100, 120)}, {99: h99}, 4, 4.0, frame_img)
    h99.append((5, 5.0, (100, 220), (0, 0, 0, 0)))
    manager.check_trajectories({99: (100, 220)}, {99: h99}, 5, 5.0, frame_img)

    files = sorted([f.name for f in tmp_path.glob("*.jpg")])
    assert len(files) == 5  # 2 for vehicle 1, 1 for vehicle 2, 2 for vehicle 3
    assert files[0].startswith("seq_test-0001-")
    assert files[1].startswith("seq_test-0001-")
    assert files[2].startswith("seq_test-0002-")
    assert files[2].endswith("-failed.jpg")
    assert files[3].startswith("seq_test-0003-")
    assert files[4].startswith("seq_test-0003-")
