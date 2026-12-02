#!/usr/bin/env python3
"""
Universal Speed Camera Pipeline
A two-stage vehicle speed estimation system with video stabilization,
browser-based HTML calibration, and automated image pair verification.
"""

import argparse
from pathlib import Path
import sys
from typing import Optional
import cv2
import numpy as np

from html_generator import create_calibration_files
from stabilizer import VideoStabilizer
from detector import VehicleDetector
from tracker import CentroidTracker
from crossing_logic import CrossingManager


def compute_default_min_area(
    line1: list[tuple[int, int]] | tuple,
    line2: list[tuple[int, int]] | tuple,
    ratio: float = 0.075,
) -> int:
    """
    Computes a resolution-independent minimum vehicle area proportional
    to the square of the calibration line lengths.
    For a typical lane width of ~200px at 1080p, this yields ~3000 px^2.
    """
    l1 = float(np.hypot(line1[1][0] - line1[0][0], line1[1][1] - line1[0][1]))
    l2 = float(np.hypot(line2[1][0] - line2[0][0], line2[1][1] - line2[0][1]))
    avg_len = (l1 + l2) / 2.0
    return max(100, int(round(ratio * (avg_len ** 2))))


def parse_calibration_file(calib_path: Path) -> dict:
    """
    Parses calibration data from a TXT calibration file.
    Format:
        LINE1=x1,y1,x2,y2
        LINE2=x1,y1,x2,y2
        DISTANCE=14.3
    """
    content = calib_path.read_text(encoding="utf-8").strip()

    line1 = None
    line2 = None
    distance_meters = None

    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, val = line.split("=", 1)
            key = key.strip().upper()
            val = val.strip()
            if key == "LINE1":
                pts = [int(float(p.strip())) for p in val.split(",")]
                if len(pts) != 4:
                    raise ValueError(f"LINE1 must have 4 coordinates (x1,y1,x2,y2), got: {val}")
                line1 = [[pts[0], pts[1]], [pts[2], pts[3]]]
            elif key == "LINE2":
                pts = [int(float(p.strip())) for p in val.split(",")]
                if len(pts) != 4:
                    raise ValueError(f"LINE2 must have 4 coordinates (x1,y1,x2,y2), got: {val}")
                line2 = [[pts[0], pts[1]], [pts[2], pts[3]]]
            elif key in ("DISTANCE", "DISTANCE_METERS"):
                distance_meters = float(val)

    if line1 is None or line2 is None or distance_meters is None:
        missing = []
        if line1 is None:
            missing.append("LINE1")
        if line2 is None:
            missing.append("LINE2")
        if distance_meters is None:
            missing.append("DISTANCE")
        raise ValueError(
            f"Failed to parse calibration file {calib_path}: Missing {', '.join(missing)}"
        )

    return {
        "line1": line1,
        "line2": line2,
        "distance_meters": distance_meters,
    }


def run_stage_one(video_path: Path):
    """
    Stage 1: Extracts reference frame and generates standalone HTML calibration tool.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'.", file=sys.stderr)
        sys.exit(1)

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        print(f"Error: Could not read first frame from '{video_path}'.", file=sys.stderr)
        sys.exit(1)

    image_path, html_path = create_calibration_files(video_path, frame)
    txt_filename = video_path.with_suffix(".txt").name

    print("\n" + "=" * 60)
    print("STAGE 1: CALIBRATION SETUP REQUIRED")
    print("=" * 60)
    print(f"Calibration files have been generated:")
    print(f"  * Reference Image : {image_path}")
    print(f"  * Calibration Tool: {html_path}")
    print("\nInstructions:")
    print(f"  1. Open '{html_path.resolve()}' in your web browser.")
    print("  2. Click 2 points to draw Line 1, and 2 points to draw Line 2.")
    print("  3. Enter the real-world distance between the lines (in meters).")
    print(f"  4. Click 'Done & Download TXT' to save '{txt_filename}'.")
    print(f"  5. Ensure '{txt_filename}' is saved in '{video_path.parent.resolve()}'.")
    print("  6. Run this command again to start Stage 2 (Video Analysis).\n")


def run_stage_two(
    video_path: Path,
    calib_path: Path,
    output_dir: Path,
    debug: bool = False,
    stabilize: bool = True,
    min_area: Optional[int] = None,
    max_distance: float = 200.0,
):
    """
    Stage 2: Processes video with stabilization, tracking, and speed calculation.
    """
    calib_data = parse_calibration_file(calib_path)
    line1 = calib_data["line1"]
    line2 = calib_data["line2"]
    distance_meters = calib_data["distance_meters"]

    if min_area is None:
        min_area = compute_default_min_area(line1, line2)

    print("\n" + "=" * 60)
    print("STAGE 2: VIDEO ANALYSIS & SPEED ESTIMATION")
    print("=" * 60)
    print(f"Video file      : {video_path}")
    print(f"Calibration     : {calib_path} (Distance: {distance_meters}m)")
    print(f"Output directory: {output_dir}")
    print(f"Stabilization   : {'Enabled' if stabilize else 'Disabled'}")
    print(f"Min vehicle area: {min_area} px²")
    print(f"Debug mode      : {'Enabled' if debug else 'Disabled'}")
    print("=" * 60 + "\n")

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_path}'.", file=sys.stderr)
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    # Read reference frame (frame 0)
    ret, ref_frame = cap.read()
    if not ret or ref_frame is None:
        print("Error: Could not read reference frame.", file=sys.stderr)
        cap.release()
        sys.exit(1)

    stabilizer = VideoStabilizer(ref_frame) if stabilize else None
    detector = VehicleDetector(min_area=min_area)
    tracker = CentroidTracker(max_disappeared=15, max_distance=max_distance)
    crossing_manager = CrossingManager(
        line1=line1,
        line2=line2,
        distance_meters=distance_meters,
        video_stem=video_path.stem,
        output_dir=output_dir,
        debug=debug,
    )

    frame_idx = 0
    last_pct_printed = 0
    while True:
        if frame_idx == 0:
            frame = ref_frame
        else:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

        timestamp = frame_idx / fps

        # Apply video stabilization relative to reference frame
        if stabilizer is not None and frame_idx > 0:
            proc_frame, _ = stabilizer.stabilize(frame)
        else:
            proc_frame = frame

        # Detect moving blobs
        rects = detector.detect(proc_frame)

        # Update tracker
        active_objects, deregistered_ids = tracker.update(rects, frame_idx, timestamp)

        # Handle lost vehicles (for debug single-line crossing capture)
        for lost_id in deregistered_ids:
            crossing_manager.handle_lost_vehicle(lost_id)

        # Check line crossing trajectories
        crossing_manager.check_trajectories(
            active_objects=active_objects,
            tracker_history=tracker.history,
            current_frame_idx=frame_idx,
            current_timestamp=timestamp,
            current_frame=proc_frame,
        )

        frame_idx += 1
        pct = int((frame_idx * 100) / total_frames) if total_frames > 0 else 0
        while pct >= last_pct_printed + 5 and last_pct_printed < 100:
            last_pct_printed += 5
            print(f"{last_pct_printed}%", flush=True)

    if last_pct_printed < 100:
        print("100%", flush=True)

    cap.release()
    crossing_manager.finalize_all_remaining()

    completed_count = len(crossing_manager.completed_vehicles)
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print(f"Total frames processed: {frame_idx}")
    print(f"Vehicle events recorded: {completed_count}")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Universal Speed Camera Pipeline with Video Stabilization and Calibration."
    )
    parser.add_argument("video", type=str, help="Path to the input video file.")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode to output single-line crossings marked as 'failed'.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save output images (default: same directory as video).",
    )
    parser.add_argument(
        "--no-stabilize",
        action="store_true",
        help="Disable video stabilization (use raw frames).",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=None,
        help="Minimum contour area in pixels to consider as vehicle (default: auto-calculated proportional to line length squared).",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=200.0,
        help="Maximum distance in pixels to track vehicle centroids between frames (default: 200.0).",
    )

    args = parser.parse_args()
    video_path = Path(args.video)

    if not video_path.exists():
        print(f"Error: Video file '{video_path}' does not exist.", file=sys.stderr)
        sys.exit(1)

    calib_path = video_path.with_suffix(".txt")

    output_dir = Path(args.output_dir) if args.output_dir else video_path.parent

    if not calib_path.exists():
        run_stage_one(video_path)
    else:
        run_stage_two(
            video_path=video_path,
            calib_path=calib_path,
            output_dir=output_dir,
            debug=args.debug,
            stabilize=not args.no_stabilize,
            min_area=args.min_area,
            max_distance=args.max_distance,
        )


if __name__ == "__main__":
    main()
