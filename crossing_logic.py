"""
Crossing Logic Module
Detects when tracked vehicle trajectories intersect calibration lines,
computes vehicle speed, and saves annotated verification images.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import cv2
import numpy as np


def ccw(A: tuple[float, float], B: tuple[float, float], C: tuple[float, float]) -> bool:
    """Tests whether three points are listed in counter-clockwise order."""
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """
    Returns True if line segment (p1, p2) intersects segment (q1, q2).
    """
    return (ccw(p1, q1, q2) != ccw(p2, q1, q2)) and (ccw(p1, p2, q1) != ccw(p1, p2, q2))


def dist_point_to_segment(
    pt: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> float:
    """Calculates minimum distance from a point to a line segment."""
    x, y = pt
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return np.hypot(x - x1, y - y1)
    t = ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return np.hypot(x - proj_x, y - proj_y)


@dataclass
class LineCrossingEvent:
    line_id: int  # 1 or 2
    frame_idx: int
    timestamp: float
    centroid: tuple[int, int]
    frame_image: np.ndarray
    bbox: Optional[tuple[int, int, int, int]] = None


class CrossingManager:
    def __init__(
        self,
        line1: list[tuple[int, int]],
        line2: list[tuple[int, int]],
        distance_meters: float,
        video_stem: str,
        output_dir: Path,
        debug: bool = False,
    ):
        self.line1 = (tuple(line1[0]), tuple(line1[1]))
        self.line2 = (tuple(line2[0]), tuple(line2[1]))
        self.distance_meters = distance_meters
        self.video_stem = video_stem
        self.output_dir = output_dir
        self.debug = debug

        # Per-vehicle tracking: vehicle_id -> list of LineCrossingEvent
        self.vehicle_crossings: dict[int, list[LineCrossingEvent]] = {}
        # Track which line was crossed to prevent duplicate triggers
        self.crossed_lines: dict[int, set[int]] = {}
        # Keep track of completed vehicle IDs
        self.completed_vehicles: set[int] = set()
        # Incremental sequential counter for output vehicles
        self.vehicle_counter: int = 0

    def check_trajectories(
        self,
        active_objects: dict[int, tuple[int, int]],
        tracker_history: dict[int, list],
        current_frame_idx: int,
        current_timestamp: float,
        current_frame: np.ndarray,
    ):
        """
        Checks moving trajectory between previous and current centroid for each active object.
        """
        for vehicle_id, curr_pt in active_objects.items():
            if vehicle_id in self.completed_vehicles:
                continue

            hist = tracker_history.get(vehicle_id, [])
            if len(hist) < 2:
                continue

            prev_pt = hist[-2][2]  # previous centroid (x, y)
            curr_bbox = hist[-1][3] if len(hist[-1]) > 3 else None

            if vehicle_id not in self.vehicle_crossings:
                self.vehicle_crossings[vehicle_id] = []
                self.crossed_lines[vehicle_id] = set()

            already_crossed = self.crossed_lines[vehicle_id]

            # Check Line 1
            if 1 not in already_crossed:
                if segments_intersect(prev_pt, curr_pt, self.line1[0], self.line1[1]):
                    event = LineCrossingEvent(
                        line_id=1,
                        frame_idx=current_frame_idx,
                        timestamp=current_timestamp,
                        centroid=curr_pt,
                        frame_image=current_frame.copy(),
                        bbox=curr_bbox,
                    )
                    self.vehicle_crossings[vehicle_id].append(event)
                    already_crossed.add(1)
                    self._check_double_crossing(vehicle_id)
                    continue

            # Check Line 2
            if 2 not in already_crossed:
                if segments_intersect(prev_pt, curr_pt, self.line2[0], self.line2[1]):
                    event = LineCrossingEvent(
                        line_id=2,
                        frame_idx=current_frame_idx,
                        timestamp=current_timestamp,
                        centroid=curr_pt,
                        frame_image=current_frame.copy(),
                        bbox=curr_bbox,
                    )
                    self.vehicle_crossings[vehicle_id].append(event)
                    already_crossed.add(2)
                    self._check_double_crossing(vehicle_id)
                    continue

    def _check_double_crossing(self, vehicle_id: int):
        events = self.vehicle_crossings.get(vehicle_id, [])
        if len(events) == 2:
            self._finalize_success(vehicle_id, events[0], events[1])
            self.completed_vehicles.add(vehicle_id)

    def handle_lost_vehicle(self, vehicle_id: int):
        """Called when a vehicle is deregistered by the tracker."""
        if vehicle_id in self.completed_vehicles:
            return

        events = self.vehicle_crossings.get(vehicle_id, [])
        if len(events) == 1 and self.debug:
            # Single line crossed and debug mode active -> save with "failed" speed
            self._finalize_failed(vehicle_id, events[0])

        self.completed_vehicles.add(vehicle_id)

    def finalize_all_remaining(self):
        """Called at end of video to flush any debug events."""
        for vehicle_id in list(self.vehicle_crossings.keys()):
            if vehicle_id not in self.completed_vehicles:
                self.handle_lost_vehicle(vehicle_id)

    def _annotate_and_save_frame(
        self,
        event: LineCrossingEvent,
        vehicle_seq: int,
        speed_str: str,
        display_speed: Optional[str] = None,
    ):
        img = event.frame_image.copy()

        # Draw reference lines
        cv2.line(img, self.line1[0], self.line1[1], (0, 255, 0), 2)
        cv2.line(img, self.line2[0], self.line2[1], (255, 128, 0), 2)

        # Draw vehicle bounding box and label if available
        if event.bbox is not None:
            bx, by, bw, bh = event.bbox
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)
            label = f"#{vehicle_seq:04d}"
            cv2.putText(
                img,
                label,
                (bx, max(25, by - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Draw vehicle centroid
        cv2.circle(img, event.centroid, 6, (0, 0, 255), -1)

        # Timestamp and speed annotation
        sec = int(event.timestamp)
        millis = int(round((event.timestamp - sec) * 1000))
        time_text = f"Time: {sec:04d}.{millis:03d}s | Line: {event.line_id}"
        speed_text = f"Speed: {display_speed if display_speed else speed_str}"

        cv2.putText(
            img,
            time_text,
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            time_text,
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            img,
            speed_text,
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        color = (0, 255, 0) if speed_str != "failed" else (0, 0, 255)
        cv2.putText(
            img,
            speed_text,
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
            cv2.LINE_AA,
        )

        filename = f"{self.video_stem}-{vehicle_seq:04d}-{sec:04d}.{millis:03d}-{speed_str}.jpg"
        out_path = self.output_dir / filename
        cv2.imwrite(str(out_path), img)
        print(f"Saved: {out_path}")

    def _finalize_success(
        self,
        vehicle_id: int,
        first_event: LineCrossingEvent,
        second_event: LineCrossingEvent,
    ):
        self.vehicle_counter += 1
        vehicle_seq = self.vehicle_counter

        delta_t = abs(second_event.timestamp - first_event.timestamp)
        if delta_t > 0:
            speed_m_s = self.distance_meters / delta_t
            speed_km_h = speed_m_s * 3.6
            speed_str = f"{speed_km_h:08.3f}"
            display_speed = f"{speed_km_h:.1f} km/h"
        else:
            speed_str = "failed"
            display_speed = "Unknown"

        # Write first frame (buffered until speed calculation is ready)
        self._annotate_and_save_frame(
            first_event, vehicle_seq, speed_str, display_speed
        )
        # Write second frame
        self._annotate_and_save_frame(
            second_event, vehicle_seq, speed_str, display_speed
        )

    def _finalize_failed(self, vehicle_id: int, single_event: LineCrossingEvent):
        self.vehicle_counter += 1
        vehicle_seq = self.vehicle_counter

        speed_str = "failed"
        display_speed = "Failed (only one line crossed)"
        self._annotate_and_save_frame(
            single_event, vehicle_seq, speed_str, display_speed
        )
