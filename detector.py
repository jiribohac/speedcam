"""
Motion Detector Module
Uses OpenCV MOG2 background subtraction with morphological filtering
to detect moving vehicle blobs.
"""

import cv2
import numpy as np


class VehicleDetector:
    def __init__(
        self,
        history: int = 300,
        var_threshold: float = 40.0,
        min_area: int = 3000,
        detect_shadows: bool = False,
    ):
        self.min_area = min_area
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self.dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """
        Applies background subtraction and extracts bounding boxes (x, y, w, h)
        for contours larger than min_area.
        """
        fg_mask = self.subtractor.apply(frame)

        # Remove small speckles (leaves, shadows, sensor noise)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel)
        # Dilate to merge broken vehicle parts into a single blob
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, self.dilate_kernel)

        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        boxes = []
        for c in contours:
            area = cv2.contourArea(c)
            if area >= self.min_area:
                x, y, w, h = cv2.boundingRect(c)
                boxes.append((x, y, w, h))

        return boxes
