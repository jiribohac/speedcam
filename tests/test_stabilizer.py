"""
Unit tests for VideoStabilizer.
"""

import cv2
import numpy as np
from stabilizer import VideoStabilizer


def test_stabilizer_realigns_shifted_frame():
    # Create reference frame with high contrast corner patterns
    ref = np.zeros((200, 200, 3), dtype=np.uint8)
    for x in range(30, 170, 30):
        for y in range(30, 170, 30):
            cv2.rectangle(ref, (x, y), (x + 10, y + 10), (255, 255, 255), -1)

    stabilizer = VideoStabilizer(ref)

    # Shift frame by (dx=4, dy=3)
    M = np.float32([[1, 0, 4], [0, 1, 3]])
    shifted = cv2.warpAffine(ref, M, (200, 200))

    stabilized, transform = stabilizer.stabilize(shifted)

    # Verify stabilized output shape and transformation matrix
    assert stabilized.shape == ref.shape
    assert transform.shape == (3, 3)

    # Difference in the inner region (away from borders) should be near zero
    diff = cv2.absdiff(ref[20:180, 20:180], stabilized[20:180, 20:180])
    assert np.mean(diff) < 10.0
