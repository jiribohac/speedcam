"""
Video Stabilizer Module
Stabilizes video frames relative to a reference frame (the first frame)
to handle handheld camera jitter and motion.
"""

import cv2
import numpy as np


class VideoStabilizer:
    def __init__(self, reference_frame: np.ndarray, max_features: int = 1000):
        """
        Initializes the stabilizer with a reference frame (frame 0).
        All subsequent frames are registered and warped back to this coordinate space.
        """
        self.ref_frame = reference_frame.copy()
        self.height, self.width = reference_frame.shape[:2]
        self.ref_gray = cv2.cvtColor(reference_frame, cv2.COLOR_BGR2GRAY)

        # Detect features in reference frame
        # We use GoodFeaturesToTrack (Shi-Tomasi corner detector)
        self.prev_gray = self.ref_gray.copy()
        
        # Cumulative transformation matrix (3x3) relative to reference frame
        self.cumulative_transform = np.eye(3, dtype=np.float32)

    def stabilize(self, current_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculates motion from previous frame to current frame, updates the
        cumulative transform relative to the reference frame, and warps current_frame.
        
        Returns:
            stabilized_frame: np.ndarray warped to match reference frame
            transform_matrix: 3x3 matrix mapping current frame to reference frame
        """
        curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)

        # Find features on previous frame
        p0 = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=500,
            qualityLevel=0.01,
            minDistance=30,
            blockSize=3,
        )

        if p0 is not None and len(p0) > 10:
            # Track points to current frame using Lucas-Kanade optical flow
            p1, status, err = cv2.calcOpticalFlowPyrLK(
                self.prev_gray,
                curr_gray,
                p0,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            )

            # Filter valid points
            good_p0 = p0[status == 1]
            good_p1 = p1[status == 1]

            if len(good_p0) > 10:
                # Estimate 2D affine partial transformation (translation, rotation, scale)
                # using RANSAC to be robust against moving vehicles and swaying trees
                affine_matrix, inliers = cv2.estimateAffinePartial2D(
                    good_p1, good_p0, method=cv2.RANSAC, ransacReprojThreshold=3.0
                )

                if affine_matrix is not None:
                    # Convert 2x3 affine to 3x3 homogeneous matrix
                    step_transform = np.eye(3, dtype=np.float32)
                    step_transform[:2, :] = affine_matrix

                    # Update cumulative transformation: ref -> curr
                    self.cumulative_transform = self.cumulative_transform @ step_transform

        self.prev_gray = curr_gray

        # Extract 2x3 affine from cumulative transform to warp current frame to reference frame
        warp_affine = self.cumulative_transform[:2, :]
        stabilized = cv2.warpAffine(
            current_frame,
            warp_affine,
            (self.width, self.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

        return stabilized, self.cumulative_transform
