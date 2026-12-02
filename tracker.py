"""
Centroid Tracker Module
Tracks moving objects across video frames by associating detection centroids.
"""

from collections import OrderedDict
import numpy as np


class CentroidTracker:
    def __init__(self, max_disappeared: int = 15, max_distance: float = 200.0):
        """
        Args:
            max_disappeared: Number of consecutive frames an object can be missing
                             before it is deregistered.
            max_distance: Maximum pixel distance to associate a centroid with an existing ID.
        """
        self.next_object_id = 1
        self.objects = OrderedDict()  # object_id -> (x, y)
        self.disappeared = OrderedDict()  # object_id -> consecutive frames missing
        self.history = OrderedDict()  # object_id -> list of (frame_idx, timestamp_sec, (x, y), bbox)
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid: tuple[int, int], frame_idx: int, timestamp: float, bbox: tuple[int, int, int, int]):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.history[self.next_object_id] = [(frame_idx, timestamp, centroid, bbox)]
        self.next_object_id += 1

    def deregister(self, object_id: int):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(
        self,
        rects: list[tuple[int, int, int, int]],
        frame_idx: int,
        timestamp: float,
    ) -> tuple[dict[int, tuple[int, int]], list[int]]:
        """
        Updates tracking with a list of bounding boxes (x, y, w, h).
        Returns:
            active_objects: dict of currently active objects: {object_id: (cx, cy)}.
            deregistered_ids: list of object IDs deregistered in this step.
        """
        deregistered_ids = []

        # If no detections in current frame
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
                    deregistered_ids.append(object_id)
            return self.objects, deregistered_ids

        # Calculate centroids of input bounding boxes
        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for i, (x, y, w, h) in enumerate(rects):
            input_centroids[i] = (int(x + w / 2.0), int(y + h / 2.0))

        # If currently tracking no objects, register all detections
        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(tuple(input_centroids[i]), frame_idx, timestamp, rects[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            # Compute Euclidean distance between each pair of existing centroid and input centroid
            dists = np.linalg.norm(
                np.array(object_centroids)[:, np.newaxis] - input_centroids[np.newaxis, :],
                axis=2,
            )

            rows = dists.min(axis=1).argsort()
            cols = dists.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue

                if dists[row, col] > self.max_distance:
                    continue

                object_id = object_ids[row]
                new_centroid = tuple(input_centroids[col])
                self.objects[object_id] = new_centroid
                self.disappeared[object_id] = 0
                self.history[object_id].append((frame_idx, timestamp, new_centroid, rects[col]))

                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(dists.shape[0])).difference(used_rows)
            unused_cols = set(range(dists.shape[1])).difference(used_cols)

            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
                    deregistered_ids.append(object_id)

            for col in unused_cols:
                self.register(tuple(input_centroids[col]), frame_idx, timestamp, rects[col])

        return self.objects, deregistered_ids
