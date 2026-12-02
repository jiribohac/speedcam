"""
Unit tests for CentroidTracker.
"""

from tracker import CentroidTracker


def test_tracker_register_and_deregister():
    tracker = CentroidTracker(max_disappeared=2, max_distance=50.0)

    # Initial frame with 1 object
    rects = [(10, 10, 20, 20)]  # centroid: (20, 20)
    objects, deregistered = tracker.update(rects, frame_idx=0, timestamp=0.0)
    assert len(objects) == 1
    assert 1 in objects
    assert objects[1] == (20, 20)
    assert deregistered == []

    # Frame 1: object moves slightly
    rects = [(15, 15, 20, 20)]  # centroid: (25, 25)
    objects, deregistered = tracker.update(rects, frame_idx=1, timestamp=0.1)
    assert len(objects) == 1
    assert objects[1] == (25, 25)
    assert deregistered == []

    # Frame 2: object disappears
    objects, deregistered = tracker.update([], frame_idx=2, timestamp=0.2)
    assert len(objects) == 1
    assert deregistered == []

    # Frame 3: object disappears again
    objects, deregistered = tracker.update([], frame_idx=3, timestamp=0.3)
    assert len(objects) == 1
    assert deregistered == []

    # Frame 4: object exceeds max_disappeared=2, should be deregistered
    objects, deregistered = tracker.update([], frame_idx=4, timestamp=0.4)
    assert len(objects) == 0
    assert deregistered == [1]
