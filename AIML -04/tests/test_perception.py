from perception_stack.perception import PerceptionStack


def test_nearest_in_path():
    w, h = 960, 540
    dets = [
        # Obstacle far to the left (cx = 100, out of ego band)
        {"xyxy": [50, 200, 150, 300], "dist_midas_m": 5.0, "dist_pinhole_m": 5.0},
        # Obstacle right in the center corridor (cx = 480, distance 12.0m)
        {"xyxy": [450, 250, 510, 350], "dist_midas_m": 12.0, "dist_pinhole_m": 12.0},
        # Obstacle in center corridor further away (cx = 480, distance 25.0m)
        {"xyxy": [460, 220, 500, 280], "dist_midas_m": 25.0, "dist_pinhole_m": 25.0},
    ]

    near = PerceptionStack.nearest_in_path(dets, w, h, band=0.40)
    assert near is not None
    # Should pick the 12.0m obstacle in the center, ignoring the 5.0m obstacle on the extreme left
    assert abs(near - 12.0) < 1e-3


def test_nearest_in_path_empty():
    w, h = 960, 540
    assert PerceptionStack.nearest_in_path([], w, h) is None
