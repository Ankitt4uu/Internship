import math
import numpy as np

from perception_stack.depth import KNOWN_HEIGHT_M, focal_from_hfov, pinhole_distance


def test_focal_from_hfov():
    # 90 deg FOV on 960 width: focal = (960/2) / tan(45 deg) = 480 / 1.0 = 480.0
    f = focal_from_hfov(960, 90.0)
    assert abs(f - 480.0) < 1e-4

    # 60 deg FOV on 640 width
    f60 = focal_from_hfov(640, 60.0)
    expected = 320.0 / math.tan(math.radians(30.0))
    assert abs(f60 - expected) < 1e-3


def test_pinhole_distance():
    focal = 721.0  # KITTI standard focal length
    # Car height = 1.5m. If bounding box height is 72.1 px, distance should be 15.0m
    d_car = pinhole_distance(72.1, "car", focal)
    assert d_car is not None
    assert abs(d_car - 15.0) < 0.1

    # Pedestrian height = 1.7m. If bbox height is 85 px, distance should be ~14.42m
    d_ped = pinhole_distance(85.0, "pedestrian", focal)
    assert d_ped is not None
    assert abs(d_ped - (721.0 * 1.7 / 85.0)) < 1e-3

    # Unknown class or too small box
    assert pinhole_distance(50.0, "unknown_obstacle_xyz", focal) is None
    assert pinhole_distance(3.0, "car", focal) is None


def test_box_inv_depth_patch():
    from perception_stack.depth import MidasDepth
    depth_map = np.ones((100, 100), dtype=float) * 5.0
    depth_map[20:80, 20:80] = 12.0
    val = MidasDepth.box_inv_depth(depth_map, [20, 20, 80, 80])
    assert abs(val - 12.0) < 1e-4
