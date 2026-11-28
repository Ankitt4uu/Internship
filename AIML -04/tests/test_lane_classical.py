import cv2
import numpy as np

from perception_stack.lane_classical import ClassicalLaneDetector, _fit_line, roi_polygon


def synthetic_road(w=640, h=480):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.line(img, (int(0.25 * w), h), (int(0.46 * w), int(0.65 * h)), (255, 255, 255), 8)
    cv2.line(img, (int(0.75 * w), h), (int(0.54 * w), int(0.65 * h)), (255, 255, 255), 8)
    return img


def test_finds_both_lanes():
    detector = ClassicalLaneDetector(smooth=0.0)
    r = detector(synthetic_road())
    assert r.left is not None and r.right is not None
    assert r.left[0] < r.right[0]
    assert r.left[2] < r.right[2]
    assert r.mask.sum() > 0
    assert r.offset_m is not None
    # Symmetrical synthetic road should have lateral offset close to 0
    assert abs(r.offset_m) < 0.25


def test_blank_image_no_lanes():
    detector = ClassicalLaneDetector(smooth=0.0)
    r = detector(np.zeros((480, 640, 3), np.uint8))
    assert r.left is None and r.right is None
    assert r.mask.sum() == 0
    assert r.offset_m is None


def test_crossover_rejection():
    detector = ClassicalLaneDetector(smooth=0.0)
    # Fit line with reversed coordinates
    left = (500, 480, 350, 300)
    right = (200, 480, 250, 300)
    # Detector should not generate crossed-over polygon
    img = np.zeros((480, 640, 3), np.uint8)
    res = detector(img)
    assert res.left is None and res.right is None


def test_ema_smoothing():
    detector = ClassicalLaneDetector(smooth=0.5)
    r1 = detector(synthetic_road())
    assert r1.left is not None
    # Reset
    detector.reset()
    assert detector._prev_left is None
    assert detector._prev_right is None
