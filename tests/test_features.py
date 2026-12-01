"""
Unit tests for feature extraction, using synthetic images with known
ground-truth shape properties (a circle should score low on asymmetry
and border irregularity; a jagged star should score high).
"""

import numpy as np
import cv2
import pytest

from mole_analyzer.features import (
    compute_asymmetry,
    compute_border_irregularity,
    compute_color_variation,
    compute_diameter,
)
from mole_analyzer.segmentation import segment_lesion, SegmentationError


def make_circle_image(size=200, radius=60, color=(60, 40, 30), bg=(210, 180, 160)):
    img = np.full((size, size, 3), bg, dtype=np.uint8)
    cv2.circle(img, (size // 2, size // 2), radius, color, -1)
    return img


def make_star_image(size=200, color=(60, 40, 30), bg=(210, 180, 160)):
    img = np.full((size, size, 3), bg, dtype=np.uint8)
    center = np.array([size // 2, size // 2])
    outer_r, inner_r = 80, 25
    points = []
    for i in range(10):
        r = outer_r if i % 2 == 0 else inner_r
        angle = np.pi * i / 5
        points.append(center + r * np.array([np.cos(angle), np.sin(angle)]))
    pts = np.array(points, dtype=np.int32)
    cv2.fillPoly(img, [pts], color)
    return img


def make_offcenter_blob_image(size=200, color=(60, 40, 30), bg=(210, 180, 160)):
    img = np.full((size, size, 3), bg, dtype=np.uint8)
    cv2.ellipse(img, (size // 2 + 30, size // 2), (50, 20), 20, 0, 360, color, -1)
    cv2.circle(img, (size // 2 - 20, size // 2 - 20), 15, color, -1)
    return img


class TestSegmentation:
    def test_segments_a_clear_circle(self):
        img = make_circle_image()
        result = segment_lesion(img)
        assert result.mask.sum() > 0
        area = cv2.contourArea(result.contour)
        expected_area = np.pi * 60 ** 2
        assert abs(area - expected_area) / expected_area < 0.25

    def test_raises_on_blank_image(self):
        blank = np.full((100, 100, 3), 200, dtype=np.uint8)
        with pytest.raises(SegmentationError):
            segment_lesion(blank)


class TestAsymmetry:
    def test_circle_is_near_symmetric(self):
        img = make_circle_image()
        seg = segment_lesion(img)
        score = compute_asymmetry(seg.mask)
        assert score < 0.1

    def test_irregular_blob_is_more_asymmetric_than_circle(self):
        circle_img = make_circle_image()
        blob_img = make_offcenter_blob_image()

        circle_score = compute_asymmetry(segment_lesion(circle_img).mask)
        blob_score = compute_asymmetry(segment_lesion(blob_img).mask)

        assert blob_score > circle_score


class TestBorderIrregularity:
    def test_circle_has_low_irregularity(self):
        img = make_circle_image()
        seg = segment_lesion(img)
        score = compute_border_irregularity(seg.contour)
        assert score < 0.15

    def test_star_has_higher_irregularity_than_circle(self):
        circle_score = compute_border_irregularity(segment_lesion(make_circle_image()).contour)
        star_score = compute_border_irregularity(segment_lesion(make_star_image()).contour)
        assert star_score > circle_score


class TestDiameter:
    def test_diameter_scales_with_calibration(self):
        img = make_circle_image(radius=60)
        seg = segment_lesion(img)
        px, mm_default, estimated = compute_diameter(seg.contour, pixels_per_mm=None)
        _, mm_calibrated, not_estimated = compute_diameter(seg.contour, pixels_per_mm=20.0)

        assert estimated is True
        assert not_estimated is False
        assert px == pytest.approx(120, abs=5)
        assert mm_calibrated == pytest.approx(px / 20.0)
        assert mm_default != mm_calibrated


def make_ellipse_image(angle, size=300, axes=(100, 35), color=(60, 40, 30), bg=(210, 180, 160)):
    img = np.full((size, size, 3), bg, dtype=np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), axes, angle, 0, 360, color, -1)
    return img


class TestAsymmetryRotationInvariance:
    @pytest.mark.parametrize("angle", [0, 20, 35, 45, 70, 90, 135])
    def test_rotated_ellipse_is_symmetric(self, angle):
        # A symmetric shape must stay symmetric no matter how the photo
        # is oriented; measuring along image axes used to score ~0.7 here.
        score = compute_asymmetry(segment_lesion(make_ellipse_image(angle)).mask)
        assert score < 0.1

    def test_lesion_near_crop_edge(self):
        img = np.full((200, 200, 3), (210, 180, 160), dtype=np.uint8)
        cv2.circle(img, (45, 100), 40, (60, 40, 30), -1)
        assert compute_asymmetry(segment_lesion(img).mask) < 0.1


class TestLesionSelection:
    def test_prefers_central_lesion_over_larger_dark_corner(self):
        img = make_circle_image(size=300, radius=30)
        img[:120, :120] = (40, 30, 25)  # dark vignette corner, larger than the lesion
        seg = segment_lesion(img)
        (cx, cy), radius = cv2.minEnclosingCircle(seg.contour)
        assert abs(cx - 150) < 3 and abs(cy - 150) < 3
        assert radius == pytest.approx(30, abs=3)


class TestColorVariation:
    def test_uniform_lesion_has_one_color(self):
        img = make_circle_image()
        count, score = compute_color_variation(img, segment_lesion(img).mask)
        assert count == 1
        assert score == 0.0

    def test_multitone_lesion_has_more_colors(self):
        img = make_circle_image()
        cv2.circle(img, (100, 100), 20, (20, 10, 10), -1)
        cv2.circle(img, (120, 90), 10, (150, 60, 60), -1)
        count, score = compute_color_variation(img, segment_lesion(img).mask)
        assert count >= 2
        assert score > 0.0
