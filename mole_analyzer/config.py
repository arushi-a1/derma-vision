"""
Central configuration for segmentation and scoring thresholds.

Keeping these in one place makes the analyzer easy to tune/calibrate
against a labeled dataset without hunting through business logic.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SegmentationConfig:
    # Morphological cleanup kernel size (odd integer, pixels)
    morph_kernel_size: int = 5
    # Minimum contour area (in pixels) to be considered a valid lesion
    min_contour_area: int = 150
    # Gaussian blur kernel applied before thresholding to reduce noise
    blur_kernel_size: int = 5
    # Near-black pixels (L* on OpenCV's 0-255 scale) connected to the image
    # edge are treated as dermatoscope vignette / frame, not lesion
    fov_dark_threshold: int = 20
    # Hair removal (black-hat + inpainting) before thresholding
    remove_hair: bool = True
    hair_threshold: int = 12
    # Minimum L* spread inside the field of view to attempt segmentation
    min_contrast: int = 10
    # Outline smoothing strength, as a fraction of sqrt(lesion area)
    smooth_fraction: float = 0.01


@dataclass(frozen=True)
class ScoringConfig:
    # Asymmetry: 0 = perfectly symmetric, 1 = fully asymmetric
    asymmetry_low: float = 0.15
    asymmetry_high: float = 0.30

    # Border irregularity: normalized deviation from a perfect circle
    # (0 = perfect circle, higher = more irregular)
    border_low: float = 0.20
    border_high: float = 0.40

    # Color variation: number of statistically distinct color clusters
    # found inside the lesion mask
    color_clusters_low: int = 2
    color_clusters_high: int = 4

    # Diameter, in millimeters, above which lesions are flagged
    # (6mm is the traditional ABCDE "pencil eraser" rule of thumb)
    diameter_mm_threshold: float = 6.0

    # Relative weight of each criterion in the overall composite score.
    # Diameter is left out (and the rest re-normalized) when no
    # pixels-per-mm calibration is available, since the mm value would
    # then rest on an assumed scale.
    weight_asymmetry: float = 0.30
    weight_border: float = 0.25
    weight_color: float = 0.25
    weight_diameter: float = 0.20

    # Overall composite score cutoffs for the Low / Moderate / Elevated bands
    overall_low: float = 0.25
    overall_high: float = 0.45


@dataclass(frozen=True)
class CalibrationConfig:
    # Default assumption if the user does not provide a reference object
    # for pixel-to-millimeter calibration. Only used to report a rough,
    # clearly-labelled mm estimate; an uncalibrated diameter is not banded
    # and does not count toward the overall score.
    default_pixels_per_mm: float = 10.0


SEGMENTATION = SegmentationConfig()
SCORING = ScoringConfig()
CALIBRATION = CalibrationConfig()
