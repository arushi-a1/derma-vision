"""
High-level orchestration: takes a cropped lesion image, runs segmentation
and ABCD(E) feature extraction, and produces a structured, human-readable
result with a risk banding (NOT a diagnosis -- see README/disclaimer).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np
from PIL import Image

from .config import SCORING
from .features import ABCDFeatures, extract_abcd_features
from .scoring import load_model
from .segmentation import SegmentationResult, segment_lesion


class RiskBand(str, Enum):
    LOW = "Low concern"
    MODERATE = "Moderate concern"
    ELEVATED = "Elevated concern"
    NOT_ASSESSED = "Not assessed"


@dataclass
class CriterionVerdict:
    name: str
    score: float
    band: RiskBand
    detail: str


@dataclass
class AnalysisResult:
    timestamp: str
    features: ABCDFeatures
    criteria: list[CriterionVerdict]
    overall_band: RiskBand
    overall_score: float  # 0-1 weighted composite, higher = more concerning
    notes: list[str] = field(default_factory=list)


def _band_from_thresholds(value: float, low: float, high: float) -> RiskBand:
    if value <= low:
        return RiskBand.LOW
    if value <= high:
        return RiskBand.MODERATE
    return RiskBand.ELEVATED


class MoleAnalyzer:
    """
    Main entry point for analyzing a single lesion image.

    Example:
        analyzer = MoleAnalyzer()
        result = analyzer.analyze(pil_image)
        print(result.overall_band, result.overall_score)
    """

    def __init__(self, pixels_per_mm: Optional[float] = None):
        if pixels_per_mm is not None and pixels_per_mm <= 0:
            raise ValueError("pixels_per_mm must be a positive number.")
        self.pixels_per_mm = pixels_per_mm

    def analyze(self, image: Image.Image) -> AnalysisResult:
        return self.analyze_detailed(image)[0]

    def analyze_detailed(self, image: Image.Image) -> tuple[AnalysisResult, SegmentationResult]:
        """Like analyze(), but also returns the segmentation (mask + contour)."""
        image_rgb = np.array(image.convert("RGB"))

        seg = segment_lesion(image_rgb)
        features = extract_abcd_features(
            image_rgb, seg.mask, seg.contour, self.pixels_per_mm
        )

        criteria = [
            CriterionVerdict(
                name="Asymmetry",
                score=features.asymmetry_score,
                band=_band_from_thresholds(
                    features.asymmetry_score, SCORING.asymmetry_low, SCORING.asymmetry_high
                ),
                detail=f"{features.asymmetry_score:.2f} (0 = symmetric, 1 = fully asymmetric)",
            ),
            CriterionVerdict(
                name="Border irregularity",
                score=features.border_irregularity_score,
                band=_band_from_thresholds(
                    features.border_irregularity_score, SCORING.border_low, SCORING.border_high
                ),
                detail=f"{features.border_irregularity_score:.2f} (0 = perfectly smooth/circular)",
            ),
            CriterionVerdict(
                name="Color variation",
                score=features.color_variation_score,
                # Band on the number of distinct colors, which is what the
                # clinical "C" criterion counts; the 0-1 score (clusters +
                # spread) feeds the weighted composite.
                band=_band_from_thresholds(
                    features.color_cluster_count,
                    SCORING.color_clusters_low,
                    SCORING.color_clusters_high,
                ),
                detail=(
                    f"{features.color_cluster_count} distinct color cluster(s) detected"
                ),
            ),
            self._diameter_verdict(features),
        ]

        # Overall score from the model fitted and evaluated in eval/ (see scoring.py).
        model = load_model()
        overall_score = model.score(features)
        if overall_score >= model.threshold_elevated:
            overall_band = RiskBand.ELEVATED
        elif overall_score >= model.threshold_moderate:
            overall_band = RiskBand.MODERATE
        else:
            overall_band = RiskBand.LOW

        notes = [
            "The overall score combines asymmetry and color features with weights "
            "learned on HAM10000 dermoscopy images (held-out AUC 0.76; see "
            "eval/README.md). Diameter is reported but not part of the score."
        ]
        if features.diameter_is_estimated:
            notes.append(
                "Diameter was not measured because no pixels-per-mm calibration was "
                "given. For a real measurement, photograph a ruler at the same "
                "distance and pass its pixels-per-mm scale (--ppm on the CLI, the "
                "scale field in the web app)."
            )
        notes.append(
            "This tool provides an automated image-processing approximation of "
            "the ABCDE rule for educational purposes only. It is not a diagnosis. "
            "Any lesion of concern should be evaluated by a dermatologist."
        )

        result = AnalysisResult(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            features=features,
            criteria=criteria,
            overall_band=overall_band,
            overall_score=overall_score,
            notes=notes,
        )
        return result, seg

    @staticmethod
    def _diameter_verdict(features: ABCDFeatures) -> CriterionVerdict:
        score = min(features.diameter_mm / SCORING.diameter_mm_threshold, 2.0) / 2
        if features.diameter_is_estimated:
            return CriterionVerdict(
                name="Diameter",
                score=score,
                band=RiskBand.NOT_ASSESSED,
                detail=(
                    f"~{features.diameter_mm:.1f} mm at an assumed scale "
                    "(no calibration; not scored)"
                ),
            )
        return CriterionVerdict(
            name="Diameter",
            score=score,
            band=(
                RiskBand.LOW
                if features.diameter_mm <= SCORING.diameter_mm_threshold
                else RiskBand.ELEVATED
            ),
            detail=f"{features.diameter_mm:.1f} mm",
        )

    def analyze_pair(
        self, earlier: Image.Image, later: Image.Image
    ) -> tuple[AnalysisResult, AnalysisResult, dict]:
        """
        Runs analysis on two images of the same lesion taken at different
        times and reports a simple "Evolution" delta -- the E in ABCDE.
        """
        result_a = self.analyze(earlier)
        result_b = self.analyze(later)

        delta = {
            "asymmetry_delta": result_b.features.asymmetry_score - result_a.features.asymmetry_score,
            "border_delta": result_b.features.border_irregularity_score
            - result_a.features.border_irregularity_score,
            "color_cluster_delta": result_b.features.color_cluster_count
            - result_a.features.color_cluster_count,
            "diameter_mm_delta": result_b.features.diameter_mm - result_a.features.diameter_mm,
            "overall_score_delta": result_b.overall_score - result_a.overall_score,
        }
        return result_a, result_b, delta
