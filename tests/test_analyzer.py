"""
End-to-end tests for MoleAnalyzer, report export and the CLI, using the
same synthetic lesion images as the feature tests.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from mole_analyzer.analyzer import MoleAnalyzer, RiskBand
from mole_analyzer.report import save_annotated_overlay, save_json_report, save_text_summary

from test_features import make_circle_image, make_star_image

REPO_ROOT = Path(__file__).resolve().parent.parent


def criterion(result, name):
    return next(c for c in result.criteria if c.name == name)


class TestAnalyzer:
    def test_smooth_circle_is_low_concern(self):
        result = MoleAnalyzer(pixels_per_mm=20.0).analyze(Image.fromarray(make_circle_image()))
        assert result.overall_band is RiskBand.LOW
        assert 0.0 <= result.overall_score <= 1.0

    def test_star_scores_higher_than_circle(self):
        analyzer = MoleAnalyzer(pixels_per_mm=20.0)
        circle = analyzer.analyze(Image.fromarray(make_circle_image()))
        star = analyzer.analyze(Image.fromarray(make_star_image()))
        assert star.overall_score > circle.overall_score

    def test_uncalibrated_diameter_is_not_scored(self):
        # Without calibration the mm value rests on an assumed scale, so it
        # must not be flagged or move the overall score, however big the crop.
        small = MoleAnalyzer().analyze(Image.fromarray(make_circle_image(size=200, radius=40)))
        large = MoleAnalyzer().analyze(Image.fromarray(make_circle_image(size=1200, radius=300)))
        for result in (small, large):
            assert criterion(result, "Diameter").band is RiskBand.NOT_ASSESSED
            assert any("diameter was not measured" in n.lower() for n in result.notes)
        assert large.overall_score == pytest.approx(small.overall_score, abs=0.05)

    def test_calibrated_diameter_is_banded(self):
        img = Image.fromarray(make_circle_image(radius=60))  # 120 px across
        assert criterion(MoleAnalyzer(pixels_per_mm=40.0).analyze(img), "Diameter").band is RiskBand.LOW
        assert criterion(MoleAnalyzer(pixels_per_mm=10.0).analyze(img), "Diameter").band is RiskBand.ELEVATED

    @pytest.mark.parametrize("ppm", [0, -3.0])
    def test_rejects_non_positive_calibration(self, ppm):
        with pytest.raises(ValueError):
            MoleAnalyzer(pixels_per_mm=ppm)

    def test_analyze_pair_reports_growth(self):
        analyzer = MoleAnalyzer(pixels_per_mm=10.0)
        earlier = Image.fromarray(make_circle_image(radius=40))
        later = Image.fromarray(make_circle_image(radius=60))
        _, _, delta = analyzer.analyze_pair(earlier, later)
        assert delta["diameter_mm_delta"] == pytest.approx(4.0, abs=0.5)


class TestReports:
    def test_exports_json_text_and_overlay(self, tmp_path):
        image = Image.fromarray(make_circle_image())
        result = MoleAnalyzer().analyze(image)

        data = json.loads(save_json_report(result, tmp_path / "r.json").read_text())
        assert data["overall_band"] == result.overall_band.value
        assert {c["name"] for c in data["criteria"]} == {
            "Asymmetry", "Border irregularity", "Color variation", "Diameter",
        }

        text = save_text_summary(result, tmp_path / "r.txt").read_text()
        assert "Overall assessment" in text

        overlay = Image.open(save_annotated_overlay(image, result, tmp_path / "o.png"))
        assert overlay.size == image.size


class TestCli:
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(REPO_ROOT / "main.py"), *args],
            capture_output=True, text=True, cwd=REPO_ROOT,
        )

    def test_writes_report(self, tmp_path):
        img_path = tmp_path / "lesion.png"
        Image.fromarray(make_circle_image()).save(img_path)
        proc = self.run_cli("--cli", str(img_path), "--out", str(tmp_path / "out"))
        assert proc.returncode == 0, proc.stderr
        assert (tmp_path / "out" / "mole_report.json").exists()

    def test_missing_file_fails_cleanly(self, tmp_path):
        proc = self.run_cli("--cli", str(tmp_path / "nope.jpg"))
        assert proc.returncode == 1
        assert "Could not open image" in proc.stderr
        assert "Traceback" not in proc.stderr

    def test_rejects_bad_ppm(self, tmp_path):
        proc = self.run_cli("--cli", str(tmp_path / "x.png"), "--ppm", "0")
        assert proc.returncode != 0
        assert "--ppm" in proc.stderr


class TestScoringModel:
    def test_model_file_is_complete(self):
        from mole_analyzer.scoring import _FEATURE_GETTERS, load_model
        model = load_model()
        assert set(model.features) <= set(_FEATURE_GETTERS)
        assert len(model.mean) == len(model.scale) == len(model.coef) == len(model.features)
        assert 0 < model.threshold_moderate < model.threshold_elevated < 1

    def test_band_follows_model_thresholds(self):
        from mole_analyzer.scoring import load_model
        model = load_model()
        for img in (make_circle_image(), make_star_image()):
            result = MoleAnalyzer().analyze(Image.fromarray(img))
            assert 0.0 <= result.overall_score <= 1.0
            expected = (
                RiskBand.ELEVATED if result.overall_score >= model.threshold_elevated
                else RiskBand.MODERATE if result.overall_score >= model.threshold_moderate
                else RiskBand.LOW
            )
            assert result.overall_band is expected
