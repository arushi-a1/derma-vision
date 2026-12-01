"""
Overall risk score: a logistic regression over the ABC features, fitted on
the HAM10000 training split by eval/evaluate.py and stored in model.json.

The bands use two thresholds frozen on the training split:
  * Elevated concern: score >= the threshold reaching 85% sensitivity
  * Moderate concern: score >= the threshold reaching 95% sensitivity
Held-out test performance for these exact parameters is in eval/README.md.

Diameter is not an input: HAM10000 has no physical scale, and relative
size added no discrimination in cross-validation on the training split.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .features import ABCDFeatures

MODEL_PATH = Path(__file__).parent / "model.json"

_FEATURE_GETTERS = {
    "asymmetry": lambda f: f.asymmetry_score,
    "border": lambda f: f.border_irregularity_score,
    "color_count": lambda f: float(f.color_cluster_count),
    "color_score": lambda f: f.color_variation_score,
}


@dataclass(frozen=True)
class LesionModel:
    features: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float
    threshold_elevated: float
    threshold_moderate: float

    def score(self, f: ABCDFeatures) -> float:
        z = self.intercept + sum(
            c * (_FEATURE_GETTERS[name](f) - m) / s
            for name, m, s, c in zip(self.features, self.mean, self.scale, self.coef)
        )
        return 1.0 / (1.0 + math.exp(-z))


@lru_cache(maxsize=1)
def load_model(path: Path = MODEL_PATH) -> LesionModel:
    d = json.loads(path.read_text())
    return LesionModel(
        features=tuple(d["features"]),
        mean=tuple(d["mean"]),
        scale=tuple(d["scale"]),
        coef=tuple(d["coef"]),
        intercept=d["intercept"],
        threshold_elevated=d["threshold_elevated"],
        threshold_moderate=d["threshold_moderate"],
    )
