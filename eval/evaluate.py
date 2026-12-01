"""
Held-out evaluation of melanoma-vs-nevus discrimination.

    python eval/evaluate.py <data_dir> <name>=<features.csv> [<name>=<features.csv> ...] [--export <name>]

With --export, the learned model for that run is written to
mole_analyzer/model.json, which the app uses for its overall score.

Protocol
--------
* Lesion-level split: every lesion_id goes wholly to train (70%) or test
  (30%), stratified by class, fixed seed. HAM10000 has several images of
  some lesions, so an image-level split would leak.
* Anything fitted (logistic-regression weights, operating thresholds) is
  fitted on train only. All reported metrics are on the held-out test set.
* Images the pipeline can't segment are kept and scored as the most
  suspicious possible value ("refer for review"), so failures cost
  specificity instead of silently disappearing.
* AUC 95% CIs come from 2,000 bootstrap resamples of test *lesions*.
* Operating points: thresholds reaching 85% ("Elevated", refer) and 95%
  ("Moderate") sensitivity on train are frozen and applied to test
  (screening favors sensitivity). Hand-set scores are also reported at the
  band cutoffs each version actually shipped with.
* The learned model's feature set (A, B, C; no relative diameter) was chosen
  by 5-fold lesion-grouped cross-validation on train only: relative
  diameter added no AUC (0.766 with vs 0.766 without) and depends on how
  the photo is cropped, so the deployable model leaves it out.
* Before/after differences get paired bootstrap CIs (same resampled
  lesions for both methods).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TEST_FRACTION = 0.30
TARGET_SENSITIVITY = 0.85        # "Elevated concern" / refer
MODERATE_SENSITIVITY = 0.95      # "Moderate concern" and above
N_BOOTSTRAP = 2000
REFER_SCORE = 1e6  # score given to images that fail segmentation (above any real score)
MODEL_FEATURES = ["asymmetry", "border", "color_count", "color_score"]
REPORT_FEATURES = MODEL_FEATURES + ["rel_diameter"]
REPO = Path(__file__).resolve().parent.parent


def load_meta(data_dir: Path) -> dict[str, dict]:
    return {m["isic_id"]: m for m in json.loads((data_dir / "metadata.json").read_text())}


def lesion_split(meta: dict[str, dict]) -> set[str]:
    """Returns the set of test lesion_ids."""
    rng = np.random.default_rng(SEED)
    test = set()
    for label in ("melanoma", "nevus"):
        lesions = sorted({m["lesion_id"] for m in meta.values() if m["label"] == label})
        rng.shuffle(lesions)
        test.update(lesions[: round(len(lesions) * TEST_FRACTION)])
    return test


def load_features(path: Path, meta: dict[str, dict]) -> dict[str, dict]:
    rows = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["isic_id"] not in meta:
                continue
            r["ok"] = r["ok"] == "1"
            for k in ("seconds", "overall_score", "asymmetry", "border", "color_count",
                      "color_score", "diameter_px", "image_w"):
                r[k] = float(r[k]) if r.get(k) not in (None, "") else np.nan
            r["rel_diameter"] = r["diameter_px"] / r["image_w"] if r["ok"] else np.nan
            rows[r["isic_id"]] = r
    return rows


def threshold_for_sensitivity(y: np.ndarray, s: np.ndarray, target: float) -> float:
    """Highest threshold whose sensitivity (s >= t) on (y, s) is >= target."""
    pos = np.sort(s[y == 1])[::-1]
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[max(0, k)])


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return {"sensitivity": sens, "specificity": spec, "balanced_accuracy": (sens + spec) / 2,
            "precision": prec, "f1_melanoma": f1, "tp": tp, "fn": fn, "tn": tn, "fp": fp}


def bootstrap_auc(y: np.ndarray, s: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    aucs = []
    for _ in range(N_BOOTSTRAP):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in sample])
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def paired_delta(y: np.ndarray, a: np.ndarray, b: np.ndarray, groups: np.ndarray) -> dict:
    """AUC(b) - AUC(a) with a paired lesion-level bootstrap 95% CI."""
    rng = np.random.default_rng(SEED)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    deltas = []
    for _ in range(N_BOOTSTRAP):
        idx = np.concatenate([idx_by_group[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        if len(np.unique(y[idx])) == 2:
            deltas.append(roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta_auc": float(roc_auc_score(y, b) - roc_auc_score(y, a)),
            "ci95": [float(lo), float(hi)], "p_le_0": float(np.mean(np.array(deltas) <= 0))}


def evaluate_scores(name, y_tr, s_tr, y_te, s_te, g_te, extra=None) -> dict:
    auc = roc_auc_score(y_te, s_te)
    lo, hi = bootstrap_auc(y_te, s_te, g_te)
    t = threshold_for_sensitivity(y_tr, s_tr, TARGET_SENSITIVITY)
    out = {"name": name, "auc": auc, "auc_ci95": [lo, hi], "threshold": t,
           "at_operating_point": binary_metrics(y_te, (s_te >= t).astype(int)),
           "scores_test": s_te}
    fpr, tpr, _ = roc_curve(y_te, s_te)
    out["roc"] = {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()}
    if extra:
        out.update(extra)
    return out


def main() -> None:
    args = sys.argv[1:]
    export = None
    if "--export" in args:
        i = args.index("--export"); export = args[i + 1]; del args[i:i + 2]
    data_dir = Path(args[0])
    runs = dict(arg.split("=", 1) for arg in args[1:])
    meta = load_meta(data_dir)
    test_lesions = lesion_split(meta)

    # Only images every run has a row for, so all methods see identical sets.
    tables = {name: load_features(Path(p), meta) for name, p in runs.items()}
    ids = sorted(set.intersection(*(set(t) for t in tables.values())))
    is_test = np.array([meta[i]["lesion_id"] in test_lesions for i in ids])
    y = np.array([meta[i]["label"] == "melanoma" for i in ids], dtype=int)
    groups = np.array([meta[i]["lesion_id"] for i in ids])
    tr, te = ~is_test, is_test

    report = {
        "protocol": {
            "dataset": "HAM10000 (ISIC Archive collection 212), melanoma vs nevus",
            "split": f"lesion-level, stratified, {int((1 - TEST_FRACTION) * 100)}/{int(TEST_FRACTION * 100)}, seed {SEED}",
            "operating_point": f"threshold reaching {TARGET_SENSITIVITY:.0%} sensitivity on train, applied to test",
            "segmentation_failures": "scored as most suspicious (referred)",
            "auc_ci": f"{N_BOOTSTRAP} lesion-level bootstrap resamples",
        },
        "data": {
            split: {
                "images": int(mask.sum()),
                "lesions": int(len(np.unique(groups[mask]))),
                "melanoma_images": int(y[mask].sum()),
                "nevus_images": int((1 - y[mask]).sum()),
                "melanoma_fraction": float(y[mask].mean()),
            }
            for split, mask in (("train", tr), ("test", te))
        },
        "confirmation": {
            label: _count([meta[i]["confirm_type"] or "not recorded" for i in ids if meta[i]["label"] == label])
            for label in ("melanoma", "nevus")
        },
        "results": [],
        "feature_auc_test": {},
    }

    for name, table in tables.items():
        ok = np.array([table[i]["ok"] for i in ids])
        secs = np.array([table[i]["seconds"] for i in ids])
        hand = np.array([table[i]["overall_score"] if table[i]["ok"] else REFER_SCORE for i in ids])
        common = {"segmentation_failure_rate_test": float(1 - ok[te].mean()),
                  "median_seconds_per_image": float(np.median(secs))}

        # (a) The score exactly as shipped in this version, also at its own band cutoffs.
        bands = np.array([table[i]["overall_band"] if table[i]["ok"] else "Elevated concern" for i in ids])
        shipped = {
            "moderate_or_above": binary_metrics(y[te], (bands[te] != "Low concern").astype(int)),
            "elevated": binary_metrics(y[te], (bands[te] == "Elevated concern").astype(int)),
        }
        report["results"].append(evaluate_scores(
            f"{name}: hand-set ABCD score", y[tr], hand[tr], y[te], hand[te], groups[te],
            {**common, "at_shipped_bands": shipped}))

        # (b) Same features, weights learned on train (logistic regression).
        X = np.array([[table[i][f] for f in MODEL_FEATURES] for i in ids], dtype=float)
        fit = ok & tr
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        model.fit(X[fit], y[fit])
        learned = np.full(len(ids), REFER_SCORE)
        learned[ok] = model.predict_proba(X[ok])[:, 1]
        t_mod = threshold_for_sensitivity(y[tr], learned[tr], MODERATE_SENSITIVITY)
        coefs = dict(zip(MODEL_FEATURES, model[-1].coef_[0].round(3).tolist()))
        result = evaluate_scores(
            f"{name}: learned ABCD weights", y[tr], learned[tr], y[te], learned[te], groups[te],
            {**common, "standardized_coefficients": coefs})
        result["at_moderate_threshold"] = binary_metrics(y[te], (learned[te] >= t_mod).astype(int))
        report["results"].append(result)

        if name == export:
            export_model(model, result["threshold"], t_mod, report)

        # Per-criterion discrimination on test (successfully segmented images).
        m = ok & te
        Xr = np.array([[table[i][f] for f in REPORT_FEATURES] for i in ids], dtype=float)
        report["feature_auc_test"][name] = {
            f: float(roc_auc_score(y[m], Xr[m, j])) for j, f in enumerate(REPORT_FEATURES)
        }

    # Before/after comparisons on identical test images.
    by_name = {r["name"]: r["scores_test"] for r in report["results"]}
    report["comparisons"] = {}
    names = list(by_name)
    for a, b in [(names[0], names[2]), (names[0], names[3]), (names[1], names[3])] if len(names) >= 4 else []:
        report["comparisons"][f"{b}  vs  {a}"] = paired_delta(y[te], by_name[a], by_name[b], groups[te])
    for r in report["results"]:
        del r["scores_test"]

    out = Path(__file__).parent / "results.json"
    out.write_text(json.dumps(report, indent=2))
    print_summary(report)


def export_model(model, t_elevated: float, t_moderate: float, report: dict) -> None:
    scaler, lr = model[0], model[-1]
    out = {
        "description": "Logistic regression over ABCD features, fit on the HAM10000 train split "
                       "(see eval/README.md). Score = P(melanoma) under balanced class weights; "
                       "not a calibrated probability.",
        "features": MODEL_FEATURES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": lr.coef_[0].tolist(),
        "intercept": float(lr.intercept_[0]),
        "threshold_elevated": t_elevated,
        "threshold_moderate": t_moderate,
        "trained_on": report["data"]["train"],
        "split": report["protocol"]["split"],
    }
    path = REPO / "mole_analyzer" / "model.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"exported model -> {path}")


def _count(values: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def print_summary(report: dict) -> None:
    for split, d in report["data"].items():
        print(f"{split}: {d['images']} images / {d['lesions']} lesions, "
              f"{d['melanoma_images']} melanoma ({d['melanoma_fraction']:.1%})")
    print(f"{'method':40} {'AUC':>6} {'95% CI':>15} {'sens':>6} {'spec':>6} {'bal':>6} {'F1':>6} {'fail':>6}")
    for r in report["results"]:
        m = r["at_operating_point"]
        print(f"{r['name']:40} {r['auc']:6.3f} [{r['auc_ci95'][0]:.3f},{r['auc_ci95'][1]:.3f}] "
              f"{m['sensitivity']:6.3f} {m['specificity']:6.3f} {m['balanced_accuracy']:6.3f} "
              f"{m['f1_melanoma']:6.3f} {r['segmentation_failure_rate_test']:6.1%}")
    for name, c in report.get("comparisons", {}).items():
        print(f"ΔAUC {name}: {c['delta_auc']:+.3f} [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]")
    for r in report["results"]:
        for key in ("at_shipped_bands",):
            for band, m in r.get(key, {}).items():
                print(f"{r['name']} @ shipped {band}: sens {m['sensitivity']:.3f} spec {m['specificity']:.3f}")
        if "at_moderate_threshold" in r:
            m = r["at_moderate_threshold"]
            print(f"{r['name']} @ moderate threshold: sens {m['sensitivity']:.3f} spec {m['specificity']:.3f}")
    for name, aucs in report["feature_auc_test"].items():
        print(f"{name} per-feature AUC:", {k: round(v, 3) for k, v in aucs.items()})


if __name__ == "__main__":
    main()
