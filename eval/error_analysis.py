"""
Error analysis of the deployed model on the held-out test split.

    python eval/error_analysis.py <data_dir> <deployed_features.csv>

<deployed_features.csv> comes from running extract_features.py with the
current checkout, so overall_score/overall_band are exactly what the app
outputs. Prints: test metrics at the shipped bands, the features of caught
vs missed melanomas and flagged vs cleared nevi, per-feature contributions
to the model's logit, and specificity by how each nevus was confirmed.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evaluate as ev  # noqa: E402
from mole_analyzer.scoring import load_model  # noqa: E402


def main() -> None:
    data_dir, csv_path = Path(sys.argv[1]), Path(sys.argv[2])
    meta = ev.load_meta(data_dir)
    test_lesions = ev.lesion_split(meta)
    table = ev.load_features(csv_path, meta)
    model = load_model()

    ids = [i for i in sorted(table) if meta[i]["lesion_id"] in test_lesions]
    y = np.array([meta[i]["label"] == "melanoma" for i in ids], dtype=int)
    score = np.array([table[i]["overall_score"] if table[i]["ok"] else ev.REFER_SCORE for i in ids])
    band = np.array([table[i]["overall_band"] if table[i]["ok"] else "Elevated concern" for i in ids])

    print(f"deployed model, test AUC {roc_auc_score(y, score):.3f}")
    for name, pred in (("Elevated", band == "Elevated concern"), ("Moderate or above", band != "Low concern")):
        m = ev.binary_metrics(y, pred.astype(int))
        print(f"  @ {name:18} sens {m['sensitivity']:.3f}  spec {m['specificity']:.3f}  "
              f"precision {m['precision']:.3f}  F1 {m['f1_melanoma']:.3f}  "
              f"(TP {m['tp']} FN {m['fn']} TN {m['tn']} FP {m['fp']})")

    flagged = band == "Elevated concern"
    groups = {
        "melanoma caught": [i for i, f, t in zip(ids, flagged, y) if t and f],
        "melanoma missed": [i for i, f, t in zip(ids, flagged, y) if t and not f],
        "nevus flagged": [i for i, f, t in zip(ids, flagged, y) if not t and f],
        "nevus cleared": [i for i, f, t in zip(ids, flagged, y) if not t and not f],
    }
    print("\nmean feature values")
    print(f"  {'':16}" + "".join(f"{k:>14}" for k in ev.REPORT_FEATURES))
    for name, grp in groups.items():
        print(f"  {name:16}" + "".join(f"{np.nanmean([table[i][k] for i in grp]):14.3f}" for k in ev.REPORT_FEATURES)
              + f"   (n={len(grp)})")

    print("\nmean contribution to the model logit (coef x standardized value)")
    for name in ("melanoma caught", "melanoma missed"):
        contrib = np.mean([
            [c * (table[i][f] - m) / s for f, m, s, c in zip(model.features, model.mean, model.scale, model.coef)]
            for i in groups[name]
        ], axis=0)
        print(f"  {name:16}" + "  ".join(f"{f} {v:+.2f}" for f, v in zip(model.features, contrib)))

    print("\nnevus specificity by confirmation type")
    nevi = [i for i, t in zip(ids, y) if not t]
    cleared = set(groups["nevus cleared"])
    for ct, n in Counter(meta[i]["confirm_type"] for i in nevi).most_common():
        grp = [i for i in nevi if meta[i]["confirm_type"] == ct]
        print(f"  {ct:35} n={n:5}  specificity {np.mean([i in cleared for i in grp]):.3f}")


if __name__ == "__main__":
    main()
