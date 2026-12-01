# Evaluation: melanoma vs nevus on HAM10000

A held-out evaluation of how well DermaVision's overall score separates
melanomas from benign nevi, comparing the original code with the current
code on exactly the same test images.

![ROC curves on the held-out test set](roc.png)

## Results (held-out test set)

| Method | ROC-AUC [95% CI] | Sensitivity | Specificity | Balanced acc. | F1 (melanoma) |
|---|---|---|---|---|---|
| Original code, hand-set score | 0.630 [0.592–0.670] | 82.5% | 31.0% | 56.7% | 0.277 |
| Original features, learned weights | 0.716 [0.682–0.748] | 85.1% | 43.2% | 64.2% | 0.324 |
| Current code, hand-set score | 0.661 [0.618–0.702] | 80.1% | 37.2% | 58.6% | 0.288 |
| **Current code, learned weights (deployed)** | **0.755 [0.720–0.786]** | **82.5%** | **53.0%** | **67.7%** | **0.355** |

Sensitivity and specificity are at the threshold that reached 85%
sensitivity on the training split, frozen and then applied to test. For the
deployed model this is exactly the app's **Elevated concern** cutoff.

**Before/after on the same test images** (paired lesion-level bootstrap):

| Comparison | ΔAUC [95% CI] |
|---|---|
| Current vs original, both with hand-set scores (better segmentation and features) | +0.030 [+0.006, +0.054] |
| Current vs original, both with learned weights | +0.039 [+0.018, +0.061] |
| **Deployed vs original as shipped** | **+0.124 [+0.089, +0.157]** |

**At the cutoffs each version actually shipped with:**

| Version | Cutoff | Sensitivity | Specificity |
|---|---|---|---|
| Original | "Moderate or above" | 100% | 0.0% (flags every lesion) |
| Original | "Elevated" | 94.5% | 8.5% |
| Deployed | "Moderate or above" | 94.5% | 28.5% |
| Deployed | **"Elevated"** | **82.5%** | **53.0%** |

The deployed app was re-run end to end on all test images. Its own scores
and bands reproduce these numbers exactly (AUC 0.755; 315 TP, 67 FN,
1,211 TN, 1,076 FP at "Elevated").

## Data

- **Dataset:** HAM10000 ([ISIC Archive collection 212](https://www.isic-archive.com)),
  restricted to the two melanocytic classes the ABCDE rule addresses:
  melanoma and nevus. 9,042 dermoscopy images (600×450) of 7,012 lesions.
  License CC-BY-NC, so images are downloaded, not committed.
- **Labels:** all 1,305 melanomas are histopathology-confirmed. Nevi were
  confirmed by serial imaging showing no change (4,238), histopathology
  (2,867), or single-image expert consensus (632).
- **Split:** by **lesion**. Each `lesion_id` goes entirely to train or test
  (HAM10000 has several images of some lesions, so an image-level split
  would leak). Stratified by class, 70/30, seed 42.

| Split | Images | Lesions | Melanoma |
|---|---|---|---|
| Train | 6,373 | 4,909 | 923 (14.5%) |
| Test | 2,669 | 2,103 | 382 (14.3%) |

## Protocol

- Everything fitted (logistic-regression weights, scaler, both band
  thresholds) uses the training split only. The test split is used once, for
  the numbers above.
- The deployed model is a logistic regression (balanced class weights)
  over four features: asymmetry, border irregularity, color-cluster count
  and color-variation score. The feature set was picked by 5-fold
  lesion-grouped cross-validation **on train only**. Adding relative lesion
  diameter gave the same AUC (0.766 vs 0.766) and it depends on how the
  photo is cropped, so it was left out. HAM10000 has no physical scale, so
  diameter in mm can't be evaluated.
- Band thresholds: **Elevated** is the score reaching 85% sensitivity on
  train; **Moderate** reaches 95%.
- Images the pipeline can't segment count as "refer" (the most suspicious
  score), so failures can't silently inflate results. No HAM10000 image
  failed segmentation in either version.
- AUC confidence intervals: 2,000 bootstrap resamples of test lesions.
  Differences use paired resamples.
- Both versions analyze the whole image, uncalibrated, with the same code
  path as the app (`MoleAnalyzer.analyze`).

## What the model learned, and where it fails

Standardized coefficients of the deployed model: asymmetry **+0.80**,
color variation **+0.69**, color-cluster count −0.22, border −0.07.
Single-feature test AUCs: asymmetry 0.67, color variation 0.66, border
0.60, color-cluster count 0.52. Border adds little once asymmetry and color
are known, and the cluster count on its own is near chance.

From [error_analysis.txt](error_analysis.txt):

- **Missed melanomas (67 of 382) are the symmetric ones.** Their mean
  asymmetry is 0.13, against 0.29 for melanomas that were caught, and
  asymmetry pulls their score down by about as much as it pushes caught ones
  up. This is the known blind spot of the ABCDE rule: small, symmetric
  early melanomas.
- **False positives are mostly atypical nevi that were biopsied.**
  Specificity is 66.8% on nevi confirmed by unchanged serial imaging, but
  33.8% on nevi that were histopathology-confirmed. A dermatologist chose
  to excise those, so they look suspicious to clinicians as well.

## Speed

Median **140 ms** per 600×450 image (p95 220 ms) for the full pipeline:
segmentation, hair removal, features and score. Single process, CPU only,
Apple M5 laptop, 300 test images.

## Limitations

- One dataset (HAM10000, mostly from two European clinics), so performance
  on other cameras, populations or skin types is unknown.
- AUC 0.76 is well below deep-learning classifiers trained on the same
  data. This is a transparent, feature-based baseline, not a diagnostic
  tool.
- Images are analyzed whole, with no hand-cropped lesion selection.

## Reproduce

```bash
pip install -r eval/requirements.txt
python eval/fetch_ham10000.py eval/data                      # ~260 MB
mkdir -p /tmp/original /tmp/current
git archive 21a4ae3 mole_analyzer | tar -x -C /tmp/original  # original code, hand-set score
git archive 7735bf1 mole_analyzer | tar -x -C /tmp/current   # current features, hand-set score
python eval/extract_features.py /tmp/original eval/data eval/original.csv
python eval/extract_features.py /tmp/current  eval/data eval/current.csv
python eval/evaluate.py eval/data original=eval/original.csv current=eval/current.csv --export current
python eval/plot_roc.py

# End-to-end check of the app as deployed (uses mole_analyzer/model.json):
python eval/extract_features.py . eval/data eval/deployed.csv
python eval/error_analysis.py eval/data eval/deployed.csv
```

Run from the repo root. `--export current` rewrites
`mole_analyzer/model.json`, the model the app loads. The feature code is
identical between `7735bf1` and the deployed version; only the scoring
changed.
