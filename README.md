# DermaVision

[![Tests](https://github.com/arushi-a1/derma-vision/actions/workflows/tests.yml/badge.svg)](https://github.com/arushi-a1/derma-vision/actions/workflows/tests.yml)

A classical computer-vision pipeline that measures the dermatological
**ABCDE rule** (Asymmetry, Border irregularity, Color variation, Diameter,
Evolution) on skin-lesion photos. It has a web app, a CLI, a JSON API and a
test suite. No deep learning: every step is an explainable image-processing
algorithm whose output is shown to the user.

> ⚠️ **Disclaimer:** This project is an educational computer-vision
> portfolio piece. It is **not a medical device**, has **not been
> clinically validated**, and does **not diagnose melanoma or any other
> condition**. If you have a lesion that concerns you, see a dermatologist.

## Demo

![DermaVision demo: analyzing benign and melanoma dermoscopy images](docs/demo/dermavision-demo.gif)

The recording shows a benign nevus and a melanoma from the ISIC Archive, a
drag-to-refine selection, and an uploaded photo, followed by the pipeline
view. [Full-quality MP4](docs/demo/dermavision-demo.mp4).

![Analysis view with lesion contour, ABCD scores and pipeline stages](docs/demo/dermavision-analysis.png)

## How it works

```
photo ─► field of view ─► hair removal ─► Otsu on L* ─► cleanup + smoothing ─► ABCD features ─► weighted score
         (drop vignette)   (black-hat +     (within FOV)   (pick central region,
                            inpainting)                     fill holes)
```

**Segmentation** ([segmentation.py](mole_analyzer/segmentation.py)) is built
for real dermoscopy images, not just clean photos:

- **Field of view.** Dermatoscopes leave a black circular vignette, and
  many exports add a thin black frame. Near-black regions reaching the image
  edge are excluded so they can't be mistaken for the lesion or skew the
  threshold.
- **Hair removal (DullRazor-style).** A morphological black-hat filter
  finds thin dark structures. Only long, thin components are kept, so
  pigment dots inside the lesion are left alone. Those components are then
  inpainted.
- **Otsu thresholding** on the L\* channel of L\*a\*b\*, computed only over
  the field of view.
- **Cleanup.** Morphological open/close, then the region at the center of
  the selection is chosen (not just the largest dark blob). Holes are
  filled and the outline is smoothed in proportion to lesion size, so
  border scores reflect shape rather than pixel staircase.

On a sample of 47 CC-0 ISIC images, this produced a correct lesion outline
on 45. The two failures were a clinical (non-dermoscopic) photo through a
lens and a very faint lesion.

**Features** ([features.py](mole_analyzer/features.py)):

| | Method | Score |
|---|---|---|
| **A** Asymmetry | Mirror the mask across its principal (major/minor) axes through the centroid; 1 − IoU | 0 = symmetric. Rotation-invariant. |
| **B** Border | 1 − compactness (`4π·area / perimeter²`) of the smoothed contour | 0 = perfect circle |
| **C** Color | k-means on in-lesion pixels with an elbow heuristic; returns the palette and cluster shares | number of distinct colors |
| **D** Diameter | Minimum enclosing circle; mm only with a pixels-per-mm calibration | > 6 mm flagged |
| **E** Evolution | `analyze_pair()` diffs two analyses of the same lesion over time | per-feature deltas |

The criteria are combined into a **weighted score and risk band**
(Low / Moderate / Elevated concern). It is not a binary "cancer or not"
call. Without calibration, diameter is reported as "Not assessed" and left
out of the score rather than guessed. All thresholds and weights live in
[config.py](mole_analyzer/config.py).

## Getting started

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py                  # opens http://127.0.0.1:8000
```

### Web app

Pick a sample or drop in a photo and it is analyzed immediately. Drag on the
image to refine the selection around the lesion. If a ruler is in frame,
enter its pixels per mm to measure the diameter. **Export JSON** downloads
the full result. Options: `--port 9000`, `--host 0.0.0.0`, `--no-browser`.

### API

The web app runs on a small FastAPI service (interactive docs at
`/api/docs`):

```bash
curl -F file=@lesion.jpg -F box=120,80,860,640 -F pixels_per_mm=25 \
     http://127.0.0.1:8000/api/analyze
```

It returns the ABCD scores, risk band, color palette, the lesion contour and
enclosing circle in image coordinates, and a thumbnail of each pipeline
stage.

### CLI

```bash
python main.py --cli path/to/lesion.jpg --out results/ [--ppm 25]
```

This writes `mole_report.json`, a text summary, and an annotated overlay
image.

### As a library

```python
from PIL import Image
from mole_analyzer import MoleAnalyzer

analyzer = MoleAnalyzer(pixels_per_mm=12.5)  # omit if uncalibrated
result = analyzer.analyze(Image.open("lesion.jpg"))

print(result.overall_band, result.overall_score)
for criterion in result.criteria:
    print(criterion.name, criterion.band, criterion.detail)
```

## Project structure

```
derma-vision/
├── main.py                   # Web app (default) and CLI entry point
├── mole_analyzer/
│   ├── config.py             # Tunable thresholds and weights, all in one place
│   ├── segmentation.py       # FOV masking, hair removal, Otsu, contour cleanup
│   ├── features.py           # ABCD feature extraction
│   ├── analyzer.py           # Orchestration, scoring, risk banding
│   ├── report.py             # JSON / text / annotated-image export
│   └── web/
│       ├── app.py            # FastAPI service
│       └── static/           # Single-page UI (HTML/CSS/JS, no build step) + ISIC samples
├── tests/                    # 37 tests: features, analyzer, reports, CLI, API
├── docs/demo/                # Demo recording and screenshot
└── .github/workflows/        # CI on Python 3.10-3.12
```

## Testing

```bash
pytest tests/ -v
```

Feature tests use synthetic images with known geometry. For example, a
circle must score near-zero asymmetry and border irregularity, a star must
score higher, a symmetric ellipse must stay symmetric at any rotation, and
the lesion must be found even next to a larger dark corner. Further tests
cover the scoring, report export, CLI and API end to end, including
coordinate mapping for downscaled uploads.

## Limitations and next steps

- **The risk thresholds are hand-picked, not calibrated.** On the ISIC
  sample above, nevi and melanomas overlap heavily in overall score, so
  the band should not be read as a predictor. The next step is to evaluate
  on a larger labeled ISIC set, report ROC-AUC and sensitivity/specificity,
  and fit the weights and cutoffs to it.
- Otsu thresholding struggles with very low-contrast lesions; a trained
  segmentation model (e.g. U-Net) would handle these.
- The color criterion could use a Gaussian Mixture Model with BIC instead
  of the k-means elbow heuristic.

## Image credits

The sample images (`mole_analyzer/web/static/samples/`) and the uploaded
image in the demo are from the [ISIC Archive](https://www.isic-archive.com)
and are licensed **CC-0**: ISIC_0000001, ISIC_0000002, ISIC_0000009,
ISIC_0000016, ISIC_0000039, ISIC_0000159, ISIC_0000160. Labels are the
diagnoses recorded in the archive; the melanomas are
histopathology-confirmed.

## License

MIT — see `LICENSE`.
