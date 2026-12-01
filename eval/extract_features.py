"""
Run one version of the analyzer over the evaluation images and write a CSV
of per-image ABCD features, overall score and timing.

    python eval/extract_features.py <code_dir> <data_dir> <out.csv>

<code_dir> is a checkout containing the `mole_analyzer` package, so any
version (e.g. the original commit, exported with `git archive`) can be
evaluated on exactly the same images. Every image is analyzed whole and
uncalibrated, since HAM10000 has no ruler/scale information.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# One thread per worker process; parallelism comes from the pool.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

FIELDS = [
    "isic_id", "ok", "error", "seconds", "overall_score", "overall_band",
    "asymmetry", "border", "color_count", "color_score", "diameter_px",
    "image_w", "image_h",
]

_analyzer = None


def _init(code_dir: str) -> None:
    global _analyzer
    sys.path.insert(0, code_dir)
    from mole_analyzer import MoleAnalyzer
    _analyzer = MoleAnalyzer()


def _run(path: str) -> dict:
    from PIL import Image
    image = Image.open(path).convert("RGB")
    row = {"isic_id": Path(path).stem, "image_w": image.width, "image_h": image.height}
    start = time.perf_counter()
    try:
        r = _analyzer.analyze(image)
    except Exception as e:  # segmentation failures are part of the result
        row.update(ok=0, error=f"{type(e).__name__}: {e}"[:200], seconds=time.perf_counter() - start)
        return row
    f = r.features
    row.update(
        ok=1, error="", seconds=time.perf_counter() - start,
        overall_score=r.overall_score, overall_band=r.overall_band.value,
        asymmetry=f.asymmetry_score, border=f.border_irregularity_score,
        color_count=f.color_cluster_count, color_score=f.color_variation_score,
        diameter_px=f.diameter_px,
    )
    return row


def main() -> None:
    code_dir, data_dir, out_csv = sys.argv[1:4]
    meta = json.loads((Path(data_dir) / "metadata.json").read_text())
    paths = [str(Path(data_dir) / "images" / f"{m['isic_id']}.jpg") for m in meta]
    paths = [p for p in paths if Path(p).exists()]

    with Pool(processes=max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=(code_dir,)) as pool, \
            open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for i, row in enumerate(pool.imap_unordered(_run, paths, chunksize=8), 1):
            writer.writerow(row)
            if i % 500 == 0 or i == len(paths):
                print(f"\r{Path(out_csv).name}: {i}/{len(paths)}", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
