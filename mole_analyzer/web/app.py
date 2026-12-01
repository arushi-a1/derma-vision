"""
FastAPI web app: serves the browser UI and a JSON API around MoleAnalyzer.

    GET  /                 the single-page UI
    GET  /api/samples      bundled ISIC sample images (CC-0) with attribution
    POST /api/analyze      analyze an uploaded image or a bundled sample

Run with `python main.py` (or `uvicorn mole_analyzer.web.app:app`).
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from ..analyzer import MoleAnalyzer
from ..report import result_to_dict
from ..segmentation import SegmentationError, remove_hair

STATIC_DIR = Path(__file__).parent / "static"
SAMPLES_DIR = STATIC_DIR / "samples"

# Large phone photos are downscaled before analysis; the segmentation and
# features don't need more detail than this, and it keeps requests fast.
MAX_ANALYSIS_SIDE = 1600
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
PIPELINE_THUMB_W = 360

app = FastAPI(title="DermaVision", docs_url="/api/docs", redoc_url=None)


def _load_samples() -> list[dict]:
    return json.loads((SAMPLES_DIR / "samples.json").read_text())


def _data_url(image_rgb: np.ndarray, width: int = PIPELINE_THUMB_W) -> str:
    im = Image.fromarray(image_rgb)
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _open_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, UnidentifiedImageError):
        raise HTTPException(status_code=400, detail="That file isn't an image we can read.")


def _parse_box(box: Optional[str], width: int, height: int) -> tuple[int, int, int, int]:
    """'x0,y0,x1,y1' in original-image pixels -> clamped box; whole image if empty."""
    if not box:
        return 0, 0, width, height
    try:
        x0, y0, x1, y1 = (float(v) for v in box.split(","))
    except ValueError:
        raise HTTPException(status_code=400, detail="box must be 'x0,y0,x1,y1'.")
    x0, x1 = sorted((max(0, min(width, x0)), max(0, min(width, x1))))
    y0, y1 = sorted((max(0, min(height, y0)), max(0, min(height, y1))))
    if x1 - x0 < 16 or y1 - y0 < 16:
        raise HTTPException(status_code=400, detail="Selection is too small. Drag a larger box around the lesion.")
    return int(x0), int(y0), int(round(x1)), int(round(y1))


def _pipeline_images(crop_rgb: np.ndarray, mask: np.ndarray, contour: np.ndarray) -> list[dict]:
    hairless, hair_mask = remove_hair(crop_rgb)

    hair_viz = crop_rgb.copy()
    hair_viz[hair_mask > 0] = (255, 64, 129)

    mask_viz = np.zeros_like(crop_rgb)
    mask_viz[mask > 0] = (235, 235, 245)

    overlay = crop_rgb.copy()
    thickness = max(2, round(max(crop_rgb.shape[:2]) / 250))
    cv2.drawContours(overlay, [contour], -1, (0, 229, 255), thickness, cv2.LINE_AA)

    return [
        {"title": "Input", "caption": "Selected region", "src": _data_url(crop_rgb)},
        {"title": "Hair detection", "caption": "Black-hat filter, then inpainting", "src": _data_url(hair_viz)},
        {"title": "Segmentation", "caption": "Otsu on L* within field of view", "src": _data_url(mask_viz)},
        {"title": "Contour", "caption": "Smoothed lesion boundary", "src": _data_url(overlay)},
    ]


@app.get("/api/samples")
def samples() -> list[dict]:
    return [{**s, "url": f"/static/samples/{s['file']}"} for s in _load_samples()]


@app.post("/api/analyze")
async def analyze(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    box: Optional[str] = Form(None),
    pixels_per_mm: Optional[float] = Form(None),
) -> dict:
    if file is not None:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image is larger than 25 MB.")
        image = _open_image(data)
    elif sample_id:
        sample = next((s for s in _load_samples() if s["id"] == sample_id), None)
        if sample is None:
            raise HTTPException(status_code=404, detail="Unknown sample.")
        image = _open_image((SAMPLES_DIR / sample["file"]).read_bytes())
    else:
        raise HTTPException(status_code=400, detail="Upload an image or choose a sample.")

    if pixels_per_mm is not None and pixels_per_mm <= 0:
        raise HTTPException(status_code=400, detail="Pixels per mm must be a positive number.")

    width, height = image.size
    x0, y0, x1, y1 = _parse_box(box, width, height)
    crop = image.crop((x0, y0, x1, y1))

    # Downscale big crops; scale the calibration and returned geometry to match.
    scale = min(1.0, MAX_ANALYSIS_SIDE / max(crop.size))
    if scale < 1.0:
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.LANCZOS)
    effective_ppm = pixels_per_mm * scale if pixels_per_mm else None

    crop_rgb = np.array(crop)
    started = time.perf_counter()
    try:
        result, seg = MoleAnalyzer(pixels_per_mm=effective_ppm).analyze_detailed(crop)
    except SegmentationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    analysis_ms = (time.perf_counter() - started) * 1000

    # Geometry in original-image pixel coordinates, for drawing over the photo.
    epsilon = 0.002 * cv2.arcLength(seg.contour, True)
    simplified = cv2.approxPolyDP(seg.contour, epsilon, True).reshape(-1, 2) / scale
    contour_pts = [[round(float(x) + x0, 1), round(float(y) + y0, 1)] for x, y in simplified]
    (cx, cy), radius = cv2.minEnclosingCircle(seg.contour)

    payload = result_to_dict(result)
    payload["features"]["diameter_px"] /= scale
    payload.update(
        image={"width": width, "height": height},
        box=[x0, y0, x1, y1],
        contour=contour_pts,
        enclosing_circle={"cx": cx / scale + x0, "cy": cy / scale + y0, "r": radius / scale},
        analysis_ms=round(analysis_ms, 1),
        lesion_area_fraction=float(cv2.contourArea(seg.contour) / (crop_rgb.shape[0] * crop_rgb.shape[1])),
        pipeline=_pipeline_images(crop_rgb, seg.mask, seg.contour),
    )
    return payload


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
