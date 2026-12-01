"""
Lesion segmentation.

The original prototype identified "mole pixels" with a flat RGB < 100
threshold. That approach fails on any image with shadows, hair, varied
lighting, or skin tone, and produces no actual shape/contour to analyze.

This module segments the lesion from surrounding skin in four steps:

1. Field of view: dermoscopy photos usually have a black vignette (the
   round dermatoscope lens) and/or a thin black frame. Near-black regions
   connected to the image edge are excluded so they can't be mistaken for
   the lesion or skew the threshold.
2. Hair removal (the "DullRazor" approach): a morphological black-hat
   filter finds thin dark structures, which are inpainted from their
   surroundings before thresholding.
3. Otsu's method on the L* (lightness) channel of L*a*b*, computed only
   over pixels inside the field of view.
4. Cleanup: morphological open/close, keep the region at the center of
   the crop, fill holes, and smooth the outline so border measurements
   reflect the lesion's shape rather than pixel staircase or hair fringes.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import SEGMENTATION


class SegmentationError(Exception):
    """Raised when no plausible lesion contour can be found in an image."""


@dataclass
class SegmentationResult:
    mask: np.ndarray          # uint8 binary mask, 255 = lesion
    contour: np.ndarray       # OpenCV contour of the selected lesion region
    image_rgb: np.ndarray     # original image as RGB ndarray, for downstream use


def _odd(n: float) -> int:
    return max(1, int(round(n)) | 1)


def field_of_view(lightness: np.ndarray) -> np.ndarray:
    """
    Boolean mask of usable pixels: everything except near-black regions
    that reach the image edge (dermatoscope vignette, black frame).

    "Edge" is a thin margin rather than the outermost pixel row, because
    many dermoscopy exports put a 1-2 px light line outside the black frame.
    """
    dark = (lightness < SEGMENTATION.fov_dark_threshold).astype(np.uint8)
    n, labels = cv2.connectedComponents(dark, connectivity=8)
    if n <= 1:
        return np.ones_like(lightness, dtype=bool)
    m = max(3, round(0.01 * min(lightness.shape)))
    edge_labels = np.unique(
        np.concatenate([
            labels[:m, :].ravel(), labels[-m:, :].ravel(),
            labels[:, :m].ravel(), labels[:, -m:].ravel(),
        ])
    )
    edge_labels = edge_labels[edge_labels != 0]
    return ~np.isin(labels, edge_labels)


def remove_hair(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Detects thin dark hairs with a black-hat transform and inpaints them.
    Returns (cleaned_image, hair_mask).
    """
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    k = _odd(max(9, min(h, w) / 60))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, candidates = cv2.threshold(blackhat, SEGMENTATION.hair_threshold, 255, cv2.THRESH_BINARY)

    # Black-hat also fires on pigment dots and globules inside the lesion,
    # which are diagnostic and must not be erased. Keep only long, thin
    # components: a hair is much longer than the filter kernel and very
    # thin (mean thickness = area / length well under the kernel size).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        length = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        thickness = stats[i, cv2.CC_STAT_AREA] / length
        keep[i] = length >= 3 * k and thickness <= k / 3
    hair = np.where(keep[labels], 255, 0).astype(np.uint8)
    hair = cv2.dilate(hair, np.ones((3, 3), np.uint8))
    if not hair.any():
        return image_rgb, hair
    return cv2.inpaint(image_rgb, hair, 3, cv2.INPAINT_TELEA), hair


def _pick_lesion_contour(contours: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """
    Chooses the lesion among several dark regions.

    The user crops around the lesion, so the crop center is a strong prior:
    prefer regions that contain the center (largest first), otherwise the
    region whose border is nearest to it. Picking simply the largest dark
    region would let a shadow, a vignette corner or a dark edge of the crop
    beat a smaller lesion in the middle.
    """
    h, w = shape
    center = ((w - 1) / 2.0, (h - 1) / 2.0)

    def score(c: np.ndarray) -> tuple[float, float]:
        # Signed distance: positive inside, negative outside the contour.
        dist = cv2.pointPolygonTest(c, center, True)
        return (min(dist, 0.0), cv2.contourArea(c))

    return max(contours, key=score)


def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea) if contours else None


def segment_lesion(image_rgb: np.ndarray) -> SegmentationResult:
    """
    Segment a lesion from a cropped RGB skin-lesion image.

    Args:
        image_rgb: HxWx3 uint8 array in RGB order (e.g. from PIL.Image
            converted via np.array(image.convert("RGB"))).

    Returns:
        SegmentationResult with a binary mask and the lesion contour.

    Raises:
        SegmentationError: if no contour of sufficient area is found.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an HxWx3 RGB image array.")
    h, w = image_rgb.shape[:2]

    raw_l = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    fov = field_of_view(raw_l)

    work = image_rgb
    if SEGMENTATION.remove_hair:
        work, _ = remove_hair(image_rgb)

    k = SEGMENTATION.blur_kernel_size | 1  # force odd
    blurred = cv2.GaussianBlur(work, (k, k), 0)
    l_channel = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB)[:, :, 0]

    values = l_channel[fov]
    if values.size == 0 or int(values.max()) - int(values.min()) < SEGMENTATION.min_contrast:
        raise SegmentationError(
            "No lesion contour found: the selection has almost no contrast. "
            "Select a region that includes the lesion and some surrounding skin."
        )

    # Lesions are darker than surrounding skin, so pixels at or below
    # Otsu's threshold (computed over the field of view only) are lesion.
    otsu_t, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((l_channel <= otsu_t) & fov).astype(np.uint8) * 255

    # Morphological cleanup: close small gaps, remove speckle noise.
    kernel_size = _odd(max(SEGMENTATION.morph_kernel_size, min(h, w) / 100))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = [c for c in contours if cv2.contourArea(c) >= SEGMENTATION.min_contour_area]
    if not candidates:
        raise SegmentationError(
            "No lesion contour found. Try selecting a tighter crop around "
            "the lesion with more surrounding skin for contrast."
            if not contours else
            "Detected region is too small to be a reliable lesion contour. "
            "Try a higher-resolution crop."
        )
    contour = _pick_lesion_contour(candidates, (h, w))

    # Rebuild a mask containing only the chosen region (this also fills
    # holes), then smooth its outline in proportion to the lesion size.
    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [contour], -1, 255, thickness=cv2.FILLED)
    sigma = SEGMENTATION.smooth_fraction * np.sqrt(cv2.contourArea(contour))
    if sigma >= 0.5:
        smoothed = cv2.GaussianBlur(clean_mask, (0, 0), sigma)
        smoothed = np.where(smoothed >= 128, 255, 0).astype(np.uint8)
        smooth_contour = _largest_contour(smoothed)
        if smooth_contour is not None and cv2.contourArea(smooth_contour) >= SEGMENTATION.min_contour_area:
            contour = smooth_contour
            clean_mask = np.zeros_like(mask)
            cv2.drawContours(clean_mask, [contour], -1, 255, thickness=cv2.FILLED)

    return SegmentationResult(mask=clean_mask, contour=contour, image_rgb=image_rgb)
