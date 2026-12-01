"""Image preprocessing for OCR. Each step is independent and toggled from config."""

from __future__ import annotations

import cv2
import numpy as np

from rxparse.config import PreprocessConfig


def load_image(source: str | bytes | np.ndarray) -> np.ndarray:
    """Load a BGR image from a path, raw encoded bytes, or pass an array through."""
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, bytes):
        img = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
    else:
        # np.fromfile + imdecode handles non-ASCII Windows paths, unlike cv2.imread.
        img = cv2.imdecode(np.fromfile(str(source), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def estimate_skew(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate page rotation in degrees from the minimum-area box around dark pixels."""
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(inv)
    if coords is None or len(coords) < 50:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    # OpenCV >= 4.5 reports angles in [0, 90); map to [-45, 45).
    if angle > 45:
        angle -= 90
    return float(angle) if abs(angle) <= max_angle else 0.0


def deskew(gray: np.ndarray) -> np.ndarray:
    angle = estimate_skew(gray)
    if abs(angle) < 0.5:
        return gray
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)


def adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize=31, C=15
    )


def preprocess(img: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Apply the enabled steps in order: resize, grayscale, deskew, denoise, threshold."""
    if cfg.resize_max_side:
        img = resize_max_side(img, cfg.resize_max_side)
    if cfg.grayscale or cfg.deskew or cfg.denoise or cfg.threshold:
        img = to_gray(img)
    if cfg.deskew:
        img = deskew(img)
    if cfg.denoise:
        img = denoise(img)
    if cfg.threshold:
        img = adaptive_threshold(img)
    return img
