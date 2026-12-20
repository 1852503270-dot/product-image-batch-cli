"""Shared helpers: every test image is drawn here, nothing is downloaded."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def solid(width, height, color=WHITE):
    img = np.empty((height, width, 3), np.uint8)
    img[:] = color
    return img


def save(path, img):
    """Write ``img`` (BGR/BGRA) using the extension of ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = ".jpg" if path.suffix.lower() == ".jpeg" else path.suffix.lower()
    ok, buffer = cv2.imencode(ext, img)
    assert ok
    buffer.tofile(path)
    return path


def load(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)


def framed_product(border=40):
    """Black 100x120 product centered on a white 100x120 + 2*border canvas."""
    img = solid(100 + 2 * border, 120 + 2 * border)
    img[border:-border, border:-border] = BLACK
    return img


@pytest.fixture
def framed_product_path(tmp_path):
    return save(tmp_path / "framed.png", framed_product())
