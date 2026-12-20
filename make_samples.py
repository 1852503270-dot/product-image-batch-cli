#!/usr/bin/env python3
"""Generate the synthetic sample catalog used by the README demo and CI.

    python make_samples.py            # writes ./samples
    python make_samples.py --out my_samples

No real product photos are used or shipped: every image is drawn with OpenCV
primitives so the demo is fully offline and redistributable.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

rng = np.random.default_rng(7)

SENTINEL = (255, 0, 255)  # stands in for "transparent" while drawing


def _shadow(canvas, box, radius=40):
    """Soft drop shadow to the lower right of ``box``. Transparent samples
    (drawn on the sentinel) get none: a shadow would corrupt the alpha mask."""
    if (canvas[0, 0] == SENTINEL).all():
        return
    x0, y0, x1, y1 = box
    mask = np.zeros(canvas.shape[:2], np.float32)
    cv2.rectangle(mask, (x0 + 15, y0 + 20), (x1 + 15, y1 + 20), 1.0, -1)
    mask = cv2.GaussianBlur(mask, (radius * 2 + 1, radius * 2 + 1), radius / 2) * 0.35
    color = canvas[..., :3].astype(np.float32)
    canvas[..., :3] = (color * (1 - mask[..., None])).astype(np.uint8)
    if canvas.shape[2] == 4:
        canvas[..., 3] = np.maximum(canvas[..., 3], (mask * 255).astype(np.uint8))


def _label(canvas, text, org, scale=1.4):
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 3, cv2.LINE_AA)


def draw_bottle(canvas, box, color):
    x0, y0, x1, y1 = box
    _shadow(canvas, box)
    w = x1 - x0
    cv2.rectangle(canvas, (x0, y0 + w // 3), (x1, y1), color, -1)
    cv2.rectangle(canvas, (x0 + w // 3, y0 + w // 8), (x1 - w // 3, y0 + w // 3), color, -1)
    cv2.rectangle(canvas, (x0 + w // 4, y0), (x1 - w // 4, y0 + w // 8), (40, 40, 40), -1)
    cv2.rectangle(canvas, (x0 + w // 8, y0 + w // 2), (x1 - w // 8, y1 - w // 4), (245, 245, 245), -1)
    _label(canvas, "SERUM", (x0 + w // 6, y0 + w // 2 + 70))


def draw_sneaker(canvas, box, color):
    x0, y0, x1, y1 = box
    _shadow(canvas, box)
    h = y1 - y0
    cx = (x0 + x1) // 2
    cv2.ellipse(canvas, (cx, y1 - h // 4), (cx - x0, h // 2), 0, 0, 360, color, -1)
    cv2.rectangle(canvas, (x0, y1 - h // 3), (x1, y1), (245, 245, 245), -1)
    cv2.ellipse(canvas, (x1 - (x1 - x0) // 4, y1 - h // 2), ((x1 - x0) // 5, h // 4), 0, 180, 360, color, -1)
    for step in range(1, 5):
        y = y1 - h // 3 - step * h // 14
        cv2.line(canvas, (x0 + (x1 - x0) // 3, y), (x0 + (x1 - x0) // 2, y - 10), (245, 245, 245), 6, cv2.LINE_AA)


def draw_mug(canvas, box, color):
    x0, y0, x1, y1 = box
    _shadow(canvas, box, 30)
    lighter = tuple(min(c + 35, 255) for c in color)
    cv2.ellipse(canvas, (x1 + 45, (y0 + y1) // 2), (70, 120), 0, 270, 90, color, 40)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), color, -1)
    cv2.ellipse(canvas, ((x0 + x1) // 2, y0), ((x1 - x0) // 2, 28), 0, 0, 360, lighter, -1)
    cv2.circle(canvas, ((x0 + x1) // 2, (y0 + y1) // 2 + 20), 90, (245, 245, 245), -1)


def draw_watch(canvas, box, color):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half = min(cx - x0, cy - y0)
    _shadow(canvas, box, 30)
    cv2.rectangle(canvas, (cx - half // 3, y0), (cx + half // 3, y1), color, -1)
    cv2.circle(canvas, (cx, cy), half, (50, 50, 50), -1)
    cv2.circle(canvas, (cx, cy), half - 30, (235, 235, 235), -1)
    cv2.line(canvas, (cx, cy), (cx, cy - half + 60), (20, 20, 20), 8, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy), (cx + half // 2, cy + 20), (20, 20, 20), 8, cv2.LINE_AA)


def draw_headphones(canvas, box, color):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    _shadow(canvas, box)
    cv2.ellipse(canvas, (cx, cy + 40), (x1 - cx, y1 - cy - 20), 0, 180, 360, color, 70, cv2.LINE_AA)
    for ear_x in (x0 + 60, x1 - 60):
        cv2.ellipse(canvas, (ear_x, cy + 90), (95, 130), 0, 0, 360, color, -1)
        cv2.ellipse(canvas, (ear_x, cy + 90), (55, 85), 0, 0, 360, (60, 60, 60), -1)


def draw_lipstick(canvas, box, color):
    x0, y0, x1, y1 = box
    cx = (x0 + x1) // 2
    _shadow(canvas, box, 30)
    cv2.rectangle(canvas, (cx - 90, y0 + 300), (cx + 90, y1), (60, 60, 60), -1)
    cv2.rectangle(canvas, (cx - 70, y0 + 60), (cx + 70, y0 + 300), (200, 200, 200), -1)
    cv2.rectangle(canvas, (cx - 50, y0), (cx + 50, y0 + 70), color, -1)
    cv2.circle(canvas, (cx, y1 - 170), 45, (200, 200, 200), -1)


def draw_scarf(canvas, box, color):
    x0, y0, x1, y1 = box
    _shadow(canvas, box)
    cv2.ellipse(canvas, ((x0 + x1) // 2, (y0 + y1) // 2), ((x1 - x0) // 2, (y1 - y0) // 2), 0, 0, 360, color, -1)
    for stripe in range(6):
        x = x0 + 60 + stripe * ((x1 - x0 - 120) // 5)
        cv2.line(canvas, (x, y0 + 30), (x, y1 - 30), (245, 245, 245), 24, cv2.LINE_AA)


def make(width, height, background, draw, color, box=None, noise=False):
    """Return a BGR image on ``background``, or BGRA when background is None.

    Transparent samples are drawn on a sentinel color that the drawings never
    use, then converted to alpha. Drawings for such samples must stay free of
    anti-aliased edges against the background.
    """
    canvas = np.empty((height, width, 3), np.uint8)
    canvas[:] = SENTINEL if background is None else background
    draw(canvas, box or (60, 60, width - 60, height - 60), color)
    if background is None:
        alpha = np.any(canvas != SENTINEL, axis=2).astype(np.uint8) * 255
        return np.dstack([canvas, alpha])
    if noise:  # slight sensor noise, as in real photos
        perturbation = rng.normal(0, 3, canvas.shape[:2])[:, :, None]
        canvas = np.clip(canvas.astype(np.float32) + perturbation, 0, 255).astype(np.uint8)
    return canvas


def save(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    params = {".jpg": [cv2.IMWRITE_JPEG_QUALITY, 90], ".webp": [cv2.IMWRITE_WEBP_QUALITY, 90]}.get(ext, [])
    ok, buffer = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"cannot encode {path.name}")
    buffer.tofile(path)


def jpg_sample(name, size, background, draw, color, box=None):
    """A photo-like JPEG: background is plain but carries a little sensor noise."""
    return (name, size, background, draw, color, box, True)


# name, (width, height), background BGR (None = transparent), drawing, product color, product box, noisy
SAMPLES = [
    jpg_sample("sneaker.jpg", (1200, 800), (255, 255, 255), draw_sneaker, (40, 70, 200)),
    jpg_sample("bottle_gray.jpg", (600, 900), (225, 225, 225), draw_bottle, (140, 90, 40)),
    ("watch_alpha.png", (1000, 1000), None, draw_watch, (30, 30, 30), None, False),
    ("scarf_banner.webp", (1400, 500), (250, 250, 250), draw_scarf, (60, 60, 160), None, False),
    ("mug_with_border.png", (700, 700), (255, 255, 255), draw_mug, (60, 120, 180), (230, 200, 470, 500), False),
    jpg_sample("headphones.jpg", (900, 900), (255, 255, 255), draw_headphones, (35, 35, 35)),
    jpg_sample("lipstick_tall.jpg", (400, 1200), (255, 255, 255), draw_lipstick, (40, 40, 190)),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="samples", help="output folder (default: ./samples)")
    args = parser.parse_args()
    out = Path(args.out)
    for name, (width, height), background, draw, color, box, noisy in SAMPLES:
        save(out / name, make(width, height, background, draw, color, box, noisy))
        print(f"wrote {out / name} ({width}x{height})")
    print(f"{len(SAMPLES)} sample images in {out}/")


if __name__ == "__main__":
    main()
