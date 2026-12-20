"""Core image operations for the batch processor.

Images are NumPy arrays in OpenCV BGR layout (BGRA right after loading a file
with transparency). Nothing here touches the filesystem except
load_image/save_image.
"""
import re

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# Names are defined in RGB because that is how people write colors.
_NAMED_COLORS = {
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "cyan": (0, 255, 255),
    "magenta": (255, 0, 255),
    "orange": (255, 165, 0),
}

_HEX_COLOR = re.compile(r"#?([0-9a-fA-F]{2})([0-9a-fA-F]{2})([0-9a-fA-F]{2})")


def parse_color(text):
    """Parse ``white``, ``#rrggbb`` or ``r,g,b`` into a BGR tuple."""
    text = text.strip()
    key = text.lower()
    if key in _NAMED_COLORS:
        rgb = _NAMED_COLORS[key]
    elif _HEX_COLOR.fullmatch(text):
        rgb = tuple(int(channel, 16) for channel in _HEX_COLOR.fullmatch(text).groups())
    else:
        parts = text.split(",")
        if len(parts) != 3:
            raise ValueError(f"invalid color {text!r}")
        try:
            rgb = tuple(int(part.strip()) for part in parts)
        except ValueError:
            raise ValueError(f"invalid color {text!r}") from None
        if any(not 0 <= channel <= 255 for channel in rgb):
            raise ValueError(f"invalid color {text!r}")
    return (rgb[2], rgb[1], rgb[0])


def load_image(path):
    """Read an image from ``path`` as BGR, or BGRA when it has transparency.

    Returns None if the bytes are not decodable.

    Uses imdecode/imencode rather than imread/imwrite so non-ASCII file names
    work on every platform.
    """
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        raise ValueError("unsupported_bit_depth: only 8-bit and 16-bit images are supported")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    return img


def save_image(path, img, pad_bgr):
    """Write ``img`` to ``path``; the extension selects the format."""
    ext = ".jpg" if path.suffix.lower() == ".jpeg" else path.suffix.lower()
    params = {".jpg": [cv2.IMWRITE_JPEG_QUALITY, 95], ".webp": [cv2.IMWRITE_WEBP_QUALITY, 95]}.get(ext, [])
    ok, buffer = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"encode_failed: cannot encode {ext} output")
    buffer.tofile(path)


def flatten_alpha(img, background_bgr):
    """Composite a BGRA image onto a solid BGR background."""
    alpha = img[:, :, 3:4].astype(np.float32) / 255.0
    foreground = img[:, :, :3].astype(np.float32)
    return (foreground * alpha + np.asarray(background_bgr, np.float32) * (1 - alpha)).astype(np.uint8)


def trim_border(img, tol):
    """Crop a uniform single-color border. Returns (image, was_trimmed).

    The border color is sampled from the four corners; if they disagree there is
    no uniform border and the image is returned untouched. Expects a 3-channel
    image. The crop is the
    bounding box of every pixel that differs from the border color by more than
    ``tol`` in any channel, so regions inside the product that happen to share
    the border color are kept.
    """
    h, w = img.shape[:2]
    values = img.astype(np.int16)
    corners = np.array([values[0, 0], values[0, w - 1], values[h - 1, 0], values[h - 1, w - 1]])
    border = np.median(corners, axis=0)
    if np.abs(corners - border).max() > tol:
        return img, False
    diff = np.abs(values - border).max(axis=2) > tol
    ys, xs = np.where(diff)
    if ys.size == 0:  # solid-color image, nothing to keep
        return img, False
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if y0 == 0 and x0 == 0 and y1 == h and x1 == w:
        return img, False
    return img[y0:y1, x0:x1], True


def pad_to_square(img, pad_bgr):
    """Pad the shorter side (centered) so width == height."""
    h, w = img.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    left = (side - w) // 2
    color = (*pad_bgr, 255) if img.shape[2] == 4 else pad_bgr
    return cv2.copyMakeBorder(
        img, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=color
    )


def process_image(img, size, pad_bgr, trim=False, trim_tol=30):
    """Flatten transparency onto the pad color, trim (optional), pad to a
    square, resize to ``size`` x ``size``. Returns (output_image, was_trimmed).
    """
    if img.shape[2] == 4:
        img = flatten_alpha(img, pad_bgr)
    trimmed = False
    if trim:
        img, trimmed = trim_border(img, trim_tol)
    square = pad_to_square(img, pad_bgr)
    side = square.shape[0]
    interpolation = cv2.INTER_AREA if size < side else cv2.INTER_CUBIC
    output = cv2.resize(square, (size, size), interpolation=interpolation)
    return output, trimmed
