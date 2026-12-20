import cv2
import numpy as np
import pytest

import processor
from conftest import BLACK, WHITE, framed_product, save, solid


# ---------- colors ----------

@pytest.mark.parametrize("text, expected_bgr", [
    ("white", (255, 255, 255)),
    ("BLACK", (0, 0, 0)),
    ("#ff0000", (0, 0, 255)),
    ("#1a2b3c", (0x3c, 0x2b, 0x1a)),
    ("10,20,30", (30, 20, 10)),
])
def test_parse_color(text, expected_bgr):
    assert processor.parse_color(text) == expected_bgr


@pytest.mark.parametrize("text", ["", "nope", "#fff", "1,2", "1,2,3,4", "a,b,c", "300,0,0"])
def test_parse_color_rejects_invalid(text):
    with pytest.raises(ValueError):
        processor.parse_color(text)


# ---------- resize and padding ----------

def test_wide_image_is_padded_to_square_on_pad_color():
    out, _ = processor.process_image(solid(1200, 400, BLACK), 1000, WHITE)
    assert out.shape == (1000, 1000, 3)
    assert tuple(out[500, 500]) == BLACK          # product stays centered
    assert tuple(out[10, 500]) == WHITE           # bars above ...
    assert tuple(out[990, 500]) == WHITE          # ... and below


def test_padding_preserves_aspect_ratio():
    out, _ = processor.process_image(solid(1200, 400, BLACK), 1000, WHITE)
    band_rows = np.where((out[:, 0] == 0).all(axis=1))[0]
    assert abs(band_rows.size - 1000 * 400 / 1200) <= 2
    assert abs(band_rows[0] - (1000 - band_rows.size) // 2) <= 1


def test_small_image_is_upscaled():
    out, _ = processor.process_image(solid(50, 50, BLACK), 1000, WHITE)
    assert out.shape == (1000, 1000, 3)
    assert tuple(out[0, 0]) == BLACK


def test_pad_color_accepts_hex():
    out, _ = processor.process_image(solid(200, 100), 1000, processor.parse_color("#ff0000"))
    assert tuple(out[0, 0]) == (0, 0, 255)


def test_transparent_image_is_flattened_onto_pad_color():
    rgba = np.zeros((80, 60, 4), np.uint8)
    rgba[20:60, 10:50] = (0, 0, 255, 255)
    out, _ = processor.process_image(rgba, 1000, processor.parse_color("230,230,230"))
    assert out.shape == (1000, 1000, 3)
    assert tuple(out[0, 0]) == (230, 230, 230)
    assert tuple(out[500, 500]) == (0, 0, 255)


def test_gray_and_16bit_inputs_become_8bit_bgr(tmp_path):
    gray = np.full((20, 30), 77, np.uint8)
    save(tmp_path / "gray.png", gray)
    loaded = processor.load_image(tmp_path / "gray.png")
    assert loaded.shape == (20, 30, 3) and (loaded == 77).all()
    deep = np.full((20, 30, 3), 0xFF00, np.uint16)
    save(tmp_path / "deep.png", deep)
    assert (processor.load_image(tmp_path / "deep.png") == 255).all()


# ---------- trim-border ----------

def test_trim_border_removes_uniform_border():
    out, trimmed = processor.trim_border(framed_product(border=40), 30)
    assert trimmed
    assert out.shape == (120, 100, 3)


def product_rows(img, column=500):
    """Rows of ``img`` whose pixel in ``column`` is dark (the product)."""
    return np.where(img[:, column].max(axis=1) < 128)[0]


def test_trim_border_off_by_default():
    out, trimmed = processor.process_image(framed_product(), 1000, WHITE)
    assert not trimmed
    assert abs(product_rows(out).size - 1000 * 120 / 200) <= 4  # product keeps its relative size


def test_trim_border_makes_product_fill_frame():
    out, trimmed = processor.process_image(framed_product(), 1000, WHITE, trim=True)
    assert trimmed
    rows = product_rows(out)
    assert rows[0] == 0 and rows[-1] == 999
    assert tuple(out[500, 5]) == WHITE  # narrower axis gets the pad color


def test_trim_border_ignores_image_without_uniform_border():
    rng = np.random.default_rng(1)
    photo = rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)
    out, trimmed = processor.trim_border(photo, 30)
    assert not trimmed and out.shape == photo.shape


def test_trim_border_returns_solid_image_untouched():
    img = solid(300, 200, WHITE)
    out, trimmed = processor.trim_border(img, 30)
    assert not trimmed and out.shape == img.shape


def test_trim_border_keeps_interior_area_that_matches_border():
    img = solid(200, 160, WHITE)
    cv2.rectangle(img, (50, 40), (150, 120), BLACK, -1)
    cv2.rectangle(img, (70, 60), (130, 100), WHITE, -1)  # white "hole" inside
    out, trimmed = processor.trim_border(img, 30)
    assert trimmed and out.shape == (81, 101, 3)  # cv2 rectangles include both corners


def test_trim_border_tolerates_jpeg_artifacts(tmp_path):
    path = save(tmp_path / "framed.jpg", framed_product(border=40))
    out, trimmed = processor.trim_border(processor.load_image(path), 30)
    assert trimmed
    assert abs(out.shape[0] - 120) <= 2 and abs(out.shape[1] - 100) <= 2


def test_trim_border_tolerance_is_configurable():
    # the border shading shifts from 200 to 250 across the image
    img = solid(200, 200, (200, 200, 200))
    img[:, 100:] = 250
    img[60:140, 60:140] = BLACK
    assert processor.trim_border(img, 20)[1] is False  # corners no longer agree
    assert processor.trim_border(img, 40)[1] is True


def test_corners_must_agree_for_a_border(tmp_path):
    img = solid(200, 200, WHITE)
    img[0, 0] = BLACK  # one dark corner means this is not a uniform frame
    assert processor.trim_border(img, 30)[1] is False


# ---------- file IO ----------

@pytest.mark.parametrize("name", ["a.jpg", "b.png", "c.webp", "d.JPEG"])
def test_save_and_load_roundtrip(tmp_path, name):
    img = solid(64, 48, BLACK)
    processor.save_image(tmp_path / name, img, WHITE)
    loaded = processor.load_image(tmp_path / name)
    assert loaded.shape[:2] == (48, 64)


def test_undecodable_file_returns_none(tmp_path):
    (tmp_path / "broken.png").write_bytes(b"not an image")
    assert processor.load_image(tmp_path / "broken.png") is None
    (tmp_path / "empty.jpg").write_bytes(b"")
    assert processor.load_image(tmp_path / "empty.jpg") is None


def test_unicode_file_names_roundtrip(tmp_path):
    img = solid(64, 48, BLACK)
    processor.save_image(tmp_path / "产品-01.png", img, WHITE)
    assert processor.load_image(tmp_path / "产品-01.png").shape[:2] == (48, 64)
