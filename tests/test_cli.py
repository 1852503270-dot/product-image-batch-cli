"""End-to-end runs of ``python batch.py ...`` in a fresh interpreter."""
import csv
import subprocess
import sys

import numpy as np
from PIL import Image

from conftest import PROJECT_ROOT, load, save, solid

BATCH = PROJECT_ROOT / "batch.py"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_cli(*args):
    return subprocess.run(
        [sys.executable, str(BATCH), *map(str, args)],
        capture_output=True, text=True, encoding="utf-8", cwd=PROJECT_ROOT,
    )


def test_cli_end_to_end_on_bundled_samples(tmp_path):
    result = run_cli("--input", PROJECT_ROOT / "samples", "--out", tmp_path / "out",
                     "--size", "1000", "--pad-color", "white", "--trim-border")

    assert result.returncode == 0, result.stderr
    assert "7 image(s) found: 7 ok, 0 failed" in result.stdout
    outputs = sorted(path for path in (tmp_path / "out").iterdir())
    assert [path.name for path in outputs] == [
        "bottle_gray.jpg", "contact_sheet.jpg", "failures.csv", "headphones.jpg", "lipstick_tall.jpg",
        "manifest.csv", "mug_with_border.png", "scarf_banner.webp", "sneaker.jpg", "watch_alpha.png",
    ]
    for name in ("sneaker.jpg", "mug_with_border.png", "scarf_banner.webp"):
        with Image.open(tmp_path / "out" / name) as img:
            assert img.size == (1000, 1000)
    rows = read_csv(tmp_path / "out" / "manifest.csv")
    assert len(rows) == 7 and all(row["status"] == "ok" for row in rows)
    assert {row["original_size"] for row in rows} >= {"1200x800", "600x900", "1400x500", "400x1200"}
    assert read_csv(tmp_path / "out" / "failures.csv") == []


def test_cli_custom_size_and_pad_color(tmp_path):
    save(tmp_path / "in" / "small.jpg", solid(300, 100))
    result = run_cli("--input", tmp_path / "in", "--out", tmp_path / "out", "--size", "640", "--pad-color", "#0000ff")

    assert result.returncode == 0, result.stderr
    img = load(tmp_path / "out" / "small.jpg")
    assert img.shape == (640, 640, 3)
    assert np.abs(img[0, 0].astype(int) - (255, 0, 0)).max() <= 3  # BGR for blue, JPEG-accurate


def test_cli_keeps_going_after_a_broken_file(tmp_path):
    save(tmp_path / "in" / "good.png", solid(200, 200))
    save(tmp_path / "in" / "also-good.PNG", solid(200, 200))
    (tmp_path / "in" / "bad.webp").write_bytes(b"\x00\x01")
    result = run_cli("--input", tmp_path / "in", "--out", tmp_path / "out")

    assert result.returncode == 1
    assert "3 image(s) found: 2 ok, 1 failed" in result.stdout
    assert "FAILED bad.webp: decode_failed" in result.stdout
    assert load(tmp_path / "out" / "good.png").shape == (1000, 1000, 3)
    assert load(tmp_path / "out" / "also-good.PNG").shape == (1000, 1000, 3)
    assert read_csv(tmp_path / "out" / "failures.csv")[0]["file"] == "bad.webp"


def test_cli_rejects_bad_arguments(tmp_path):
    save(tmp_path / "in" / "a.png", solid(10, 10))
    out = tmp_path / "out"
    assert "invalid color" in run_cli("--input", tmp_path / "in", "--out", out, "--pad-color", "purple-ish").stderr
    assert "--size must be a positive integer" in run_cli("--input", tmp_path / "in", "--out", out, "--size", "0").stderr
    assert run_cli("--input", tmp_path / "in", "--out", tmp_path / "in").returncode == 2
    assert run_cli("--input", tmp_path / "in", "--out", out, "--size", "abc").returncode == 2
