import csv

import pytest
from PIL import Image

import batch
from conftest import BLACK, framed_product, load, save, solid


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def input_dir(tmp_path):
    """Two good images (one in a sub-folder), one corrupt file, two ignored files."""
    save(tmp_path / "in" / "wide.png", solid(600, 200, BLACK))
    save(tmp_path / "in" / "nested" / "tall.jpg", solid(150, 450, BLACK))
    (tmp_path / "in" / "broken.png").write_bytes(b"this is not a png")
    (tmp_path / "in" / "notes.txt").write_text("ignore me")
    (tmp_path / "in" / "anim.gif").write_bytes(b"GIF89a")
    return tmp_path / "in"


def test_collect_images_finds_supported_files_recursively(input_dir):
    names = [path.name for path in batch.collect_images(input_dir)]
    assert names == ["broken.png", "tall.jpg", "wide.png"]


def test_failed_file_does_not_stop_the_batch(input_dir, tmp_path):
    manifest, failures = batch.run(input_dir, tmp_path / "out", 1000, (255, 255, 255))

    assert [row["file"] for row in manifest] == ["broken.png", "nested/tall.jpg", "wide.png"]
    assert [row["status"] for row in manifest] == ["failed", "ok", "ok"]
    assert load(tmp_path / "out" / "wide.png").shape == (1000, 1000, 3)
    assert load(tmp_path / "out" / "nested" / "tall.jpg").shape == (1000, 1000, 3)
    assert not (tmp_path / "out" / "broken.png").exists()

    assert failures == [{"file": "broken.png", "reason": "decode_failed: file is not a readable image"}]


def test_manifest_records_sizes_and_timing(input_dir, tmp_path):
    out = tmp_path / "out"
    batch.run(input_dir, out, 800, (255, 255, 255))

    with open(out / "manifest.csv", newline="", encoding="utf-8") as handle:
        header = handle.readline().strip()
    assert header == "file,status,original_size,output_size,elapsed_ms"
    rows = {row["file"]: row for row in read_csv(out / "manifest.csv")}
    assert rows["wide.png"]["original_size"] == "600x200"
    assert rows["wide.png"]["output_size"] == "800x800"
    assert float(rows["wide.png"]["elapsed_ms"]) >= 0
    assert rows["broken.png"]["original_size"] == ""
    assert rows["broken.png"]["output_size"] == ""


def test_failures_csv_is_written_even_when_empty(input_dir, tmp_path):
    out = tmp_path / "out"
    (input_dir / "broken.png").unlink()
    _, failures = batch.run(input_dir, out, 1000, (255, 255, 255))

    assert failures == []
    assert read_csv(out / "failures.csv") == []
    with open(out / "failures.csv", encoding="utf-8") as handle:
        assert handle.readline().strip() == "file,reason"


def test_contact_sheet_shows_every_output(input_dir, tmp_path):
    out = tmp_path / "out"
    batch.run(input_dir, out, 1000, (255, 255, 255))

    with Image.open(out / "contact_sheet.jpg") as sheet:
        assert sheet.format == "JPEG"
        assert sheet.size == (512, 278)  # 2 thumbs -> 2 columns, 1 row of 256 + 22 px


def test_contact_sheet_with_and_without_items(tmp_path):
    batch.build_contact_sheet([], tmp_path / "empty.jpg")
    with Image.open(tmp_path / "empty.jpg") as sheet:
        assert sheet.size == (256, 278)

    items = [(save(tmp_path / f"{index}.png", solid(40, 40, BLACK)), f"{index}.png") for index in range(5)]
    batch.build_contact_sheet(items, tmp_path / "five.jpg")
    with Image.open(tmp_path / "five.jpg") as sheet:
        assert sheet.size == (768, 556)  # 5 thumbs -> 3 columns, 2 rows


def test_unicode_file_name_survives_the_batch(tmp_path):
    save(tmp_path / "in" / "产品-01.png", solid(64, 48, BLACK))
    manifest, failures = batch.run(tmp_path / "in", tmp_path / "out", 1000, (255, 255, 255))

    assert failures == []
    assert (tmp_path / "out" / "产品-01.png").exists()


def test_trim_border_option_is_applied(tmp_path):
    save(tmp_path / "in" / "framed.png", framed_product())
    out = tmp_path / "out"
    batch.run(tmp_path / "in", out, 1000, (255, 255, 255))
    batch.run(tmp_path / "in", tmp_path / "out-trim", 1000, (255, 255, 255), trim=True)

    def product_height(path):
        return int((load(path)[:, 500].max(axis=1) < 128).sum())

    assert abs(product_height(out / "framed.png") - 600) <= 4  # 120 / 200 of the frame
    assert product_height(tmp_path / "out-trim" / "framed.png") == 1000


def test_main_exit_code_reflects_failures(input_dir, tmp_path, capsys):
    assert batch.main(["--input", str(input_dir), "--out", str(tmp_path / "a")]) == 1
    (input_dir / "broken.png").unlink()
    assert batch.main(["--input", str(input_dir), "--out", str(tmp_path / "b")]) == 0
