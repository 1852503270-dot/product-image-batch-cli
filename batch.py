#!/usr/bin/env python3
"""Batch-process e-commerce product images.

Trims uniform borders (optional), pads every image to a square on a single
background color and resizes it to a fixed size. One broken file never stops
the batch: results land in manifest.csv, problems in failures.csv, and a
thumbnail overview in contact_sheet.jpg.

    python batch.py --input samples/ --out out/ --size 1000 --pad-color white
    python batch.py --input samples/ --out out/ --trim-border
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import processor

MANIFEST_COLUMNS = ["file", "status", "original_size", "output_size", "elapsed_ms"]
MAX_CONTACT_SHEET_ITEMS = 200


def collect_images(input_dir):
    """All supported images under ``input_dir``, recursive, in stable order."""
    return sorted(
        path
        for path in Path(input_dir).rglob("*")
        if path.is_file() and path.suffix.lower() in processor.SUPPORTED_EXTENSIONS
    )


def format_size(img):
    return f"{img.shape[1]}x{img.shape[0]}"


def process_one(src, dst, rel, size, pad_bgr, trim, trim_tol):
    """Process a single file. Never raises; failures are recorded in the row."""
    row = {"file": rel.as_posix(), "status": "failed", "original_size": "", "output_size": "", "error": ""}
    started = time.perf_counter()
    try:
        img = processor.load_image(src)
        if img is None:
            raise ValueError("decode_failed: file is not a readable image")
        row["original_size"] = format_size(img)
        output, _ = processor.process_image(img, size, pad_bgr, trim=trim, trim_tol=trim_tol)
        dst.parent.mkdir(parents=True, exist_ok=True)
        processor.save_image(dst, output, pad_bgr)
        row["status"] = "ok"
        row["output_size"] = format_size(output)
    except Exception as exc:  # any problem is one row in failures.csv
        row["error"] = str(exc) or exc.__class__.__name__
    row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return row


def build_contact_sheet(items, dest, thumb_size=256):
    """Grid of labeled thumbnails. ``items`` is a list of (path, label)."""
    from PIL import Image, ImageDraw, ImageFont

    shown = items[:MAX_CONTACT_SHEET_ITEMS]
    columns = max(1, math.ceil(math.sqrt(len(shown))))
    label_height = 22
    tile_height = thumb_size + label_height
    rows = max(1, math.ceil(len(shown) / columns))
    sheet = Image.new("RGB", (columns * thumb_size, rows * tile_height), (64, 64, 64))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)

    if not shown:
        draw.text((8, 8), "No images processed", fill=(255, 255, 255), font=font)
    for index, (path, label) in enumerate(shown):
        tile_x = (index % columns) * thumb_size
        tile_y = (index // columns) * tile_height
        with Image.open(path) as source:
            thumb = source.convert("RGBA")
            thumb.thumbnail((thumb_size, thumb_size), Image.LANCZOS)
            sheet.paste(thumb, (tile_x + (thumb_size - thumb.width) // 2, tile_y + (thumb_size - thumb.height) // 2), thumb)
        draw.text((tile_x + 4, tile_y + thumb_size + 3), label, fill=(255, 255, 255), font=font)
    sheet.save(dest, "JPEG", quality=90)


def run(input_dir, out_dir, size, pad_bgr, trim=False, trim_tol=30):
    """Process every image in ``input_dir``. Returns (manifest_rows, failure_rows)."""
    input_dir = Path(input_dir)
    out_dir = Path(out_dir)
    sources = collect_images(input_dir)
    outputs = []
    manifest = []
    failures = []
    for src in sources:
        rel = src.relative_to(input_dir)
        row = process_one(src, out_dir / rel, rel, size, pad_bgr, trim, trim_tol)
        manifest.append(row)
        if row["status"] == "ok":
            outputs.append((out_dir / rel, rel.name))
        else:
            failures.append({"file": row["file"], "reason": row["error"]})

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(manifest)
    with open(out_dir / "failures.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "reason"])
        writer.writeheader()
        writer.writerows(failures)
    build_contact_sheet(outputs, out_dir / "contact_sheet.jpg")
    return manifest, failures


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Batch-trim, square-pad and resize product images.",
        epilog="Pad colors: a name (white, black, ...), '#rrggbb' or 'r,g,b'.",
    )
    parser.add_argument("--input", required=True, help="folder of jpg/png/webp images (searched recursively)")
    parser.add_argument("--out", required=True, help="output folder (created if missing)")
    parser.add_argument("--size", type=int, default=1000, help="output width and height in pixels (default: 1000)")
    parser.add_argument("--pad-color", default="white", help="background color added around the product (default: white)")
    parser.add_argument("--trim-border", action="store_true", help="crop a uniform single-color border before padding")
    parser.add_argument("--trim-tol", type=int, default=30, help="per-channel tolerance for --trim-border, 0-255 (default: 30)")
    args = parser.parse_args(argv)
    if args.size < 1:
        parser.error("--size must be a positive integer")
    if not 0 <= args.trim_tol <= 255:
        parser.error("--trim-tol must be between 0 and 255")
    try:
        args.pad_bgr = processor.parse_color(args.pad_color)
    except ValueError as exc:
        parser.error(f"--pad-color: {exc}; expected a name, '#rrggbb' or 'r,g,b'")
    if Path(args.input).resolve() == Path(args.out).resolve():
        parser.error("--out must be different from --input")
    return args


def main(argv=None):
    args = parse_args(argv)
    manifest, failures = run(args.input, args.out, args.size, args.pad_bgr, args.trim_border, args.trim_tol)
    ok_count = len(manifest) - len(failures)
    print(f"{len(manifest)} image(s) found: {ok_count} ok, {len(failures)} failed")
    for failure in failures:
        print(f"  FAILED {failure['file']}: {failure['reason']}")
    print(f"Output: {Path(args.out).resolve()}")
    print("  manifest.csv, failures.csv, contact_sheet.jpg")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
