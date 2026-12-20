# Product Image Batch CLI

A command-line tool that prepares e-commerce product photos in bulk: every image is trimmed (optional), padded to a square on one background color and resized to a fixed size, so a whole catalog looks consistent on a marketplace listing.

- One command for a whole folder (searched recursively).
- JPG, PNG and WebP in and out; transparent files are flattened onto the background color.
- A broken file never stops the batch. Every file is accounted for in `manifest.csv` and `failures.csv`.
- `contact_sheet.jpg` gives a visual overview of all results.
- No network access, no AI services: plain OpenCV, runs offline.

![Before and after](docs/before-after.jpg)

## 3-minute demo

```bash
git clone https://github.com/1852503270-dot/product-image-batch-cli.git
cd product-image-batch-cli
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python batch.py --input samples/ --out out/ --size 1000 --pad-color white --trim-border
```

Expected output:

```
7 image(s) found: 7 ok, 0 failed
Output: /path/to/product-image-batch-cli/out
  manifest.csv, failures.csv, contact_sheet.jpg
```

Open `out/contact_sheet.jpg` to see all seven results side by side, and `out/manifest.csv` for per-file details:

| file | status | original_size | output_size | elapsed_ms |
|---|---|---|---|---|
| sneaker.jpg | ok | 1200x800 | 1000x1000 | 81.4 |
| mug_with_border.png | ok | 700x700 | 1000x1000 | 65.1 |

The `samples/` folder contains seven synthetic product images (drawn with code, no real photos): landscape, portrait, wide banner, square, a file with a uniform border, a transparent PNG and a WebP. Regenerate them any time with `python make_samples.py`.

## Usage

```
python batch.py --input <folder> --out <folder> [--size N] [--pad-color COLOR] [--trim-border] [--trim-tol N]
```

| Option | Default | Description |
|---|---|---|
| `--input` | required | Folder with JPG/PNG/WebP images. Sub-folders are searched; other file types are ignored. |
| `--out` | required | Output folder. The input's sub-folder structure is kept. |
| `--size` | `1000` | Width and height of every output image in pixels. |
| `--pad-color` | `white` | Background added around the product: a name (`white`, `black`, `gray`, `red`, `green`, `blue`, `yellow`, `cyan`, `magenta`, `orange`), `#rrggbb`, or `r,g,b`. |
| `--trim-border` | off | Crop a uniform single-color border before padding. |
| `--trim-tol` | `30` | Per-channel color tolerance (0-255) used by `--trim-border`; raise it for noisy JPEG borders. |

The exit code is `0` when every image succeeded and `1` when at least one failed (`2` for an invalid command line).

### How each image is processed

1. **Trim** (only with `--trim-border`): the four corner pixels are sampled. If they share one color, everything that differs from it is kept and the rest is cropped. Images without a uniform border are left untouched.
2. **Pad**: the shorter side is extended, centered, with `--pad-color` so the image is a square.
3. **Resize**: the square is resized to `--size` x `--size`. Transparent PNG/WebP input is flattened onto the pad color in step 2.

### Output files

| File | Content |
|---|---|
| `<original name>.jpg/.png/.webp` | Processed images, same names and folder layout as the input. |
| `manifest.csv` | One row per input image: `file`, `status` (`ok` / `failed`), `original_size`, `output_size`, `elapsed_ms`. |
| `failures.csv` | `file` and `reason` for each failed image. Header only when everything succeeded. |
| `contact_sheet.jpg` | Labeled thumbnails of all successful outputs (first 200). |

## Limitations

- **Plain backgrounds only.** Padding adds a solid color; it does not remove or replace the existing background of a photo. The tool performs no AI background removal, segmentation or masking. Use it for photos that already sit on a plain background, or on cut-outs with transparency.
- `--trim-border` needs a uniform border whose four corners match; a gradient or textured border is not detected. Photos whose corners happen to share a color may be cropped slightly.
- No upscaling quality tricks: enlarging a small image uses cubic interpolation, nothing more.
- Contact-sheet labels use a built-in Latin font; non-ASCII file names show as placeholders there (the files themselves keep their names).
- Very large catalogs are processed one image at a time; there is no parallelism.

## Development

```bash
pip install -r requirements.txt
pytest -q
```

The 46 tests use synthetic images generated in the test itself and run fully offline. GitHub Actions runs them on Python 3.12 for every push and pull request.

## License

[MIT](LICENSE)
