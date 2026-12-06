# figure-vector-free

Turn **raster figures into editable PowerPoint shapes** — locally, offline, free.

Scientific figures and screenshots usually arrive as flat bitmaps: you can see them, but you cannot
edit a curve, fix a label, or reuse one panel. Commercial "path recognition" services solve this by
charging per image (roughly $0.15 each) and uploading your figures to someone else's server.

This project does the same job with three free, local components plus a few things they do not do:

| Step | Component | License |
| --- | --- | --- |
| bitmap → vector paths | [vtracer](https://github.com/visioncortex/vtracer) | MIT |
| text detection | [RapidOCR](https://github.com/RapidAI/RapidOCR) | Apache-2.0 |
| text removal | built-in `smart` backend (background fill + line repair) | this project |
| PPTX authoring | [python-pptx](https://github.com/scanny/python-pptx) | MIT |

Output is **native PowerPoint geometry** — every shape is a real `Freeform` you can drag, and every
label is a real text box. Nothing is an embedded image.

## What makes it different

**Text removed from a line does not leave a gap.** When a label sits on top of a curve, filling the
text box cuts the curve. `line_restore.py` detects the fragments on both sides of the box, pairs them
by colour, direction and collinearity, and draws the missing segment back — straight lines or fitted
curves, including diagonal, curved and crossing lines.

Measured on 5 purpose-built fixtures, sample-by-sample continuity along the original path:

| fixture | continuity | redundancy |
| --- | --- | --- |
| diagonal | 1.00 | 1.00 |
| curve | 1.00 | 1.63 |
| three crossings | 1.00 | 1.03 |
| curve + line crossing | 1.00 | 1.43 |
| **mean** | **1.00** | **1.29** |

**Text removal backends, measured** (13 fixtures, Δ = colour distance from the true background):

| backend | correct fills | mean Δ |
| --- | --- | --- |
| `smart` (default) | 13/13 | 0.0 |
| `cv2` (Telea) | 12/13 | 3.8 |
| `lama` (ONNX) | 11/13 | 9.2 |

**Batch runs in parallel, and the defaults were tuned by measurement** (40 images, 16 cores):

| configuration | wall clock | speedup |
| --- | --- | --- |
| `--jobs 1` | 24.8 s | 1.00x |
| `--jobs 4 --ort-threads 4` | 14.1 s | 1.76x |
| **`--jobs 6 --ort-threads 2`** (CPU default) | **13.5 s** | **1.84x** |
| GPU + `--jobs 5` (DirectML default) | 11.2 s | — |

GPU: OCR runs on **DirectML** (`onnxruntime-directml`, ~200 MB) instead of CUDA (~3.5 GB of
dependencies). Measured 3.0x on 900×600 and 2.4x on 1800×1200 versus CPU.

## Install

```bash
python -m venv .venv
.venv/Scripts/pip install vtracer rapidocr-onnxruntime onnxruntime-directml \
    opencv-python-headless python-pptx svgpathtools pymupdf pillow numpy psutil
```

## Use

```bash
# one figure → one editable PPTX
python fig2ppt.py figure.png -o figure.pptx

# a folder, in parallel
python fig2ppt.py --batch ./figures -o ./out

# correct OCR text before writing
python fig2ppt.py figure.png --review-dump           # writes figure_review.csv
# edit the text_yours column, then
python fig2ppt.py figure.png --apply-review figure_review.csv
```

Useful flags: `--inpaint smart|cv2|lama`, `--colors N`, `--speckle N`, `--no-ocr`,
`--jobs N`, `--ort-threads N`, `--force`.

## Layout

```
fig2ppt.py          pipeline: OCR → vectorize → remove text → assemble PPTX
line_restore.py     reconnects lines broken by text removal
README.md           detailed notes (Chinese) with all measured tables
SKILL.md            agent-skill definition if you drive it from an assistant
samples/            synthetic fixtures used by the benchmarks
bench_*.py, test_*.py, check_*.py, score_lines.py   the measurement harness
```

## Known limits

- Compound paths with holes become solid — a `python-pptx` limitation, not a tracing one.
- OCR needs proofreading on dense figures; that is what `--review-dump` is for.
- `lama` cannot run on DirectML: its FFT-based `MatMul` has no DML kernel, so it stays on CPU.
- Native-shape redraw of a chart is a different job from tracing; see `README.md` for that path.

## License

MIT — see [LICENSE](LICENSE).
