"""三方对比：cv2 / smart / LaMa —— 用填充色一致性作为客观判据。"""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
PY = HERE / ".venv" / "Scripts" / "python.exe"
SAMPLES = ["fig01_flow", "fig02_steps", "fig03_pathway"]
BACKENDS = ["cv2", "smart", "lama"]


def run(backend: str, stem: str) -> Path | None:
    outdir = HERE / f"cmp-{backend}"
    outdir.mkdir(exist_ok=True)
    r = subprocess.run(
        [str(PY), str(HERE / "fig2ppt.py"), str(HERE / "samples" / f"{stem}.png"),
         "-o", str(outdir / f"{stem}.pptx"), "--inpaint", backend,
         "--colors", "24", "--speckle", "3"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    p = outdir / f"{stem}_cleaned.png"
    if not p.exists():
        print(f"    [warn] {backend}/{stem} 无产物: {r.stdout[-200:]} {r.stderr[-200:]}")
        return None
    return p


def mode_color(px: np.ndarray):
    c = Counter(map(tuple, px.reshape(-1, 3)))
    return c.most_common(1)[0][0]


def ring_pixels(arr, box, pad=8):
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = arr.shape[:2]
    ox0, oy0 = max(0, x0 - pad), max(0, y0 - pad)
    ox1, oy1 = min(w, x1 + pad), min(h, y1 + pad)
    outer = arr[oy0:oy1, ox0:ox1]
    m = np.ones(outer.shape[:2], bool)
    m[y0 - oy0:y1 - oy0, x0 - ox0:x1 - x0] = False
    return outer[m]


def score(cleaned: Path, manifest: Path) -> tuple[int, int, float]:
    regions = json.loads(manifest.read_text(encoding="utf-8"))["regions"]
    arr = np.array(Image.open(cleaned).convert("RGB"))
    ok = 0
    tot = 0
    deltas = []
    for r in regions:
        box = [int(v) for v in r["bbox"]]
        x0, y0, x1, y1 = box
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        inside = mode_color(arr[y0:y1, x0:x1])
        around = mode_color(ring_pixels(arr, box))
        d = max(abs(a - b) for a, b in zip(inside, around))
        deltas.append(d)
        tot += 1
        if d <= 12:
            ok += 1
    return ok, tot, (sum(deltas) / len(deltas) if deltas else 0)


def main() -> int:
    print(f"{'图':16s} {'后端':7s} {'填充一致':10s} {'平均色差':9s}")
    print("-" * 50)
    summary = {}
    for stem in SAMPLES:
        man = HERE / "samples" / f"{stem}_text-manifest.json"
        if not man.exists():
            man = HERE / f"cmp-cv2/{stem}_text-manifest.json"
        for b in BACKENDS:
            p = run(b, stem)
            if p is None:
                print(f"{stem:16s} {b:7s} {'产物缺失':10s}")
                continue
            ok, tot, avg = score(p, man)
            print(f"{stem:16s} {b:7s} {ok}/{tot:<8d} {avg:7.1f}")
            summary.setdefault(b, []).append((ok, tot, avg))
        print()
    print("=== 汇总（全部样本）===")
    for b, rows in summary.items():
        ok = sum(r[0] for r in rows)
        tot = sum(r[1] for r in rows)
        avg = sum(r[2] for r in rows) / len(rows)
        print(f"  {b:7s} 填充一致 {ok}/{tot}  平均色差 {avg:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())