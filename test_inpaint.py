"""对比 cv2 与 LaMa 两种去字后端的效果差异。"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
PY = HERE / ".venv" / "Scripts" / "python.exe"


def run(backend: str, outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(PY), str(HERE / "fig2ppt.py"), str(HERE / "samples" / "fig01_flow.png"),
         "-o", str(outdir / "fig01_flow.pptx"), "--inpaint", backend,
         "--colors", "24", "--speckle", "3"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return outdir / "fig01_flow_cleaned.png"


def diff_stats(a: Path, b: Path) -> str:
    ia = np.array(Image.open(a).convert("RGB"), dtype=np.int16)
    ib = np.array(Image.open(b).convert("RGB"), dtype=np.int16)
    if ia.shape != ib.shape:
        return "尺寸不一致"
    d = np.abs(ia - ib)
    changed = (d.max(axis=2) > 8).sum()
    return (f"差异像素 {changed} ({changed / d.shape[0] / d.shape[1] * 100:.2f}%) "
            f"最大差 {d.max()} 平均差 {d.mean():.2f}")


def main() -> int:
    print("[1] 跑 cv2 ...")
    c = run("cv2", HERE / "cmp-cv2")
    print(f"    {c}")
    print("[2] 跑 LaMa ...")
    l = run("lama", HERE / "cmp-lama")
    print(f"    {l}")
    if not c.exists() or not l.exists():
        print("[x] 产物缺失")
        return 1

    print("[3] " + diff_stats(c, l))

    # 拼三格：原图 / cv2 / LaMa，并放大文字区域
    orig = Image.open(HERE / "samples" / "fig01_flow.png").convert("RGB")
    a, b = Image.open(c).convert("RGB"), Image.open(l).convert("RGB")
    w = orig.size[0]
    h = sum(im.size[1] for im in (orig, a, b)) + 22 * 3
    canvas = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(canvas)
    y = 0
    for label, im in [("1. original", orig), ("2. cv2 Telea (fast)", a), ("3. LaMa ONNX (better)", b)]:
        d.rectangle([0, y, w, y + 20], fill=(240, 240, 245))
        d.text((6, y + 5), label, fill=(160, 30, 30))
        y += 22
        canvas.paste(im, (0, y))
        y += im.size[1]
    out = HERE / "inpaint-compare.png"
    canvas.save(out)
    print(f"[4] 对比图 {out} ({canvas.size[0]}x{canvas.size[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())