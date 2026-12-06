#!/usr/bin/env python3
"""对比图：原图 | 去字图 | SVG 矢量化还原 —— 用来判断还原度。"""
import io
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def render_svg(svg: Path, size: tuple[int, int]) -> Image.Image | None:
    """不依赖 cairo 的 SVG 渲染：用 PyMuPDF(fitz) 把 SVG 转位图。"""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=svg.read_bytes(), filetype="svg")
        page = doc[0]
        pix = page.get_pixmap(matrix=fitz.Matrix(1, 1), alpha=False)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    except Exception as e:
        print(f"  fitz 渲染失败: {e}")
    # 兜底：极简 SVG 光栅化（只画 path 的多边形近似，够看轮廓）
    try:
        from svgpathtools import svg2paths2

        paths, attrs, svg_attr = svg2paths2(str(svg))
        w, h = size
        img = Image.new("RGB", (w, h), "white")
        d = ImageDraw.Draw(img)
        for p, a in zip(paths, attrs):
            fill = a.get("fill", "none")
            if fill in ("none", None):
                continue
            col = fill if fill.startswith("#") else None
            if not col:
                continue
            pts = []
            for seg in p:
                for i in range(0, 11):
                    q = seg.point(i / 10)
                    pts.append((q.real, q.imag))
            if len(pts) > 2:
                d.polygon(pts, fill=col)
        return img
    except Exception as e:
        print(f"  兜底渲染也失败: {e}")
        return None


def main(stem: str) -> int:
    src = Path(f"{stem}.png")
    clean = Path(f"{stem}_cleaned.png")
    svg = Path(f"{stem}.svg")
    out = Path(f"{stem}_compare.png")

    panels: list[tuple[str, Image.Image]] = []
    base_size = (900, 600)
    if src.exists():
        im = Image.open(src).convert("RGB")
        base_size = im.size
        panels.append(("1. original", im))
    if clean.exists():
        panels.append(("2. text removed (OCR + inpaint)", Image.open(clean).convert("RGB")))
    if svg.exists():
        r = render_svg(svg, base_size)
        if r:
            panels.append(("3. vectorized (vtracer)", r))

    if not panels:
        print("no files to compare")
        return 1

    w = max(p.size[0] for _, p in panels)
    h = sum(p.size[1] for _, p in panels) + 22 * len(panels)
    canvas = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(canvas)
    y = 0
    for label, p in panels:
        d.rectangle([0, y, w, y + 20], fill=(240, 240, 245))
        d.text((6, y + 5), label, fill=(160, 30, 30))
        y += 22
        canvas.paste(p, (0, y))
        y += p.size[1]
    canvas.save(out)
    print(f"wrote {out}  ({canvas.size[0]}x{canvas.size[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "test_figure"))
