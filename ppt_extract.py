"""从 pptx 提取指定页的图片，保留原始分辨率。

用法：
    python ppt_extract.py <deck.pptx> [页码 ...] [-o 输出目录]

示例：
    python ppt_extract.py slides.pptx 9 13
    python ppt_extract.py slides.pptx 9 13 -o ./extracted
页码从 1 开始；省略页码则提取全部页。
"""
from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation


def parse_args(argv: list[str]) -> tuple[Path, list[int], Path]:
    args = list(argv[1:])
    out_dir = Path("ppt-extract")
    if "-o" in args:
        i = args.index("-o")
        out_dir = Path(args[i + 1])
        del args[i:i + 2]
    if not args:
        raise SystemExit(__doc__)
    deck = Path(args[0])
    pages = [int(x) for x in args[1:]] if len(args) > 1 else []
    return deck, pages, out_dir


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv
    deck, pages, out_dir = parse_args(argv)
    if not deck.exists():
        raise SystemExit(f"找不到文件: {deck}")
    out_dir.mkdir(parents=True, exist_ok=True)

    prs = Presentation(str(deck))
    targets = pages or list(range(1, len(prs.slides) + 1))
    for pg in targets:
        slide = prs.slides[pg - 1]
        n = 0
        for sh in slide.shapes:
            if sh.shape_type is None or "PICTURE" not in str(sh.shape_type):
                continue
            n += 1
            img = sh.image
            w_in = (sh.width or 0) / 914400
            h_in = (sh.height or 0) / 914400
            dpi_x = img.size[0] / w_in if w_in else 0
            dpi_y = img.size[1] / h_in if h_in else 0
            name = f"p{pg:02d}_{n}.{img.ext}"
            path = out_dir / name
            path.write_bytes(img.blob)
            print(f"p{pg} #{n}  {img.size[0]}x{img.size[1]} px  {img.ext}  "
                  f"显示 {w_in:.2f}x{h_in:.2f} in  ≈{dpi_x:.0f}/{dpi_y:.0f} DPI  "
                  f"{len(img.blob) / 1024:.0f} KB  → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())