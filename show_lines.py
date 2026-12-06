"""把线测试图的文字区域放大对比：原图 vs 去字后。"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent


def main(folder: str = "v3", zoom: int = 3) -> int:
    stems = ["line01_diagonal", "line02_curve", "line03_multi",
             "line04_curve_cross", "line05_parallel"]
    rows = []
    for stem in stems:
        src = HERE / "samples" / f"{stem}.png"
        man = HERE / folder / f"{stem}_text-manifest.json"
        cur = HERE / folder / f"{stem}_cleaned.png"
        if not (src.exists() and man.exists() and cur.exists()):
            continue
        regions = json.loads(man.read_text(encoding="utf-8"))["regions"]
        if not regions:
            continue
        xs0 = min(int(r["bbox"][0]) for r in regions) - 45
        ys0 = min(int(r["bbox"][1]) for r in regions) - 35
        xs1 = max(int(r["bbox"][2]) for r in regions) + 45
        ys1 = max(int(r["bbox"][3]) for r in regions) + 35
        a = Image.open(src).convert("RGB").crop((xs0, ys0, xs1, ys1))
        b = Image.open(cur).convert("RGB").crop((xs0, ys0, xs1, ys1))
        w, h = a.size
        pair = Image.new("RGB", (w, h * 2 + 26), "white")
        d = ImageDraw.Draw(pair)
        d.text((4, 4), f"{stem}: original", fill=(160, 30, 30))
        pair.paste(a, (0, 13))
        d.text((4, h + 17), "after text removal", fill=(160, 30, 30))
        pair.paste(b, (0, h + 26))
        pair = pair.resize((pair.size[0] * zoom, pair.size[1] * zoom), Image.NEAREST)
        rows.append(pair)

    if not rows:
        print("没有可用的对比样本")
        return 1
    W = max(p.size[0] for p in rows)
    H = sum(p.size[1] + 10 for p in rows)
    canvas = Image.new("RGB", (W, H), "white")
    y = 0
    for p in rows:
        canvas.paste(p, (0, y))
        y += p.size[1] + 10
    out = HERE / "line-restore-compare.png"
    canvas.save(out)
    print(f"wrote {out} ({canvas.size[0]}x{canvas.size[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "v3"))