"""逐列/逐行检查：去字后，被文字覆盖的那段线是否真的连贯（无空洞）。"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
LINE_BGR = {(140, 80, 40): "blue(LINE)", (40, 60, 180): "red(LINE2)"}


def line_mask(px, col, tol=60):
    return np.all(np.abs(px.astype(int) - np.array(col)) <= tol, axis=-1)


def gaps(seq: np.ndarray) -> int:
    """返回 0 的连续段数量（忽略首尾）。"""
    s = "".join("1" if v else "0" for v in seq)
    inner = s.strip("0")
    return sum(1 for i in range(1, len(inner)) if inner[i] == "0" and inner[i - 1] == "1")


def report(stem: str, folder: str = "v3") -> None:
    man = HERE / folder / f"{stem}_text-manifest.json"
    cur = HERE / folder / f"{stem}_cleaned.png"
    if not man.exists() or not cur.exists():
        print(f"{stem}: 缺产物")
        return
    regions = json.loads(man.read_text(encoding="utf-8"))["regions"]
    img = np.array(Image.open(cur).convert("RGB"))[:, :, ::-1]   # BGR
    xs0 = min(int(r["bbox"][0]) for r in regions) - 20
    ys0 = min(int(r["bbox"][1]) for r in regions) - 20
    xs1 = max(int(r["bbox"][2]) for r in regions) + 20
    ys1 = max(int(r["bbox"][3]) for r in regions) + 20
    sub = img[max(0, ys0):ys1, max(0, xs0):xs1]
    print(f"\n=== {stem}  检查区 {sub.shape[1]}x{sub.shape[0]} ===")
    for col, name in LINE_BGR.items():
        m = line_mask(sub, col)
        if m.sum() < 40:
            continue
        # 逐行统计该行是否有线像素 → 判断纵向是否断开
        rows = m.any(axis=1)
        cols = m.any(axis=0)
        print(f"  {name}: 像素 {int(m.sum())}  "
              f"行覆盖 {rows.sum()}/{len(rows)}  行内断口 {gaps(rows)}  "
              f"列覆盖 {cols.sum()}/{len(cols)}  列内断口 {gaps(cols)}")


for s in ("line01_diagonal", "line02_curve", "line03_multi", "line04_curve_cross", "line05_parallel"):
    report(s)