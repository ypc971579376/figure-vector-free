"""定位 smart 后端引入的异常像素：找出去字后与原图差异大、且颜色接近纯白的像素。"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent


def main(stem: str = "fig01_flow") -> None:
    orig = np.array(Image.open(HERE / "samples" / f"{stem}.png").convert("RGB"), dtype=np.int16)
    man = json.loads((HERE / f"cmp-cv2" / f"{stem}_text-manifest.json").read_text(encoding="utf-8"))
    for b in ("cv2", "smart", "lama"):
        p = HERE / f"cmp-{b}" / f"{stem}_cleaned.png"
        if not p.exists():
            continue
        cur = np.array(Image.open(p).convert("RGB"), dtype=np.int16)
        diff = np.abs(cur - orig).max(axis=2)
        changed = diff > 8
        # 变化区域里，颜色是纯白(>=250)但原图不是纯白的像素
        white_now = np.all(cur >= 248, axis=2)
        was_not_white = ~np.all(orig >= 248, axis=2)
        bad = changed & white_now & was_not_white
        print(f"{b:6s} 变化像素 {changed.sum():6d}  其中「变成白但原本不白」{bad.sum():5d}")
        if bad.sum():
            ys, xs = np.where(bad)
            print(f"       范围 x[{xs.min()}-{xs.max()}] y[{ys.min()}-{ys.max()}]")

    # 逐个文字框看 smart 的填充
    cur = np.array(Image.open(HERE / "cmp-smart" / f"{stem}_cleaned.png").convert("RGB"), dtype=np.int16)
    print("\n各文字框内 smart 的众数色：")
    from collections import Counter
    for i, r in enumerate(man["regions"]):
        x0, y0, x1, y1 = [int(v) for v in r["bbox"]]
        px = cur[y0:y1, x0:x1].reshape(-1, 3)
        c = Counter(map(tuple, px)).most_common(2)
        print(f"  [{i}] {r['text'][:24]:26s} 众数={c[0][0]} ({c[0][1]}/{len(px)})")


if __name__ == "__main__":
    main()