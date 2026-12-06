"""量化检查：去字后，文字区域的填充色是否与周围背景一致。

判据：取每个文字框内像素的众数色，与其外围一圈像素的众数色比较。
理想情况两者一致（填对了背景）；填白而周围是彩色 = 错误。
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent


def mode_color(px: np.ndarray) -> tuple[int, int, int]:
    flat = px.reshape(-1, 3)
    c = Counter(map(tuple, flat))
    return c.most_common(1)[0][0]


def ring_pixels(arr: np.ndarray, box, pad: int = 8) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = arr.shape[:2]
    ox0, oy0 = max(0, x0 - pad), max(0, y0 - pad)
    ox1, oy1 = min(w, x1 + pad), min(h, y1 + pad)
    outer = arr[oy0:oy1, ox0:ox1]
    mask = np.ones(outer.shape[:2], bool)
    mask[y0 - oy0:y1 - oy0, x0 - ox0:x1 - ox0] = False
    return outer[mask]


def check(name: str, path: Path) -> list[str]:
    man = HERE / "samples" / "fig01_flow_text-manifest.json"
    if not man.exists():
        # 用最近一次跑出的清单
        cands = sorted(HERE.glob("**/fig01_flow_text-manifest.json"))
        if not cands:
            return [f"{name}: 没有找到 manifest"]
        man = cands[0]
    regions = json.loads(man.read_text(encoding="utf-8"))["regions"]
    arr = np.array(Image.open(path).convert("RGB"))

    lines = [f"--- {name} ---"]
    bad = 0
    for i, r in enumerate(regions):
        box = r["bbox"]
        x0, y0, x1, y1 = [int(v) for v in box]
        inside = mode_color(arr[y0:y1, x0:x1])
        around = mode_color(ring_pixels(arr, box))
        delta = max(abs(a - b) for a, b in zip(inside, around))
        flag = "OK " if delta <= 12 else "BAD"
        if delta > 12:
            bad += 1
        lines.append(f"  {flag} [{i}] {r['text'][:34]:36s} 填充={inside} 周围={around} 差={delta}")
    lines.append(f"  结论: {bad}/{len(regions)} 段填充色与背景不符")
    return lines


def main() -> int:
    for name, p in [("cv2", HERE / "cmp-cv2" / "fig01_flow_cleaned.png"),
                    ("LaMa", HERE / "cmp-lama" / "fig01_flow_cleaned.png")]:
        if p.exists():
            print("\n".join(check(name, p)))
        else:
            print(f"{name}: 缺 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())