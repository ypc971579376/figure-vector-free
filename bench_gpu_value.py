"""评估 GPU 加速的实际收益：对比不同尺寸图像的 CPU OCR 耗时。

用途：判断「等 3.5GB CUDA 库」是否值得。
如果图像都很小（<1200px），GPU 的 kernel 启动开销会吃掉大部分收益。
"""
import time
from pathlib import Path

import numpy as np
from PIL import Image

import fig2ppt as F

HERE = Path(__file__).parent
BASE = HERE / "samples" / "fig01_flow.png"


def bench(img: np.ndarray, n: int = 5) -> float:
    F._get_ocr()
    F.ocr_text_regions(img)                       # 预热
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        F.ocr_text_regions(img)
        ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2]


def main() -> None:
    src = Image.open(BASE).convert("RGB")
    print(f"{'尺寸':>14s} {'像素量':>10s} {'OCR 中位':>10s}")
    print("-" * 40)
    for scale in (0.5, 1.0, 2.0, 3.0):
        w, h = int(src.width * scale), int(src.height * scale)
        im = src.resize((w, h), Image.LANCZOS)
        arr = np.array(im)[:, :, ::-1].copy()
        t = bench(arr, 3)
        print(f"{w}x{h:>7d} {w*h/1e6:>8.2f}M {t*1000:>8.0f}ms")


if __name__ == "__main__":
    main()