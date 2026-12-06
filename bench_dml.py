"""对比 CPU 与 DirectML(GPU) 的 OCR 速度。"""
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
BASE = HERE / "samples" / "fig01_flow.png"


def make_engine(use_dml: bool):
    from rapidocr_onnxruntime import RapidOCR

    if use_dml:
        return RapidOCR(det_use_dml=True, cls_use_dml=True, rec_use_dml=True)
    return RapidOCR()


def bench(engine, arr, n=5) -> tuple[float, float]:
    """返回 (首次含预热, 中位)"""
    t0 = time.perf_counter()
    engine(arr)
    first = time.perf_counter() - t0
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        engine(arr)
        ts.append(time.perf_counter() - t0)
    return first, sorted(ts)[len(ts) // 2]


def main() -> None:
    src = Image.open(BASE).convert("RGB")
    print(f"{'尺寸':>13s} {'设备':>7s} {'首次':>8s} {'中位':>8s}")
    print("-" * 42)
    engines = {}
    for label, dml in (("CPU", False), ("DML", True)):
        try:
            engines[label] = make_engine(dml)
        except Exception as e:
            print(f"  {label} 初始化失败: {e}")

    for scale in (1.0, 2.0):
        w, h = int(src.width * scale), int(src.height * scale)
        arr = np.array(src.resize((w, h), Image.LANCZOS))[:, :, ::-1].copy()
        for label in ("CPU", "DML"):
            if label not in engines:
                continue
            first, med = bench(engines[label], arr, 3)
            print(f"{w}x{h:<7d} {label:>7s} {first*1000:>7.0f}ms {med*1000:>7.0f}ms")


if __name__ == "__main__":
    main()