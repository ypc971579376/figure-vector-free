"""分阶段计时：OCR / 去字 / 矢量化 / PPTX / 对比图，看并发瓶颈在哪。"""
import time
from pathlib import Path

import numpy as np
from PIL import Image

import fig2ppt as F

HERE = Path(__file__).parent
img_path = HERE / "samples" / "fig01_flow.png"

t = {}
t0 = time.perf_counter()
pil = Image.open(img_path).convert("RGB")
arr = np.array(pil)[:, :, ::-1].copy()
t["读图"] = time.perf_counter() - t0

t0 = time.perf_counter()
manifest = F.ocr_text_regions(arr)     # 首次含模型加载
t["OCR(含加载)"] = time.perf_counter() - t0

t0 = time.perf_counter()
manifest2 = F.ocr_text_regions(arr)    # 第二次不含加载
t["OCR(热)"] = time.perf_counter() - t0

mask = F.mask_from_regions(arr.shape[:2], manifest)
t0 = time.perf_counter()
cleaned, backend = F.inpaint_text(arr, mask, "smart")
t[f"去字({backend})"] = time.perf_counter() - t0

t0 = time.perf_counter()
svg = HERE / "_t.svg"
F.vectorize(img_path, svg, 32, 4)
t["vtracer"] = time.perf_counter() - t0

t0 = time.perf_counter()
F.svg_to_pptx(svg, HERE / "_t.pptx", manifest, pil.size)
t["写 PPTX"] = time.perf_counter() - t0

t0 = time.perf_counter()
F.build_compare(img_path, None, svg, HERE / "_t.png", pil.size)
t["对比图"] = time.perf_counter() - t0

for k, v in t.items():
    print(f"  {k:16s} {v*1000:7.0f} ms")
print(f"  {'合计':16s} {sum(t.values())*1000:7.0f} ms")

for f in (svg, HERE / "_t.pptx", HERE / "_t.png"):
    f.unlink(missing_ok=True)

import os
print(f"\nCPU 逻辑核 {os.cpu_count()}")
import onnxruntime as ort
print("onnxruntime 版本", ort.__version__)