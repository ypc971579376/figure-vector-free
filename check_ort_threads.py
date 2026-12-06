"""确认 ORT session 的真实线程配置，以及 RapidOCR kwargs 是否生效。"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["FIG2PPT_ORT_THREADS"] = "1"

import time

import numpy as np
import onnxruntime as ort
from PIL import Image

from rapidocr_onnxruntime import RapidOCR

print("onnxruntime", ort.__version__)
print("可用 providers:", ort.get_available_providers())

# 1) 直接建 session，看默认 vs 限 1 线程
so = ort.SessionOptions()
print(f"\n默认 SessionOptions: intra={so.intra_op_num_threads} inter={so.inter_op_num_threads}")

so1 = ort.SessionOptions()
so1.intra_op_num_threads = 1
so1.inter_op_num_threads = 1

# 2) RapidOCR 构造后，检查内部引擎的 session 线程数
img = np.array(Image.open("samples/fig01_flow.png").convert("RGB"))[:, :, ::-1].copy()

for label, kw in [("默认", {}), ("限1线程", dict(
        intra_op_num_threads=1, inter_op_num_threads=1,
        det_intra_op_num_threads=1, det_inter_op_num_threads=1,
        cls_intra_op_num_threads=1, cls_inter_op_num_threads=1,
        rec_intra_op_num_threads=1, rec_inter_op_num_threads=1))]:
    t0 = time.perf_counter()
    eng = RapidOCR(**kw)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(3):
        eng(img)
    t_run = (time.perf_counter() - t0) / 3
    # 探测内部 session 选项
    intra = []
    for attr in ("text_det", "text_cls", "text_rec"):
        sub = getattr(eng, attr, None)
        if sub is None:
            continue
        for a2 in ("session", "infer", "engine"):
            obj = getattr(sub, a2, None)
            if obj is None:
                continue
            sess = getattr(obj, "session", obj)
            opts = getattr(sess, "_sess_options", None) or getattr(sess, "sess_options", None)
            if opts is not None:
                intra.append((attr, opts.intra_op_num_threads, opts.inter_op_num_threads))
    print(f"\n[{label}] 加载 {t_load*1000:.0f}ms  单次识别 {t_run*1000:.0f}ms")
    print(f"  内部 session 线程: {intra or '读不到'}")