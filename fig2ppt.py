#!/usr/bin/env python3
"""
fig2ppt — 科研图/位图 → 可编辑 PPTX 的免费本地流水线

对标 yrui-cmd/cell_su7 的收费环节（每张约 1 元的「图片路径识别」云端接口），
用三个完全免费、可离线、MIT/Apache 许可的开源件替换：

  cell_su7 的付费链路          本脚本的免费链路
  ────────────────────────    ─────────────────────────────────────────
  云端路径识别（1 元/张）   →   vtracer  (MIT, Rust, 本地位图转矢量)
  云端去字模型             →   RapidOCR (Apache-2.0, ONNX 离线) + inpaint
  服务端生成 PPTX          →   python-pptx 原生 Freeform 写入（真·可编辑矢量）

子命令:
  单文件    python fig2ppt.py IMG.png -o OUT.pptx
  批量      python fig2ppt.py --batch 文件夹 -o 输出文件夹
  校对导出  python fig2ppt.py IMG.png --review-dump
  校对回填  python fig2ppt.py IMG.png -o OUT.pptx --apply-review IMG_review.csv

常用选项:
  --no-ocr              只矢量化，不去字
  --svg-only            只出 SVG
  --colors N            量化色数（默认 32，越大越精细）
  --speckle N           噪点过滤像素（默认 4）
  --inpaint BACKEND     去字后端: auto | cv2 | lama （auto 优先 lama）
  --recursive           批量时递归子目录
  --force               批量时重跑已有产物
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:                                    # 线条接回 v2（独立模块，便于单测）
    from line_restore import restore_lines as _restore_lines_v2
except Exception:                       # 缺失时退化为「不接线」，不影响主流程
    def _restore_lines_v2(img, box, bg, band: int = 12) -> int:  # type: ignore
        return 0

EMU_PER_INCH = 914400
PX_PER_INCH = 96.0
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


# ═══════════════════════════ 配置 ═══════════════════════════
@dataclass
class Opts:
    colors: int = 32
    speckle: int = 4
    no_ocr: bool = False
    svg_only: bool = False
    keep_clean: bool = True
    inpaint: str = "auto"          # auto | smart | cv2 | lama
    recursive: bool = False
    force: bool = False
    max_dim: int = 4000            # 超大图先等比缩小，防止 trace 爆内存
    jobs: int = 0                  # 批量并发进程数；0 = 自动
    ort_threads: int = 0           # 每进程 ORT 线程；0 = 自动（按并发数分摊）

    def resolved_jobs(self) -> int:
        if self.jobs > 0:
            return self.jobs
        cpu = os.cpu_count() or 2
        if _gpu_provider() and os.environ.get("FIG2PPT_USE_GPU", "auto") != "0":
            # GPU 模式：只有 OCR 用 GPU，其余阶段（vtracer / python-pptx）仍是 CPU，
            # 所以多进程仍有收益。实测 40 张图：
            #   jobs=1 26.5s → 2 16.5s → 3 13.3s → 4 12.0s → 5 11.2s → 6 11.5s → 8 12.0s
            return max(1, min(5, max(1, cpu // 3)))
        # CPU 模式实测最优：jobs≈6、每进程 ORT≈2 线程
        #   jobs=1 24.8s → 4 14.1s → 6 13.5s → 8 13.7s
        return max(1, min(6, max(1, cpu // 2)))

    def resolved_ort_threads(self, jobs: int) -> int:
        if self.ort_threads > 0:
            return self.ort_threads
        cpu = os.cpu_count() or 2
        if jobs <= 1:
            return 0                   # 单进程交给 ORT 自己决定（=用满核心）
        # 多进程时按进程数分摊核心，实测 2 线程/进程最稳
        return max(1, min(2, cpu // max(1, jobs)))


# ═══════════════════════════ 颜色工具 ═══════════════════════════
def parse_color(spec: str | None) -> tuple[int, int, int] | None:
    """SVG 颜色串 → (r,g,b)。支持 #rgb / #rrggbb / rgb() / 具名色。"""
    if not spec or spec in ("none", "transparent"):
        return None
    spec = spec.strip()
    if spec.startswith("#"):
        h = spec[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) >= 6:
            return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    m = re.match(r"rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)", spec)
    if m:
        return tuple(int(float(x)) for x in m.groups())  # type: ignore[return-value]
    named = {
        "white": (255, 255, 255), "black": (0, 0, 0), "red": (255, 0, 0),
        "green": (0, 128, 0), "blue": (0, 0, 255), "gray": (128, 128, 128),
        "grey": (128, 128, 128), "yellow": (255, 255, 0), "cyan": (0, 255, 255),
        "magenta": (255, 0, 255),
    }
    return named.get(spec.lower())


# ═══════════════════════════ OCR ═══════════════════════════
_OCR_ENGINE = None


def _gpu_provider() -> str:
    """返回可用的 GPU provider 名，无则空串。

    DirectML 优先：Windows 上不需要装 CUDA/cuDNN（CUDA 全套约 3.5GB，
    实测下载一小时未完成），DirectML 只要 ~200MB，且任何 DX12 显卡都能用。
    实测 900×600 图 OCR 从 250ms 降到 84ms（3.0x），1800×1200 从 561ms 降到 235ms（2.4x）。
    """
    try:
        import onnxruntime as ort

        provs = ort.get_available_providers()
        for p in ("DmlExecutionProvider", "CUDAExecutionProvider",
                  "TensorrtExecutionProvider"):
            if p in provs:
                return p
    except Exception:
        pass
    return ""


def _get_ocr():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        # RapidOCR 每次建 session 都会打一行 "Windows 10 or above detected..."，
        # 多进程批量时会刷屏。它用的是 loguru 风格的 logger 名，需要把
        # 根 logger 和 OrtInferSession 都压到 WARNING，并关掉传播。
        import logging

        for name in ("OrtInferSession", "rapidocr_onnxruntime", "RapidOCR",
                     "rapidocr", "onnxruntime"):
            lg = logging.getLogger(name)
            lg.setLevel(logging.WARNING)
            lg.propagate = False
            if not lg.handlers:
                lg.addHandler(logging.NullHandler())

        from rapidocr_onnxruntime import RapidOCR

        mode = os.environ.get("FIG2PPT_USE_GPU", "auto")      # auto | 1 | 0
        want_gpu = (mode == "1") or (mode == "auto" and _gpu_provider() != "")
        threads = int(os.environ.get("FIG2PPT_ORT_THREADS", "-1"))

        kw: dict = {}
        if want_gpu:
            # RapidOCR 的三个模型分别开关；DML 与 CUDA 参数名不同，这里都传，
            # 不支持的会被忽略。
            for prefix in ("det", "cls", "rec"):
                kw[f"{prefix}_use_dml"] = True
            try:
                _OCR_ENGINE = RapidOCR(**kw)
            except Exception as e:
                print(f"      [warn] GPU 初始化失败（{type(e).__name__}: {e}），退回 CPU")
                _OCR_ENGINE = RapidOCR()
        else:
            if threads > 0:
                for k in ("intra_op_num_threads", "inter_op_num_threads"):
                    kw[k] = threads
                    for p in ("det", "cls", "rec"):
                        kw[f"{p}_{k}"] = threads
            _OCR_ENGINE = RapidOCR(**kw) if kw else RapidOCR()
    return _OCR_ENGINE


_OCR_FIX = [
    (r"^个\s*=", "n ="),            # n= 被认成 个=
    (r"^η\s*=", "n ="),
    (r"^([a-zA-Z])\s*=\s*(\d)", r"\1 = \2"),  # n =128 → n = 128
    (r"(?<=[a-z])(?=[A-Z])", " "),  # ControlGroup → Control Group
    (r"\s{2,}", " "),
]


def normalize_text(s: str) -> str:
    """修正 OCR 的典型错误，不改动中文与数字本身。"""
    if not s:
        return s
    t = s.strip()
    for pat, rep in _OCR_FIX:
        t = re.sub(pat, rep, t)
    return t


def ocr_text_regions(img_bgr: np.ndarray) -> list[dict]:
    """RapidOCR 离线识别，返回文字块与像素框。无网络、无 API key。"""
    engine = _get_ocr()
    result, _ = engine(img_bgr)
    out: list[dict] = []
    if not result:
        return out
    for item in result:
        box, text, score = item[0], item[1], float(item[2])
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        out.append({
            "text": normalize_text(text),
            "raw": text,
            "score": round(score, 4),
            "bbox": [round(min(xs), 1), round(min(ys), 1),
                     round(max(xs), 1), round(max(ys), 1)],
            "height": round(max(ys) - min(ys), 1),
        })
    return out


# ═══════════════════════════ 去字（多后端） ═══════════════════════════
def mask_from_regions(shape: tuple[int, int], regions: list[dict], pad: int = 3) -> np.ndarray:
    import cv2

    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    for r in regions:
        x0, y0, x1, y1 = [int(v) for v in r["bbox"]]
        cv2.rectangle(mask, (max(0, x0 - pad), max(0, y0 - pad)),
                      (min(w - 1, x1 + pad), min(h - 1, y1 + pad)), 255, -1)
    return mask


def _inpaint_cv2(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.inpaint(img_bgr, mask, 3, cv2.INPAINT_TELEA)


_LAMA_MODEL = None


def _ensure_torch_home() -> None:
    """LaMa 权重下载到 ~/.cache/torch，某些机器不可写。
    自动切到脚本旁的 .cache 目录，避免 PermissionError 导致回退 cv2。"""
    import os

    env_home = os.environ.get("TORCH_HOME")
    if env_home and Path(env_home).is_dir():
        return
    candidates = [Path.cwd() / ".cache" / "torch",
                  Path(__file__).parent / ".cache" / "torch"]
    for c in candidates:
        try:
            c.mkdir(parents=True, exist_ok=True)
            probe = c / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            os.environ["TORCH_HOME"] = str(c)
            return
        except Exception:
            continue


_LAMA_ONNX = None
LAMA_ONNX_PATH = Path(__file__).parent / ".models" / "lama_fp32.onnx"
LAMA_SIZE = 512          # 该 ONNX 导出是固定尺寸


def _lama_onnx_ready() -> bool:
    try:
        import importlib.util

        return (LAMA_ONNX_PATH.is_file()
                and LAMA_ONNX_PATH.stat().st_size > 100 * 1024 * 1024
                and importlib.util.find_spec("onnxruntime") is not None)
    except Exception:
        return False


def _region_boxes(mask: np.ndarray, expand: int = 24, min_side: int = 64) -> list[tuple[int, int, int, int]]:
    """把掩膜连通域并成若干比文字框略大的正方形窗口，供 512×512 推理使用。"""
    import cv2

    h, w = mask.shape[:2]
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), 8)
    boxes: list[list[int]] = []
    for i in range(1, n):
        x, y, bw, bh, _area = stats[i]
        if bw <= 0 or bh <= 0:
            continue
        boxes.append([x, y, x + bw, y + bh])
    if not boxes:
        return []

    # 合并相交/相邻的框
    def inter(a, b, pad=8):
        return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])

    merged: list[list[int]] = []
    for b in sorted(boxes):
        for m in merged:
            if inter(m, b):
                m[0] = min(m[0], b[0]); m[1] = min(m[1], b[1])
                m[2] = max(m[2], b[2]); m[3] = max(m[3], b[3])
                break
        else:
            merged.append(b)

    out = []
    for x0, y0, x1, y1 in merged:
        x0, y0 = max(0, x0 - expand), max(0, y0 - expand)
        x1, y1 = min(w, x1 + expand), min(h, y1 + expand)
        cw, ch = x1 - x0, y1 - y0
        side = max(cw, ch, min_side)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        nx0 = max(0, min(w - side, cx - side // 2))
        ny0 = max(0, min(h - side, cy - side // 2))
        out.append((nx0, ny0, min(w, nx0 + side), min(h, ny0 + side)))
    return out


def _inpaint_lama_onnx(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """LaMa ONNX 推理。只用 onnxruntime，不需要 torch。

    模型输入固定 512×512，因此按文字连通域裁窗口分别推理，
    再把结果只填回掩膜内像素——既保留原分辨率，也不改动掩膜外内容。
    """
    global _LAMA_ONNX
    import cv2
    import onnxruntime as ort

    if _LAMA_ONNX is None:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        # LaMa 在 DirectML 上会在 rttn 的 MatMul 节点报错
        # （MLOperatorAuthorImpl.cpp(2508)：该算子 DML 实现不支持），
        # 因此 LaMa 固定走 CPU；OCR 仍可用 GPU，两者独立。
        _LAMA_ONNX = ort.InferenceSession(str(LAMA_ONNX_PATH), so,
                                          providers=["CPUExecutionProvider"])

    in_name = _LAMA_ONNX.get_inputs()[0].name
    mask_name = _LAMA_ONNX.get_inputs()[1].name
    S = LAMA_SIZE

    h, w = img_bgr.shape[:2]
    res = img_bgr.copy()
    boxes = _region_boxes(mask, expand=28)
    if not boxes:                      # 掩膜为空则不动
        return res

    for (x0, y0, x1, y1) in boxes:
        crop = img_bgr[y0:y1, x0:x1]
        cmask = mask[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        if ch < 4 or cw < 4:
            continue
        rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
        m = (cmask > 127).astype(np.float32)

        rgb_s = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_AREA if cw > S else cv2.INTER_LINEAR)
        m_s = cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST)

        img_t = np.transpose(rgb_s, (2, 0, 1))[None, ...].astype(np.float32)
        m_t = m_s[None, None, ...].astype(np.float32)

        out = _LAMA_ONNX.run(None, {in_name: img_t, mask_name: m_t})[0]
        out = np.clip(out[0], 0, 1)
        out_rgb = np.transpose(out, (1, 2, 0))
        back = cv2.resize(out_rgb, (cw, ch), interpolation=cv2.INTER_LINEAR)
        back_bgr = np.clip(back[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)

        sel = cmask > 127
        seg = res[y0:y1, x0:x1]
        seg[sel] = back_bgr[sel]
        res[y0:y1, x0:x1] = seg

    return res


def _inpaint_smart(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """结构感知去字：按区域背景色精确填充 + 接回被文字压断的线条。

    科研图多为纯色块 + 线条，通用修复（Telea/LaMa）会把纯色区糊出渐变，
    或在彩色框内填成白色。这里改为：
      1. 按文字连通域逐个处理
      2. 从框外一圈取众数色作为背景（纯色区 → 直接平填，Δ≈0）
      3. 检查框四边外侧的线头：若对边有成对同色像素，画直线接回
      4. 背景本身不纯（纹理/渐变）→ 退回 cv2.inpaint
    """
    import cv2

    h, w = img_bgr.shape[:2]
    res = img_bgr.copy()
    binm = (mask > 127).astype(np.uint8)
    if binm.sum() == 0:
        return res

    # 先按「合并后的文字组」划分区域：
    # OCR 常把同一行文字拆成几块（如 "crossin" + "point"），
    # 逐块去字会让压在上面的同一条线被接两次、且每段只有半截锚点。
    # 这里先横向膨胀把同组文字连起来，再取连通域得到整组的外框。
    kx = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    grouped = cv2.dilate(binm, kx, iterations=1)
    ng, _, gstats, _ = cv2.connectedComponentsWithStats(grouped, 8)

    def ring(px_box, pad=6):
        x0, y0, x1, y1 = px_box
        ox0, oy0 = max(0, x0 - pad), max(0, y0 - pad)
        ox1, oy1 = min(w, x1 + pad), min(h, y1 + pad)
        outer = res[oy0:oy1, ox0:ox1]
        m = np.ones(outer.shape[:2], bool)
        m[y0 - oy0:y1 - oy0, x0 - ox0:x1 - x0] = False
        return outer[m]

    for gi in range(1, ng):
        gx, gy, gw, gh, garea = gstats[gi]
        if garea < 6:
            continue
        # 该组实际覆盖的文字像素范围（去掉膨胀带来的边）
        sub_mask = binm[gy:gy + gh, gx:gx + gw]
        ys, xs = np.where(sub_mask > 0)
        if len(xs) == 0:
            continue
        x0, y0 = gx + int(xs.min()), gy + int(ys.min())
        x1, y1 = gx + int(xs.max()) + 1, gy + int(ys.max()) + 1

        px = ring((x0, y0, x1, y1))
        if px.size == 0:
            continue
        colors = px.reshape(-1, 3)
        q = (colors // 8) * 8
        vals, counts = np.unique(q, axis=0, return_counts=True)
        bg_q = vals[counts.argmax()]
        uniformity = counts.max() / counts.sum()

        if uniformity < 0.55:
            # 背景本身不纯：局部 cv2 修复
            pad = 10
            sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
            sx1, sy1 = min(w, x1 + pad), min(h, y1 + pad)
            sub = res[sy0:sy1, sx0:sx1]
            subm = mask[sy0:sy1, sx0:sx1]
            fixed = cv2.inpaint(sub, (subm > 127).astype(np.uint8) * 255, 3, cv2.INPAINT_NS)
            sel = subm > 127
            sub[sel] = fixed[sel]
            res[sy0:sy1, sx0:sx1] = sub
            continue

        # 取该量化桶的真实均值作背景色
        sel_bg = np.all((colors // 8) * 8 == bg_q, axis=1)
        bg = colors[sel_bg].mean(axis=0).astype(np.uint8)

        # 先平填
        res[y0:y1, x0:x1][mask[y0:y1, x0:x1] > 127] = bg

        # 线条接回 v3（在平填之后：先把文字抹净，再把压断的线补回来）
        _restore_lines_v2(res, (x0, y0, x1, y1), bg)

    return res


def _lama_ready() -> bool:
    """LaMa 是否真的可用：ONNX 权重就位，或 .pt 权重就位（都不触发下载）。"""
    if _lama_onnx_ready():
        return True
    try:
        import importlib.util

        if importlib.util.find_spec("simple_lama_inpainting") is None:
            return False
        if importlib.util.find_spec("torch") is None:
            return False
        from simple_lama_inpainting.models.model import LAMA_MODEL_URL
        from simple_lama_inpainting.utils.util import get_cache_path_by_url

        return Path(get_cache_path_by_url(LAMA_MODEL_URL)).is_file()
    except Exception:
        return False


def _inpaint_lama(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """优先 ONNX（轻、快、不依赖 torch），退回 simple-lama 的 .pt 实现。"""
    if _lama_onnx_ready():
        return _inpaint_lama_onnx(img_bgr, mask)
    global _LAMA_MODEL
    if _LAMA_MODEL is None:
        _ensure_torch_home()
        from simple_lama_inpainting import SimpleLama
        _LAMA_MODEL = SimpleLama()
    rgb = np.array(img_bgr[:, :, ::-1], dtype=np.uint8)
    m = np.array(mask, dtype=np.uint8)
    out = _LAMA_MODEL(Image.fromarray(rgb), Image.fromarray(m))
    return np.array(out.convert("RGB"))[:, :, ::-1].copy()


def inpaint_text(img_bgr: np.ndarray, mask: np.ndarray, backend: str = "auto") -> tuple[np.ndarray, str]:
    """按后端去字，返回 (图, 实际用的后端名)。

    smart : 背景色精确填充 + 线条接回（默认；对纯色/线框类科研图最准）
    cv2   : OpenCV Telea，通用但对纯色区会糊
    lama  : LaMa，权重就位才用；纹理背景更强，纯色区可能偏色
    auto  : smart 为主；若 LaMa 权重就位且 smart 判定为纹理背景则可能不如 lama，
            这里仍用 smart（可预测、零依赖），需要时用 --inpaint lama 显式指定
    """
    if backend == "smart":
        try:
            return _inpaint_smart(img_bgr, mask), "smart"
        except Exception as e:
            print(f"      [warn] smart 失败（{type(e).__name__}: {e}），回退 cv2")
            return _inpaint_cv2(img_bgr, mask), "cv2(fallback)"
    if backend == "lama":
        try:
            return _inpaint_lama(img_bgr, mask), "lama"
        except Exception as e:
            print(f"      [warn] LaMa 不可用（{type(e).__name__}: {e}），回退 smart")
            return _inpaint_smart(img_bgr, mask), "smart(fallback)"
    if backend == "auto":
        try:
            return _inpaint_smart(img_bgr, mask), "smart"
        except Exception:
            return _inpaint_cv2(img_bgr, mask), "cv2"
    return _inpaint_cv2(img_bgr, mask), "cv2"


# ═══════════════════════════ 矢量化 ═══════════════════════════
def vectorize(src: Path, dst: Path, colors: int, speckle: int) -> None:
    """vtracer 本地矢量化。MIT 许可，纯 Rust，无网络调用。"""
    import vtracer

    precision = 8 if colors <= 8 else (6 if colors <= 32 else 5)
    vtracer.convert_image_to_svg_py(
        str(src), str(dst),
        colormode="color",
        hierarchical="stacked",     # 保持原图层叠顺序，底层先画
        mode="spline",              # 曲线路径，比 polygon 更贴原图
        filter_speckle=speckle,
        color_precision=precision,
        layer_difference=max(8, 128 // max(1, colors // 4)),
        corner_threshold=60,
        length_threshold=4.0,
        max_iterations=10,
        splice_threshold=45,
        path_precision=6,
    )


# ═══════════════════════════ SVG → PPTX ═══════════════════════════
def flatten_path(path, samples_per_curve: int = 12) -> list[list[tuple[float, float]]]:
    """svgpathtools Path → 若干条折线（按不连续点切分）。"""
    polys: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    prev_end = None
    for seg in path:
        start = (seg.start.real, seg.start.imag)
        if prev_end is None or abs(start[0] - prev_end[0]) > 1e-6 or abs(start[1] - prev_end[1]) > 1e-6:
            if len(current) >= 3:
                polys.append(current)
            current = [start]
        try:
            n = max(2, int(seg.length(error=1e-3) / 3.0))
            n = min(max(n, 2), 48)
        except Exception:
            n = samples_per_curve
        for i in range(1, n + 1):
            p = seg.point(i / n)
            current.append((p.real, p.imag))
        prev_end = (seg.end.real, seg.end.imag)
    if len(current) >= 3:
        polys.append(current)
    return polys


def svg_to_pptx(svg_file: Path, pptx_file: Path, manifest: list[dict],
                img_size: tuple[int, int]) -> dict:
    """SVG 路径 → PPTX 原生可编辑 Freeform + 可编辑文本框。"""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Emu, Pt
    from svgpathtools import svg2paths2

    paths, attributes, _ = svg2paths2(str(svg_file))
    img_w, img_h = img_size

    w_in = img_w / PX_PER_INCH
    h_in = img_h / PX_PER_INCH
    scale_in = 1.0
    if max(w_in, h_in) > 56:            # PPT 画布上限 56 英寸
        scale_in = 56 / max(w_in, h_in)
        w_in *= scale_in
        h_in *= scale_in

    prs = Presentation()
    prs.slide_width = Emu(int(w_in * EMU_PER_INCH))
    prs.slide_height = Emu(int(h_in * EMU_PER_INCH))
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    emu_per_px = (w_in * EMU_PER_INCH) / img_w

    added = skipped = 0
    for path, attr in zip(paths, attributes):
        fill = parse_color(attr.get("fill"))
        if fill is None:
            skipped += 1
            continue
        for poly in flatten_path(path):
            if len(poly) < 3:
                continue
            try:
                fb = slide.shapes.build_freeform(
                    Emu(int(poly[0][0] * emu_per_px)),
                    Emu(int(poly[0][1] * emu_per_px)),
                    scale=1.0,
                )
                fb.add_line_segments(
                    [(Emu(int(x * emu_per_px)), Emu(int(y * emu_per_px))) for x, y in poly[1:]],
                    close=True,
                )
                shp = fb.convert_to_shape()
                shp.fill.solid()
                shp.fill.fore_color.rgb = RGBColor(*fill)
                shp.line.fill.background()
                added += 1
            except Exception:
                skipped += 1

    texts = 0
    for r in manifest:
        if not r.get("text"):
            continue
        x0, y0, x1, y1 = r["bbox"]
        try:
            tb = slide.shapes.add_textbox(
                Emu(int(x0 * emu_per_px)), Emu(int(y0 * emu_per_px)),
                Emu(int(max(1, x1 - x0) * emu_per_px)),
                Emu(int(max(1, y1 - y0) * emu_per_px)),
            )
            tf = tb.text_frame
            tf.word_wrap = False
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            run = tf.paragraphs[0].add_run()
            run.text = r["text"]
            run.font.size = Pt(max(6, round(r.get("height", 12) * 0.75 * (scale_in or 1), 1)))
            run.font.color.rgb = RGBColor(0, 0, 0)
            texts += 1
        except Exception:
            pass

    prs.save(str(pptx_file))
    return {"shapes": added, "texts": texts, "skipped": skipped,
            "canvas_in": (round(w_in, 2), round(h_in, 2))}


# ═══════════════════════════ 对比图 ═══════════════════════════
def render_svg(svg: Path, size: tuple[int, int]) -> Image.Image | None:
    """用 PyMuPDF 把 SVG 渲染成位图（不依赖 cairo）。"""
    try:
        import pymupdf as fitz

        doc = fitz.open(stream=svg.read_bytes(), filetype="svg")
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(1, 1), alpha=False)
        import io
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    except Exception as e:
        print(f"      [warn] SVG 渲染失败: {e}")
        return None


def build_compare(stem_path: Path, clean: Path | None, svg: Path,
                  out: Path, size: tuple[int, int]) -> Path | None:
    """生成 原图 / 去字 / 矢量化 三格对比图。"""
    panels: list[tuple[str, Image.Image]] = []
    if stem_path.exists():
        panels.append(("1. original", Image.open(stem_path).convert("RGB")))
    if clean and clean.exists():
        panels.append(("2. text removed", Image.open(clean).convert("RGB")))
    r = render_svg(svg, size)
    if r:
        panels.append(("3. vectorized (vtracer)", r))
    if len(panels) < 2:
        return None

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
    return out


# ═══════════════════════════ 校对清单 (C) ═══════════════════════════
REVIEW_COLS = ["idx", "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1",
               "height_px", "score", "ocr_raw", "text_auto", "text_yours"]


def dump_review_csv(csv_path: Path, manifest: list[dict]) -> None:
    """导出可编辑校对表；text_yours 留空供人工填写。"""
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS)
        w.writeheader()
        for i, r in enumerate(manifest):
            x0, y0, x1, y1 = r["bbox"]
            w.writerow({
                "idx": i,
                "bbox_x0": x0, "bbox_y0": y0, "bbox_x1": x1, "bbox_y1": y1,
                "height_px": r.get("height", ""),
                "score": r.get("score", ""),
                "ocr_raw": r.get("raw", r.get("text", "")),
                "text_auto": r.get("text", ""),
                "text_yours": "",
            })


def apply_review_csv(csv_path: Path, manifest: list[dict]) -> tuple[list[dict], int]:
    """回填人工校对：按 idx 匹配，text_yours 非空则覆盖。"""
    by_idx: dict[int, str] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                idx = int(row["idx"])
            except (KeyError, ValueError):
                continue
            val = (row.get("text_yours") or "").strip()
            if val:
                by_idx[idx] = val
    if not by_idx:
        return manifest, 0
    # 若 CSV 比当前 manifest 多（例如手工加了行），以 CSV 为准补齐
    for idx, text in sorted(by_idx.items()):
        if 0 <= idx < len(manifest):
            manifest[idx]["text"] = text
    return manifest, len(by_idx)


def needs_review(manifest: list[dict], threshold: float = 0.90) -> list[dict]:
    return [r for r in manifest if r.get("score", 1.0) < threshold]


# ═══════════════════════════ 单图处理 ═══════════════════════════
def process_one(src: Path, out_dir: Path, opts: Opts,
                apply_review: Path | None = None,
                dump_review: bool = False,
                want_compare: bool = True) -> dict:
    """处理一张图，返回统计。异常向上抛，由批量层捕获。"""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem

    pil = Image.open(src).convert("RGB")
    img_w, img_h = pil.size
    scaled = False
    if max(img_w, img_h) > opts.max_dim:
        ratio = opts.max_dim / max(img_w, img_h)
        img_w, img_h = int(img_w * ratio), int(img_h * ratio)
        pil = pil.resize((img_w, img_h), Image.LANCZOS)
        scaled = True

    manifest: list[dict] = []
    clean_path: Path | None = None
    backend_used = "skipped"

    if not opts.no_ocr:
        arr = np.array(pil)[:, :, ::-1].copy()
        manifest = ocr_text_regions(arr)
        if manifest:
            mask = mask_from_regions((img_h, img_w), manifest)
            cleaned, backend_used = inpaint_text(arr, mask, opts.inpaint)
            clean_path = out_dir / f"{stem}_cleaned.png"
            Image.fromarray(cleaned[:, :, ::-1]).save(clean_path)
    else:
        backend_used = "no-ocr"

    # 校对回填 (C)
    corrected = 0
    if apply_review and apply_review.is_file():
        manifest, corrected = apply_review_csv(apply_review, manifest)

    # 校对导出 (C)
    review_csv = out_dir / f"{stem}_review.csv"
    if dump_review:
        dump_review_csv(review_csv, manifest)

    trace_src = clean_path if (clean_path and clean_path.exists()) else src
    svg_path = out_dir / f"{stem}.svg"
    vectorize(trace_src, svg_path, opts.colors, opts.speckle)

    stats = {
        "file": src.name,
        "size": f"{img_w}x{img_h}",
        "scaled": scaled,
        "texts": len(manifest),
        "corrected": corrected,
        "low_conf": len(needs_review(manifest)),
        "inpaint": backend_used,
        "svg_kb": round(svg_path.stat().st_size / 1024, 1),
        "ppt_shapes": 0,
        "ppt_texts": 0,
        "pptx": "",
        "compare": "",
        "review": str(review_csv.name) if dump_review else "",
        "secs": 0.0,
        "error": "",
    }

    if not opts.svg_only:
        pptx_path = out_dir / f"{stem}.pptx"
        st = svg_to_pptx(svg_path, pptx_path, manifest, (img_w, img_h))
        stats["ppt_shapes"] = st["shapes"]
        stats["ppt_texts"] = st["texts"]
        stats["pptx"] = str(pptx_path.name)

    if want_compare:
        cmp_path = out_dir / f"{stem}_compare.png"
        if build_compare(src, clean_path, svg_path, cmp_path, (img_w, img_h)):
            stats["compare"] = str(cmp_path.name)

    man_path = out_dir / f"{stem}_text-manifest.json"
    man_path.write_text(json.dumps(
        {"source": src.name, "canvas": [img_w, img_h], "inpaint": backend_used,
         "regions": manifest}, ensure_ascii=False, indent=2), encoding="utf-8")

    stats["secs"] = round(time.time() - t0, 2)
    return stats


# ═══════════════════════════ 批量 (A) ═══════════════════════════
_SUCCESS_KEYS = {"file", "size", "texts", "ppt_shapes", "ppt_texts", "secs", "error"}


def collect_images(folder: Path, recursive: bool) -> list[Path]:
    it = folder.rglob("*") if recursive else folder.glob("*")
    out = []
    for p in it:
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        if re.search(r"_(cleaned|compare)$", p.stem):    # 跳过自己的产物
            continue
        out.append(p)
    return sorted(out)


def write_reports(out_dir: Path, rows: list[dict], opts: Opts,
                  wall_secs: float | None = None, jobs: int = 1) -> tuple[Path, Path]:
    ok = [r for r in rows if not r["error"]]
    bad = [r for r in rows if r["error"]]
    sum_secs = sum(r["secs"] for r in rows)          # 各图耗时之和（单进程口径）
    wall = wall_secs if wall_secs is not None else sum_secs
    total_texts = sum(r["texts"] for r in ok)
    total_shapes = sum(r["ppt_shapes"] for r in ok)
    low_conf = [r for r in ok if r["low_conf"] > 0]

    csv_path = out_dir / "batch-report.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["file"])
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# fig2ppt 批量处理报告",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 输入图片：**{len(rows)}** 张（成功 {len(ok)} / 失败 {len(bad)}）",
        f"- 并发：**{jobs}** 进程",
        f"- 墙钟耗时：**{wall:.1f} 秒**（平均 {wall / max(1, len(rows)):.2f} 秒/张）",
        f"- 各图耗时合计：{sum_secs:.1f} 秒（单进程口径，用于估算串行所需时间）",
        f"- 参数量化色数 {opts.colors} / 噪点过滤 {opts.speckle} / 去字后端 {opts.inpaint}",
        "",
        "## 汇总",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 识别文字总数 | {total_texts} |",
        f"| PPTX 矢量对象总数 | {total_shapes} |",
        f"| 平均矢量对象/图 | {total_shapes / max(1, len(ok)):.1f} |",
        f"| 需要人工校对的图 | {len(low_conf)} |",
        "",
    ]

    if low_conf:
        lines += ["## ⚠ 建议校对（存在置信度 < 0.90 的文字）", "",
                  "| 文件 | 低置信文字数 | 校对表 |", "| --- | --- | --- |"]
        for r in low_conf:
            lines.append(f"| {r['file']} | {r['low_conf']} | `{r['review'] or '未导出'}` |")
        lines.append("")

    if bad:
        lines += ["## ✗ 失败", "", "| 文件 | 错误 |", "| --- | --- |"]
        for r in bad:
            lines.append(f"| {r['file']} | {r['error']} |")
        lines.append("")

    lines += ["## 明细", "",
              "| 文件 | 尺寸 | 文字 | 矢量对象 | 文本框 | inpaint | SVG | 对比图 | 耗时 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in ok:
        lines.append(
            f"| {r['file']} | {r['size']}{' *' if r['scaled'] else ''} | {r['texts']} "
            f"| {r['ppt_shapes']} | {r['ppt_texts']} | {r['inpaint']} "
            f"| {r['svg_kb']} KB | {'✓' if r['compare'] else '—'} | {r['secs']}s |")
    if any(r["scaled"] for r in ok):
        lines += ["", "\\* 表示原图超过 `--max-dim`，已等比缩小后再矢量化。"]
    lines += ["", "> 对比图（`*_compare.png`）为 原图 / 去字 / 矢量化 三格，可直接肉眼验收。"]

    md_path = out_dir / "batch-report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, csv_path


_EMPTY_ROW_KEYS = ["file", "size", "scaled", "texts", "corrected", "low_conf",
                   "inpaint", "svg_kb", "ppt_shapes", "ppt_texts", "pptx",
                   "compare", "review", "secs"]


def _err_row(name: str, err: str) -> dict:
    row = {k: "" for k in _EMPTY_ROW_KEYS}
    row["file"] = name
    row["secs"] = 0.0
    row["error"] = err
    return row


# ── 多进程 worker（必须是模块级函数，否则 Windows 下无法 pickle）──
def _worker_init() -> None:
    """每个子进程启动时：限制线程数 + 预热 OCR 引擎。

    必须在创建 ORT session 之前设环境变量，否则无效。
    """
    os.environ.setdefault("FIG2PPT_ORT_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        _get_ocr()
    except Exception:
        pass


def _worker_task(payload) -> dict:
    src_s, out_s, opts, dump_review = payload
    src, out_dir = Path(src_s), Path(out_s)
    try:
        return process_one(src, out_dir, opts, None, dump_review, True)
    except Exception as e:
        return _err_row(src.name, f"{type(e).__name__}: {e}")


def run_batch(folder: Path, out_dir: Path, opts: Opts) -> int:
    files = collect_images(folder, opts.recursive)
    if not files:
        print(f"[x] {folder} 下没有找到图片（支持 {', '.join(sorted(IMG_EXTS))}）")
        return 2

    # 先筛出真正要跑的（已产出且未 --force 的跳过）
    pending: list[Path] = []
    skipped = 0
    for src in files:
        done = (out_dir / f"{src.stem}.pptx").exists() or (out_dir / f"{src.stem}.svg").exists()
        if done and not opts.force:
            skipped += 1
        else:
            pending.append(src)

    jobs = opts.resolved_jobs()
    print(f"批量处理 {len(files)} 张图（待跑 {len(pending)}，跳过 {skipped}）→ {out_dir}")
    print(f"并发：{jobs} 进程{'（单进程顺序执行）' if jobs == 1 else ''}")
    print("=" * 68)

    rows: list[dict] = []
    t0 = time.time()
    n_pending = len(pending)

    if pending and jobs > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        # 必须在**父进程派生之前**设线程上限：
        # 子进程会继承环境变量，numpy/cv2/onnxruntime 在 import 时读取。
        # 不设的话每个子进程各开 16 个 BLAS 线程，实测多进程反而慢 10 倍。
        # GPU 模式下不要限制 ORT 线程（DML 走 GPU，限制线程没有意义还拖慢后处理）。
        in_gpu = bool(_gpu_provider()) and os.environ.get("FIG2PPT_USE_GPU", "auto") != "0"
        ort_threads = 0 if in_gpu else opts.resolved_ort_threads(jobs)
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[var] = "1"
        os.environ["FIG2PPT_ORT_THREADS"] = str(ort_threads)
        if in_gpu:
            print(f"设备：GPU（{_gpu_provider()}）用于 OCR；LaMa 因 DML 算子不支持固定走 CPU")
        else:
            print(f"每进程 ORT 线程：{ort_threads}")

        payloads = [(str(p), str(out_dir), opts, True) for p in pending]
        done_n = 0
        with ProcessPoolExecutor(max_workers=jobs, initializer=_worker_init) as ex:
            futures = {ex.submit(_worker_task, pl): pl[0] for pl in payloads}
            for fut in as_completed(futures):
                done_n += 1
                name = Path(futures[fut]).name
                st = fut.result()
                rows.append(st)
                if st.get("error"):
                    print(f"[{done_n}/{n_pending}] {name}  FAIL  {st['error']}")
                else:
                    print(f"[{done_n}/{n_pending}] {name}  OK  "
                          f"{st['texts']}文字/{st['ppt_shapes']}矢量  {st['secs']}s")
    else:
        for i, src in enumerate(pending, 1):
            print(f"[{i}/{len(pending)}] {src.name} ...", end=" ", flush=True)
            st = _worker_task((str(src), str(out_dir), opts, True))
            rows.append(st)
            if st.get("error"):
                print(f"FAIL  {st['error']}")
            else:
                print(f"OK  {st['texts']}文字/{st['ppt_shapes']}矢量  {st['secs']}s")

    print("=" * 68)
    if not rows:
        print(f"没有实际处理任何文件（{skipped} 张已存在被跳过）。加 --force 强制重跑。")
        return 0

    # 报告按文件名排序，便于比对
    rows.sort(key=lambda r: r.get("file", ""))
    ok = len([r for r in rows if not r.get("error")])
    el = time.time() - t0
    md, csvp = write_reports(out_dir, rows, opts, wall_secs=el, jobs=jobs)
    print(f"完成：成功 {ok} / 失败 {len(rows) - ok}，墙钟 {el:.1f} 秒"
          f"（平均 {el / max(1, len(rows)):.2f} 秒/张）")
    print(f"  报告   : {md}")
    print(f"  明细表 : {csvp}")
    print(f"  校对表 : 每张图的 <名字>_review.csv（改 text_yours 列后用 --apply-review 回填）")
    return 0 if ok == len(rows) else 1


# ═══════════════════════════ CLI ═══════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(
        description="科研图 → 可编辑 PPTX（免费本地流水线）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("input", nargs="?", type=Path, help="输入图片；批量时用 --batch")
    ap.add_argument("-o", "--output", type=Path, help="输出文件或目录")
    ap.add_argument("--batch", type=Path, metavar="DIR", help="批量处理整个文件夹")
    ap.add_argument("--colors", type=int, default=32, help="量化色数（默认 32）")
    ap.add_argument("--speckle", type=int, default=4, help="噪点过滤像素（默认 4）")
    ap.add_argument("--no-ocr", action="store_true", help="跳过 OCR/去字")
    ap.add_argument("--svg-only", action="store_true", help="只输出 SVG")
    ap.add_argument("--inpaint", choices=["auto", "smart", "cv2", "lama"], default="auto",
                    help="去字后端（auto=smart；smart 背景填充+线条接回；lama 需权重）")
    ap.add_argument("--review-dump", action="store_true", help="导出校对 CSV")
    ap.add_argument("--apply-review", type=Path, metavar="CSV", help="回填校对 CSV")
    ap.add_argument("--recursive", action="store_true", help="批量时递归子目录")
    ap.add_argument("--force", action="store_true", help="批量时重跑已有产物")
    ap.add_argument("--max-dim", type=int, default=4000, help="超此尺寸先等比缩小")
    ap.add_argument("--jobs", "-j", type=int, default=0, help="批量并发进程数（0=自动）")
    ap.add_argument("--ort-threads", type=int, default=0, help="每进程 ORT 线程数（0=按并发自动分摊）")
    args = ap.parse_args()

    opts = Opts(colors=args.colors, speckle=args.speckle, no_ocr=args.no_ocr, jobs=args.jobs, ort_threads=args.ort_threads,
                svg_only=args.svg_only, inpaint=args.inpaint,
                recursive=args.recursive, force=args.force, max_dim=args.max_dim)

    # 批量模式
    if args.batch:
        if not args.batch.is_dir():
            print(f"[x] 不是目录: {args.batch}")
            return 2
        out_dir = args.output or (args.batch / "fig2ppt-output")
        return run_batch(args.batch, out_dir, opts)

    # 单文件模式
    if not args.input:
        ap.print_help()
        return 2
    src: Path = args.input
    if not src.is_file():
        print(f"[x] 输入不存在: {src}")
        return 2

    out = args.output or src.with_suffix(".pptx")
    if args.svg_only:
        out_dir = out if out.suffix == "" else out.parent
    elif out.suffix.lower() in (".pptx", ".svg"):
        out_dir = out.parent
    else:
        out_dir = out              # -o 给了个目录
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] 读图 {src.name}")
    try:
        st = process_one(src, out_dir, opts,
                         apply_review=args.apply_review,
                         dump_review=args.review_dump,
                         want_compare=True)

        # 单文件模式下 -o 指定了别的名字时，把产物改成用户要的名字
        if not args.svg_only and out.suffix.lower() == ".pptx" and out.name != f"{src.stem}.pptx":
            produced = out_dir / f"{src.stem}.pptx"
            if produced.exists():
                shutil.move(str(produced), str(out))
                st["pptx"] = out.name

        print(f"[2/4] OCR {st['texts']} 段文字" +
              (f"，人工回填 {st['corrected']} 段" if st["corrected"] else "") +
              (f"，{st['low_conf']} 段低置信需校对" if st["low_conf"] else ""))
        print(f"[3/4] vtracer 矢量化 → {src.stem}.svg ({st['svg_kb']} KB)，去字后端 {st['inpaint']}")
        if not args.svg_only:
            print(f"[4/4] PPTX：矢量对象 {st['ppt_shapes']} 个 / 文本框 {st['ppt_texts']} 个")
        else:
            print("[4/4] --svg-only，跳过 PPTX")
        print(f"\n完成 {st['secs']}s")
        print(f"  PPTX     : {out_dir / st['pptx'] if st['pptx'] else '(未生成)'}")
        print(f"  SVG      : {out_dir / (src.stem + '.svg')}")
        print(f"  对比图   : {out_dir / st['compare'] if st['compare'] else '(未生成)'}")
        if st["review"]:
            print(f"  校对表   : {out_dir / st['review']}  ← 改 text_yours 列后加 --apply-review 回填")
        print("\n提示：PPTX 里每个图形是原生 Freeform，可直接改色/改形状；文字是独立可编辑文本框。")
        return 0
    except Exception as e:
        print(f"[x] 失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())



