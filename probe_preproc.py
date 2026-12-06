"""系统探测 LaMa ONNX 的正确预处理：颜色序 / 归一化 / 掩膜量纲。

方法：造一张纯色图（200,225,245 浅蓝），中间挖一个已知的洞，跑模型，
看洞是否被填回同色。只有正确的预处理组合才能复原。
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).parent
MODEL = HERE / ".models" / "lama_fp32.onnx"
S = 512

BLUE_RGB = (200, 225, 245)


def main() -> None:
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    print("inputs:", names)
    try:
        md = sess.get_modelmeta().custom_metadata_map
        print("metadata:", dict(md) if md else "(none)")
    except Exception:
        pass

    # 纯色画布 + 中央洞
    canvas = np.zeros((S, S, 3), np.uint8)
    canvas[:] = BLUE_RGB[::-1]                       # BGR
    hole = np.zeros((S, S), np.uint8)
    hole[200:312, 180:332] = 1                       # 1=待填

    variants = []
    for order in ("rgb", "bgr"):
        base = canvas[:, :, ::-1] if order == "rgb" else canvas
        for norm in ("0-1", "255", "pm1"):
            img = base.astype(np.float32)
            if norm == "0-1":
                img = img / 255.0
            elif norm == "pm1":
                img = img / 127.5 - 1.0
            for mval in (1.0, 255.0):
                variants.append((order, norm, mval, img.copy(), (hole.astype(np.float32) * mval)))

    rows = []
    for order, norm, mval, img, m in variants:
        feed = {
            names[0]: np.transpose(img, (2, 0, 1))[None].astype(np.float32),
            names[1]: m[None, None].astype(np.float32),
        }
        try:
            out = np.clip(sess.run(None, feed)[0][0], -1, 1)
        except Exception as e:
            rows.append((order, norm, mval, "ERR", str(e)[:40], None))
            continue
        o = np.transpose(out, (1, 2, 0))
        if norm == "pm1":
            o = (o + 1) / 2
        elif norm == "255":
            o = o / 255.0
        o = np.clip(o, 0, 1)
        o8 = (o * 255).astype(np.uint8)            # RGB 顺序
        if order == "bgr":
            o8 = o8[:, :, ::-1]                    # 转回 RGB
        # 洞内均值 vs 目标色
        hole_px = o8[210:302, 190:322].reshape(-1, 3)
        mean = hole_px.mean(axis=0)
        delta = float(np.abs(mean - np.array(BLUE_RGB)).max())
        rows.append((order, norm, mval, f"mean={tuple(int(v) for v in mean)}", f"Δ={delta:.1f}", delta))

    print(f"\n{'order':6s} {'norm':6s} {'mask':6s}  {'洞内均值':28s} Δ")
    print("-" * 68)
    for r in rows:
        print(f"{r[0]:6s} {r[1]:6s} {r[2]:<6.0f}  {r[3]:28s} {r[4]}")

    ok = [r for r in rows if r[5] is not None]
    if ok:
        best = min(ok, key=lambda r: r[5])
        print(f"\n最佳组合: order={best[0]} norm={best[1]} mask={best[2]:.0f}  Δ={best[5]:.1f}")
        if best[5] > 40:
            print("⚠ 所有组合都无法复原纯色，该 ONNX 导出可能不完整或不是 LaMa 主模型")


if __name__ == "__main__":
    main()