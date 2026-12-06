"""探测 LaMa ONNX 的掩膜极性：1=待修复 还是 1=保留。"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).parent
MODEL = HERE / ".models" / "lama_fp32.onnx"
IMG = HERE / "samples" / "fig01_flow.png"

# "Control Group" 位于蓝色矩形内 (200,225,245)，取其框
BOX = (87, 88, 200, 110)
S = 512


def build(img_bgr, box, pad=28, polarity=1):
    h, w = img_bgr.shape[:2]
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    crop = img_bgr[y0:y1, x0:x1].copy()
    m = np.zeros(crop.shape[:2], np.float32)
    m[box[1] - y0:box[3] - y0, box[0] - x0:box[2] - x0] = polarity
    rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
    rgb_s = cv2.resize(rgb, (S, S))
    m_s = cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST)
    return crop, m, rgb_s, m_s


def main() -> None:
    img = np.array(Image.open(IMG).convert("RGB"))[:, :, ::-1].copy()
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    print("inputs:", names)

    bg = np.array(img[100, 150])  # 矩形内部背景色 (BGR)
    print(f"矩形内背景色 BGR = {tuple(int(v) for v in bg)}")

    for polarity in (1.0, 0.0):
        crop, m, rgb_s, m_s = build(img, BOX, polarity=polarity)
        feed = {
            names[0]: np.transpose(rgb_s, (2, 0, 1))[None].astype(np.float32),
            names[1]: m_s[None, None].astype(np.float32),
        }
        out = np.clip(sess.run(None, feed)[0][0], 0, 1)
        back = cv2.resize(np.transpose(out, (1, 2, 0)), (crop.shape[1], crop.shape[0]))
        back_bgr = np.clip(back[:, :, ::-1] * 255, 0, 255).astype(np.uint8)

        # 取文字框中心区域（模型应把它填成背景色）
        cy0 = (BOX[1] + BOX[3]) // 2 - 5
        cy1 = cy0 + 10
        cx0 = (BOX[0] + BOX[2]) // 2 - 20
        cx1 = cx0 + 40
        reg = back_bgr[cy0 - (BOX[1] - 28 if BOX[1] - 28 > 0 else 0):, :]
        # 直接按 crop 坐标算
        ry0 = BOX[1] - (BOX[1] - 28) + 0
        patch = back_bgr[max(0, BOX[1] - 28):max(0, BOX[3] - 28),
                         max(0, BOX[0] - 28):max(0, BOX[2] - 28)]
        if patch.size:
            mean = patch.reshape(-1, 3).mean(axis=0)
            d = np.abs(mean - bg).max()
            print(f"  polarity={polarity}: 填充区均值 BGR={tuple(int(v) for v in mean)} 与背景差={d:.1f} "
                  f"{'<= 接近正确' if d < 20 else '<= 不符'}")
        else:
            print(f"  polarity={polarity}: patch 为空")


if __name__ == "__main__":
    main()