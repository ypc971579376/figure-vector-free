"""逐图诊断：文字框位置、框内线像素、检出的线片段、配对与绘制结果。"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

import line_restore as lr

HERE = Path(__file__).parent
LINE_COLORS = [(40, 80, 140), (180, 60, 40), (40, 130, 70)]


def is_line(px, tol=45):
    out = np.zeros(px.shape[:-1], bool)
    for c in LINE_COLORS:
        out |= np.all(np.abs(px.astype(int) - np.array(c)) <= tol, axis=-1)
    return out


def main(folder: str = "v3") -> None:
    for png in sorted((HERE / "samples").glob("line*.png")):
        stem = png.stem
        man = HERE / folder / f"{stem}_text-manifest.json"
        if not man.exists():
            print(f"{stem}: 无 manifest（OCR 未检出文字）")
            continue
        img = np.array(Image.open(png).convert("RGB"))[:, :, ::-1].copy()
        h, w = img.shape[:2]
        regions = json.loads(man.read_text(encoding="utf-8"))["regions"]
        print(f"\n===== {stem} =====")
        for r in regions:
            x0, y0, x1, y1 = [int(v) for v in r["bbox"]]
            sub = img[y0:y1, x0:x1][:, :, ::-1]
            n_line = int(is_line(sub).sum())
            # 背景估计
            pad = 6
            ox0, oy0 = max(0, x0 - pad), max(0, y0 - pad)
            ox1, oy1 = min(w, x1 + pad), min(h, y1 + pad)
            outer = img[oy0:oy1, ox0:ox1]
            m = np.ones(outer.shape[:2], bool)
            m[y0 - oy0:y1 - oy0, x0 - ox0:x1 - x0] = False
            cols = outer[m].reshape(-1, 3)
            q = (cols // 8) * 8
            vals, cnt = np.unique(q, axis=0, return_counts=True)
            bg = cols[np.all(q == vals[cnt.argmax()], axis=1)].mean(axis=0).astype(np.uint8)

            pieces = lr._pieces(img, (x0, y0, x1, y1), bg)
            pairs = lr._pairs(pieces, (x0, y0, x1, y1)) if len(pieces) >= 2 else []
            print(f"  text={r['text'][:22]!r} bbox=({x0},{y0},{x1},{y1}) "
                  f"框内线像素={n_line}")
            print(f"    片段 {len(pieces)} 个: " +
                  ", ".join(f"[{tuple(int(v) for v in p['color'])} len={p['length']:.0f} t={p['thick']:.0f}]"
                            for p in pieces[:6]))
            print(f"    配对 {len(pairs)} 组: " +
                  ", ".join(k for k, _, _, _ in pairs))


if __name__ == "__main__":
    main()