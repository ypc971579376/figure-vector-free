"""在子进程内部做阶段计时，定位并发时的瓶颈环节。"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import fig2ppt as F

HERE = Path(__file__).parent
BENCH = HERE / "benchset"


def stage_task(payload):
    src, out = Path(payload[0]), Path(payload[1])
    t = {}
    t0 = time.perf_counter()
    pil = Image.open(src).convert("RGB")
    arr = np.array(pil)[:, :, ::-1].copy()
    t["读图"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    man = F.ocr_text_regions(arr)
    t["OCR"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    mask = F.mask_from_regions(arr.shape[:2], man)
    cleaned, be = F.inpaint_text(arr, mask, "smart")
    t["去字"] = time.perf_counter() - t0

    clean_p = out / f"{src.stem}_c.png"
    Image.fromarray(cleaned[:, :, ::-1]).save(clean_p)

    t0 = time.perf_counter()
    svg = out / f"{src.stem}.svg"
    F.vectorize(clean_p, svg, 32, 4)
    t["vtracer"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    F.svg_to_pptx(svg, out / f"{src.stem}.pptx", man, pil.size)
    t["写PPTX"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    F.build_compare(src, clean_p, svg, out / f"{src.stem}_cmp.png", pil.size)
    t["对比图"] = time.perf_counter() - t0

    return t


def init():
    os.environ.setdefault("FIG2PPT_ORT_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    F._get_ocr()


def agg(rows):
    keys = rows[0].keys()
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}


def main() -> int:
    files = sorted(BENCH.glob("*.png"))[:8]
    out = HERE / "_stage"; out.mkdir(exist_ok=True)

    seq = [stage_task((str(p), str(out))) for p in files]
    a1 = agg(seq)
    print("顺序（每阶段平均 ms）: " + "  ".join(f"{k}={v*1000:.0f}" for k, v in a1.items()))

    with ProcessPoolExecutor(max_workers=8, initializer=init) as ex:
        par = list(ex.map(stage_task, [(str(p), str(out)) for p in files]))
    a2 = agg(par)
    print("并发（每阶段平均 ms）: " + "  ".join(f"{k}={v*1000:.0f}" for k, v in a2.items()))
    print("\n倍率（并发/顺序）:")
    for k in a1:
        print(f"  {k:8s} {a2[k]/max(a1[k],1e-6):6.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())