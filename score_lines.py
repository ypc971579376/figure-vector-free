"""线条接回评分 v2 —— 用「连续性」代替像素计数。

为什么换指标：
  像素计数把「原图可见的线像素」当分母，而文字遮住的那段本来就不在分母里；
  完美还原必然 >1 倍（还原越多倍率越高），无法区分「补对了」和「画多了」。

新指标：连续性 continuity ∈ [0,1]
  1. 用原图文字框附近的线像素拟合出这条线的走向（真值）
  2. 沿该走向在框内等距采样 N 个点
  3. 统计去字结果里这些点有多少落在「线色」上
  → 1.0 表示线完整穿过文字区；0 表示完全断开（没接或接错位置）

同时报告「冗余率」：去字后框内线像素 / 原图框内线像素，>2.5 视为画多了。
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
LINE_COLORS = [(40, 80, 140), (180, 60, 40), (40, 130, 70)]


def is_line(px: np.ndarray, tol: int = 45) -> np.ndarray:
    out = np.zeros(px.shape[:-1], bool)
    for c in LINE_COLORS:
        out |= np.all(np.abs(px.astype(int) - np.array(c)) <= tol, axis=-1)
    return out


def load(p: Path) -> np.ndarray:
    return np.array(Image.open(p).convert("RGB"))


def fit_line_through(pts: np.ndarray):
    """最小二乘拟合直线，返回 (方向, 过点)。"""
    mean = pts.mean(axis=0)
    c = pts - mean
    cov = np.cov(c.T)
    evals, evecs = np.linalg.eigh(cov)
    d = evecs[:, np.argsort(evals)[::-1][0]]
    return d / np.linalg.norm(d), mean


def sample_points(pts: np.ndarray, x0, y0, x1, y1, samples: int = 48):
    """沿点集的真实走向生成框内的采样点。

    先试直线；残差大说明是曲线，改用二次拟合（与还原算法同一族），
    否则用直线基准去衡量曲线还原会误判。
    """
    mean = pts.mean(axis=0)
    d, _ = fit_line_through(pts)
    n = np.array([-d[1], d[0]])
    res_line = float(np.sqrt(np.mean(((pts - mean) @ n) ** 2)))

    diag = float(np.hypot(x1 - x0, y1 - y0))
    out = []
    if res_line <= 2.0:
        ts = np.linspace(-diag / 2, diag / 2, samples)
        for t in ts:
            p = mean + d * t
            px, py = int(round(p[0])), int(round(p[1]))
            if x0 <= px <= x1 and y0 <= py <= y1:
                out.append((px, py, n))
        return out

    span = pts.max(axis=0) - pts.min(axis=0)
    if span[0] >= span[1]:
        cf = np.polyfit(pts[:, 0], pts[:, 1], 2)
        xs = np.linspace(min(x0, pts[:, 0].min()), max(x1, pts[:, 0].max()), samples * 2)
        for x in xs:
            px, py = int(round(x)), int(round(float(np.polyval(cf, x))))
            if x0 <= px <= x1 and y0 <= py <= y1:
                out.append((px, py, np.array([0.0, 1.0])))
    else:
        cf = np.polyfit(pts[:, 1], pts[:, 0], 2)
        ys = np.linspace(min(y0, pts[:, 1].min()), max(y1, pts[:, 1].max()), samples * 2)
        for y in ys:
            px, py = int(round(float(np.polyval(cf, y)))), int(round(y))
            if x0 <= px <= x1 and y0 <= py <= y1:
                out.append((px, py, np.array([1.0, 0.0])))
    return out


def continuity(orig: np.ndarray, cur: np.ndarray, box, samples: int = 48) -> float | None:
    """沿每条线的走向分别检查连续性，返回各线的平均值。

    必须按颜色分组：一块文字上可能压着多条不同色的线，
    合并拟合会把它们平均成一条不存在的方向。
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = orig.shape[:2]
    pad = 16
    nx0, ny0 = max(0, x0 - pad), max(0, y0 - pad)
    nx1, ny1 = min(w, x1 + pad), min(h, y1 + pad)
    om_full = orig[ny0:ny1, nx0:nx1]
    cm = is_line(cur)

    scores: list[float] = []
    for col in LINE_COLORS:
        om = np.all(np.abs(om_full.astype(int) - np.array(col)) <= 45, axis=-1)
        ys, xs = np.where(om)
        if len(xs) < 25:
            continue
        pts = np.stack([xs + nx0, ys + ny0], axis=1).astype(float)
        samples_pts = sample_points(pts, x0, y0, x1, y1, samples)
        if len(samples_pts) < 6:
            continue
        hits = 0
        for px, py, off in samples_pts:
            found = False
            for k in (-2, -1, 0, 1, 2):
                q = np.array([px, py]) + off * k
                qx, qy = int(round(q[0])), int(round(q[1]))
                if 0 <= qx < w and 0 <= qy < h and cm[qy, qx]:
                    found = True
                    break
            hits += int(found)
        scores.append(hits / len(samples_pts))

    if not scores:
        return None
    return sum(scores) / len(scores)


def main(folder: str, min_orig: int = 60) -> int:
    d = HERE / folder
    if not d.is_dir():
        print(f"目录不存在: {d}")
        return 2
    print(f"{'图':22s} {'文字':18s} {'连续性':>7s} {'冗余率':>7s}  判定")
    print("-" * 62)
    conts, reds = [], []
    skip = 0
    for man in sorted(d.glob("*_text-manifest.json")):
        stem = man.name.replace("_text-manifest.json", "")
        cleaned = d / f"{stem}_cleaned.png"
        src = HERE / "samples" / f"{stem}.png"
        if not cleaned.exists() or not src.exists():
            continue
        orig = load(src)
        cur = load(cleaned)
        for r in json.loads(man.read_text(encoding="utf-8"))["regions"]:
            box = [int(v) for v in r["bbox"]]
            x0, y0, x1, y1 = box
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            n_orig = int(is_line(orig[y0:y1, x0:x1]).sum())
            if n_orig < min_orig:
                skip += 1
                continue
            c = continuity(orig, cur, box)
            if c is None:
                continue
            n_cur = int(is_line(cur[y0:y1, x0:x1]).sum())
            red = n_cur / n_orig
            okc = c >= 0.90
            okr = red <= 2.5
            conts.append(c)
            reds.append(red)
            print(f"{stem:22s} {r['text'][:16]:18s} {c:7.2f} {red:7.2f}  "
                  f"{'OK' if (okc and okr) else 'BAD'}")
    if conts:
        good = sum(1 for c, r_ in zip(conts, reds) if c >= 0.90 and r_ <= 2.5)
        print("-" * 62)
        print(f"合格 {good}/{len(conts)}   平均连续性 {sum(conts)/len(conts):.2f}   "
              f"平均冗余 {sum(reds)/len(reds):.2f}")
        print(f"（跳过 {skip} 个框内线像素<{min_orig} 的样本——那里本来没有线穿过）")
    else:
        print("没有足够样本")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "v3"))
