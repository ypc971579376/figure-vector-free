"""线条接回 v3 —— 支持斜线、曲线、平行线、多线交叉。

思路（比 v2 的「边侧桩点」稳得多）：

  1. 取文字框外扩一个邻域，找出「非背景」像素（= 线条）
  2. 剔除框内像素（那里是文字，不可信）
  3. 对剩下的线条做连通域标记，得到框外一段段「线片段」
  4. 两两配对：颜色相近 + 分处框的两侧 + 合并后能拟合出低残差的
     直线（cv2.fitLine）或二次曲线
  5. 每个配对在框内画出连接段，粗细取片段的法向厚度

为什么不用「沿边扫描」：与边平行的粗线会把整条扫描带连成一段，
长度超过阈值就被丢弃（这正是 v2 在 line03 上漏检底部桩点的原因）。
连通域按几何形状分段，不受方向影响。
"""
from __future__ import annotations

import numpy as np

BG_TOL = 26           # 非背景判定容差
COLOR_TOL = 45        # 同一线条允许的色差
MIN_PIECE_AREA = 12   # 线片段最小像素数
MAX_LINE_RESIDUAL = 1.8   # 直线拟合允许的 RMS 残差
MAX_CURVE_RESIDUAL = 9.0  # 二次曲线拟合允许的 RMS 残差
STRAIGHT_ALIGN = 0.42     # 兼容旧接口，v3 不再使用


# ─────────────────────────── 片段提取 ───────────────────────────
def _pieces(img: np.ndarray, box, bg: np.ndarray, pad: int = 28,
            shrink: int = 3) -> list[dict]:
    """框外邻域内的线条片段。每段带像素坐标、颜色、方向、厚度。

    shrink：挖掉的矩形比文字框**内缩**几像素。
      整块挖掉文字框会把紧贴文字的线段切短甚至切碎（框稍大就整段消失），
      内缩后线段能延伸到文字边缘，锚点更长、配对更稳。
      框内残留的少量线像素参与拟合无妨——它们本来就在线上。
    """
    import cv2

    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    nx0, ny0 = max(0, x0 - pad), max(0, y0 - pad)
    nx1, ny1 = min(w, x1 + pad), min(h, y1 + pad)
    nb = img[ny0:ny1, nx0:nx1]
    nonbg = np.abs(nb.astype(int) - bg.astype(int)).max(axis=2) > BG_TOL

    ex0, ey0 = x0 + shrink, y0 + shrink
    ex1, ey1 = x1 - shrink, y1 - shrink
    if ex1 > ex0 and ey1 > ey0:
        bx0, by0 = ex0 - nx0, ey0 - ny0
        bx1, by1 = ex1 - nx0, ey1 - ny0
        nonbg[max(0, by0):max(0, by1), max(0, bx0):max(0, bx1)] = False

    if not nonbg.any():
        return []

    # 按颜色分组后再各自做连通域。
    # 直接对「所有非背景像素」做连通域，两条不同色的线一旦交叉就会连成
    # 同一个连通域，几何上一团乱（厚度、方向都失去意义）而被丢弃——
    # 这正是 line04（曲线+斜线相交）漏接的原因。
    q = (nb // 24).astype(np.int16)            # 量化到 6 档/通道，容忍抗锯齿
    keys = q[..., 0] * 121 + q[..., 1] * 11 + q[..., 2]
    out: list[dict] = []
    for key in np.unique(keys[nonbg]):
        cmask = (keys == key) & nonbg
        if int(cmask.sum()) < MIN_PIECE_AREA:
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cmask.astype(np.uint8), 8)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < MIN_PIECE_AREA:
                continue
            ys, xs = np.where(labels == i)
            pts = np.stack([xs + nx0, ys + ny0], axis=1).astype(np.float64)
            cols = img[pts[:, 1].astype(int), pts[:, 0].astype(int)].astype(np.float64)
            color = np.median(cols, axis=0)

            # PCA：主轴方向 + 法向厚度
            c = pts - pts.mean(axis=0)
            cov = np.cov(c.T)
            evals, evecs = np.linalg.eigh(cov)
            order = np.argsort(evals)[::-1]
            major = evecs[:, order[0]]
            minor = evecs[:, order[1]]
            if major[0] < 0 or (abs(major[0]) < 1e-6 and major[1] < 0):
                major = -major
            proj_major = c @ major
            proj_minor = c @ minor
            thick = float(proj_minor.max() - proj_minor.min() + 1) - 2
            length = float(proj_major.max() - proj_major.min() + 1)
            if not (1.5 <= thick <= 16 and length >= 6):
                continue
            i_min, i_max = int(np.argmin(proj_major)), int(np.argmax(proj_major))
            out.append({
                "pts": pts, "color": color, "thick": thick, "length": length,
                "dir": major, "end_a": pts[i_min], "end_b": pts[i_max],
                "centroid": pts.mean(axis=0),
            })

    # 同一条线被量化拆成相邻两档时会产生碎片，按「颜色极近 + 相邻」合并
    merged: list[dict] = []
    for p in sorted(out, key=lambda d: -d["length"]):
        for m in merged:
            if (np.abs(m["color"] - p["color"]).max() < 25
                    and np.linalg.norm(m["centroid"] - p["centroid"]) < 14):
                m["pts"] = np.vstack([m["pts"], p["pts"]])
                m["length"] += p["length"]
                break
        else:
            merged.append(p)
    return merged


# ─────────────────────────── 拟合与配对 ───────────────────────────
def _fit(pts: np.ndarray) -> tuple[str, np.ndarray, float]:
    """对点集做直线/二次拟合，返回 (类型, 参数, RMS 残差)。"""
    import cv2

    # 直线
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    d = np.array([float(vx), float(vy)])
    d /= (np.linalg.norm(d) + 1e-9)
    n = np.array([-d[1], d[0]])
    res_line = float(np.sqrt(np.mean(((pts - np.array([x0, y0])) @ n) ** 2)))
    if res_line <= MAX_LINE_RESIDUAL:
        return "line", np.array([d, np.array([x0, y0])], dtype=object), res_line

    # 二次曲线：按跨度大的轴做自变量
    span = pts.max(axis=0) - pts.min(axis=0)
    if span[0] >= span[1]:
        cf = np.polyfit(pts[:, 0], pts[:, 1], 2)
        pred = np.polyval(cf, pts[:, 0])
        res_q = float(np.sqrt(np.mean((pred - pts[:, 1]) ** 2)))
        kind, axis = "quad_y_of_x", 0
    else:
        cf = np.polyfit(pts[:, 1], pts[:, 0], 2)
        pred = np.polyval(cf, pts[:, 1])
        res_q = float(np.sqrt(np.mean((pred - pts[:, 0]) ** 2)))
        kind, axis = "quad_x_of_y", 1
    if res_q <= MAX_CURVE_RESIDUAL:
        return kind, (cf, axis), res_q
    return "line", np.array([d, np.array([x0, y0])], dtype=object), res_line


def _pairs(pieces: list[dict], box, max_pairs: int = 6):
    """配对：颜色近似 + 分处框两侧 + 合并拟合残差小。"""
    x0, y0, x1, y1 = box
    cands = []
    for i, a in enumerate(pieces):
        for j, b in enumerate(pieces):
            if j <= i:
                continue
            cdist = float(np.abs(a["color"] - b["color"]).max())
            if cdist > COLOR_TOL:
                continue
            # 方向应接近共线（允许曲线时放宽）
            dot = float(np.dot(a["dir"], b["dir"]))
            if dot < 0.90:
                continue
            # 两侧性：质心应分布在框的相对侧
            ca, cb = a["centroid"], b["centroid"]
            sep_x = (ca[0] < x0 and cb[0] > x1) or (cb[0] < x0 and ca[0] > x1)
            sep_y = (ca[1] < y0 and cb[1] > y1) or (cb[1] < y0 and ca[1] > y1)
            if not (sep_x or sep_y):
                continue
            # 关键：两片段应沿**自身方向**排布。
            # 平移开的平行线（一上一下、方向都水平）偏移方向与线方向近似垂直，
            # 若把它们配对就会画出一条斜线。用方向一致性挡掉。
            off = cb - ca
            L = float(np.linalg.norm(off))
            if L < 4:
                continue
            u = off / L
            along = float(abs(np.dot(u, a["dir"])))
            if along < 0.75:
                continue
            pts = np.vstack([a["pts"], b["pts"]])
            kind, params, resid = _fit(pts)
            score = cdist / 60.0 + resid / 3.0
            cands.append((score, resid, cdist, kind, params, a, b))

    cands.sort(key=lambda t: t[0])
    used: set[int] = set()
    out = []
    for score, resid, cdist, kind, params, a, b in cands:
        if id(a) in used or id(b) in used:
            continue
        used.add(id(a)); used.add(id(b))
        out.append((kind, params, a, b))
        if len(out) >= max_pairs:
            break
    return out


def _nearest(a_pt, b_pt, box):
    """取两片段各自离框最近的两个端点。"""
    x0, y0, x1, y1 = box

    def dist(p):
        dx = max(x0 - p[0], 0, p[0] - x1)
        dy = max(y0 - p[1], 0, p[1] - y1)
        return (dx * dx + dy * dy) ** 0.5

    ea = a_pt["end_a"] if dist(a_pt["end_a"]) < dist(a_pt["end_b"]) else a_pt["end_b"]
    eb = b_pt["end_a"] if dist(b_pt["end_a"]) < dist(b_pt["end_b"]) else b_pt["end_b"]
    return ea, eb


# ─────────────────────────── 主入口 ───────────────────────────
def _box_variants(box, shrink=3):
    """还原时尝试的框尺寸。

    片段提取对框大小敏感：框略大就可能把紧贴文字的线段切碎而漏配。
    用「原框 / 内缩框 / 外扩框」各试一次，再对结果去重。
    """
    x0, y0, x1, y1 = box
    return [
        (x0, y0, x1, y1),
        (x0 + shrink, y0 + shrink, x1 - shrink, y1 - shrink),
        (x0 - shrink, y0 - shrink, x1 + shrink, y1 + shrink),
    ]


def _draw_seg(img, ea, eb, color, thick, kind=None, params=None, box=None) -> None:
    import cv2

    if kind == "quad" and params is not None:
        cf, axis = params
        if axis == 0:
            xs = np.linspace(min(ea[0], eb[0]), max(ea[0], eb[0]), 32)
            ys = np.polyval(cf, xs)
        else:
            ys = np.linspace(min(ea[1], eb[1]), max(ea[1], eb[1]), 32)
            xs = np.polyval(cf, ys)
        poly = np.array([[int(round(float(x))), int(round(float(y)))]
                         for x, y in zip(xs, ys)], np.int32)
        if len(poly) >= 2:
            cv2.polylines(img, [poly], False, color, thick, cv2.LINE_AA)
    else:
        cv2.line(img, (int(round(ea[0])), int(round(ea[1]))),
                 (int(round(eb[0])), int(round(eb[1]))), color, thick, cv2.LINE_AA)


def restore_lines(img: np.ndarray, box, bg: np.ndarray, band: int = 12) -> int:
    """把被文字压断的线接回去，返回接入的线数。band 参数保留兼容。"""
    x0, y0, x1, y1 = box
    if x1 - x0 < 6 or y1 - y0 < 6:
        return 0

    drawn_segs: list[dict] = []       # 去重记录：中点、方向、颜色
    drawn = 0

    def already_drawn(ea, eb, color) -> bool:
        """同一根线被不同框尺寸各找到一次时，只画一遍。

        判据：中点接近（≤9px）+ 方向一致（点积≥0.975）+ 颜色接近。
        """
        mid = (np.array(ea, float) + np.array(eb, float)) / 2
        d = np.array(eb, float) - np.array(ea, float)
        n_ = np.linalg.norm(d)
        if n_ < 1e-6:
            return True
        d = d / n_
        for rec in drawn_segs:
            if np.linalg.norm(rec["mid"] - mid) > 9:
                continue
            if abs(float(np.dot(rec["dir"], d))) < 0.975:
                continue
            if np.abs(rec["color"] - np.array(color, float)).max() > 40:
                continue
            return True
        return False

    for vb in _box_variants(box):
        if vb[2] - vb[0] < 6 or vb[3] - vb[1] < 6:
            continue
        pieces = _pieces(img, vb, bg, pad=28)
        if len(pieces) < 2:
            continue
        for kind, params, a, b in _pairs(pieces, vb):
            ea, eb = _nearest(a, b, box)
            color = tuple(int(v) for v in ((a["color"] + b["color"]) / 2))
            thick = max(2, int(round((a["thick"] + b["thick"]) / 2)))

            if already_drawn(ea, eb, color):
                continue
            dvec = np.array(eb, float) - np.array(ea, float)
            dvec /= (np.linalg.norm(dvec) + 1e-9)
            drawn_segs.append({
                "mid": (np.array(ea, float) + np.array(eb, float)) / 2,
                "dir": dvec, "color": np.array(color, float),
            })

            _draw_seg(img, ea, eb, color, thick,
                      kind="quad" if kind != "line" else None, params=params)
            drawn += 1
    return drawn