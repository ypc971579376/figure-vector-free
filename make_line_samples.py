"""生成线条接回专项测试图 —— 文字精确压在线上。

与上一版的区别：文字位置按线/曲线的方程反算，确保真的穿过文字，
否则测不出接回能力（上一版文字离斜线差了 30px）。
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "samples"
BG = (255, 255, 255)
LINE = (40, 80, 140)
LINE2 = (180, 60, 40)
LINE3 = (40, 130, 70)
TEXT = (20, 20, 20)
W, H = 800, 600
THICK = 5


def font(size: int = 14):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def text_size(s: str, f) -> tuple[int, int]:
    box = f.getbbox(s)
    return box[2] - box[0], box[3] - box[1]


def draw_text_on(im, s: str, cx: int, cy: int, f, fill=TEXT) -> None:
    """把文字的**实际墨迹**中心放在 (cx, cy)。

    做法：在全画布 RGBA 图层上渲染 → getbbox() 得到真实墨迹范围 →
    反推贴图偏移，使墨迹中心精确落在 (cx, cy)。不依赖字体度量。
    """
    pad = 60
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((pad, pad), s, font=f, fill=(*fill, 255))
    ink = layer.getbbox()
    if not ink:
        return
    ink_cx = (ink[0] + ink[2]) / 2
    ink_cy = (ink[1] + ink[3]) / 2
    dx, dy = int(round(cx - ink_cx)), int(round(cy - ink_cy))

    final = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(final).text((pad + dx, pad + dy), s, font=f, fill=(*fill, 255))
    im.paste(final, (0, 0), final)


def fig_diagonal(path: Path) -> None:
    """45° 斜线，文字中心正落在线上。"""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    p0, p1 = (120, 470), (690, 150)
    d.line([p0, p1], fill=LINE, width=THICK)
    f = font(15)
    cx = 400
    cy = int(p0[1] + (cx - p0[0]) * (p1[1] - p0[1]) / (p1[0] - p0[0]))
    draw_text_on(im, "diagonal path", cx, cy, f)
    im.save(path)


def fig_curve(path: Path) -> None:
    """正弦曲线，文字中心落在曲线上（曲线在一段内近似下降）。"""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    def fy(x):
        return int(300 + 120 * math.sin((x - 100) / 620 * 3.2))

    d.line([(x, fy(x)) for x in range(100, 710, 3)], fill=LINE2, width=THICK, joint="curve")
    f = font(15)
    cx = 300
    draw_text_on(im, "sigmoid fit", cx, fy(cx), f)
    im.save(path)


def fig_multi(path: Path) -> None:
    """两条斜线交叉处压上一块较大的文字（OCR 需能识别，故字号放大）。"""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    a0, a1 = (80, 480), (720, 200)
    b0, b1 = (80, 200), (720, 480)
    d.line([a0, a1], fill=LINE, width=THICK)
    d.line([b0, b1], fill=LINE2, width=THICK)
    f = font(19)
    draw_text_on(im, "three crossings", 400, 340, f)
    im.save(path)


def fig_curve_cross(path: Path) -> None:
    """一条曲线与一条斜线在文字中心相交（两种形状、两种颜色）。"""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    def curve(x):
        return int(300 + 46 * math.sin((x - 255) / 34))

    d.line([(x, curve(x)) for x in range(100, 710, 2)], fill=LINE, width=THICK, joint="curve")
    d.line([(100, 300 + int(0.8 * 155)), (700, 300 - int(0.8 * 445))],
           fill=LINE2, width=THICK)
    f = font(19)
    draw_text_on(im, "crossing point", 255, 300, f)
    im.save(path)


def fig_parallel(path: Path) -> None:
    """文字压在一条横线上，22px 外另有一条同色平行线——考验不误配。"""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.line([(100, 290), (700, 290)], fill=LINE, width=THICK)
    d.line([(100, 312), (700, 312)], fill=LINE, width=THICK)   # 邻近平行线
    f = font(19)
    draw_text_on(im, "parallel test", 400, 290, f)
    im.save(path)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    fig_diagonal(OUT / "line01_diagonal.png")
    fig_curve(OUT / "line02_curve.png")
    fig_multi(OUT / "line03_multi.png")
    fig_curve_cross(OUT / "line04_curve_cross.png")
    fig_parallel(OUT / "line05_parallel.png")
    print("generated:", sorted(p.name for p in OUT.glob("line*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())