"""目视验收：原图 / cv2 / smart 三格对比（含文字区放大）。"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent


def main(stem: str = "fig01_flow") -> int:
    panels = []
    orig = HERE / "samples" / f"{stem}.png"
    if orig.exists():
        panels.append(("1. original", Image.open(orig).convert("RGB")))
    for b, label in [("cv2", "2. cv2 Telea"), ("smart", "3. smart (bg fill + line restore)"),
                     ("lama", "4. LaMa ONNX")]:
        p = HERE / f"cmp-{b}" / f"{stem}_cleaned.png"
        if p.exists():
            panels.append((label, Image.open(p).convert("RGB")))

    if len(panels) < 2:
        print("缺产物")
        return 1

    w = max(im.size[0] for _, im in panels)
    h = sum(im.size[1] for _, im in panels) + 22 * len(panels)
    canvas = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(canvas)
    y = 0
    for label, im in panels:
        d.rectangle([0, y, w, y + 20], fill=(240, 240, 245))
        d.text((6, y + 5), label, fill=(160, 30, 30))
        y += 22
        canvas.paste(im, (0, y))
        y += im.size[1]
    out = HERE / "inpaint-compare.png"
    canvas.save(out)
    print(f"wrote {out} ({canvas.size[0]}x{canvas.size[1]})")

    # 文字区放大：菱形内 "n = 128"（线条被压断处，最能看出差异）
    crops = []
    box = (280, 400, 580, 480)
    for label, p in [("original", orig)] + [
        (b, HERE / f"cmp-{b}" / f"{stem}_cleaned.png") for b in ("cv2", "smart", "lama")]:
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB").crop(box)
        im = im.resize((im.size[0] * 3, im.size[1] * 3), Image.NEAREST)
        crops.append((label, im))
    if crops:
        cw = max(im.size[0] for _, im in crops)
        ch = sum(im.size[1] for _, im in crops) + 20 * len(crops)
        z = Image.new("RGB", (cw, ch), "white")
        dz = ImageDraw.Draw(z)
        yy = 0
        for label, im in crops:
            dz.text((4, yy + 4), f"{label}  (3x zoom on line through 'n = 128')", fill=(160, 30, 30))
            yy += 20
            z.paste(im, (0, yy))
            yy += im.size[1]
        zout = HERE / "inpaint-zoom.png"
        z.save(zout)
        print(f"wrote {zout} ({z.size[0]}x{z.size[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "fig01_flow"))