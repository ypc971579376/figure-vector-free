"""生成演示用科研图样本（用于验证 fig2ppt 流水线）。"""
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).parent / "samples"


def make_flow(path: Path) -> None:
    img = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([60, 60, 380, 260], fill=(200, 225, 245), outline=(40, 80, 140), width=3)
    d.ellipse([470, 80, 760, 300], fill=(250, 225, 200), outline=(180, 110, 40), width=3)
    d.line([380, 160, 470, 190], fill=(40, 80, 140), width=4)
    d.polygon([(300, 420), (420, 340), (540, 420), (420, 500)],
              fill=(215, 240, 215), outline=(40, 120, 60))
    d.line([300, 420, 540, 420], fill=(40, 120, 60), width=3)
    d.text((90, 90), "Control Group", fill=(20, 20, 20))
    d.text((500, 140), "Treatment", fill=(20, 20, 20))
    d.text((330, 440), "n = 128", fill=(20, 20, 20))
    d.text((70, 540), "Figure 1. Comparative analysis of cohorts (p < 0.01)", fill=(60, 60, 60))
    img.save(path)


def make_steps(path: Path) -> None:
    img = Image.new("RGB", (800, 620), "white")
    d = ImageDraw.Draw(img)
    for i in range(3):
        y = 80 + i * 160
        d.rectangle([80, y, 300, y + 90], fill=(230, 240, 250), outline=(50, 90, 150), width=3)
        d.line([300, y + 45, 430, y + 45], fill=(50, 90, 150), width=4)
        d.text((100, y + 28), f"Step {i + 1}", fill=(20, 20, 20))
        d.text((100, y + 52), f"n = {100 + i * 20}", fill=(60, 60, 60))
    d.text((80, 570), "Workflow stages", fill=(20, 20, 20))
    img.save(path)


def make_pathway(path: Path) -> None:
    img = Image.new("RGB", (760, 420), "white")
    d = ImageDraw.Draw(img)
    d.polygon([(200, 80), (320, 180), (200, 280), (80, 180)],
              fill=(215, 240, 215), outline=(40, 120, 60))
    d.polygon([(560, 80), (680, 180), (560, 280), (440, 180)],
              fill=(245, 215, 235), outline=(140, 40, 110))
    d.line([320, 180, 440, 180], fill=(60, 60, 60), width=5)
    d.text((110, 320), "Pathway diagram", fill=(20, 20, 20))
    d.text((450, 320), "p < 0.001", fill=(20, 20, 20))
    img.save(path)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    make_flow(OUT / "fig01_flow.png")
    make_steps(OUT / "fig02_steps.png")
    make_pathway(OUT / "fig03_pathway.png")
    files = sorted(p.name for p in OUT.glob("*.png"))
    print(f"generated {len(files)} samples in {OUT}: {files}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
