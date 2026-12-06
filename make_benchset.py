"""造一个较大的测试集，用于测量并发加速比。"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE / "samples"
DST = HERE / "benchset"


def main(copies: int = 5) -> int:
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir()
    n = 0
    for p in sorted(SRC.glob("*.png")):
        if "_cleaned" in p.stem or "_compare" in p.stem:
            continue
        for k in range(copies):
            shutil.copy2(p, DST / f"{p.stem}_c{k}{p.suffix}")
            n += 1
    print(f"{DST} 共 {n} 张图")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 5))