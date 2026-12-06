"""验证进程池是否真的并行：打印子进程 PID 与各自耗时。"""
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import fig2ppt as F

HERE = Path(__file__).parent
BENCH = HERE / "benchset"


def task(payload):
    src, out = payload
    t0 = time.perf_counter()
    try:
        st = F.process_one(Path(src), Path(out), F.Opts(colors=24, speckle=3), None, False, False)
        return (os.getpid(), time.perf_counter() - t0, st.get("texts"), "")
    except Exception as e:
        return (os.getpid(), time.perf_counter() - t0, -1, f"{type(e).__name__}: {e}")


def init():
    os.environ.setdefault("FIG2PPT_ORT_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    F._get_ocr()


def main() -> int:
    files = sorted(BENCH.glob("*.png"))[:16]
    out = HERE / "_pidtest"
    out.mkdir(exist_ok=True)

    t0 = time.perf_counter()
    seq = [task((str(p), str(out))) for p in files]
    t_seq = time.perf_counter() - t0
    seqt = [s[1] for s in seq]
    print(f"顺序 {len(files)} 张: {t_seq:.2f}s  "
          f"单张 min/med/max = {min(seqt):.2f}/{sorted(seqt)[len(seqt)//2]:.2f}/{max(seqt):.2f}s")

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=8, initializer=init) as ex:
        futs = [ex.submit(task, (str(p), str(out))) for p in files]
        res = [f.result() for f in as_completed(futs)]
    t_par = time.perf_counter() - t0
    pert = [r[1] for r in res]
    print(f"并发 8 进程: {t_par:.2f}s  "
          f"单张 min/med/max = {min(pert):.2f}/{sorted(pert)[len(pert)//2]:.2f}/{max(pert):.2f}s")
    print(f"加速比 {t_seq/t_par:.2f}x   （单张耗时若明显变大=线程超订）")
    errs = [r[3] for r in res if r[3]]
    if errs:
        print("错误:", errs[:3])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
