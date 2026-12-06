"""对照实验 v2：逐档测试并发，捕获 worker 异常，并打印内存。"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def cpu_task(_):
    a = np.random.rand(400, 400).astype(np.float32)
    for _ in range(10):
        a = a @ a.T * 0.001
    return float(a.sum())


def sleep_io(_):
    time.sleep(0.3)
    return 0


def run(workers: int, fn, n: int, label: str):
    try:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(fn, range(n)))
        el = time.perf_counter() - t0
        print(f"  {label} workers={workers}: {el:.2f}s  ok={len(res)}")
        return el
    except Exception as e:
        print(f"  {label} workers={workers}: FAILED {type(e).__name__}: {e}")
        return None


def main():
    print(f"逻辑核 {os.cpu_count()}")
    import psutil
    vm = psutil.virtual_memory()
    print(f"内存 {vm.total/1024**3:.1f} GB，可用 {vm.available/1024**3:.1f} GB")
    print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS','(未设)')}")

    print("\n纯计算（numpy 矩阵乘，n=8）:")
    base = run(1, cpu_task, 8, "cpu")
    for w in (2, 4, 6):
        t = run(w, cpu_task, 8, "cpu")
        if t and base:
            print(f"      相对单进程 {base/t:.2f}x")

    print("\nsleep（n=16）：")
    base2 = run(1, sleep_io, 16, "sleep")
    for w in (2, 4, 8):
        t = run(w, sleep_io, 16, "sleep")
        if t and base2:
            print(f"      相对单进程 {base2/t:.2f}x")


if __name__ == "__main__":
    main()
