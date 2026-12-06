"""验证 C 校对闭环：修改 text_yours 列 → --apply-review 回填 → 检查 PPTX 文字。"""
import csv
import subprocess
from pathlib import Path

from pptx import Presentation

HERE = Path(__file__).parent
CSV = HERE / "out-review" / "fig01_flow_review.csv"
SRC = HERE / "samples" / "fig01_flow.png"
PY = HERE / ".venv" / "Scripts" / "python.exe"


def ensure_csv() -> None:
    """先跑一次 --review-dump 生成校对表（不依赖任何历史产物）。"""
    if CSV.exists():
        return
    CSV.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [str(PY), str(HERE / "fig2ppt.py"), str(SRC),
         "-o", str(CSV.parent / "fig01_flow.pptx"), "--review-dump",
         "--colors", "24", "--speckle", "3"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if not CSV.exists():
        raise SystemExit(f"生成校对表失败:\n{r.stdout[-500:]}\n{r.stderr[-500:]}")


def read_rows(p: Path) -> list[dict]:
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(p: Path, rows: list[dict]) -> None:
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def pptx_texts(p: Path) -> list[str]:
    prs = Presentation(str(p))
    out = []
    for sh in prs.slides[0].shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            out.append(sh.text_frame.text)
    return out


def main() -> int:
    ensure_csv()
    rows = read_rows(CSV)
    print(f"[1] 读校对表 {CSV.name}，{len(rows)} 行")
    for r in rows:
        print(f"    idx={r['idx']}  auto={r['text_auto']!r}  yours={r['text_yours']!r}")

    # 模拟人工校对：修正 n 值写法 + 给标题加粗体标记（验证覆盖生效）
    edits = {
        "2": "n = 128  (corrected)",
        "1": "Treatment group",
    }
    for r in rows:
        if r["idx"] in edits:
            r["text_yours"] = edits[r["idx"]]
    write_rows(CSV, rows)
    print(f"[2] 已写入人工修正 {len(edits)} 处: {edits}")

    print("[3] 用 --apply-review 回填并重新生成 ...")
    py = PY
    r = subprocess.run(
        [str(py), str(HERE / "fig2ppt.py"), str(SRC),
         "-o", str(HERE / "out-review" / "fig01_flow.pptx"),
         "--apply-review", str(CSV), "--colors", "24", "--speckle", "3"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("\n".join(l for l in r.stdout.splitlines() if l.strip())[:900])
    if r.returncode != 0:
        print("STDERR:", r.stderr[-600:])
        return 1

    fin = HERE / "out-review" / "fig01_flow.pptx"
    texts = pptx_texts(fin)
    print(f"\n[4] 回填后 PPTX 里的文字（{len(texts)} 个）：")
    for t in texts:
        print("    ", repr(t))
    ok = any("corrected" in t for t in texts) and any("Treatment group" in t for t in texts)
    print(f"\n[{'PASS' if ok else 'FAIL'}] 人工修正是否生效: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


