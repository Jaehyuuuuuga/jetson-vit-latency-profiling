#!/usr/bin/env python3
"""해상도별 프로파일을 모아 어텐션 구간과 나머지 구간의 시간이 해상도에 따라 어떻게 변하는지 본다.

가설: 어텐션 세 연산(MatMul, Softmax, MatMul_1)은 토큰 수의 제곱에 비례하는 행렬을
메모리에 쓰고 읽는다. 토큰 수는 해상도의 제곱에 비례하므로, 이 구간의 시간은
해상도의 4제곱에 가깝게, 나머지 구간은 2제곱에 가깝게 변해야 한다.

사용법:
  python3 scripts/analyze_sweep.py \
      384=results/orin/vit_distilled_r384 448=results/orin/vit_distilled_r448 \
      512=results/orin/vit_distilled_r512 576=results/orin/vit_distilled_r576 \
      640=results/orin/vit_distilled -o figures/resolution_sweep
"""
import argparse
import json
import math
import re
from pathlib import Path

# 백본 블록의 어텐션 세 연산. 인코더·디코더의 self_attn은 이름이 달라 포함되지 않는다.
ATTN = re.compile(r"/blocks\.\d+/attn/(MatMul|Softmax|MatMul_1)$")
PATCH = 16


def load(folder):
    folder = Path(folder)
    rows = [r for r in json.load(open(folder / "profile.json")) if isinstance(r, dict) and "name" in r]
    attn = sum(r["averageMs"] for r in rows if ATTN.search(r["name"]))
    total = sum(r["averageMs"] for r in rows)
    median = None
    summary = folder / "timing_summary.txt"
    if summary.exists():
        m = re.search(r"median = ([\d.]+) ms", summary.read_text())
        median = float(m.group(1)) if m else None
    return {"layers": len(rows), "attn": attn, "rest": total - attn, "profile_total": total, "median": median}


def slope(xs, ys):
    """log-log 직선의 기울기. 시간이 해상도의 몇 제곱에 비례하는지를 뜻한다."""
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    n = len(lx); mx, my = sum(lx) / n, sum(ly) / n
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="해상도=결과폴더")
    ap.add_argument("-o", "--out", default="figures/resolution_sweep")
    a = ap.parse_args()

    data = {}
    for item in a.runs:
        res, folder = item.split("=", 1)
        data[int(res)] = load(folder)
    res_list = sorted(data)
    ref = data[res_list[-1]]

    lines = ["| 해상도 | 토큰 수 | 어텐션 행렬(FP16) | 추론 시간 | 어텐션 세 연산 | 나머지 | 어텐션 비중 | 레이어 수 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res_list:
        d = data[r]
        tokens = (r // PATCH) ** 2 + 1
        mb = 3 * tokens * tokens * 2 / 1e6
        med = f"{d['median']:.2f} ms" if d["median"] else "-"
        lines.append(f"| {r} | {tokens:,} | {mb:.1f} MB | {med} | {d['attn']:.2f} ms | {d['rest']:.2f} ms | "
                     f"{d['attn'] / d['profile_total'] * 100:.0f}% | {d['layers']:,} |")
    table = "\n".join(lines)
    print(table)
    print("\n어텐션 세 연산과 나머지는 레이어별 프로파일의 합이다. 프로파일 오버헤드 때문에 합계가 추론 시간과 일치하지 않는다.")

    result = [table]
    if len(res_list) >= 3:
        s_attn = slope(res_list, [data[r]["attn"] for r in res_list])
        s_rest = slope(res_list, [data[r]["rest"] for r in res_list])
        msg = (f"\n해상도에 대한 지수(log-log 기울기): 어텐션 세 연산 {s_attn:.2f}, 나머지 {s_rest:.2f}\n"
               f"가설의 예상: 어텐션 약 4, 나머지 약 2")
        print(msg); result.append(msg)
    else:
        print("\n기울기를 구하려면 해상도가 3개 이상 필요하다.")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(result) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib이 없어 그래프는 건너뛴다.")
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for key, label, color in (("attn", "attention (MatMul, Softmax, MatMul)", "#1F3A8A"),
                              ("rest", "everything else", "#E07B39")):
        ys = [data[r][key] / ref[key] for r in res_list]
        ax.plot(res_list, ys, "o-", color=color, label=label, lw=1.8)
    top = res_list[-1]
    ax.plot(res_list, [(r / top) ** 4 for r in res_list], ":", color="#1F3A8A", lw=1, label="resolution^4")
    ax.plot(res_list, [(r / top) ** 2 for r in res_list], ":", color="#E07B39", lw=1, label="resolution^2")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(res_list); ax.set_xticklabels([str(r) for r in res_list]); ax.minorticks_off()
    ax.set_xlabel("input resolution"); ax.set_ylabel(f"time relative to {top}")
    ax.set_title("Layer time vs. input resolution (Orin, FP16)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight", facecolor="white")
    print(f"저장: {out.with_suffix('.md')}, {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()