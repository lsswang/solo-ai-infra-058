"""第三关基准：千余样本 / 32 轮 / 四路并行 / 隐宽 384 满载。

在独立子进程里分别跑两种汇总写法，测量：
* 反传（backward）、汇总（aggregate）、全局范数+裁剪（norm_clip）、更新（update）
  各阶段墙钟时间；预算红线是「全局范数聚合与更新」32 轮总和 <= 1.8s；
* tracemalloc 峰值与进程常驻 RSS，红线 350MB；
* 两种写法最终参数与整批轨迹仍对齐到浮点极限（顺带回归第一关）。

用法：
    python -m bench.benchmark                # 两个变体各起一个子进程
    python -m bench.benchmark --variant fused
"""

from __future__ import annotations

import argparse
import gc
import resource
import sys
import time
import tracemalloc

import numpy as np

from railvoice import (
    grad_diff,
    make_dataset,
    fresh_model,
    train_full_batch,
    train_sharded_global,
)

N_SAMPLES = 1024
EPOCHS = 32
N_SHARDS = 4
HIDDEN = 384
LR = 0.05
MAX_NORM = 1.0
TIME_BUDGET_S = 1.8
MEM_BUDGET_MB = 350.0


def _sum_phase(history, key):
    return sum(h.timing[key] for h in history)


def run_variant(variant: str) -> dict:
    data = make_dataset(n_samples=N_SAMPLES, n_critical=160, seed=7)

    # 参考整批轨迹（同初始权重），用于最终对齐核对。
    ref_model = fresh_model(seed=0, hidden=HIDDEN, in_dim=data.x.shape[1])
    ref = train_full_batch(ref_model, data, EPOCHS, LR, MAX_NORM, "oscillate")

    gc.collect()
    tracemalloc.start()
    t_wall = time.perf_counter()
    model = fresh_model(seed=0, hidden=HIDDEN, in_dim=data.x.shape[1])
    result = train_sharded_global(
        model, data, EPOCHS, LR, MAX_NORM, N_SHARDS,
        split_mode="skewed", aggregator=variant, schedule="oscillate",
    )
    wall = time.perf_counter() - t_wall
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss_kb / 1024.0  # Linux 上 ru_maxrss 单位为 KB

    h = result.history
    timings = {
        "backward": _sum_phase(h, "backward"),
        "aggregate": _sum_phase(h, "aggregate"),
        "norm_clip": _sum_phase(h, "norm_clip"),
        "update": _sum_phase(h, "update"),
    }
    timings["clip_and_update"] = timings["norm_clip"] + timings["update"]
    timings["agg_clip_update"] = (
        timings["aggregate"] + timings["norm_clip"] + timings["update"]
    )
    max_abs, max_rel = grad_diff(ref_model.params(), model.params())

    return {
        "variant": variant,
        "wall_total": wall,
        "timings": timings,
        "peak_python_mb": peak_py / (1024 ** 2),
        "rss_mb": rss_mb,
        "grad_max_abs": max_abs,
        "grad_max_rel": max_rel,
        "final_clip_ratio": h[-1].clip_ratio,
    }


def print_report(r: dict) -> None:
    t = r["timings"]
    print(f"\n=== 汇总写法：{r['variant']} ===")
    print(f"样本 {N_SAMPLES} / 轮次 {EPOCHS} / 支路 {N_SHARDS} / 隐宽 {HIDDEN}")
    print(f"总墙钟时间                 : {r['wall_total']:.4f} s")
    print(f"  反传 backward 累计       : {t['backward']:.4f} s")
    print(f"  汇总 aggregate 累计      : {t['aggregate']:.4f} s")
    print(f"  全局范数+裁剪 累计       : {t['norm_clip']:.4f} s")
    print(f"  参数更新 update 累计     : {t['update']:.4f} s")
    print(f"  范数聚合+更新（红线口径）: {t['clip_and_update']:.4f} s "
          f"[预算 {TIME_BUDGET_S}s]")
    print(f"  汇总+裁剪+更新 全程      : {t['agg_clip_update']:.4f} s")
    print(f"tracemalloc 峰值           : {r['peak_python_mb']:.1f} MB")
    print(f"进程常驻 RSS (ru_maxrss)   : {r['rss_mb']:.1f} MB [预算 {MEM_BUDGET_MB}MB]")
    print(f"对整批轨迹最大绝对/相对差  : {r['grad_max_abs']:.2e} / {r['grad_max_rel']:.2e}")

    ok_time = t["clip_and_update"] <= TIME_BUDGET_S
    ok_mem = r["rss_mb"] <= MEM_BUDGET_MB and r["peak_python_mb"] <= MEM_BUDGET_MB
    ok_align = r["grad_max_abs"] <= 1e-12
    print(f"判定: 时间{'达标' if ok_time else '超限'} | "
          f"内存{'达标' if ok_mem else '超限'} | "
          f"对齐{'达标' if ok_align else '失败'}")
    if not (ok_time and ok_mem and ok_align):
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["fused", "buffered"], default=None)
    args = parser.parse_args()
    if args.variant:
        print_report(run_variant(args.variant))
        return
    # 子进程隔离，保证各自 RSS 独立计量。
    import subprocess
    reports = []
    for variant in ("fused", "buffered"):
        proc = subprocess.run(
            [sys.executable, "-m", "bench.benchmark", "--variant", variant],
            check=True,
            capture_output=True,
            text=True,
        )
        print(proc.stdout)
        reports.append(run_variant_collected(variant))
    fused, buffered = reports
    # 省内存写法必须在总墙钟与 Python 峰值内存上同时压过朴素缓冲重算写法。
    assert fused["wall_total"] < buffered["wall_total"]
    assert fused["peak_python_mb"] < buffered["peak_python_mb"]
    print(
        f"fused 相对 buffered：墙钟 {fused['wall_total']:.3f}s vs "
        f"{buffered['wall_total']:.3f}s，峰值 "
        f"{fused['peak_python_mb']:.1f}MB vs {buffered['peak_python_mb']:.1f}MB —— "
        "单累加器写法确实更快更省。"
    )


def run_variant_collected(variant: str) -> dict:
    """静默跑一遍用于变体间对比（子进程里已做过带打印的正式计量）。"""
    import io
    import contextlib

    with contextlib.redirect_stdout(io.StringIO()):
        return run_variant(variant)


if __name__ == "__main__":
    main()
