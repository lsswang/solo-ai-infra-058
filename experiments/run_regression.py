"""实验一：复现「四路局部裁剪 -> 临界钢轨漏判」事故，并给出全局裁剪修复对照。

输出三种训练跑法在 15 轮内的临界区段召回、平均故障分与裁剪比例：
  1. global/skewed/fused   —— 合规：四路反传合算后一次全局范数裁剪；
  2. local/skewed          —— 旧程序：各路反传后各自局部裁剪再平均；
  3. local/interleaved     —— 同样的局部裁剪，换成交错分摊（病根对照）。

运行：python -m experiments.run_regression
"""

from __future__ import annotations

import numpy as np

from railvoice import (
    fresh_model,
    make_dataset,
    train_sharded_global,
    train_sharded_local,
)

SEED = 7
EPOCHS = 15
LR = 0.08
MAX_NORM = 1.0
N_CRITICAL = 160


def critical_miss_both(model, data):
    idx = np.where(data.critical)[0]
    pf, ps = model.predict(data.x[idx])
    return float(((pf < 0.5) & (ps < 0.5)).mean())


def main() -> None:
    data = make_dataset(n_samples=1024, n_critical=N_CRITICAL, seed=SEED)
    runs = {
        "global/skewed/fused": train_sharded_global(
            fresh_model(0, hidden=384), data, EPOCHS, LR, MAX_NORM,
            4, "skewed", "fused"),
        "local/skewed": train_sharded_local(
            fresh_model(0, hidden=384), data, EPOCHS, LR, MAX_NORM,
            4, "skewed"),
        "local/interleaved": train_sharded_local(
            fresh_model(0, hidden=384), data, EPOCHS, LR, MAX_NORM,
            4, "interleaved"),
    }

    header = f"{'epoch':>5} | " + " | ".join(
        f"{name:^34}" for name in runs
    )
    print(header)
    print("-" * len(header))
    for epoch in range(EPOCHS):
        cols = []
        for name, res in runs.items():
            h = res.history[epoch]
            extra = ""
            if name == "local/skewed":
                extra = f" r0={h.timing['local_ratios'][0]:.2f}"
            cols.append(
                f"rec {h.critical_recall_f:.2f}/{h.critical_recall_s:.2f} "
                f"score {h.critical_mean_score:.3f} clip {h.clip_ratio:.2f}{extra}"
            )
        print(f"{epoch:>5} | " + " | ".join(f"{c:^34}" for c in cols))

    print("\n=== 第 15 轮临界区段双隐患漏判率（越低越好）===")
    for name, res in runs.items():
        print(f"{name:<22} miss={critical_miss_both(res.model, data):.3f}")
    print("\n结论：偏斜分摊下局部裁剪把承载临界样本的支路提前砍扁，"
          "临界段被漏判成正常；全局裁剪与交错分摊均不翻盘。")


if __name__ == "__main__":
    main()
