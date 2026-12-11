"""Ridge 回归：闭式解 + L2 正则，比较对数目标与原始目标。

本地五折（k=5）历史最优（experiments/ridge_regression/history/）：

| 目标 | alpha | 验证 log-RMSE |
|---|---:|---:|
| 对数目标 | 10 | 0.1395 |
| 原始目标 | 100 | 0.1455 |

对数目标明显更好：Ridge 对 log(SalePrice) 线性建模时，误差更接近相对误差。

用法：
    python models/ridge_regression/train.py                    # 对数目标，扫 alpha 网格
    python models/ridge_regression/train.py --target raw --alphas 100
    python models/ridge_regression/train.py --alphas 1,3,10,30
    python models/ridge_regression/train.py --smoke
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from house_prices import cv, data, tracking  # noqa: E402

EXPERIMENT_DIR = ROOT / "experiments" / "ridge_regression"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Ridge 回归（对数/原始目标）")
    parser.add_argument("--alphas", default="1,10,100,1000", help="逗号分隔的 alpha 网格")
    parser.add_argument("--target", choices=["log", "raw"], default="log")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    alphas = [float(value) for value in args.alphas.split(",") if value.strip()]
    log_target = args.target == "log"
    X, y, _, _ = data.load_features()
    folds = cv.fold_list(len(y), args.k)

    if args.smoke:
        folds = folds[:1]
        alphas = alphas[:1]
        out_dir = EXPERIMENT_DIR / "smoke"
    else:
        out_dir = Path(args.out) if args.out else EXPERIMENT_DIR / "runs" / f"{args.target}_k{args.k}"

    log = tracking.ExperimentLog("ridge_log" if log_target else "ridge_raw", out_dir, k=args.k)
    start = time.time()
    for alpha in alphas:
        for fold, (train_idx, valid_idx) in enumerate(folds, 1):
            model = Ridge(alpha=alpha, solver="cholesky")
            model.fit(X[train_idx], np.log(y[train_idx]) if log_target else y[train_idx])
            log.record(
                params={"alpha": alpha, "solver": "cholesky"},
                seed=42, num_epochs=0, fold=fold,
                train_log_rmse=cv.log_rmse(model.predict(X[train_idx]), y[train_idx], log_target),
                valid_log_rmse=cv.log_rmse(model.predict(X[valid_idx]), y[valid_idx], log_target),
            )
        best = log.summary().sort_values("valid_log_rmse").iloc[0]
        print(f"alpha={alpha:g}  best valid log-RMSE={best.valid_log_rmse:.4f}", flush=True)

    summary = log.write()
    log.write_protocol({
        "model": "Ridge (sklearn, cholesky)",
        "target": "log(SalePrice)" if log_target else "raw SalePrice",
        "alphas": alphas, "k": args.k,
        "n_rows": int(len(y)), "n_features": int(X.shape[1]),
        "split": "contiguous equal-size folds (same as notebook)",
        "preprocessing": "shared house_prices.data",
        "metric": "RMSE(log(pred), log(actual))",
        "elapsed_seconds": round(time.time() - start, 1),
    })

    print()
    print(summary.sort_values("valid_log_rmse").head(8).to_string(index=False))
    print(f"results written to {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
