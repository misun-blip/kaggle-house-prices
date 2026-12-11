"""梯度提升树：GBR 与 HistGBR 两种实现，训练目标是 log(SalePrice)。

本地五折（k=5）历史最优（experiments/gradient_boosting/history/）：

| 实现 | 关键参数 | 验证 log-RMSE |
|---|---|---:|
| GradientBoostingRegressor | 600 棵, lr 0.03, depth 3, huber | 0.1266 |
| GradientBoostingRegressor | 600 棵, lr 0.03, depth 2, huber | 0.1276 |
| HistGradientBoostingRegressor | 500 轮, lr 0.05, 7 叶, l2=10 | 0.1284 |
| HistGradientBoostingRegressor | 500 轮, lr 0.05, 15 叶, l2=10 | 0.1294 |

目前是四个模型分支里最好的（0.1266），但和 MLP 的 0.1272 差距很小。

用法：
    python models/gradient_boosting/train.py                  # 两种实现、默认参数
    python models/gradient_boosting/train.py --model gbr --depth 3
    python models/gradient_boosting/train.py --model hist --leaves 15
    python models/gradient_boosting/train.py --smoke
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from house_prices import cv, data, tracking  # noqa: E402

EXPERIMENT_DIR = ROOT / "experiments" / "gradient_boosting"
SEED = 42


def gbr_config(depth: int, n_estimators: int = 600) -> dict:
    return dict(learning_rate=0.03, loss="huber", max_depth=depth,
                min_samples_leaf=5, n_estimators=n_estimators, random_state=SEED)


def hist_config(leaves: int, max_iter: int = 500) -> dict:
    return dict(early_stopping=False, l2_regularization=10, learning_rate=0.05,
                max_iter=max_iter, max_leaf_nodes=leaves, random_state=SEED)


def run_config(X, y, folds, name, constructor, params, log):
    for fold, (train_idx, valid_idx) in enumerate(folds, 1):
        model = constructor(**params)
        model.fit(X[train_idx], np.log(y[train_idx]))
        log.record(
            params=params, seed=SEED, num_epochs=0, fold=fold,
            train_log_rmse=cv.log_rmse(model.predict(X[train_idx]), y[train_idx], log_target=True),
            valid_log_rmse=cv.log_rmse(model.predict(X[valid_idx]), y[valid_idx], log_target=True),
            model=name,
        )
    best = log.summary()
    best = best[best.model == name].sort_values("valid_log_rmse").iloc[0]
    print(f"{name}  valid log-RMSE={best.valid_log_rmse:.4f}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="梯度提升树（对数目标）")
    parser.add_argument("--model", choices=["gbr", "hist", "both"], default="both")
    parser.add_argument("--depth", type=int, default=None, help="GBR 深度，默认 2 和 3 都跑")
    parser.add_argument("--leaves", type=int, default=None, help="HistGBR 叶子数，默认 7 和 15 都跑")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    X, y, _, _ = data.load_features()
    folds = cv.fold_list(len(y), args.k)

    plans = []
    if args.model in ("gbr", "both"):
        for depth in ([args.depth] if args.depth else [2, 3]):
            plans.append(("gradient_boosting_log", GradientBoostingRegressor,
                          gbr_config(depth, n_estimators=20 if args.smoke else 600)))
    if args.model in ("hist", "both"):
        for leaves in ([args.leaves] if args.leaves else [7, 15]):
            plans.append(("histogram_boosting_log", HistGradientBoostingRegressor,
                          hist_config(leaves, max_iter=20 if args.smoke else 500)))

    if args.smoke:
        folds = folds[:1]
        out_dir = EXPERIMENT_DIR / "smoke"
    else:
        out_dir = Path(args.out) if args.out else EXPERIMENT_DIR / "runs" / "default"

    log = tracking.ExperimentLog("gradient_boosting_log", out_dir, k=args.k)
    start = time.time()
    with threadpool_limits(limits=1):
        for name, constructor, params in plans:
            run_config(X, y, folds, name, constructor, params, log)

    summary = log.write()
    log.write_protocol({
        "model": "GradientBoostingRegressor / HistGradientBoostingRegressor",
        "target": "log(SalePrice)", "k": args.k,
        "configs": [dict(name=name, params=params) for name, _, params in plans],
        "n_rows": int(len(y)), "n_features": int(X.shape[1]),
        "split": "contiguous equal-size folds (same as notebook)",
        "preprocessing": "shared house_prices.data",
        "metric": "RMSE(log(pred), log(actual))",
        "threads": 1,
        "elapsed_seconds": round(time.time() - start, 1),
    })

    print()
    print(summary.sort_values("valid_log_rmse").to_string(index=False))
    print(f"results written to {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
