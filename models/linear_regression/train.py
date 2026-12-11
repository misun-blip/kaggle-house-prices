"""线性回归基线：nn.Linear(330, 1) 直接回归原始房价（SalePrice 美元尺度）。

训练损失是原始房价的 MSE，评估指标是 log 空间 RMSE，与教材 Notebook 一致。
本地五折交叉验证（k=5）的历史结果（完整数据在 experiments/linear_regression/history/）：

| 配置 | lr | weight_decay | batch_size | epochs | 验证 log-RMSE |
|---|---|---:|---:|---:|---:|
| 网格搜索最优 | 0.3 | 0.03 | 32 | 3000 | 0.1452 |
| 少轮数推荐 | 1 | 0.03 | 32 | 1000 | 0.1455 |
| 初始对照最优 | 1 | 0 | 64 | 1000 | 0.1465 |
| 对数目标变体 | 0.01 | 0.01 | 64 | 100 | 0.1562 |

用法：
    python models/linear_regression/train.py                  # 默认取网格搜索最优配置
    python models/linear_regression/train.py --lr 1 --weight-decay 0.03 --batch-size 32 --epochs 1000
    python models/linear_regression/train.py --epochs 100,300,1000,3000   # 记录多个轮数
    python models/linear_regression/train.py --log-target     # 对数目标变体
    python models/linear_regression/train.py --smoke          # 1 折 2 轮自检
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from house_prices import cv, data, tracking  # noqa: E402

EXPERIMENT_DIR = ROOT / "experiments" / "linear_regression"
DEFAULT_CHECKPOINTS = [3000]


def build_net(n_features: int) -> nn.Module:
    """原始线性模型：330 维特征直接映射到 1 个输出。"""
    return nn.Linear(n_features, 1)


def train_fold(X, y, train_idx, valid_idx, *, config, seed, fold, log):
    """训练一折，在指定轮数处记录训练/验证 log-RMSE。"""
    torch.manual_seed(seed + fold)
    xtr = torch.from_numpy(X[train_idx])
    xva = torch.from_numpy(X[valid_idx])
    target = np.log(y[train_idx]) if config["log_target"] else y[train_idx]
    offset = float(target.mean()) if config["log_target"] else 0.0
    ytr = torch.from_numpy((target - offset).reshape(-1, 1).astype(np.float32))

    net = build_net(X.shape[1])
    optimizer = torch.optim.Adam(
        net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    loader = DataLoader(
        TensorDataset(xtr, ytr), batch_size=config["batch_size"], shuffle=True
    )

    model_name = "linear_log_adam" if config["log_target"] else "linear_raw_adam"
    params = {
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
        "batch_size": config["batch_size"],
    }
    checkpoints = sorted(set(config["checkpoints"]))
    scores = {}
    for epoch in range(1, checkpoints[-1] + 1):
        for features, labels in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(net(features), labels)
            loss.backward()
            optimizer.step()
        if epoch in checkpoints:
            with torch.no_grad():
                train_pred = net(xtr).numpy().ravel() + offset
                valid_pred = net(xva).numpy().ravel() + offset
            train_score = cv.log_rmse(train_pred, y[train_idx], config["log_target"])
            valid_score = cv.log_rmse(valid_pred, y[valid_idx], config["log_target"])
            log.record(
                params=params, seed=seed, num_epochs=epoch, fold=fold,
                train_log_rmse=train_score, valid_log_rmse=valid_score, model=model_name,
            )
            scores[epoch] = valid_score
    return scores


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="线性回归基线（原始房价目标）")
    parser.add_argument("--lr", type=float, default=0.3, help="Adam 学习率")
    parser.add_argument("--weight-decay", type=float, default=0.03, help="Adam 权重衰减（同时作用于偏置）")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=str, default="3000",
                        help="记录结果的轮数，逗号分隔；最大值即训练总轮数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=5, help="折数，需整除 1460")
    parser.add_argument("--log-target", action="store_true", help="改为对 log(SalePrice) 回归")
    parser.add_argument("--out", type=str, default=None, help="结果目录，默认 experiments/linear_regression/runs/<配置名>")
    parser.add_argument("--smoke", action="store_true", help="1 折 2 轮的快速自检")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    checkpoints = [int(value) for value in args.epochs.split(",") if value.strip()]
    config = dict(lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
                  checkpoints=checkpoints, log_target=args.log_target)
    if args.smoke:
        config["checkpoints"] = [2]
        out_dir = EXPERIMENT_DIR / "smoke"
        folds = 1
    else:
        slug = f"lr{args.lr:g}_wd{args.weight_decay:g}_bs{args.batch_size}_ep{max(checkpoints)}_seed{args.seed}"
        if args.log_target:
            slug += "_log"
        out_dir = Path(args.out) if args.out else EXPERIMENT_DIR / "runs" / slug
        folds = args.k

    X, y, _, names = data.load_features()
    fold_pairs = cv.fold_list(len(y), args.k)[:folds]
    log = tracking.ExperimentLog(
        "linear_log_adam" if args.log_target else "linear_raw_adam", out_dir, k=args.k
    )

    start = time.time()
    for fold, (train_idx, valid_idx) in enumerate(fold_pairs, 1):
        scores = train_fold(X, y, train_idx, valid_idx,
                            config=config, seed=args.seed, fold=fold, log=log)
        best_epoch = min(scores, key=scores.get)
        print(f"fold {fold}/{len(fold_pairs)}  best epoch={best_epoch}  "
              f"valid log-RMSE={scores[best_epoch]:.4f}", flush=True)

    summary = log.write()
    log.write_protocol({
        "model": "linear regression on raw SalePrice, nn.Linear(330, 1)",
        "config": {key: value for key, value in config.items()},
        "seed": args.seed, "k": args.k,
        "n_rows": int(len(y)), "n_features": int(X.shape[1]),
        "split": "contiguous equal-size folds (same as notebook)",
        "preprocessing": "shared house_prices.data: train+test feature scaling then one-hot",
        "metric": "RMSE(log(pred), log(actual))",
        "target_labels": "training CSV only",
        "torch": torch.__version__, "numpy": np.__version__,
        "elapsed_seconds": round(time.time() - start, 1),
        "limitations": "CV used for tuning and epoch selection; no nested CV or Kaggle score",
    })

    best = summary.sort_values("valid_log_rmse").iloc[0]
    print(f"\n{summary.sort_values('valid_log_rmse').head(8).to_string(index=False)}")
    print(f"\nbest: epochs={int(best.num_epochs)}  valid log-RMSE={best.valid_log_rmse:.4f}")
    print(f"results written to {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
