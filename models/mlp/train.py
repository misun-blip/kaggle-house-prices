"""多层感知机：330 -> hidden -> ReLU -> 1，训练目标是 log(SalePrice)。

本地五折（k=5）历史最优（experiments/mlp/history/）：

| hidden | lr | weight_decay | epochs | 验证 log-RMSE |
|---:|---:|---:|---:|---:|
| 64 | 0.001 | 0.01 | 100 | 0.1272 |
| 64 | 0.001 | 0.01 | 300 | 0.1299 |
| 32 | 0.001 | 0.001 | 100 | 0.1357 |

轮数越多不一定越好：100 轮之后开始过拟合。

用法：
    python models/mlp/train.py                          # hidden=64，记录 100/300 轮
    python models/mlp/train.py --hidden 32 --weight-decay 0.001
    python models/mlp/train.py --epochs 50,100,300,600
    python models/mlp/train.py --smoke
"""

from __future__ import annotations

import argparse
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

EXPERIMENT_DIR = ROOT / "experiments" / "mlp"


def build_net(n_features: int, hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, 1))


def train_fold(X, y, train_idx, valid_idx, *, config, seed, fold, log):
    torch.manual_seed(seed + fold)
    xtr, xva = torch.from_numpy(X[train_idx]), torch.from_numpy(X[valid_idx])
    target = np.log(y[train_idx])
    offset = float(target.mean())
    ytr = torch.from_numpy((target - offset).reshape(-1, 1).astype(np.float32))

    net = build_net(X.shape[1], config["hidden"])
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=config["batch_size"], shuffle=True)

    params = {"batch_size": config["batch_size"], "hidden": config["hidden"],
              "lr": config["lr"], "weight_decay": config["weight_decay"]}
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
            train_score = cv.log_rmse(train_pred, y[train_idx], log_target=True)
            valid_score = cv.log_rmse(valid_pred, y[valid_idx], log_target=True)
            log.record(params=params, seed=seed, num_epochs=epoch, fold=fold,
                       train_log_rmse=train_score, valid_log_rmse=valid_score)
            scores[epoch] = valid_score
    return scores


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MLP（对数目标）")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", default="100,300", help="记录结果的轮数，逗号分隔")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    checkpoints = [int(value) for value in args.epochs.split(",") if value.strip()]
    config = dict(hidden=args.hidden, lr=args.lr, weight_decay=args.weight_decay,
                  batch_size=args.batch_size, checkpoints=checkpoints)
    if args.smoke:
        config["checkpoints"] = [2]
        out_dir = EXPERIMENT_DIR / "smoke"
        folds = 1
    else:
        slug = f"h{args.hidden}_lr{args.lr:g}_wd{args.weight_decay:g}_ep{max(checkpoints)}"
        out_dir = Path(args.out) if args.out else EXPERIMENT_DIR / "runs" / slug
        folds = args.k

    X, y, _, _ = data.load_features()
    fold_pairs = cv.fold_list(len(y), args.k)[:folds]
    log = tracking.ExperimentLog("mlp_log", out_dir, k=args.k)
    start = time.time()
    for fold, (train_idx, valid_idx) in enumerate(fold_pairs, 1):
        scores = train_fold(X, y, train_idx, valid_idx, config=config,
                            seed=args.seed, fold=fold, log=log)
        best_epoch = min(scores, key=scores.get)
        print(f"fold {fold}/{len(fold_pairs)}  best epoch={best_epoch}  "
              f"valid log-RMSE={scores[best_epoch]:.4f}", flush=True)

    summary = log.write()
    log.write_protocol({
        "model": "MLP 330 -> hidden -> ReLU -> 1",
        "target": "log(SalePrice)", "config": config,
        "seed": args.seed, "k": args.k,
        "n_rows": int(len(y)), "n_features": int(X.shape[1]),
        "split": "contiguous equal-size folds (same as notebook)",
        "preprocessing": "shared house_prices.data",
        "metric": "RMSE(log(pred), log(actual))",
        "torch": torch.__version__,
        "elapsed_seconds": round(time.time() - start, 1),
    })

    print()
    print(summary.sort_values("valid_log_rmse").head(8).to_string(index=False))
    print(f"results written to {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
