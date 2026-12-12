#!/usr/bin/env python
"""用当前模型分支的最优配置在全量训练集上重训，生成 Kaggle 提交文件。

用法（在任意 model/* 分支上）：
    python scripts/make_submission.py

输出：submissions/<模型目录>/submission.csv（1459 行，表头 Id,SalePrice）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from house_prices import data

ROOT = Path(__file__).resolve().parents[1]

# 各分支在 README 里报告的最优配置（本地五折 log-RMSE）
CONFIGS: dict[str, dict] = {
    "model/linear-regression": dict(
        dir="linear_regression",
        lr=0.3,
        weight_decay=0.03,
        batch_size=32,
        epochs=3000,
        log_target=False,
        score=0.1452,
    ),
    "model/ridge-regression": dict(
        dir="ridge_regression",
        alpha=10.0,
        solver="cholesky",
        log_target=True,
        score=0.1395,
    ),
    "model/mlp": dict(
        dir="mlp",
        hidden=64,
        lr=0.001,
        weight_decay=0.01,
        batch_size=64,
        epochs=100,
        score=0.1272,
    ),
    "model/gradient-boosting": dict(
        dir="gradient_boosting",
        kind="gbr",
        learning_rate=0.03,
        loss="huber",
        max_depth=3,
        min_samples_leaf=5,
        n_estimators=600,
        random_state=42,
        score=0.1266,
    ),
}


def predict_linear(config: dict, X, y, X_test) -> np.ndarray:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(1)
    torch.manual_seed(42)
    target = np.log(y) if config["log_target"] else y
    offset = float(target.mean()) if config["log_target"] else 0.0
    labels = torch.from_numpy((target - offset).reshape(-1, 1).astype(np.float32))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), labels),
        batch_size=config["batch_size"],
        shuffle=True,
    )
    net = nn.Linear(X.shape[1], 1)
    optimizer = torch.optim.Adam(
        net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    for _ in range(config["epochs"]):
        for features, batch_labels in loader:
            optimizer.zero_grad()
            nn.functional.mse_loss(net(features), batch_labels).backward()
            optimizer.step()
    with torch.no_grad():
        pred = net(torch.from_numpy(X_test)).numpy().ravel() + offset
    return np.exp(pred) if config["log_target"] else pred


def predict_ridge(config: dict, X, y, X_test) -> np.ndarray:
    from sklearn.linear_model import Ridge

    model = Ridge(alpha=config["alpha"], solver=config["solver"])
    model.fit(X, np.log(y) if config["log_target"] else y)
    pred = model.predict(X_test)
    return np.exp(pred) if config["log_target"] else pred


def predict_mlp(config: dict, X, y, X_test) -> np.ndarray:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(1)
    torch.manual_seed(42)
    target = np.log(y)
    offset = float(target.mean())
    labels = torch.from_numpy((target - offset).reshape(-1, 1).astype(np.float32))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), labels),
        batch_size=config["batch_size"],
        shuffle=True,
    )
    net = nn.Sequential(
        nn.Linear(X.shape[1], config["hidden"]),
        nn.ReLU(),
        nn.Linear(config["hidden"], 1),
    )
    optimizer = torch.optim.Adam(
        net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    for _ in range(config["epochs"]):
        for features, batch_labels in loader:
            optimizer.zero_grad()
            nn.functional.mse_loss(net(features), batch_labels).backward()
            optimizer.step()
    with torch.no_grad():
        pred = net(torch.from_numpy(X_test)).numpy().ravel() + offset
    return np.exp(pred)


def predict_gb(config: dict, X, y, X_test) -> np.ndarray:
    from sklearn.ensemble import GradientBoostingRegressor

    model = GradientBoostingRegressor(
        learning_rate=config["learning_rate"],
        loss=config["loss"],
        max_depth=config["max_depth"],
        min_samples_leaf=config["min_samples_leaf"],
        n_estimators=config["n_estimators"],
        random_state=config["random_state"],
    )
    model.fit(X, np.log(y))
    return np.exp(model.predict(X_test))


PREDICTORS = {
    "model/linear-regression": predict_linear,
    "model/ridge-regression": predict_ridge,
    "model/mlp": predict_mlp,
    "model/gradient-boosting": predict_gb,
}


def main() -> int:
    import subprocess

    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=ROOT, text=True
    ).strip()
    if branch not in CONFIGS:
        print(f"当前分支 {branch} 不是模型分支；请在 model/* 分支上运行。", file=sys.stderr)
        return 1

    config = CONFIGS[branch]
    X, y, X_test, _ = data.load_features()
    predictions = PREDICTORS[branch](config, X, y, X_test)
    prices = np.maximum(np.asarray(predictions, dtype=np.float64).ravel(), 1.0)

    ids = data.load_test_ids()
    if len(ids) != len(prices):
        raise ValueError(f"Id 数量 {len(ids)} 与预测数量 {len(prices)} 不一致")
    out = ROOT / "submissions" / config["dir"] / "submission.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Id": ids.astype(int), "SalePrice": prices}).to_csv(out, index=False)
    print(f"{branch}: 已写入 {out.relative_to(ROOT)}（{len(prices)} 行，"
          f" SalePrice {prices.min():.0f}~{prices.max():.0f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
