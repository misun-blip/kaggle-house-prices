"""实验记录：把逐折结果写成统一格式，方便跨模型分支比较。

每个模型分支把自己的结果写到 experiments/<模型>/：

    fold_scores.csv  每折一行
    results.csv      按 (model, params, seed, num_epochs, k) 聚合后的均值/标准差
    protocol.json    这次实验的协议说明

列名固定，历史结果（迁移前 experiments/house_prices/ 下的 CSV）与新结果可以直接拼接。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FOLD_COLUMNS = [
    "model", "params", "seed", "num_epochs", "fold", "k",
    "train_log_rmse", "valid_log_rmse",
]
SUMMARY_COLUMNS = [
    "model", "params", "seed", "num_epochs", "k",
    "train_log_rmse", "valid_log_rmse", "fold_std", "folds_done",
]


class ExperimentLog:
    """收集逐折结果，并写出 fold_scores.csv / results.csv / protocol.json。"""

    def __init__(self, model: str, out_dir: str | Path, k: int = 5) -> None:
        self.model = model
        self.out_dir = Path(out_dir)
        self.k = k
        self.rows: list[dict] = []

    def record(
        self,
        *,
        params: dict,
        seed: int,
        num_epochs: int,
        fold: int,
        train_log_rmse: float,
        valid_log_rmse: float,
        model: str | None = None,
        k: int | None = None,
    ) -> None:
        self.rows.append({
            "model": model or self.model,
            "params": json.dumps(params, sort_keys=True),
            "seed": int(seed),
            "num_epochs": int(num_epochs),
            "fold": int(fold),
            "k": int(k or self.k),
            "train_log_rmse": float(train_log_rmse),
            "valid_log_rmse": float(valid_log_rmse),
        })

    @property
    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=FOLD_COLUMNS)

    def summary(self) -> pd.DataFrame:
        frame = self.frame
        if frame.empty:
            return pd.DataFrame(columns=SUMMARY_COLUMNS)
        return frame.groupby(
            ["model", "params", "seed", "num_epochs", "k"], dropna=False, as_index=False
        ).agg(
            train_log_rmse=("train_log_rmse", "mean"),
            valid_log_rmse=("valid_log_rmse", "mean"),
            fold_std=("valid_log_rmse", lambda values: float(np.std(values))),
            folds_done=("fold", "count"),
        )

    def write(self, out_dir: str | Path | None = None) -> pd.DataFrame:
        directory = Path(out_dir) if out_dir is not None else self.out_dir
        directory.mkdir(parents=True, exist_ok=True)
        self.frame.to_csv(directory / "fold_scores.csv", index=False)
        summary = self.summary()
        summary.to_csv(directory / "results.csv", index=False)
        return summary

    def write_protocol(self, metadata: dict, out_dir: str | Path | None = None) -> None:
        directory = Path(out_dir) if out_dir is not None else self.out_dir
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "protocol.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
