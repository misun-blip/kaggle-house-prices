"""交叉验证切分与评估指标。

切分方式与教材 Notebook 的 get_k_fold_data 完全一致：按行顺序切成 k 段等长的
连续折，第 i 折做验证、其余做训练。k 必须整除样本数（1460 = 5 x 292）。
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

DEFAULT_FOLDS = 5


def contiguous_folds(n: int, k: int = DEFAULT_FOLDS) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """依次产出 (训练索引, 验证索引)。"""
    if k < 2:
        raise ValueError(f"折数必须 >= 2，收到 {k}")
    if n % k:
        raise ValueError(f"样本数 {n} 不能被折数 {k} 整除")
    indices = np.arange(n)
    for valid in np.split(indices, k):
        yield np.setdiff1d(indices, valid), valid


def fold_list(n: int, k: int = DEFAULT_FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    """contiguous_folds 的列表版本，方便反复使用。"""
    return list(contiguous_folds(n, k))


def log_rmse(prediction: np.ndarray, labels: np.ndarray, log_target: bool = False) -> float:
    """log 空间 RMSE：RMSE(log(pred), log(actual))。

    log_target=True 表示 prediction 已经是 log 尺度（模型直接预测 log 房价）。
    与教材一致，预测值下限截断到 1，避免 log 非正数。
    """
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    if prediction.shape != labels.shape:
        raise ValueError(f"预测与标签长度不一致：{prediction.shape} vs {labels.shape}")
    log_prediction = prediction if log_target else np.log(np.maximum(prediction, 1.0))
    return float(np.sqrt(np.mean((log_prediction - np.log(labels)) ** 2)))
