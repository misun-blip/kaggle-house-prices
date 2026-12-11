"""House Prices 数据加载与预处理（与教材 Notebook 保持一致）。

预处理顺序（顺序本身会影响结果，不要随意调整）：

1. 取出训练集与测试集的特征列并纵向合并（只用特征，测试集标签不存在）；
2. 对数值列用合并后的均值/标准差标准化，缺失值填 0；
3. 用 pandas 的 get_dummies(dummy_na=True) 独热编码，得到 330 维特征。

注意：标准化使用的是训练集 + 测试集特征的统计量，与教材 Notebook 一致；
这不是严格独立的预处理方式，跨模型比较时应沿用同一套，否则分数不可比。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
TRAIN_CSV = "kaggle_house_pred_train.csv"
TEST_CSV = "kaggle_house_pred_test.csv"
ID_COLUMN = "Id"
TARGET_COLUMN = "SalePrice"


def load_frames(data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取训练集与测试集原始 DataFrame。"""
    directory = Path(data_dir) if data_dir is not None else DATA_DIR
    train = pd.read_csv(directory / TRAIN_CSV)
    test = pd.read_csv(directory / TEST_CSV)
    return train, test


def build_design_matrix(
    train: pd.DataFrame,
    test: pd.DataFrame,
    dtype: type = np.float32,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """把原始 DataFrame 转成 (X_train, X_test, feature_names)。

    列位置沿用 Notebook：训练集第 1 列是 Id、最后一列是 SalePrice，测试集第 1 列是 Id。
    """
    train_features = train.iloc[:, 1:-1]
    test_features = test.iloc[:, 1:]
    if list(train_features.columns) != list(test_features.columns):
        raise ValueError("训练集与测试集的特征列不一致，无法合并预处理")

    features = pd.concat((train_features, test_features))
    numeric = features.select_dtypes(include=np.number).columns
    features[numeric] = features[numeric].apply(
        lambda column: (column - column.mean()) / column.std()
    ).fillna(0)
    features = pd.get_dummies(features, dummy_na=True, dtype=float)

    split = len(train)
    X_train = features.iloc[:split].to_numpy(dtype=dtype)
    X_test = features.iloc[split:].to_numpy(dtype=dtype)
    return X_train, X_test, [str(name) for name in features.columns]


def load_features(
    data_dir: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """一次拿到 (X_train, y_train, X_test, feature_names)。"""
    train, test = load_frames(data_dir)
    X_train, X_test, names = build_design_matrix(train, test)
    y_train = train[TARGET_COLUMN].to_numpy(dtype=np.float32)
    return X_train, y_train, X_test, names


def load_test_ids(data_dir: str | Path | None = None) -> np.ndarray:
    """测试集 Id 列，生成提交文件时用。"""
    _, test = load_frames(data_dir)
    return test[ID_COLUMN].to_numpy()
