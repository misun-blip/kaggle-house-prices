"""House Prices 研究的共享基础设施（不包含任何具体模型）。

模块划分：
    data      读取 data/ 下的 CSV，按教材 Notebook 的顺序预处理成特征矩阵
    cv        教材同款连续五折切分与 log-RMSE 指标
    tracking  把逐折结果写成统一的 CSV，便于跨模型分支比较

模型代码放在各自的 model/<名称> 分支上，通过 import house_prices 复用这里的能力。
"""

from . import cv, data, tracking

__all__ = ["cv", "data", "tracking"]
__version__ = "0.1.0"
