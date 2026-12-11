# Kaggle 房价预测 · 多模型研究仓

[House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
的研究仓库。项目源自《动手学深度学习》教材的房价预测章节实验，现在拆成**「一个模型一个分支」**的结构：

- `main` 不含任何具体模型，只放所有模型共享的基础设施：数据加载与预处理、交叉验证切分、
  指标、实验记录工具、文档和原始数据。
- 每个模型占一个 `model/<名称>` 分支，模型代码、超参数、实验结果和提交文件都留在该分支上。

这样模型之间不会互相污染，各自演进；跨分支可比的前提是共享的预处理与评估口径。

## 指标定义

所有分支用同一套口径，否则分数不可比：

- **指标**：`RMSE(log(pred), log(actual))`。预测值和真实 `SalePrice` 都取自然对数后算均方根误差。
  越小越好；因为取了对数，它近似「相对误差」——0.1266 大致对应 12.7% 量级的相对偏差（小误差下）。
- **目标尺度不影响指标**：直接回归原始房价的模型（线性回归）先对预测取 log；
  直接回归 log 房价的模型（Ridge / MLP / 树模型）预测值本就在 log 尺度。预测值下限截断为 1，避免 log 非正数。
- **聚合方式**：先对每一折算一个 RMSE，再对 5 个折取算术平均（不是把所有折残差拼起来算）。
- **切分**：教材同款连续五折，按行顺序切成 5 段等长折，每折 292 行验证、1168 行训练；k 必须整除 1460。
- **预处理**：训练集 + 测试集特征合并后做标准化与独热编码（只用特征，不碰标签）。
- **性质**：这是本地交叉验证分数，用于调参与模型对比，**不是 Kaggle 榜单分数**。
  调参和评估用的是同一套折，所以偏乐观，跨模型差距 0.001 量级时不要当真。

## 分支一览

| 分支 | 模型 | 关键配置 | 验证 log-RMSE |
|---|---|---|---:|
| `main` | — | 共享底座，不含模型 | — |
| `model/linear-regression` | 线性回归 | `nn.Linear(330, 1)` 直接回归原始房价 | 0.1452 |
| `model/ridge-regression` | Ridge | 对数目标 + L2 正则，闭式解 | 0.1395 |
| `model/mlp` | 多层感知机 | 对数目标，单隐藏层 64 | 0.1272 |
| `model/gradient-boosting` | 梯度提升树 | 对数目标，GBR depth=3 | 0.1266 |

表中每个数字都用对应分支自己的 `train.py` 重跑过完整五折（seed 42），与迁移前的历史结果逐位一致。

## 共享基础设施 `src/house_prices/`

| 模块 | 作用 |
|---|---|
| `data.py` | 读取 `data/` 下的训练/测试 CSV，按教材顺序预处理成 330 维特征 |
| `cv.py` | 连续五折切分 `contiguous_folds()`，以及 `log_rmse()` 指标 |
| `tracking.py` | `ExperimentLog`：把逐折结果写成 `fold_scores.csv` / `results.csv` / `protocol.json` |

预处理顺序固定为：合并训练/测试特征 → 数值列标准化（用合并后的均值/标准差）→ 独热编码（`dummy_na=True`）。
**改动预处理会同时影响所有分支的分数可比性**，需要谨慎。

## 目录约定

| 路径 | 内容 | 出现在 |
|---|---|---|
| `src/house_prices/` | 共享代码 | `main` |
| `tests/` | 共享代码自检 | `main` |
| `data/` | 1460 行训练集、1459 行测试集（竞赛公开数据，仅用于复现） | `main`（所有分支共享） |
| `docs/` | 分支工作流、迁移记录 | `main` |
| `img/` | 文档插图 | `main` |
| `models/<模型>/` | 模型代码与说明 | 模型分支 |
| `experiments/<模型>/` | 实验结果 CSV / JSON | 模型分支 |
| `submissions/<模型>/` | 提交文件 | 模型分支 |

## 环境

项目自带虚拟环境（Python 3.10.22），依赖见 `requirements.txt`：

```bash
source .venv/bin/activate
python -c "import torch, pandas, sklearn; print(torch.__version__, pandas.__version__, sklearn.__version__)"
# 2.14.1 2.0.3 1.3.2
```

在别的机器重建：用 Python 3.10 建虚拟环境后 `pip install -r requirements.txt`。
Notebook 额外依赖 `d2l==0.17.6`。

## 自检

```bash
source .venv/bin/activate
python -m unittest discover tests -v
```

默认校验特征形状（1460×330）、折划分边界与指标定义，几秒跑完。

## 用某个模型

```bash
git switch model/linear-regression      # 切到线性回归分支
python models/linear_regression/train.py --help
```

每个模型的 `train.py` 都支持 `--smoke`（1 折、少量轮数）做快速自检，
smoke 结果写到被忽略的 `smoke/` 目录——**它只用来验证代码能跑，不代表模型分数**。

## 新增一个模型分支

见 `docs/branch-workflow.md`。要点：从 `main` 开 `model/<名称>` 分支，模型代码放 `models/<名称>/`，
结果用 `ExperimentLog` 写到 `experiments/<名称>/`，列名保持一致。

## 远端

公开仓库：[misun-blip/kaggle-house-prices](https://github.com/misun-blip/kaggle-house-prices)
（远端名 `origin`，SSH 方式；`main` 与四个 `model/*` 分支都在远端）。

```bash
git clone git@github.com:misun-blip/kaggle-house-prices.git
cd kaggle-house-prices
git branch -a
```

## 背景

竞赛入口：[House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)。
公开高分参考：[Nanashi 的前 1% 方案](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/discussion/83751)
（报告使用多模型融合与特征工程，历史榜单 0.10649）。
