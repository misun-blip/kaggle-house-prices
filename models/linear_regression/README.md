# 线性回归基线（model/linear-regression）

模型：`nn.Linear(330, 1)`，直接回归**原始房价**（SalePrice 美元尺度）。
训练损失是原始房价的 MSE，评估指标是 log 空间 RMSE，与教材 Notebook 一致。

数据加载、五折切分、指标和实验记录都来自 `main` 的 `src/house_prices/`，
本分支只放线性模型本身和它的实验结果。

## 已验证结果（本地五折交叉验证，k=5）

| 配置 | lr | weight_decay | batch_size | epochs | 验证 log-RMSE |
|---|---|---:|---:|---:|---:|
| 网格搜索最优 | 0.3 | 0.03 | 32 | 3000 | **0.1452** |
| 少轮数推荐 | 1 | 0.03 | 32 | 1000 | 0.1455 |
| 初始对照最优 | 1 | 0 | 64 | 1000 | 0.1465 |
| 对数目标变体 | 0.01 | 0.01 | 64 | 100 | 0.1562 |

- 第一行的 0.1452 在种子 7 / 42 / 2026 下一致，是这套网格里最稳的点。
- 原始教材配置是 lr=5、weight_decay=0、batch=64、100 轮，分数明显更差。
- 同一配置在 `k=10` 时约 0.1417，**折数不同不能直接比较**。

## 运行

```bash
source .venv/bin/activate

# 默认配置（网格搜索最优），五折
python models/linear_regression/train.py

# 指定一组参数，并记录多个轮数
python models/linear_regression/train.py --lr 1 --weight-decay 0.03 --batch-size 32 --epochs 100,300,1000,3000

# 对数目标变体
python models/linear_regression/train.py --log-target

# 快速自检：1 折 2 轮
python models/linear_regression/train.py --smoke
```

超参数搜索（lr / weight_decay / batch_size 网格，并行 Adam 实现）：

```bash
python models/linear_regression/sweep.py --verify   # 先校验并行实现与 torch.optim.Adam 一致
python models/linear_regression/sweep.py            # 全网格，耗时较长
python models/linear_regression/sweep.py --plot     # 重画对照曲线
python models/linear_regression/sweep.py --smoke    # 小网格自检
```

## 目录

| 路径 | 内容 |
|---|---|
| `models/linear_regression/train.py` | 单配置五折训练与记录 |
| `models/linear_regression/sweep.py` | lr / wd / batch 网格搜索（`ParallelAdam`） |
| `experiments/linear_regression/history/` | 迁移前的结果，只读参考 |
| `experiments/linear_regression/runs/<配置名>/` | `train.py` 新跑的结果 |
| `experiments/linear_regression/lr_wd_batch_sweep/` | `sweep.py` 新跑的网格结果 |
| `notebooks/kaggle-house-price.ipynb` | 教材 Notebook（线性模型 + 本数据集） |
| `submissions/linear_regression/submission.csv` | 教材 Notebook 生成的提交文件 |

`history/` 里分别是：`initial/`（初始对照与鲁棒性检查）、`fine/`（wd 细化）、
`lr_wd_batch_sweep/`（280 组网格 + PyTorch 复核 + 对照图）。

## 注意

- `submissions/linear_regression/submission.csv` 从教材目录原样迁移，**训练参数未随文件保存**，
  不能据此认定它来自最优配置。
- 预处理沿用教材：先合并训练/测试特征再标准化、独热编码。重复标准化会让验证误差恶化到 ~3.65。
- `ParallelAdam` 的权重衰减同时作用于权重和偏置，与 Notebook 一致；实现经 `--verify` 与
  `torch.optim.Adam` 逐步校验（`history/lr_wd_batch_sweep/pytorch_reference_check.json`）。
