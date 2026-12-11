# Ridge 回归（model/ridge-regression）

sklearn 的 `Ridge`（`solver="cholesky"`）在 330 维特征上做线性回归，闭式解、无迭代。
共享的预处理与五折切分来自 `main` 的 `src/house_prices/`。

## 已验证结果（本地五折，k=5）

| 目标 | alpha | 验证 log-RMSE |
|---|---:|---:|
| `log(SalePrice)` | 10 | **0.1395** |
| `log(SalePrice)` | 100 | 0.1414 |
| 原始 `SalePrice` | 100 | 0.1455 |
| 原始 `SalePrice` | 1000 | 0.1505 |

同一个模型换目标函数，分数差 0.006 左右；对数目标占优。

## 运行

```bash
source .venv/bin/activate
python models/ridge_regression/train.py                      # 对数目标，扫 1/10/100/1000
python models/ridge_regression/train.py --alphas 1,3,10,30
python models/ridge_regression/train.py --target raw --alphas 100
python models/ridge_regression/train.py --smoke              # 1 折 1 个 alpha 自检
```

结果写到 `experiments/ridge_regression/runs/<目标>_k<折数>/`，
迁移前的历史结果在 `experiments/ridge_regression/history/initial/`。

## 备注

- Ridge 没有超参数搜索的随机性，跑一次就够；`num_epochs` 记为 0，表示不是迭代训练。
- 想进一步压低误差，可以试按折拟合预处理，或加入特征工程，这部分属于新分支的活。
