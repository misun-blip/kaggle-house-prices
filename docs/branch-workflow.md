# 分支工作流

本仓库按「一个模型一个分支」组织：`main` 只放共享底座，模型代码与实验结果跟着模型分支走。

## 分支命名

| 分支 | 用途 |
|---|---|
| `main` | 共享代码 `src/house_prices/`、数据、文档；**不放任何模型** |
| `model/<模型名>` | 一个模型一个分支，例如 `model/linear-regression`、`model/xgboost` |
| `model/<模型名>/<改动>` | 同一个模型的不同思路，例如 `model/mlp/dropout` |

目录名与分支名的对应关系（分支用连字符，目录用下划线）：

| 分支 | 模型代码 | 实验结果 | 提交文件 |
|---|---|---|---|
| `model/linear-regression` | `models/linear_regression/` | `experiments/linear_regression/` | `submissions/linear_regression/` |
| `model/mlp` | `models/mlp/` | `experiments/mlp/` | `submissions/mlp/` |

## 新建一个模型分支

```bash
git switch main
git switch -c model/xxx
mkdir -p models/xxx experiments/xxx submissions/xxx
```

然后：

1. 在 `models/xxx/train.py` 写模型。数据、切分、指标、记录都从共享模块导入：

   ```python
   from house_prices import cv, data, tracking

   X, y, X_test, names = data.load_features()
   folds = cv.fold_list(len(y), 5)
   ```

   `scripts` 之外不需要自己再写一份预处理，否则各分支分数不可比。

2. 结果只用 `ExperimentLog` 写盘，列名保持统一：

   ```python
   log = tracking.ExperimentLog("xxx", ROOT / "experiments" / "xxx")
   log.record(params=..., seed=..., num_epochs=..., fold=..., train_log_rmse=..., valid_log_rmse=...)
   log.write()
   ```

3. 提供 `--smoke` 快速自检（1 折、2 轮），确认代码能跑通；smoke 结果会被 `.gitignore` 忽略。
4. 在 `models/xxx/README.md` 写清模型假设、默认超参数、结果表。
5. 提交：

   ```bash
   git add models/xxx experiments/xxx
   git commit -m "model/xxx: 初始版本，五折验证 log-RMSE=..."
   ```

## 从 `main` 同步共享代码

共享代码只在 `main` 上改，模型分支定期合并：

```bash
git switch model/xxx
git merge main
```

如果模型分支上临时改过 `src/house_prices/`，把能复用的部分回写到 `main`，不要让各分支各存一份。

## 保持 `main` 干净

- 不要在 `main` 上提交模型代码、实验结果或提交文件。
- 只有新增共享能力（例如统一的早停工具）才改 `src/house_prices/`。
- `data/` 只在 `main` 维护；所有分支共享同一份原始数据。

## 提交信息约定

```
model/<名称>: <做了什么>
main: <共享底座改了什么>
docs: <文档改动>
```

正式实验前先提交代码，实验参数写进 `protocol.json`，保证结果和代码一一对应。
