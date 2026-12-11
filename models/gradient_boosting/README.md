# 梯度提升树（model/gradient-boosting）

两种 sklearn 实现，训练目标都是 `log(SalePrice)`：

- `GradientBoostingRegressor`：600 棵、lr 0.03、huber 损失
- `HistGradientBoostingRegressor`：500 轮、lr 0.05、l2 正则 10

共享预处理与五折切分来自 `main` 的 `src/house_prices/`。

## 已验证结果（本地五折，k=5）

| 实现 | 关键参数 | 验证 log-RMSE |
|---|---|---:|
| GBR | 600 棵, lr 0.03, depth 3, huber | **0.1266** |
| GBR | 600 棵, lr 0.03, depth 2, huber | 0.1276 |
| HistGBR | 500 轮, lr 0.05, 7 叶, l2=10 | 0.1284 |
| HistGBR | 500 轮, lr 0.05, 15 叶, l2=10 | 0.1294 |

四个模型分支里目前最好，但与 MLP（0.1272）只差 0.0006，属于同一量级，
不要据此认定树模型更强；种子、折划分变动都可能翻转这个差距。

## 运行

```bash
source .venv/bin/activate
python models/gradient_boosting/train.py                    # 两种实现、各自两组默认参数
python models/gradient_boosting/train.py --model gbr --depth 3
python models/gradient_boosting/train.py --model hist --leaves 15
python models/gradient_boosting/train.py --smoke            # 1 折、20 棵树的自检
```

结果写到 `experiments/gradient_boosting/runs/<名字>/`，
迁移前的结果在 `experiments/gradient_boosting/history/initial/`。

## 可以接着试的方向

- 早停（`early_stopping=True` + 验证集）而不是固定棵树。
- 目标编码（target encoding）处理高基类别特征，可能比独热更省维度。
- 与线性/MLP 做简单平均或 stacking，通常比单模型再涨一点。
