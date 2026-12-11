# 多层感知机（model/mlp）

`Linear(330, hidden) -> ReLU -> Linear(hidden, 1)`，训练目标是 `log(SalePrice)`，
Adam 更新，评估仍用 log 空间 RMSE。共享预处理与五折切分来自 `main`。

## 已验证结果（本地五折，k=5）

| hidden | lr | weight_decay | epochs | 验证 log-RMSE |
|---:|---:|---:|---:|---:|
| 64 | 0.001 | 0.01 | 100 | **0.1272** |
| 64 | 0.001 | 0.01 | 300 | 0.1299 |
| 32 | 0.001 | 0.001 | 100 | 0.1357 |
| 32 | 0.001 | 0.001 | 300 | 0.1379 |

比线性回归（0.1452）和 Ridge（0.1395）都好，但明显对轮数敏感：100 轮后开始过拟合。

## 运行

```bash
source .venv/bin/activate
python models/mlp/train.py                                   # hidden=64，记录 100/300 轮
python models/mlp/train.py --hidden 32 --weight-decay 0.001
python models/mlp/train.py --epochs 50,100,300,600
python models/mlp/train.py --smoke                           # 1 折 2 轮自检
```

结果写到 `experiments/mlp/runs/<配置名>/`，迁移前的结果在 `experiments/mlp/history/initial/`。

## 可以接着试的方向

- 早停：用验证折决定轮数，而不是提前固定 100 轮。
- 加 dropout / 权重初始化调整。
- 输入特征做目标编码或对数变换，可能比加宽隐藏层更有效。
