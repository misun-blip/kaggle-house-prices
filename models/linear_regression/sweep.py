"""Sweep the original raw-price linear model's lr, weight decay and batch size.

Run from the repository root with the project virtualenv:
    python models/linear_regression/sweep.py
Independent linear models are batched for speed. The Adam update is checked
against torch.optim.Adam before the experiment; weight decay includes the bias,
matching the notebook. All settings use the same initialization and minibatches
within a fold/batch-size pair. No target transformation or model change.
"""

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from house_prices import data as shared_data  # noqa: E402

OUT = ROOT / 'experiments/linear_regression/lr_wd_batch_sweep'
LRS = [0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, 5]
WDS = [0, 0.0001, 0.001, 0.01, 0.03, 0.1, 0.3]
BATCHES = [16, 32, 64, 128, 256]
CHECKPOINTS = [100, 300, 1000, 3000]


class ParallelAdam:
    def __init__(self, weight, bias, lrs, wds):
        self.weight = weight.clone()
        self.bias = bias.clone()
        self.lr = torch.as_tensor(lrs, dtype=weight.dtype)
        self.wd = torch.as_tensor(wds, dtype=weight.dtype)
        self.mw, self.vw = torch.zeros_like(weight), torch.zeros_like(weight)
        self.mb, self.vb = torch.zeros_like(bias), torch.zeros_like(bias)
        self.step_number = 0

    def step(self, X, y):
        error = X @ self.weight.T + self.bias - y[:, None]
        gw = (2 / len(y)) * error.T @ X + self.wd[:, None] * self.weight
        gb = 2 * error.mean(0) + self.wd * self.bias
        self.step_number += 1
        for parameter, gradient, moment, variance, lr in (
                (self.weight, gw, self.mw, self.vw, self.lr[:, None]),
                (self.bias, gb, self.mb, self.vb, self.lr)):
            moment.lerp_(gradient, 0.1)
            variance.mul_(0.999).addcmul_(gradient, gradient, value=0.001)
            denominator = variance.sqrt() / math.sqrt(1 - 0.999 ** self.step_number)
            denominator.add_(1e-8)
            parameter.sub_((lr / (1 - 0.9 ** self.step_number)) * moment / denominator)

    def predict(self, X):
        return X @ self.weight.T + self.bias


def verify_adam():
    torch.manual_seed(123)
    configs = [(0.001, 0), (0.1, 0.01), (1, 0.1), (5, 0.3)]
    nets = [nn.Linear(7, 1) for _ in configs]
    weights = torch.stack([net.weight.detach().ravel() for net in nets])
    biases = torch.stack([net.bias.detach().squeeze() for net in nets])
    parallel = ParallelAdam(weights, biases, *zip(*configs))
    optimizers = [torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
                  for net, (lr, wd) in zip(nets, configs)]
    for step in range(100):
        X, y = torch.randn(17, 7), torch.randn(17) * 80000 + 180000
        parallel.step(X, y)
        for net, optimizer in zip(nets, optimizers):
            optimizer.zero_grad()
            nn.functional.mse_loss(net(X).ravel(), y).backward()
            optimizer.step()
        reference_w = torch.stack([net.weight.detach().ravel() for net in nets])
        reference_b = torch.stack([net.bias.detach().squeeze() for net in nets])
        torch.testing.assert_close(parallel.weight, reference_w, rtol=2e-5, atol=2e-4)
        torch.testing.assert_close(parallel.bias, reference_b, rtol=2e-5, atol=2e-4)
    print('Parallel Adam matches torch.optim.Adam for all four reference settings.', flush=True)


def load_data():
    """特征来自共享模块，保证与其它分支同源可比。"""
    features, target, _, _ = shared_data.load_features()
    return torch.from_numpy(features), torch.from_numpy(target)


def log_rmse(prediction, labels):
    return (torch.log(prediction.clamp_min(1)) - torch.log(labels[:, None])).square().mean(0).sqrt().numpy()


def save(records):
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / 'fold_scores.csv', index=False)
    summary = frame.groupby(['seed', 'lr', 'weight_decay', 'batch_size', 'num_epochs'],
                            as_index=False).agg(
        train_log_rmse=('train_log_rmse', 'mean'),
        valid_log_rmse=('valid_log_rmse', 'mean'),
        fold_std=('valid_log_rmse', lambda x: float(np.std(x))),
        folds_done=('fold', 'count'))
    summary.to_csv(OUT / 'results.csv', index=False)
    complete = summary[summary.folds_done == 5].sort_values('valid_log_rmse')
    if len(complete):
        complete.groupby(['seed', 'lr', 'weight_decay', 'batch_size'], sort=False).head(1).to_csv(
            OUT / 'best_epoch_per_setting.csv', index=False)
        complete.groupby(['seed', 'lr'], sort=False).head(1).to_csv(OUT / 'best_per_lr.csv', index=False)
    return complete


def run_batch(X, y, batch, configs, checkpoints, records, seed=42):
    learning_rates, decays = zip(*configs)
    for fold, valid_indices in enumerate(np.split(np.arange(len(y)), 5), 1):
        train_indices = np.setdiff1d(np.arange(len(y)), valid_indices)
        xtr, xva, ytr, yva = X[train_indices], X[valid_indices], y[train_indices], y[valid_indices]
        torch.manual_seed(seed + fold)
        initial = nn.Linear(X.shape[1], 1)
        weight = initial.weight.detach().expand(len(configs), -1)
        bias = initial.bias.detach().expand(len(configs))
        model = ParallelAdam(weight, bias, learning_rates, decays)
        generator = torch.Generator().manual_seed(seed * 1000 + fold)
        for epoch in range(1, max(checkpoints) + 1):
            order = torch.randperm(len(ytr), generator=generator)
            for indices in order.split(batch):
                model.step(xtr[indices], ytr[indices])
            if epoch in checkpoints:
                train_scores = log_rmse(model.predict(xtr), ytr)
                valid_scores = log_rmse(model.predict(xva), yva)
                for (lr, wd), train_score, valid_score in zip(configs, train_scores, valid_scores):
                    records.append(dict(seed=seed, lr=lr, weight_decay=wd, batch_size=batch,
                                        num_epochs=epoch, fold=fold,
                                        train_log_rmse=float(train_score), valid_log_rmse=float(valid_score)))
        complete = save(records)
        print(f'batch={batch}, seed={seed}, fold={fold}/5 complete', flush=True)
    selected = complete[(complete.batch_size == batch) & (complete.seed == seed)]
    print(selected.head(4).to_string(index=False), flush=True)


def confirm_best(X, y, best, records):
    """Recheck initialization and minibatch-order stability with new seeds."""
    for seed in (7, 2026):
        configs = list(dict.fromkeys([(float(best.lr), float(best.weight_decay)), (1.0, 0.0)]))
        batches = {int(best.batch_size), 64}
        for batch in sorted(batches):
            run_batch(X, y, batch, configs, [1000, max(1000, int(best.num_epochs))], records, seed)


def confirm_with_pytorch(X, y, best, records):
    """Check a whole selected training run with ordinary torch.optim.Adam."""
    valid = np.arange(len(y) // 5)
    train = np.arange(len(y) // 5, len(y))
    torch.manual_seed(43)
    net = nn.Linear(X.shape[1], 1)
    optimizer = torch.optim.Adam(net.parameters(), lr=float(best.lr),
                                 weight_decay=float(best.weight_decay))
    generator = torch.Generator().manual_seed(42001)
    for epoch in range(int(best.num_epochs)):
        order = torch.randperm(len(train), generator=generator)
        for indices in order.split(int(best.batch_size)):
            idx = train[indices.numpy()]
            optimizer.zero_grad()
            nn.functional.mse_loss(net(X[idx]).ravel(), y[idx]).backward()
            optimizer.step()
    with torch.no_grad():
        actual = float(log_rmse(net(X[valid]), y[valid])[0])
    reference = next(row['valid_log_rmse'] for row in records
                     if row['seed'] == 42 and row['fold'] == 1
                     and row['lr'] == best.lr and row['weight_decay'] == best.weight_decay
                     and row['batch_size'] == best.batch_size and row['num_epochs'] == best.num_epochs)
    result = dict(torch_adam_valid_log_rmse=actual, parallel_adam_valid_log_rmse=reference,
                  absolute_difference=abs(actual - reference), fold=1,
                  lr=float(best.lr), weight_decay=float(best.weight_decay),
                  batch_size=int(best.batch_size), num_epochs=int(best.num_epochs),
                  weight_abs_median=float(net.weight.detach().abs().median()),
                  weight_abs_max=float(net.weight.detach().abs().max()),
                  bias=float(net.bias.detach()[0]))
    if abs(actual - reference) > 0.001:
        raise AssertionError(f'Long-run Adam comparison failed: {result}')
    (OUT / 'pytorch_reference_check.json').write_text(json.dumps(result, indent=2))
    print('Ordinary torch.optim.Adam long-run check:', result, flush=True)


def plot_results():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame = pd.read_csv(OUT / 'results.csv')
    frame = frame[(frame.seed == 42) & (frame.folds_done == 5)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    selections = [
        ('lr', frame[(frame.batch_size == 64) & (frame.weight_decay == 0)],
         'Learning rate (batch=64, wd=0)'),
        ('weight_decay', frame[(frame.batch_size == 64) & (frame.lr == 1)],
         'Weight decay (lr=1, batch=64)'),
        ('batch_size', frame[(frame.weight_decay == 0) & (frame.lr == 1)],
         'Batch size (lr=1, wd=0)'),
    ]
    for ax, (column, data, title) in zip(axes, selections):
        epochs_to_plot = [1000, 3000] if column == 'weight_decay' else CHECKPOINTS
        for epochs in epochs_to_plot:
            line = data[data.num_epochs == epochs].sort_values(column)
            ax.plot(line[column], line.valid_log_rmse, marker='o', markersize=3,
                    label=f'{epochs} epochs')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(column)
        ax.set_ylabel('Mean 5-fold validation log-RMSE (lower is better)')
        if column == 'weight_decay':
            ax.set_xscale('symlog', linthresh=0.0001)
            ax.set_xlim(0, max(WDS) * 1.1)
        else:
            ax.set_yscale('log')
            ax.set_xscale('log')
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(OUT / 'comparison.png', dpi=180)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    verify_adam()
    X, y = load_data()
    protocol = dict(model='330-feature linear regression, raw dollar target',
                    training_loss='mean squared error on raw SalePrice',
                    optimizer='Adam betas=(0.9,0.999), eps=1e-8, coupled weight decay on weights AND bias',
                    folds='same five contiguous folds as notebook',
                    preprocessing='same train+test feature-only preprocessing as notebook',
                    lr=LRS, weight_decay=WDS, batch_size=BATCHES, checkpoints=CHECKPOINTS,
                    initial_seed=42, comparison='shared initial weights and minibatch order within each fold/batch',
                    limitations='CV used for tuning and epoch selection; no nested CV or Kaggle submission',
                    torch=torch.__version__, target_mean=float(y.mean()),
                    reference_check='100 updates match torch.optim.Adam, rtol=2e-5 atol=2e-4')
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    records = []
    configs = list(itertools.product(LRS, WDS))
    for batch in BATCHES:
        run_batch(X, y, batch, configs, CHECKPOINTS, records)
    complete = save(records)
    best = complete.iloc[0]
    print('BEST GRID SETTING:', best.to_dict(), flush=True)
    confirm_with_pytorch(X, y, best, records)
    # Extra seeds assess initialization/order stability on the SAME five folds.
    confirm_best(X, y, best, records)
    save(records)
    protocol.update(elapsed_seconds=round(time.time() - start, 1),
                    grid_trajectories=len(configs) * len(BATCHES),
                    grid_checkpoints=len(configs) * len(BATCHES) * len(CHECKPOINTS),
                    best_grid_setting=best.to_dict())
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    plot_results()
    print('FINISHED', protocol['elapsed_seconds'], 'seconds', flush=True)


def smoke():
    """小网格自检：2 个配置、2 轮，结果写到被忽略的 smoke 目录。"""
    global OUT
    OUT = ROOT / 'experiments/linear_regression/smoke/sweep'
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    X, y = load_data()
    records = []
    run_batch(X, y, 256, [(0.1, 0.0), (1.0, 0.0)], [2], records)
    print('SMOKE OK:', len(records), 'records ->', OUT)


if __name__ == '__main__':
    if '--plot' in sys.argv:
        plot_results()
    elif '--verify' in sys.argv:
        verify_adam()
    elif '--smoke' in sys.argv:
        smoke()
    else:
        main()