"""共享代码的自检。

    source .venv/bin/activate
    python -m unittest discover tests -v

只检查形状、折划分和指标定义，不训练模型，几秒内跑完。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from house_prices import cv, data, tracking  # noqa: E402


class DataTest(unittest.TestCase):
    def test_shapes_match_notebook(self):
        X_train, y_train, X_test, names = data.load_features()
        self.assertEqual(X_train.shape, (1460, 330))
        self.assertEqual(X_test.shape, (1459, 330))
        self.assertEqual(len(names), 330)
        self.assertEqual(y_train.shape, (1460,))
        self.assertEqual(X_train.dtype, np.float32)
        self.assertEqual(y_train.dtype, np.float32)

    def test_no_nan_after_preprocessing(self):
        X_train, y_train, X_test, _ = data.load_features()
        self.assertTrue(np.isfinite(X_train).all())
        self.assertTrue(np.isfinite(X_test).all())
        self.assertTrue((y_train > 0).all())


class CrossValidationTest(unittest.TestCase):
    def test_folds_are_disjoint_and_cover_all_rows(self):
        folds = cv.fold_list(1460, 5)
        self.assertEqual(len(folds), 5)
        validations = np.concatenate([valid for _, valid in folds])
        self.assertEqual(len(validations), 1460)
        self.assertEqual(len(np.unique(validations)), 1460)
        for train, valid in folds:
            self.assertEqual(len(train), 1168)
            self.assertEqual(len(valid), 292)
            self.assertFalse(set(train.tolist()) & set(valid.tolist()))

    def test_matches_notebook_split_boundaries(self):
        train, valid = cv.fold_list(1460, 5)[0]
        self.assertEqual(valid[0], 0)
        self.assertEqual(valid[-1], 291)
        self.assertEqual(train[0], 292)

    def test_rejects_bad_fold_count(self):
        with self.assertRaises(ValueError):
            cv.fold_list(1460, 7)


class MetricTest(unittest.TestCase):
    def test_perfect_prediction_scores_zero(self):
        y = np.array([100.0, 200.0, 300.0], dtype=np.float64)
        self.assertAlmostEqual(cv.log_rmse(y, y), 0.0, delta=1e-12)
        self.assertAlmostEqual(cv.log_rmse(np.log(y), y, log_target=True), 0.0, delta=1e-12)

    def test_relative_error_is_symmetric_in_log_space(self):
        y = np.array([200000.0, 150000.0], dtype=np.float64)
        up = cv.log_rmse(y * 1.1, y)
        down = cv.log_rmse(y / 1.1, y)
        self.assertAlmostEqual(up, down, delta=1e-12)

    def test_clamps_non_positive_predictions(self):
        y = np.array([100.0, 100.0], dtype=np.float32)
        self.assertTrue(np.isfinite(cv.log_rmse(np.array([-5.0, 0.0]), y)))


class TrackingTest(unittest.TestCase):
    def test_roundtrip_writes_comparable_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = tracking.ExperimentLog("demo", tmp, k=5)
            for fold in range(1, 6):
                log.record(params={"lr": 1.0}, seed=42, num_epochs=100, fold=fold,
                           train_log_rmse=0.1, valid_log_rmse=0.2)
            self.assertEqual(list(log.frame.columns), tracking.FOLD_COLUMNS)
            summary = log.write()
            self.assertEqual(list(summary.columns), tracking.SUMMARY_COLUMNS)
            self.assertEqual(int(summary.loc[0, "folds_done"]), 5)
            self.assertAlmostEqual(float(summary.loc[0, "valid_log_rmse"]), 0.2)
            header = pd.read_csv(Path(tmp, "fold_scores.csv"), nrows=0).columns.tolist()
            self.assertEqual(header, tracking.FOLD_COLUMNS)


if __name__ == "__main__":
    unittest.main()
