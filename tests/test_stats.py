"""
Tests for the cross-validated significance tests.

These pin the properties that make the tests worth running at all: that the
Nadeau-Bengio correction is strictly more conservative than the naive t-test, that a
null difference is not called significant, and that a handful of folds is reported as
underpowered rather than as a result.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from stats import compare_folds, nadeau_bengio_t, paired_bootstrap  # noqa: E402


class TestPairedBootstrap:
    def test_clear_difference_excludes_zero(self):
        a = np.full(40, 0.80)
        b = np.full(40, 0.70)
        out = paired_bootstrap(a, b)
        assert out["mean_difference"] == pytest.approx(0.10)
        assert out["ci95"][0] > 0
        assert out["folds_favouring_a"] == 40

    def test_null_difference_includes_zero(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0.7, 0.05, 60)
        b = a + rng.normal(0.0, 0.05, 60)
        out = paired_bootstrap(a, b)
        assert out["ci95"][0] < 0 < out["ci95"][1]
        assert out["p_value"] > 0.05

    def test_nan_folds_are_dropped_not_imputed(self):
        a = np.array([0.8, 0.9, np.nan, 0.85])
        b = np.array([0.7, 0.8, 0.6, np.nan])
        out = paired_bootstrap(a, b)
        assert out["n_folds"] == 2

    def test_too_few_folds_returns_nan_rather_than_a_number(self):
        out = paired_bootstrap(np.array([0.8]), np.array([0.7]))
        assert np.isnan(out["mean_difference"])


class TestNadeauBengio:
    def test_correction_is_always_more_conservative(self):
        """The whole point: the corrected p-value must never be smaller."""
        rng = np.random.default_rng(1)
        a = rng.normal(0.72, 0.03, 10)
        b = rng.normal(0.70, 0.03, 10)
        out = nadeau_bengio_t(a, b, n_train=1800, n_test=400)
        assert out["p_value"] >= out["p_value_uncorrected"]
        assert out["variance_inflation"] > 1.0

    def test_five_fold_split_inflates_variance_substantially(self):
        """At an 80/20 split the overlap term (0.25) exceeds 1/k (0.20)."""
        a = np.array([0.80, 0.81, 0.79, 0.82, 0.80])
        b = np.array([0.78, 0.79, 0.77, 0.80, 0.78])
        out = nadeau_bengio_t(a, b, n_train=1600, n_test=400)
        assert out["variance_inflation"] == pytest.approx((0.2 + 0.25) / 0.2, rel=1e-6)

    def test_many_folds_with_small_test_sets_barely_inflates(self):
        """LOTO: ~1800 train vs ~20 test over 51 folds -- the correction is mild."""
        rng = np.random.default_rng(2)
        a = rng.normal(0.64, 0.10, 51)
        b = rng.normal(0.63, 0.10, 51)
        out = nadeau_bengio_t(a, b, n_train=1800, n_test=20)
        assert out["variance_inflation"] < 1.6

    def test_identical_inputs_are_not_called_a_difference(self):
        a = b = np.array([0.7, 0.8, 0.75, 0.72])
        out = nadeau_bengio_t(a, b, n_train=1000, n_test=250)
        assert out["mean_difference"] == 0.0


class TestCompareFolds:
    def test_few_folds_is_reported_as_underpowered(self):
        a = np.array([0.80, 0.81, 0.79, 0.82, 0.80])
        b = np.array([0.70, 0.71, 0.69, 0.72, 0.70])
        out = compare_folds(a, b, n_train=1600, n_test=400)
        assert "underpowered" in out["verdict"]

    def test_null_over_many_folds_is_reported_as_not_significant(self):
        rng = np.random.default_rng(3)
        a = rng.normal(0.64, 0.12, 51)
        b = a + rng.normal(0.0, 0.12, 51)
        out = compare_folds(a, b, n_train=1800, n_test=20)
        assert out["verdict"] == "not significant under either test"

    def test_large_consistent_difference_over_many_folds_is_significant(self):
        rng = np.random.default_rng(4)
        base = rng.normal(0.64, 0.10, 51)
        out = compare_folds(base + 0.15, base, n_train=1800, n_test=20)
        assert out["verdict"] == "significant under both tests"
