"""
Tests for the continuous-potency layer.

The claim this project now rests on is that qualified readouts (">100 nM") are
right-censored observations rather than missing data. These tests pin down that
representation, because getting the censoring direction backwards would invert the
whole result while still producing plausible-looking numbers.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from potency import (  # noqa: E402
    MAX_PLAUSIBLE_DC50_NM, MIN_PLAUSIBLE_DC50_NM, build_potency_targets,
    dc50_to_pdc50, regression_frame,
)
from potency_benchmark import concordance_index  # noqa: E402


def frame(rows):
    base = dict(dc50_nm=None, dc50_qualifier=None, dmax_pct=None)
    return pd.DataFrame([{**base, **r} for r in rows])


class TestPdc50Conversion:
    @pytest.mark.parametrize("dc50_nm,expected", [
        (1.0, 9.0),        # 1 nM
        (100.0, 7.0),      # 100 nM
        (1000.0, 6.0),     # 1 uM
        (0.1, 10.0),       # 100 pM
    ])
    def test_known_values(self, dc50_nm, expected):
        assert dc50_to_pdc50(dc50_nm) == pytest.approx(expected)

    def test_more_potent_means_higher_pdc50(self):
        assert dc50_to_pdc50(1.0) > dc50_to_pdc50(1000.0)


class TestCensoringRepresentation:
    def test_exact_measurement_has_equal_bounds(self):
        out, _ = build_potency_targets(frame([{"dc50_nm": 50.0}]))
        assert out.loc[0, "censoring"] == "exact"
        assert out.loc[0, "dc50_lower"] == 50.0
        assert out.loc[0, "dc50_upper"] == 50.0
        assert out.loc[0, "pdc50"] == pytest.approx(dc50_to_pdc50(50.0))

    def test_right_censored_has_infinite_upper_bound(self):
        """'>100 nM' means the true DC50 is AT LEAST 100 -- unbounded above."""
        out, _ = build_potency_targets(frame([{"dc50_nm": 100.0, "dc50_qualifier": ">"}]))
        assert out.loc[0, "censoring"] == "right"
        assert out.loc[0, "dc50_lower"] == 100.0
        assert np.isinf(out.loc[0, "dc50_upper"])

    def test_left_censored_has_zero_lower_bound(self):
        out, _ = build_potency_targets(frame([{"dc50_nm": 5.0, "dc50_qualifier": "<"}]))
        assert out.loc[0, "censoring"] == "left"
        assert out.loc[0, "dc50_lower"] == 0.0
        assert out.loc[0, "dc50_upper"] == 5.0

    def test_censored_rows_get_no_point_estimate(self):
        """Inventing a point value is how censoring silently becomes bias."""
        out, _ = build_potency_targets(frame([
            {"dc50_nm": 100.0, "dc50_qualifier": ">"},
            {"dc50_nm": 5.0, "dc50_qualifier": "<"},
        ]))
        assert out["pdc50"].isna().all()

    def test_pdc50_bound_direction_is_flipped(self):
        """A LOWER bound on DC50 is an UPPER bound on pDC50. Getting this backwards
        would invert the result while still looking reasonable."""
        out, _ = build_potency_targets(frame([{"dc50_nm": 100.0, "dc50_qualifier": ">"}]))
        assert out.loc[0, "pdc50_upper_bound"] == pytest.approx(7.0)
        assert pd.isna(out.loc[0, "pdc50_lower_bound"])

    def test_approximate_values_are_treated_as_exact(self):
        out, _ = build_potency_targets(frame([{"dc50_nm": 5.6, "dc50_qualifier": "~"}]))
        assert out.loc[0, "censoring"] == "exact"


class TestPhysicalValidity:
    def test_zero_dc50_is_rejected(self):
        """-log10(0) is infinite; a DC50 of zero is a data-entry artefact."""
        out, report = build_potency_targets(frame([{"dc50_nm": 0.0}]))
        assert pd.isna(out.loc[0, "pdc50"])
        assert report["dc50"]["n_invalid_dropped"] == 1

    def test_absurdly_large_dc50_is_rejected(self):
        out, report = build_potency_targets(
            frame([{"dc50_nm": MAX_PLAUSIBLE_DC50_NM * 10}]))
        assert report["dc50"]["n_invalid_dropped"] == 1

    def test_dmax_above_100_percent_is_rejected(self):
        """A compound cannot degrade more than all of its target."""
        out, report = build_potency_targets(frame([{"dmax_pct": 2000.0}]))
        assert pd.isna(out.loc[0, "dmax_frac"])
        assert report["dmax"]["n_impossible_dropped"] == 1

    def test_valid_dmax_becomes_a_fraction(self):
        out, _ = build_potency_targets(frame([{"dmax_pct": 86.0}]))
        assert out.loc[0, "dmax_frac"] == pytest.approx(0.86)


class TestRegressionFrame:
    def test_censored_rows_are_recovered_only_when_asked_for(self):
        df, _ = build_potency_targets(frame([
            {"dc50_nm": 10.0},
            {"dc50_nm": 100.0, "dc50_qualifier": ">"},
        ]))
        assert len(regression_frame(df, "pdc50", include_censored=True)) == 2
        assert len(regression_frame(df, "pdc50", include_censored=False)) == 1

    def test_unknown_target_is_refused(self):
        df, _ = build_potency_targets(frame([{"dc50_nm": 10.0}]))
        with pytest.raises(ValueError):
            regression_frame(df, "not_a_target")


class TestConcordanceIndex:
    def test_perfect_ranking_scores_one(self):
        lower = np.array([1.0, 10.0, 100.0])
        upper = np.array([1.0, 10.0, 100.0])
        pred = np.array([9.0, 8.0, 7.0])          # pDC50: matches the potency order
        c, n = concordance_index(lower, upper, pred)
        assert c == pytest.approx(1.0)
        assert n == 3

    def test_inverted_ranking_scores_zero(self):
        lower = upper = np.array([1.0, 10.0, 100.0])
        pred = np.array([7.0, 8.0, 9.0])
        c, _ = concordance_index(lower, upper, pred)
        assert c == pytest.approx(0.0)

    def test_overlapping_intervals_are_not_counted(self):
        """A right-censored row whose interval overlaps another carries no ordering."""
        lower = np.array([100.0, 50.0])
        upper = np.array([np.inf, np.inf])        # both unbounded above -> no order
        c, n = concordance_index(lower, upper, np.array([7.0, 8.0]))
        assert n == 0
        assert np.isnan(c)

    def test_censored_row_still_orders_against_a_potent_one(self):
        """The whole point: '>1000 nM' is definitely weaker than an exact 1 nM."""
        lower = np.array([1.0, 1000.0])
        upper = np.array([1.0, np.inf])
        c, n = concordance_index(lower, upper, np.array([9.0, 6.0]))
        assert n == 1
        assert c == pytest.approx(1.0)

    def test_ties_score_half(self):
        lower = upper = np.array([1.0, 100.0])
        c, _ = concordance_index(lower, upper, np.array([8.0, 8.0]))
        assert c == pytest.approx(0.5)
