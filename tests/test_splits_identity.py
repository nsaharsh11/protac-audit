"""
Tests for sequence-identity-graded target holdout.

The regression these exist for: a blank identity bin was being read as "no alignment
found" and filed under the most-novel fold. In the SE(3)-PROTACs release that is
exactly backwards -- 18 of the 19 blank cold-target rows belong to the same ~90%
identity targets that make up the easy bins, so the fold reported as hardest was built
from some of the easiest rows in the set.

That class of bug is invisible in aggregate metrics and flatters whichever number a
reader cares most about, so it gets a test rather than a comment.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from splits_identity import (  # noqa: E402
    UNMATCHED_BIN, UNMEASURED_BIN, _resolve_blank_bins, protocol_identity_fixed,
)


def _frame(rows):
    return pd.DataFrame(rows)


class TestResolveBlankBins:
    def test_blank_inherits_its_own_target_measured_bin(self):
        """
        The shape of the real bug: a target with some rows measured at 90-100 and
        others blank. The blank ones are the same protein, so they are 90-100 too.
        """
        df = _frame([
            {"uniprot": "P51532", "piden_bin": "90-100"},
            {"uniprot": "P51532", "piden_bin": "90-100"},
            {"uniprot": "P51532", "piden_bin": None},
        ])
        out = _resolve_blank_bins(df, np.arange(3), "piden_bin", "uniprot")
        assert list(out) == ["90-100", "90-100", "90-100"]
        assert UNMATCHED_BIN not in set(out)

    def test_blank_is_never_silently_called_no_hit(self):
        """`no-hit` asserts novelty. A missing measurement asserts nothing."""
        df = _frame([{"uniprot": "Q00001", "piden_bin": None}])
        out = _resolve_blank_bins(df, np.arange(1), "piden_bin", "uniprot")
        assert out.iloc[0] == UNMEASURED_BIN
        assert out.iloc[0] != UNMATCHED_BIN

    def test_unresolvable_blank_stays_unmeasured(self):
        df = _frame([
            {"uniprot": "P51532", "piden_bin": "90-100"},
            {"uniprot": None, "piden_bin": None},
        ])
        out = _resolve_blank_bins(df, np.arange(2), "piden_bin", "uniprot")
        assert out.iloc[0] == "90-100"
        assert out.iloc[1] == UNMEASURED_BIN

    def test_a_real_no_hit_value_is_left_alone(self):
        """Resolution fills gaps; it must not overwrite a measurement."""
        df = _frame([
            {"uniprot": "Q00001", "piden_bin": UNMATCHED_BIN},
            {"uniprot": "Q00001", "piden_bin": UNMATCHED_BIN},
        ])
        out = _resolve_blank_bins(df, np.arange(2), "piden_bin", "uniprot")
        assert list(out) == [UNMATCHED_BIN, UNMATCHED_BIN]

    def test_missing_target_column_degrades_to_unmeasured(self):
        """Without a target column nothing can be inherited -- but still not 'no-hit'."""
        df = _frame([{"piden_bin": None}, {"piden_bin": "25-60"}])
        out = _resolve_blank_bins(df, np.arange(2), "piden_bin", "uniprot")
        assert out.iloc[0] == UNMEASURED_BIN
        assert out.iloc[1] == "25-60"

    def test_an_easy_target_cannot_land_in_the_hard_fold(self):
        """
        End-to-end statement of the bug, in miniature: twelve blank rows of a
        90%-identity target must not become a 'most novel' fold.
        """
        rows = ([{"uniprot": "P51531", "piden_bin": "60-90"}] * 34
                + [{"uniprot": "P51531", "piden_bin": None}] * 12)
        out = _resolve_blank_bins(_frame(rows), np.arange(46), "piden_bin", "uniprot")
        assert set(out) == {"60-90"}
        assert (out == "60-90").sum() == 46


class TestProtocolIdentityFixed:
    def _release_like(self):
        """A miniature of the release's shape, including the blank-bin trap."""
        rows = []
        for _ in range(40):
            rows.append({"split": "train", "uniprot": "TRAIN1",
                         "piden_bin": None, "label": 1})
            rows.append({"split": "train", "uniprot": "TRAIN2",
                         "piden_bin": None, "label": 0})
        for i in range(20):
            rows.append({"split": "test", "uniprot": "P51531",
                         "piden_bin": "60-90", "label": i % 2})
        for i in range(12):
            rows.append({"split": "test", "uniprot": "P51531",
                         "piden_bin": None, "label": i % 2})
        for i in range(14):
            rows.append({"split": "test", "uniprot": "Q08881",
                         "piden_bin": "25-60", "label": i % 2})
        return pd.DataFrame(rows)

    def test_blank_rows_join_their_targets_bin_not_a_novel_one(self):
        proto = protocol_identity_fixed(self._release_like())
        names = {f.name for f in proto.folds}
        assert "identity_fixed_no-hit" not in names
        by_name = {f.name: f for f in proto.folds}
        # 20 measured + 12 resolved
        assert len(by_name["identity_fixed_60-90"].test_idx) == 32
        assert len(by_name["identity_fixed_25-60"].test_idx) == 14

    def test_unmeasured_is_never_emitted_as_a_fold(self):
        df = self._release_like()
        df.loc[len(df)] = {"split": "test", "uniprot": None,
                           "piden_bin": None, "label": 1}
        proto = protocol_identity_fixed(df)
        assert all(UNMEASURED_BIN not in f.name for f in proto.folds)

    def test_train_and_test_rows_never_overlap(self):
        proto = protocol_identity_fixed(self._release_like())
        for fold in proto.folds:
            assert not set(fold.train_idx) & set(fold.test_idx), fold.name

    def test_missing_columns_are_skipped_not_guessed(self):
        proto = protocol_identity_fixed(pd.DataFrame({"label": [0, 1]}))
        assert proto.folds == []
