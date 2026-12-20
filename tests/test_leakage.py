"""
Leakage regression tests -- the guard rails on every number this project reports.

Each protocol in splits.py makes a claim in its name ("scaffold-disjoint",
"target-disjoint"). These tests assert the claim is MEASURED, not asserted. The old
tree's whole problem was a split called "scaffold" that still shared 89% of warheads
and 98% of targets with train; a test like this would have caught it on day one.

If a test here fails, a reported metric is wrong. Treat it as such.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import FeatureConfig, Featuriser  # noqa: E402
from splits import audit_fold, build_protocols   # noqa: E402

DATA = ROOT / "data" / "curated.csv"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="curated.csv not built yet")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(DATA, low_memory=False)


# Each protocol and the overlap column its name promises will be zero.
ZERO_OVERLAP_CLAIMS = {
    "scaffold": "frac_test_scaffold_in_train",
    "warhead": "frac_test_warhead_in_train",
    "target": "frac_test_target_in_train",
    "publication": "frac_test_doi_in_train",
}


@pytest.mark.parametrize("protocol,column", ZERO_OVERLAP_CLAIMS.items())
def test_protocol_honours_its_own_name(df, protocol, column):
    protos = build_protocols(df, [protocol], n_splits=5, seed=42)
    assert protos[0].folds, f"{protocol} produced no folds"
    for fold in protos[0].folds:
        overlap = audit_fold(df, fold)[column]
        assert overlap == 0.0 or np.isnan(overlap), (
            f"{protocol}/{fold.name} claims to be disjoint on {column} "
            f"but {overlap:.1%} of test rows overlap train"
        )


def test_scaffold_split_does_not_imply_warhead_disjoint(df):
    """
    Documents the finding, so a future refactor cannot quietly 'fix' it.

    A Bemis-Murcko scaffold split leaves most of the analogue series intact, because
    a PROTAC series shares a warhead and varies the linker. This is WHY the warhead
    protocol exists. If this assertion ever starts failing, the scaffold protocol has
    changed meaning and the paper's framing needs revisiting.
    """
    protos = build_protocols(df, ["scaffold"], n_splits=5, seed=42)
    warhead_overlaps = [audit_fold(df, f)["frac_test_warhead_in_train"] for f in protos[0].folds]
    finite = [v for v in warhead_overlaps if not np.isnan(v)]
    assert finite, "no warhead overlap could be measured"
    assert np.mean(finite) > 0.5, (
        "scaffold splits used to retain ~89% warhead overlap; it is now "
        f"{np.mean(finite):.1%}. Verify before trusting any scaffold-split number."
    )


def test_no_fold_leaks_identical_rows(df):
    """No protocol may place the exact same measurement row on both sides."""
    from freeze_holdout import row_keys
    keys = row_keys(df)
    for proto in build_protocols(df, list(ZERO_OVERLAP_CLAIMS), n_splits=5, seed=42):
        for fold in proto.folds:
            shared = set(keys.iloc[fold.train_idx]) & set(keys.iloc[fold.test_idx])
            assert not shared, f"{proto.name}/{fold.name} shares {len(shared)} row keys"


def test_warhead_split_is_compound_disjoint_on_full_corpus():
    """
    Duplicate compounds sourced from multiple databases can have warhead_scaffold
    present on one row and missing on another; propagating by canonical SMILES must
    keep both rows in the same fold so warhead splits remain compound-disjoint.
    """
    full = ROOT / "data" / "dataset.csv"
    if not full.exists():
        pytest.skip("dataset.csv not built yet")
    fdf = pd.read_csv(full, low_memory=False)
    protos = build_protocols(fdf, ["warhead"], n_splits=5, seed=42)
    for fold in protos[0].folds:
        audit = audit_fold(fdf, fold)
        assert audit["frac_test_warhead_in_train"] == 0.0, f"{fold.name} leaked warhead"
        assert audit["frac_test_smiles_in_train"] == 0.0, f"{fold.name} leaked SMILES"


def test_every_fold_partitions_the_data(df):
    for proto in build_protocols(df, None, n_splits=5, seed=42):
        for fold in proto.folds:
            assert not set(fold.train_idx) & set(fold.test_idx), f"{fold.name} overlaps"
            assert len(fold.train_idx) and len(fold.test_idx), f"{fold.name} has an empty side"


class TestFeaturiserIsolation:
    """The featuriser must never learn anything from the rows it will be scored on."""

    def test_transform_before_fit_is_refused(self, df):
        with pytest.raises(RuntimeError):
            Featuriser(FeatureConfig()).transform(df.head(10))

    def test_categories_come_from_train_only(self, df):
        """
        A cell line present only in test must encode as __rare__/__missing__, never as
        its own column. Fitting the vocabulary on the full table is a quiet leak that
        inflates every downstream number.
        """
        cells = df["cell_line"].dropna().unique()
        assert len(cells) > 10, "not enough cell lines to test isolation"
        holdout_cell = cells[-1]

        train = df[df["cell_line"] != holdout_cell]
        test = df[df["cell_line"] == holdout_cell]
        assert len(test), "no rows for the held-out cell line"

        f = Featuriser(FeatureConfig()).fit(train)
        assert f"cell_line={holdout_cell}" not in f.feature_names

        X = f.transform(test)
        rare_idx = f.feature_names.index("cell_line=__rare__")
        assert X[:, rare_idx].sum() == len(test), (
            "rows with an unseen cell line must all land in the __rare__ bucket"
        )

    def test_medians_are_not_recomputed_on_transform(self, df):
        f = Featuriser(FeatureConfig()).fit(df.head(300))
        before = f._medians.copy()
        f.transform(df.tail(300))
        np.testing.assert_array_equal(before, f._medians)
