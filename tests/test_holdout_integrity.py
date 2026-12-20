"""
The frozen holdout must never reach a model.

A freeze is a promise, and `freeze_holdout.py` kept its half of it: `development.csv`
contains none of the 481 frozen rows. But nothing downstream ever read that file.
`potency.py` defaulted to `dataset.csv` (the full corpus) and `benchmark.py` to
`curated.csv`, so 339 frozen rows with usable DC50 entered the potency
cross-validation and 412 entered the classification benchmark. The holdout was never
*scored*, which is what the manuscript claimed, while being trained on -- a worse
failure than scoring it would have been, and one no amount of care in the splitter
could catch, because the leak was upstream of every split.

These tests are the guard that should have existed from the start. They assert the
property directly on the files a benchmark is allowed to consume, so the next person
to point an entry point at the wrong CSV gets a red test instead of a clean-looking
result.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
IDS = ROOT / "data" / "holdout_ids.json"

# Must stay in step with freeze_holdout.ROW_KEY.
ROW_KEY = ["smiles_canonical", "target_uniprot", "e3_ligase", "cell_line", "treatment_hours"]

# Files a model is permitted to train on. Anything here must be holdout-free.
TRAINABLE = ["data/development.csv", "data/development_potency.csv"]

# Files that legitimately hold the whole corpus, holdout included. These are inputs to
# curation and to descriptive statistics, never to a fit.
FULL_CORPUS = ["data/dataset.csv", "data/dataset_potency.csv", "data/curated.csv"]


def _load_frozen() -> tuple[set[str], set[str]]:
    rec = json.loads(IDS.read_text(encoding="utf-8"))
    return set(rec["holdout_keys"]), set(rec["holdout_dois"])


def _row_keys(df: pd.DataFrame) -> pd.Series:
    return df[ROW_KEY].astype("string").fillna("<NA>").agg("|".join, axis=1)


@pytest.mark.skipif(not IDS.exists(), reason="no frozen holdout in this checkout")
@pytest.mark.parametrize("rel", TRAINABLE)
def test_trainable_files_contain_no_frozen_rows(rel: str) -> None:
    """A file a model may fit on must contain none of the frozen rows."""
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not built yet")
    keys, _ = _load_frozen()
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in ROW_KEY if c not in df.columns]
    assert not missing, f"{rel} lacks key columns {missing}; identity cannot be checked"
    present = int(_row_keys(df).isin(keys).sum())
    assert present == 0, (
        f"{rel} contains {present} frozen holdout rows. A model fitted on this file has "
        f"seen the holdout, and no result derived from it is a held-out estimate."
    )


@pytest.mark.skipif(not IDS.exists(), reason="no frozen holdout in this checkout")
@pytest.mark.parametrize("rel", TRAINABLE)
def test_trainable_files_contain_no_frozen_publications(rel: str) -> None:
    """The freeze groups by publication, so no row may come from a frozen DOI.

    Checked separately from row identity: a frozen publication can contribute a row
    whose key differs (a re-curated cell line, a parsed duration) while still carrying
    that publication's assay conditions and compound series. Row-key disjointness alone
    would not catch it.
    """
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not built yet")
    _, dois = _load_frozen()
    df = pd.read_csv(path, low_memory=False)
    if "doi" not in df.columns:
        pytest.skip(f"{rel} has no doi column")
    present = int(df["doi"].isin(dois).sum())
    assert present == 0, (
        f"{rel} contains {present} rows from the {len(dois)} frozen publications. "
        f"The freeze is by publication, so these leak the holdout even where row keys differ."
    )


@pytest.mark.skipif(not IDS.exists(), reason="no frozen holdout in this checkout")
def test_development_is_the_complement_of_the_holdout() -> None:
    """development.csv plus the holdout must account for the full corpus exactly.

    Guards the other direction: a development set that silently lost rows would pass
    the disjointness tests above while no longer being the set the freeze defined.
    """
    dev, full = ROOT / "data" / "development.csv", ROOT / "data" / "dataset.csv"
    if not (dev.exists() and full.exists()):
        pytest.skip("development.csv or dataset.csv not built")
    rec = json.loads(IDS.read_text(encoding="utf-8"))
    n_dev = len(pd.read_csv(dev, low_memory=False))
    n_full = len(pd.read_csv(full, low_memory=False))
    assert n_dev == rec["n_development"], (
        f"development.csv has {n_dev} rows, the freeze recorded {rec['n_development']}"
    )
    assert n_dev + rec["n_holdout"] == n_full, (
        f"{n_dev} development + {rec['n_holdout']} holdout != {n_full} total; "
        f"the split no longer partitions the corpus"
    )


@pytest.mark.skipif(not IDS.exists(), reason="no frozen holdout in this checkout")
@pytest.mark.parametrize("rel", FULL_CORPUS)
def test_full_corpus_files_do_hold_the_holdout(rel: str) -> None:
    """The converse, so the guard cannot be satisfied by deleting the holdout.

    These files are meant to contain every row. If one stops containing the frozen
    rows, the holdout has been dropped from the corpus rather than withheld from
    training, and the tests above would pass for the wrong reason.
    """
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not built yet")
    keys, _ = _load_frozen()
    df = pd.read_csv(path, low_memory=False)
    if any(c not in df.columns for c in ROW_KEY):
        pytest.skip(f"{rel} lacks key columns")
    present = int(_row_keys(df).isin(keys).sum())
    assert present > 0, (
        f"{rel} is meant to be the full corpus but contains none of the frozen rows; "
        f"the holdout appears to have been deleted rather than withheld"
    )


@pytest.mark.skipif(not IDS.exists(), reason="no frozen holdout in this checkout")
def test_frozen_keys_digest_is_intact() -> None:
    """The recorded digest must match the keys, or the freeze has been edited."""
    import hashlib

    rec = json.loads(IDS.read_text(encoding="utf-8"))
    digest = hashlib.sha256(
        json.dumps(rec["holdout_keys"], sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert digest == rec["keys_digest"], (
        "holdout_ids.json keys do not match their recorded digest; the freeze was modified "
        "after it was taken, so it no longer certifies anything"
    )
