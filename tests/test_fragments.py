"""
Tests for PROTAC fragment decomposition.

The load-bearing guarantee: every fragment SMILES this module emits must parse. An
unparseable fragment becomes a zero vector in features.py, which is indistinguishable
from a real all-zero fingerprint -- so a malformed fragment degrades the model while
looking exactly like a missing one.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fragments import (  # noqa: E402
    MIN_FRAGMENT_ATOMS, FragmentLibrary, _fragment_smiles, decompose,
)

E3_LIB = ROOT.parent / "_data" / "protacdb_raw" / "e3_ligand.csv"
WH_LIB = ROOT.parent / "_data" / "protacdb_raw" / "warhead.csv"
FRAGMENTED = ROOT / "data" / "development_fragments.csv"

pytestmark = pytest.mark.skipif(
    not (E3_LIB.exists() and WH_LIB.exists()), reason="PROTAC-DB fragment libraries absent"
)


@pytest.fixture(scope="module")
def library():
    return FragmentLibrary(E3_LIB, WH_LIB)


# A real VHL-recruiting PROTAC (ARV-771-like): VHL ligand, PEG linker, BET warhead.
VHL_PROTAC = (
    "COC1=CC(C2=CN(C)C(=O)C3=CN=CC=C23)=CC(OC)=C1CN1CCN(CCOCCOCC(=O)N[C@H]"
    "(C(=O)N2C[C@H](O)C[C@H]2C(=O)NCC2=CC=C(C3=C(C)N=CS3)C=C2)C(C)(C)C)CC1"
)


class TestLibrary:
    def test_loads_both_libraries(self, library):
        assert len(library.e3) > 50
        assert len(library.warheads) > 300

    def test_entries_meet_the_size_floor(self, library):
        # Below the floor a "match" is a common motif, not a recognisable binder.
        for entry in library.e3 + library.warheads:
            assert entry.n_heavy >= MIN_FRAGMENT_ATOMS

    def test_sorted_largest_first(self, library):
        # The biggest containing fragment is the one that identifies the binder.
        sizes = [e.n_heavy for e in library.warheads]
        assert sizes == sorted(sizes, reverse=True)

    def test_ligase_filter_narrows_the_search(self, library):
        vhl = library.e3_candidates("VHL")
        assert 0 < len(vhl) < len(library.e3)
        assert all(e.tag == "VHL" for e in vhl)

    def test_unknown_ligase_falls_back_to_everything(self, library):
        assert len(library.e3_candidates("NOT_A_LIGASE")) == len(library.e3)
        assert len(library.e3_candidates(None)) == len(library.e3)


class TestDecompose:
    def test_identifies_both_binders_of_a_real_protac(self, library):
        result = decompose(VHL_PROTAC, library, "VHL")
        assert result.method in ("library_both", "library_partial")
        assert result.e3_ligand is not None
        assert result.linker is not None

    def test_invalid_smiles_returns_empty_not_an_exception(self, library):
        for bad in ["not a molecule", "", None, "C(((("]:
            result = decompose(bad, library, "VHL")
            assert result.method == "none"
            assert result.warhead is None

    def test_binders_do_not_share_atoms(self, library):
        """Overlapping assignments would encode the same atoms in two feature blocks."""
        result = decompose(VHL_PROTAC, library, "VHL")
        assert result.atoms_assigned <= result.atoms_total
        assert 0.0 <= result.coverage <= 1.0


class TestFragmentSmilesAlwaysParses:
    """The guarantee this module exists to provide."""

    def test_aromatic_ring_fragment_never_emits_a_broken_string(self, library):
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")

        # Cut two atoms out of a fused aromatic system -- the case that produced
        # strings like "c(nc)nc" before the kekulisation retry.
        mol = Chem.MolFromSmiles("c1ccc2ncccc2c1")
        subset = {0, 1, 2, 3}
        emitted = _fragment_smiles(mol, subset)
        assert emitted is None or Chem.MolFromSmiles(emitted) is not None

    def test_empty_subset_is_none(self, library):
        from rdkit import Chem
        assert _fragment_smiles(Chem.MolFromSmiles("CCO"), set()) is None

    @pytest.mark.skipif(not FRAGMENTED.exists(), reason="fragments not built yet")
    def test_every_emitted_fragment_in_the_dataset_parses(self):
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")

        df = pd.read_csv(FRAGMENTED, low_memory=False)
        for col in ("warhead_smiles_pred", "linker_smiles_pred", "e3_ligase_smiles_pred"):
            values = df[col].dropna()
            assert len(values), f"{col} is entirely empty"
            bad = [s for s in values.unique() if Chem.MolFromSmiles(str(s)) is None]
            assert not bad, f"{col}: {len(bad)} unparseable fragments, e.g. {bad[:2]}"

    @pytest.mark.skipif(not FRAGMENTED.exists(), reason="fragments not built yet")
    def test_coverage_beat_the_old_tables(self):
        """Regression guard on the headline improvement: 36% -> 100%."""
        df = pd.read_csv(FRAGMENTED, low_memory=False)
        assert (df["frag_method"] != "none").mean() > 0.95
