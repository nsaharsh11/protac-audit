"""
fragments.py -- decompose a PROTAC into warhead / linker / E3 ligand.

Why
---
A PROTAC is three parts: a warhead that binds the target protein, an E3 ligand that
recruits the ubiquitin ligase, and a linker joining them. Modelling the parts
separately is worth more than modelling the whole molecule, because degradation
depends on the geometry the linker imposes between two independently-chosen binders.

`data_prep.py` currently borrows fragment assignments from older decomposed tables and
reaches only 35% coverage, because the curated set is larger than those tables.

Method
------
Library matching rather than a generic rule, using data PROTAC-DB already ships:

  * `e3_ligand.csv` -- 107 unique E3 ligands, each TAGGED with its ligase (VHL, CRBN,
    cIAP1, XIAP, MDM2, ...). Since every curated row already knows its `e3_ligase`,
    the candidate set collapses from 107 to roughly 30.
  * `warhead.csv` -- 570 unique target-binding warheads, tagged by target.

For each PROTAC: find the largest library E3 ligand contained in it, then the largest
library warhead among the atoms left over, then take the remaining atoms as the
linker. Where no library hit exists, fall back to BRICS bond cleavage.

Substructure search is prescreened with RDKit pattern fingerprints -- without that,
2,657 molecules x 570 warheads is several million full matches.

Honesty note: this assigns fragments, it does not verify them. Accuracy is estimated
by agreement against the 942 rows whose fragments are already known from an
independent source (`--validate`), and that agreement figure is what gets reported.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

log = logging.getLogger("fragments")

# Below this many heavy atoms a "match" is a common motif (a benzene, an amide), not a
# recognisable binder. Glutarimide, the smallest real CRBN ligand core, has 9.
MIN_FRAGMENT_ATOMS = 8


# --------------------------------------------------------------------------
# Library
# --------------------------------------------------------------------------

@dataclass
class LibraryEntry:
    smiles: str
    mol: object
    pattern_fp: object
    n_heavy: int
    tag: str | None = None          # ligase name, or target name for warheads


class FragmentLibrary:
    """Substructure libraries built from PROTAC-DB's own fragment tables."""

    def __init__(self, e3_path: Path, warhead_path: Path):
        self.e3: list[LibraryEntry] = []
        self.warheads: list[LibraryEntry] = []
        self._load(e3_path, warhead_path)

    @staticmethod
    def _entries(df: pd.DataFrame, tag_col: str | None) -> list[LibraryEntry]:
        from rdkit import Chem
        from rdkit.Chem import rdmolops

        out: list[LibraryEntry] = []
        seen: set[str] = set()
        for row in df.itertuples():
            smiles = getattr(row, "Smiles", None)
            if not isinstance(smiles, str) or not smiles.strip():
                continue
            mol = Chem.MolFromSmiles(smiles.strip())
            if mol is None:
                continue
            canon = Chem.MolToSmiles(mol, canonical=True)
            if canon in seen:
                continue
            seen.add(canon)
            n_heavy = mol.GetNumHeavyAtoms()
            if n_heavy < MIN_FRAGMENT_ATOMS:
                continue
            tag = None
            if tag_col:
                raw = getattr(row, tag_col, None)
                tag = str(raw).strip().upper() if isinstance(raw, str) else None
            out.append(LibraryEntry(
                smiles=canon, mol=mol,
                pattern_fp=rdmolops.PatternFingerprint(mol),
                n_heavy=n_heavy, tag=tag,
            ))
        # Largest first: a PROTAC contains many small common motifs, and the biggest
        # containing fragment is the one that actually identifies the binder.
        out.sort(key=lambda e: -e.n_heavy)
        return out

    def _load(self, e3_path: Path, warhead_path: Path) -> None:
        e3_df = pd.read_csv(e3_path, low_memory=False)
        wh_df = pd.read_csv(warhead_path, low_memory=False)
        self.e3 = self._entries(e3_df, "Target")       # E3 table's Target IS the ligase
        self.warheads = self._entries(wh_df, "Target")
        log.info("library: %d E3 ligands, %d warheads", len(self.e3), len(self.warheads))

    def e3_candidates(self, ligase: str | None) -> list[LibraryEntry]:
        """E3 ligands for a known ligase, falling back to the whole library."""
        if ligase:
            key = str(ligase).strip().upper()
            subset = [e for e in self.e3 if e.tag == key]
            if subset:
                return subset
        return self.e3


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------

def _contains(host_fp, host_mol, entry: LibraryEntry):
    """Prescreened substructure match; returns the matched atom indices or None."""
    from rdkit import DataStructs

    # Pattern-fingerprint screen: if the query's bits are not all set in the host, a
    # full match is impossible. Cheap, and it removes the great majority of candidates.
    if not DataStructs.AllProbeBitsMatch(entry.pattern_fp, host_fp):
        return None
    match = host_mol.GetSubstructMatch(entry.mol)
    return set(match) if match else None


def _fragment_smiles(mol, atom_indices: set[int]) -> str | None:
    """
    SMILES for a subset of a molecule's atoms, or None.

    Cutting a subset out of an aromatic ring leaves aromatic atoms that are no longer
    in a ring, and the resulting SMILES does not parse ("non-ring atom marked
    aromatic"). Downstream, an unparseable fragment silently becomes a zero vector --
    indistinguishable from a real all-zero fingerprint. So the output is validated
    here, retried kekulized, and returned as None if it is still not a molecule.
    A missing fragment is honest; a malformed one is a silent lie.
    """
    from rdkit import Chem

    if not atom_indices:
        return None
    ordered = sorted(atom_indices)
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if b.GetBeginAtomIdx() in atom_indices and b.GetEndAtomIdx() in atom_indices]

    def _emit(source, kekule: bool) -> str | None:
        try:
            smi = Chem.MolFragmentToSmiles(source, atomsToUse=ordered, bondsToUse=bonds,
                                          canonical=True, kekuleSmiles=kekule)
        except Exception:
            return None
        if not smi:
            return None
        return smi if Chem.MolFromSmiles(smi) is not None else None

    direct = _emit(mol, False)
    if direct:
        return direct

    try:
        kekulised = Chem.Mol(mol)
        Chem.Kekulize(kekulised, clearAromaticFlags=True)
    except Exception:
        return None
    return _emit(kekulised, True)


@dataclass
class Decomposition:
    warhead: str | None = None
    linker: str | None = None
    e3_ligand: str | None = None
    e3_matched_tag: str | None = None
    warhead_matched_tag: str | None = None
    method: str = "none"
    atoms_assigned: int = 0
    atoms_total: int = 0

    @property
    def coverage(self) -> float:
        return self.atoms_assigned / self.atoms_total if self.atoms_total else 0.0

    def as_dict(self) -> dict:
        return {
            "warhead_smiles_pred": self.warhead,
            "linker_smiles_pred": self.linker,
            "e3_ligase_smiles_pred": self.e3_ligand,
            "frag_e3_tag": self.e3_matched_tag,
            "frag_warhead_tag": self.warhead_matched_tag,
            "frag_method": self.method,
            "frag_coverage": round(self.coverage, 4),
        }


def decompose(smiles: str, library: FragmentLibrary,
              e3_ligase: str | None = None) -> Decomposition:
    """Split one PROTAC. Never raises; an undecomposable molecule returns method='none'."""
    from rdkit import Chem
    from rdkit.Chem import rdmolops

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return Decomposition()

    result = Decomposition(atoms_total=mol.GetNumHeavyAtoms())
    host_fp = rdmolops.PatternFingerprint(mol)
    assigned: set[int] = set()

    # --- E3 ligand first: the smaller, ligase-filtered search ---
    for entry in library.e3_candidates(e3_ligase):
        hit = _contains(host_fp, mol, entry)
        if hit:
            result.e3_ligand = _fragment_smiles(mol, hit)
            result.e3_matched_tag = entry.tag
            assigned |= hit
            break

    # --- Warhead from the atoms not already claimed ---
    for entry in library.warheads:
        hit = _contains(host_fp, mol, entry)
        # Reject a warhead that mostly re-covers the E3 ligand; overlapping assignments
        # would make the two blocks encode the same atoms twice.
        if hit and len(hit - assigned) >= MIN_FRAGMENT_ATOMS:
            result.warhead = _fragment_smiles(mol, hit - assigned)
            result.warhead_matched_tag = entry.tag
            assigned |= hit
            break

    # --- Linker is whatever is left ---
    remainder = set(range(mol.GetNumAtoms())) - assigned
    remainder = {i for i in remainder if mol.GetAtomWithIdx(i).GetAtomicNum() > 1}

    if result.e3_ligand and result.warhead:
        result.method = "library_both"
    elif result.e3_ligand or result.warhead:
        result.method = "library_partial"

    if remainder:
        result.linker = _fragment_smiles(mol, remainder)

    if result.method == "none":
        brics = _brics_fallback(mol, library, e3_ligase)
        if brics:
            return brics

    result.atoms_assigned = len(assigned)
    return result


def _brics_fallback(mol, library: FragmentLibrary, e3_ligase: str | None) -> Decomposition | None:
    """
    No library hit: cut BRICS bonds and take the two largest pieces as the binders,
    the rest as linker. Weaker than a library match, and labelled as such so the
    ablation can tell the two apart.
    """
    from rdkit import Chem
    from rdkit.Chem import BRICS

    try:
        bonds = list(BRICS.FindBRICSBonds(mol))
    except Exception:
        return None
    if not bonds:
        return None

    bond_indices = []
    for (a, b), _ in bonds:
        bond = mol.GetBondBetweenAtoms(a, b)
        if bond is not None:
            bond_indices.append(bond.GetIdx())
    if not bond_indices:
        return None

    try:
        pieces = Chem.GetMolFrags(
            Chem.FragmentOnBonds(mol, bond_indices, addDummies=False), asMols=True
        )
    except Exception:
        return None
    if len(pieces) < 3:
        return None

    ordered = sorted(pieces, key=lambda m: -m.GetNumHeavyAtoms())
    return Decomposition(
        warhead=Chem.MolToSmiles(ordered[0]),
        e3_ligand=Chem.MolToSmiles(ordered[1]),
        linker=".".join(Chem.MolToSmiles(p) for p in ordered[2:]) or None,
        method="brics",
        atoms_assigned=sum(p.GetNumHeavyAtoms() for p in ordered[:2]),
        atoms_total=mol.GetNumHeavyAtoms(),
    )


# --------------------------------------------------------------------------
# Validation against the independently-known subset
# --------------------------------------------------------------------------

def _canon(smiles) -> str | None:
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    return Chem.MolToSmiles(mol, canonical=True) if mol else None


def validate(df: pd.DataFrame) -> dict:
    """
    Agreement with the 942 rows whose fragments came from an independent source.

    Exact SMILES equality understates agreement: our fragment is cut at the linker
    bond and the reference fragment is usually capped with a hydrogen or a methyl. So
    a scaffold-level comparison is reported alongside, and both are stated rather than
    the flattering one alone.
    """
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit import Chem

    def scaffold(smiles):
        canon = _canon(smiles)
        if not canon:
            return None
        mol = Chem.MolFromSmiles(canon)
        if mol is None:
            return None
        try:
            return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
        except Exception:
            return None

    out = {}
    for ref_col, pred_col, name in [
        ("warhead_smiles", "warhead_smiles_pred", "warhead"),
        ("e3_ligase_smiles", "e3_ligase_smiles_pred", "e3_ligand"),
    ]:
        if ref_col not in df.columns or pred_col not in df.columns:
            continue
        both = df[df[ref_col].notna() & df[pred_col].notna()]
        if not len(both):
            out[name] = {"n_comparable": 0}
            continue
        exact = sum(_canon(a) == _canon(b) for a, b in zip(both[ref_col], both[pred_col]))
        scaf = sum(
            (s1 := scaffold(a)) is not None and s1 == scaffold(b)
            for a, b in zip(both[ref_col], both[pred_col])
        )
        out[name] = {
            "n_comparable": int(len(both)),
            "exact_agreement": round(exact / len(both), 4),
            "scaffold_agreement": round(scaf / len(both), 4),
        }
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/curated.csv")
    ap.add_argument("--e3-library", default="../_data/protacdb_raw/e3_ligand.csv")
    ap.add_argument("--warhead-library", default="../_data/protacdb_raw/warhead.csv")
    ap.add_argument("--out", default="data/curated_fragments.csv")
    ap.add_argument("--report", default="reports/fragment_report.json")
    ap.add_argument("--limit", type=int, default=0, help="decompose only N rows (smoke test)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        stream=sys.stdout)

    df = pd.read_csv(args.data, low_memory=False)
    if args.limit:
        df = df.head(args.limit).copy()
    log.info("decomposing %d PROTACs", len(df))

    library = FragmentLibrary(Path(args.e3_library), Path(args.warhead_library))

    # The same compound appears under several assay contexts; decompose each once.
    unique = df[["smiles_canonical", "e3_ligase"]].drop_duplicates()
    log.info("%d unique (compound, ligase) pairs to decompose", len(unique))

    cache: dict[tuple, dict] = {}
    for n, row in enumerate(unique.itertuples(index=False), 1):
        key = (row.smiles_canonical, row.e3_ligase)
        cache[key] = decompose(row.smiles_canonical, library, row.e3_ligase).as_dict()
        if n % 200 == 0:
            log.info("  %d / %d", n, len(unique))

    records = [cache[(r.smiles_canonical, r.e3_ligase)] for r in df.itertuples(index=False)]
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(records)], axis=1)

    methods = out["frag_method"].value_counts().to_dict()
    stats = {
        "n_rows": int(len(out)),
        "n_unique_decomposed": int(len(unique)),
        "methods": {k: int(v) for k, v in methods.items()},
        "coverage_any_fragment": round(float(
            (out["frag_method"] != "none").mean()), 4),
        "coverage_both_binders": round(float(
            (out["frag_method"] == "library_both").mean()), 4),
        "mean_atom_coverage": round(float(out["frag_coverage"].mean()), 4),
        "previous_coverage_from_old_tables": round(float(
            out["warhead_smiles"].notna().mean()), 4) if "warhead_smiles" in out else None,
        "validation_vs_known_subset": validate(out),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(stats, indent=2), encoding="utf-8")

    log.info("wrote %s and %s", args.out, args.report)
    print()
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
