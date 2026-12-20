"""
features.py -- feature matrix for PROTAC degradation prediction.

Design follows what the 2026 benchmarks actually found to matter, in order:

  1. Assay context (cell line, treatment duration) -- absent from every earlier
     attempt in this tree, and the cheapest large win available.
  2. E3 ligase identity -- 11 categories, strongly predictive.
  3. Whole-molecule fingerprints. AtomPair is the single best performer reported
     for this task; Morgan counts and MACCS add orthogonal signal.
  4. Per-fragment fingerprints (warhead / linker / E3 ligand) where available.
  5. Physicochemical descriptors.

Deliberately NOT included: 3D conformers, SE(3) geometry, protein structure
embeddings. The TACK benchmark found classical models on 2D features beat the
graph/geometry models on this task (0.85 vs 0.75), and with ~2.6k rows the
geometry branches in this repository only ever learned to memorise.

Fit/transform is split so that every encoder is fitted on TRAIN ONLY. Fitting a
category vocabulary or an imputation median on the full table is a leak that
quietly inflates every downstream number.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

log = logging.getLogger("features")

# --------------------------------------------------------------------------
# Fingerprints
# --------------------------------------------------------------------------

_FP_CACHE: dict[tuple, np.ndarray] = {}


def _mol(smiles: object):
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())


def fingerprint(smiles: object, kind: str, n_bits: int, radius: int = 2) -> np.ndarray:
    """
    One fingerprint vector. Unparseable or missing SMILES yield zeros, which is a
    truthful encoding of "no molecule here" for a tree model.
    """
    key = (smiles, kind, n_bits, radius)
    hit = _FP_CACHE.get(key)
    if hit is not None:
        return hit

    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    mol = _mol(smiles)
    if mol is None:
        vec = np.zeros(167 if kind == "maccs" else n_bits, dtype=np.float32)
        _FP_CACHE[key] = vec
        return vec

    if kind == "morgan":
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        arr = gen.GetCountFingerprintAsNumPy(mol)
    elif kind == "atompair":
        gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=n_bits)
        arr = gen.GetCountFingerprintAsNumPy(mol)
    elif kind == "topological":
        gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=n_bits)
        arr = gen.GetCountFingerprintAsNumPy(mol)
    elif kind == "maccs":
        arr = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
    else:
        raise ValueError(f"unknown fingerprint kind {kind!r}")

    vec = np.asarray(arr, dtype=np.float32)
    _FP_CACHE[key] = vec
    return vec


def _fp_block(series: pd.Series, kind: str, n_bits: int, radius: int = 2) -> np.ndarray:
    return np.vstack([fingerprint(s, kind, n_bits, radius) for s in series])


# --------------------------------------------------------------------------
# Descriptors
# --------------------------------------------------------------------------

_DESCRIPTORS = [
    "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "HeavyAtomCount",
    "NumRotatableBonds", "RingCount", "NumAromaticRings", "FractionCSP3",
    "NumHeteroatoms", "BertzCT", "BalabanJ", "MolMR", "NumSaturatedRings",
    "NumAliphaticRings", "HallKierAlpha", "Kappa1", "Kappa2", "Kappa3",
]


@lru_cache(maxsize=20000)
def _descriptor_vector_cached(smiles: str) -> tuple:
    return tuple(_descriptor_vector_uncached(smiles))


def descriptor_vector(smiles: object) -> np.ndarray:
    """
    RDKit descriptors; NaN where the molecule or a single descriptor fails.

    Cached by SMILES. The benchmark refits the featuriser twice per fold, across five
    folds and five models, so every row's descriptors would otherwise be recomputed
    ~50 times -- and BertzCT alone is slow enough for that to dominate the run.
    """
    if isinstance(smiles, str) and smiles.strip():
        return np.asarray(_descriptor_vector_cached(smiles.strip()), dtype=np.float32)
    return np.full(len(_DESCRIPTORS), np.nan, dtype=np.float32)


def _descriptor_vector_uncached(smiles: object) -> np.ndarray:
    from rdkit.Chem import Descriptors

    mol = _mol(smiles)
    if mol is None:
        return np.full(len(_DESCRIPTORS), np.nan, dtype=np.float32)
    out = np.empty(len(_DESCRIPTORS), dtype=np.float32)
    for i, name in enumerate(_DESCRIPTORS):
        fn = getattr(Descriptors, name, None)
        try:
            out[i] = float(fn(mol)) if fn is not None else np.nan
        except Exception:
            out[i] = np.nan
    return out


def _descriptor_block(series: pd.Series) -> np.ndarray:
    return np.vstack([descriptor_vector(s) for s in series])


# --------------------------------------------------------------------------
# The featuriser
# --------------------------------------------------------------------------

@dataclass
class FeatureConfig:
    morgan_bits: int = 1024
    atompair_bits: int = 1024
    topological_bits: int = 512
    fragment_bits: int = 256
    use_maccs: bool = True
    use_fragments: bool = True
    use_assay_context: bool = True
    use_descriptors: bool = True
    # Categories rarer than this collapse into one "__rare__" bucket, so a cell
    # line seen three times in train does not become its own memorisable label.
    min_category_count: int = 5


@dataclass
class Featuriser:
    """Fit on train, transform anything. Never fit on a test fold."""
    config: FeatureConfig = field(default_factory=FeatureConfig)
    _cat_vocab: dict[str, list[str]] = field(default_factory=dict, init=False)
    _medians: np.ndarray | None = field(default=None, init=False)
    _names: list[str] = field(default_factory=list, init=False)
    _fitted: bool = field(default=False, init=False)

    CATEGORICALS = ("e3_ligase", "cell_line")

    # -- categorical handling -------------------------------------------------

    def _fit_categories(self, df: pd.DataFrame) -> None:
        for col in self.CATEGORICALS:
            if col not in df.columns:
                self._cat_vocab[col] = []
                continue
            counts = df[col].astype("string").value_counts()
            keep = [str(v) for v, n in counts.items() if n >= self.config.min_category_count]
            self._cat_vocab[col] = sorted(keep)
            log.info("%s: %d categories kept of %d (min count %d)",
                     col, len(keep), len(counts), self.config.min_category_count)

    def _encode_categories(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        blocks, names = [], []
        for col in self.CATEGORICALS:
            vocab = self._cat_vocab.get(col, [])
            if not vocab:
                continue
            values = df[col].astype("string")
            block = np.zeros((len(df), len(vocab) + 2), dtype=np.float32)
            index = {v: i for i, v in enumerate(vocab)}
            for row, val in enumerate(values):
                if val is None or pd.isna(val):
                    block[row, len(vocab) + 1] = 1.0          # missing
                elif str(val) in index:
                    block[row, index[str(val)]] = 1.0
                else:
                    block[row, len(vocab)] = 1.0              # rare / unseen
            blocks.append(block)
            names += [f"{col}={v}" for v in vocab] + [f"{col}=__rare__", f"{col}=__missing__"]
        if not blocks:
            return np.zeros((len(df), 0), dtype=np.float32), []
        return np.hstack(blocks), names

    # -- assembly -------------------------------------------------------------

    def _blocks(self, df: pd.DataFrame) -> tuple[list[np.ndarray], list[str]]:
        cfg = self.config
        blocks: list[np.ndarray] = []
        names: list[str] = []

        smiles = df["smiles_canonical"]

        blocks.append(_fp_block(smiles, "atompair", cfg.atompair_bits))
        names += [f"ap_{i}" for i in range(cfg.atompair_bits)]

        blocks.append(_fp_block(smiles, "morgan", cfg.morgan_bits))
        names += [f"mg_{i}" for i in range(cfg.morgan_bits)]

        blocks.append(_fp_block(smiles, "topological", cfg.topological_bits))
        names += [f"tp_{i}" for i in range(cfg.topological_bits)]

        if cfg.use_maccs:
            blocks.append(_fp_block(smiles, "maccs", 167))
            names += [f"maccs_{i}" for i in range(167)]

        if cfg.use_fragments:
            for col, tag in [("warhead_smiles", "wh"), ("linker_smiles", "lk"),
                             ("e3_ligase_smiles", "e3l")]:
                if col not in df.columns:
                    continue
                blocks.append(_fp_block(df[col], "morgan", cfg.fragment_bits))
                names += [f"{tag}_{i}" for i in range(cfg.fragment_bits)]
                # An explicit presence flag: zeros from a missing fragment and zeros
                # from a real all-zero fingerprint are otherwise indistinguishable.
                present = df[col].notna().to_numpy(dtype=np.float32).reshape(-1, 1)
                blocks.append(present)
                names.append(f"{tag}_present")

        if cfg.use_descriptors:
            blocks.append(_descriptor_block(smiles))
            names += [f"desc_{n}" for n in _DESCRIPTORS]
            # PROTAC-DB's own precomputed descriptors, where present.
            db_cols = [c for c in ("mw", "xlogp3", "heavy_atoms", "rings", "hba",
                                   "hbd", "rotatable_bonds", "tpsa") if c in df.columns]
            if db_cols:
                blocks.append(df[db_cols].to_numpy(dtype=np.float32))
                names += [f"db_{c}" for c in db_cols]

        if cfg.use_assay_context:
            cat_block, cat_names = self._encode_categories(df)
            if cat_block.shape[1]:
                blocks.append(cat_block)
                names += cat_names
            hours = pd.to_numeric(df.get("treatment_hours"), errors="coerce")
            blocks.append(np.column_stack([
                hours.to_numpy(dtype=np.float32),
                np.log1p(hours.clip(lower=0)).to_numpy(dtype=np.float32),
                hours.notna().to_numpy(dtype=np.float32),
            ]))
            names += ["treatment_hours", "treatment_hours_log1p", "treatment_hours_present"]

        return blocks, names

    # -- public API -----------------------------------------------------------

    def _fit_from_matrix(self, X: np.ndarray, names: list[str]) -> None:
        # Medians come from TRAIN ONLY and are reused verbatim at transform time.
        medians = np.nanmedian(X, axis=0)
        self._medians = np.where(np.isnan(medians), 0.0, medians)
        self._names = names
        self._fitted = True
        log.info("featuriser fitted: %d features", X.shape[1])

    def fit(self, df: pd.DataFrame) -> "Featuriser":
        self._fit_categories(df)
        blocks, names = self._blocks(df)
        self._fit_from_matrix(np.hstack(blocks), names)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("call fit() on the training fold first")
        blocks, names = self._blocks(df)
        if names != self._names:
            raise RuntimeError("feature layout changed between fit and transform")
        return self._impute(np.hstack(blocks))

    def _impute(self, X: np.ndarray) -> np.ndarray:
        bad = ~np.isfinite(X)
        if bad.any():
            X[bad] = np.broadcast_to(self._medians, X.shape)[bad]
        return X

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Fit and transform in a single pass over the frame.

        `fit(df).transform(df)` builds the same ~3,600-column matrix twice. Per fold
        that is one wasted full build of the training frame, and across a protocol it
        is the single largest avoidable cost in the harness. The discipline is
        unchanged: medians and category vocabularies still come from this frame alone,
        which at call sites is always the training fold.
        """
        self._fit_categories(df)
        blocks, names = self._blocks(df)
        X = np.hstack(blocks)
        self._fit_from_matrix(X, names)
        return self._impute(X)

    @property
    def feature_names(self) -> list[str]:
        return list(self._names)
