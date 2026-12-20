"""
se3_protacs.py -- run the published SE(3)-PROTACs checkpoint on its own data.

This is a *reproduction wrapper*, not a reimplementation. Everything that touches
featurisation is copied verbatim from the upstream repository
(github.com/drugparadigm/SE3-protacs, vendored at ``--repo``) so that a silent
difference in preprocessing cannot be mistaken for a difference in model quality:

  * ``mol2graph`` and ``collater``  -- copied character-for-character from their
    ``dataset.py`` (see ``_UPSTREAM_SHA`` checks below). The only change is
    ``eval(...)`` -> ``float(...)`` on the three mol2 coordinate fields, which is
    behaviourally identical for numeric text and avoids executing file contents.
  * The ESM embedder -- same model (``esm2_t6_8M_UR50D``), same representation
    layer (6), same BOS/EOS stripping as their ``utils.ESMEmbedder``. Cached by
    sequence string; there are only 137 distinct target sequences in the whole
    table, so caching changes nothing but runtime.
  * The architecture -- built exactly as their ``test.py``/``main.py`` build it
    (``GraphTransformer(num_embeddings=10, dim=128)`` x3, ``Model(dim=320)``), and
    the checkpoint is loaded with ``strict=True`` so an architecture mismatch is
    an error rather than a silently randomly-initialised branch.
  * The score -- ``softmax(logits)[:, 1]``, the predicted class ``argmax(logits)``,
    exactly as their ``train.valids`` and ``test.py`` do.

Their ``dataset.py`` is not imported directly only because it pulls in
``utils.py``, which imports OpenBabel at module scope; OpenBabel is needed solely
to *generate* the ``.mol2`` files, which ship pre-generated in ``data/mol2_files``.
Pass ``--verify-upstream`` to assert that the vendored source of the copied
functions still matches what this file reproduces.

Evaluation sets
---------------
``--eval-set published``  rows of ``data/test.csv`` -- the held-out tenth of the
                         random 80/10/10 split that ``main.py`` actually trains
                         against, i.e. the set the shipped checkpoint was selected
                         and reported on.
``--eval-set identity``  rows of ``data/1979_samples.csv`` with ``split == "test"``
                         -- the later, sequence-identity-aware split, which the
                         shipped checkpoint has *seen in training* (quantified in
                         the output as ``contamination``). Read it as a ceiling.
``--eval-set both``      both of the above, in one JSON.

Usage
-----
    python -m src.baselines.se3_protacs --eval-set both \
        --repo /mnt/e/Protac/SE3KHUB2/SE3-protacs \
        --out reports/baseline_se3_protacs.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("se3_protacs")

LIGAND_ATOM_TYPE = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
EDGE_ATTR = {"1": 1, "2": 2, "3": 3, "ar": 4, "am": 5}

ESM_MODEL = "esm2_t6_8M_UR50D"
ESM_REPR_LAYER = 6
CHECKPOINT_NAME = "SE(3)-PROTACs.pt"


# --------------------------------------------------------------------------
# Preprocessing -- copied from upstream dataset.py
# --------------------------------------------------------------------------

def mol2graph(path, ATOM_TYPE):
    """Verbatim from upstream ``dataset.mol2graph`` (eval -> float, see module doc)."""
    import torch
    from torch_geometric.data import Data
    from torch_geometric.utils import to_scipy_sparse_matrix

    with open(path) as f:
        lines = f.readlines()
    try:
        atom_end_line = lines.index("@<TRIPOS>UNITY_ATOM_ATTR\n")
    except ValueError:
        atom_end_line = lines.index("@<TRIPOS>BOND\n")

    atom_lines = lines[lines.index("@<TRIPOS>ATOM\n") + 1:atom_end_line]
    bond_lines = lines[lines.index("@<TRIPOS>BOND\n") + 1:]
    atoms = []
    positions = []
    for atom in atom_lines:
        ele = atom.split()[5].split(".")[0]
        atoms.append(ATOM_TYPE.index(ele)
                     if ele in ATOM_TYPE
                     else len(ATOM_TYPE))
        positions.append([float(atom.split()[2]), float(atom.split()[3]),
                          float(atom.split()[4])])
    edge_1 = [int(i.split()[1]) - 1 for i in bond_lines]
    edge_2 = [int(i.split()[2]) - 1 for i in bond_lines]
    edge_attr = [EDGE_ATTR[i.split()[3]] for i in bond_lines]
    x = torch.tensor(atoms)
    edge_idx = torch.tensor([edge_1 + edge_2, edge_2 + edge_1])
    edge_attr = torch.tensor(edge_attr + edge_attr)

    positions = torch.tensor(positions)
    tdEdge = to_scipy_sparse_matrix(edge_idx, edge_attr).todense()
    tdEdge = torch.from_numpy(np.array(tdEdge, dtype=np.float32).flatten())
    graph = Data(x=x, pos=positions, edge=tdEdge)

    return graph


def collater(data_list):
    """Verbatim from upstream ``dataset.collater``."""
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from torch_geometric.data import Batch

    batch = {}
    ligase_ligand = [x["ligase_ligand"] for x in data_list]
    ligase = [x["ligase"] for x in data_list]
    target_ligand = [x["target_ligand"] for x in data_list]
    target = [x["target"] for x in data_list]
    linker = [x["linker"] for x in data_list]
    label = [x["label"] for x in data_list]

    batch["ligase_ligand"] = Batch.from_data_list(ligase_ligand)
    batch["ligase"] = pad_sequence(ligase, batch_first=True)
    batch["target_ligand"] = Batch.from_data_list(target_ligand)
    batch["target"] = pad_sequence(target, batch_first=True)
    batch["linker"] = Batch.from_data_list(linker)
    batch["label"] = torch.tensor(label)
    return batch


class ESMEmbedder:
    """Same model / layer / slicing as upstream ``utils.ESMEmbedder``, with a cache."""

    def __init__(self, model_name: str = ESM_MODEL, device: str = "cpu"):
        import esm
        import torch
        self.torch = torch
        self.model, self.alphabet = esm.pretrained.load_model_and_alphabet(model_name)
        self.batch_converter = self.alphabet.get_batch_converter()
        self.model.eval().to(device)
        self.device = device
        self.repr_layer = ESM_REPR_LAYER
        self._cache: dict[str, object] = {}

    def embed_sequence(self, seq: str):
        hit = self._cache.get(seq)
        if hit is not None:
            return hit
        _, _, batch_tokens = self.batch_converter([("protein", seq)])
        batch_tokens = batch_tokens.to(self.device)
        with self.torch.no_grad():
            results = self.model(batch_tokens, repr_layers=[self.repr_layer],
                                 return_contacts=False)
        rep = results["representations"][self.repr_layer][0, 1:-1]
        self._cache[seq] = rep
        return rep


# --------------------------------------------------------------------------
# Upstream-source verification
# --------------------------------------------------------------------------

def _normalise_source(src: str) -> list[str]:
    """
    Reduce a function to a comparable token stream: drop the docstring, drop
    comments, apply the one documented substitution (``eval`` -> ``float``), drop
    the function-local import statements our copies add, and normalise whitespace.
    """
    import ast

    tree = ast.parse(src.strip())
    fn = tree.body[0]
    body = list(fn.body)
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        body = body[1:]                      # docstring
    body = [n for n in body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    text = "\n".join(ast.unparse(n) for n in body)
    text = re.sub(r"\beval\(", "float(", text)
    return [t for t in re.split(r"(\W)", text) if t.strip()]


def verify_upstream(repo: Path) -> dict:
    """
    Check that the preprocessing copied into this file still matches the vendored
    upstream source, token for token, after dropping docstrings/comments/imports
    and applying the documented ``eval`` -> ``float`` substitution.

    Returns a report instead of raising, so a mismatch is *recorded in the output*
    rather than turning into a crash somebody re-runs until it passes.
    """
    import inspect

    src = (repo / "dataset.py").read_text()
    out = {"upstream_file": str(repo / "dataset.py")}
    for name, ours in (("mol2graph", mol2graph), ("collater", collater)):
        m = re.search(rf"^def {name}\(.*?(?=\n(?:def |class )|\Z)", src, re.S | re.M)
        if not m:
            out[name] = {"upstream_found": False}
            continue
        try:
            theirs_tokens = _normalise_source(m.group(0))
            ours_tokens = _normalise_source(inspect.getsource(ours))
        except SyntaxError as exc:
            out[name] = {"upstream_found": True, "parse_error": repr(exc)}
            continue
        same = theirs_tokens == ours_tokens
        entry = {"upstream_found": True, "token_identical": same,
                 "n_tokens_upstream": len(theirs_tokens),
                 "n_tokens_ours": len(ours_tokens)}
        if not same:
            import difflib
            entry["first_differences"] = [
                line for line in difflib.unified_diff(theirs_tokens, ours_tokens,
                                                      "upstream", "ours", n=0, lineterm="")
            ][:40]
        out[name] = entry
    return out


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

def load_model(repo: Path, device: str = "cpu"):
    """Build the architecture exactly as upstream ``test.load_trained_model`` does."""
    import torch
    sys.path.insert(0, str(repo))
    from model import ESMWrapper, GraphTransformer, Model  # noqa: E402  (upstream)

    ESM_DIM = 128
    model = Model(
        ligase_ligand_model=GraphTransformer(num_embeddings=10, dim=ESM_DIM),
        ligase_model=ESMWrapper(),
        target_ligand_model=GraphTransformer(num_embeddings=10, dim=ESM_DIM),
        target_model=ESMWrapper(),
        linker_model=GraphTransformer(num_embeddings=10, dim=ESM_DIM),
        dim=320,
    )
    ckpt_path = repo / "model" / CHECKPOINT_NAME
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    # strict=True: a shape or key mismatch must be an error, never a silent
    # randomly-initialised branch that would look like "the model just isn't good".
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    meta = {
        "checkpoint": str(ckpt_path),
        "checkpoint_keys": sorted(k for k in ckpt if k != "model_state_dict")
                           if isinstance(ckpt, dict) else [],
        "checkpoint_epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "checkpoint_val_auroc": ckpt.get("val_auroc") if isinstance(ckpt, dict) else None,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
    }
    return model, meta


def _build_sample(row: pd.Series, mol2_dir: Path, esm: ESMEmbedder) -> dict:
    cid = row["compound id"]
    return {
        "ligase_ligand": mol2graph(mol2_dir / f"e3_ligand_{cid}.mol2", LIGAND_ATOM_TYPE),
        "ligase": esm.embed_sequence(row["e3_ligase_sequence"]),
        "target_ligand": mol2graph(mol2_dir / f"warhead_{cid}.mol2", LIGAND_ATOM_TYPE),
        "target": esm.embed_sequence(row["target_sequence"]),
        "linker": mol2graph(mol2_dir / f"linker_{cid}.mol2", LIGAND_ATOM_TYPE),
        "label": int(row["label"]),
    }


def score_rows(df: pd.DataFrame, repo: Path, model=None, esm=None,
               device: str = "cpu", batch_size: int = 1) -> pd.DataFrame:
    """Score every row of ``df``; returns the frame plus ``y_score`` / ``y_pred``."""
    import torch

    mol2_dir = repo / "data" / "mol2_files"
    if model is None:
        model, _ = load_model(repo, device)
    if esm is None:
        esm = ESMEmbedder(device=device)

    scores, preds = [], []
    t0 = time.time()
    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start:start + batch_size]
        batch = collater([_build_sample(r, mol2_dir, esm) for _, r in chunk.iterrows()])
        with torch.no_grad():
            logits, _, _ = model(
                batch["ligase_ligand"].to(device),
                batch["ligase"].to(device),
                batch["target_ligand"].to(device),
                batch["target"].to(device),
                batch["linker"].to(device),
            )
            probs = torch.softmax(logits, dim=1)
        scores.extend(probs[:, 1].cpu().tolist())
        preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
        if (start // max(batch_size, 1)) % 20 == 0:
            log.info("scored %d/%d (%.1fs)", start + len(chunk), len(df), time.time() - t0)

    out = df.copy()
    out["y_score"] = scores
    out["y_pred"] = preds
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def metrics(y: np.ndarray, p: np.ndarray, yhat: np.ndarray) -> dict:
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score, matthews_corrcoef,
                                 roc_auc_score)
    out = {
        "n": int(len(y)),
        "pos_rate": float(np.mean(y)) if len(y) else None,
        "auroc": None, "auprc": None, "mcc": None,
        "balanced_accuracy": None, "f1": None,
        "accuracy": float(np.mean(yhat == y)) if len(y) else None,
        "confusion_matrix": None,
    }
    if len(y) and len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
        out["mcc"] = float(matthews_corrcoef(y, yhat))
        out["balanced_accuracy"] = float(balanced_accuracy_score(y, yhat))
        out["f1"] = float(f1_score(y, yhat, zero_division=0))
    if len(y):
        cm = confusion_matrix(y, yhat, labels=[0, 1])
        out["confusion_matrix"] = {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                                   "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}
    return out


def evaluate(scored: pd.DataFrame) -> dict:
    y = scored["label"].to_numpy(dtype=int)
    p = scored["y_score"].to_numpy(dtype=float)
    yhat = scored["y_pred"].to_numpy(dtype=int)
    out = {"overall": metrics(y, p, yhat), "by_piden_bin": {}}
    if "piden_bin" in scored.columns:
        for bin_name, grp in scored.groupby(scored["piden_bin"].fillna("no-hit")):
            out["by_piden_bin"][str(bin_name)] = metrics(
                grp["label"].to_numpy(dtype=int),
                grp["y_score"].to_numpy(dtype=float),
                grp["y_pred"].to_numpy(dtype=int),
            )
    return out


# --------------------------------------------------------------------------
# Eval sets
# --------------------------------------------------------------------------

def _contamination(eval_df: pd.DataFrame, repo: Path) -> dict:
    """
    How much of this eval set the shipped checkpoint already saw.

    ``main.py`` trains on ``data/train.csv`` and selects on ``data/val.csv``, so
    anything appearing there is, for this checkpoint, training data.
    """
    d = repo / "data"
    tr = pd.read_csv(d / "train.csv")
    va = pd.read_csv(d / "val.csv")
    seen_ids = set(tr["compound id"]) | set(va["compound id"])
    key_cols = ["compound id", "label", "target_sequence", "warhead_smiles",
                "linker_smiles", "e3_ligase_smiles"]
    seen_rows = set(map(tuple, pd.concat([tr, va])[key_cols].astype(str).values))
    rows = list(map(tuple, eval_df[key_cols].astype(str).values))
    return {
        "checkpoint_train_files": ["data/train.csv", "data/val.csv"],
        "n_eval": int(len(eval_df)),
        "frac_compound_ids_in_checkpoint_train": round(
            float(eval_df["compound id"].isin(seen_ids).mean()), 4),
        "n_exact_rows_in_checkpoint_train": int(sum(r in seen_rows for r in rows)),
    }


def load_eval_set(name: str, repo: Path) -> tuple[pd.DataFrame, dict]:
    d = repo / "data"
    full = pd.read_csv(d / "1979_samples.csv", low_memory=False)
    if name == "identity":
        df = full[full["split"] == "test"].reset_index(drop=True)
        note = ("rows of 1979_samples.csv with split=='test': the sequence-identity-"
                "aware split. The shipped checkpoint was NOT trained against this "
                "split -- see 'contamination'.")
    elif name == "published":
        te = pd.read_csv(d / "test.csv")
        # recover piden_bin / split / uniprot for these rows from the master table
        key = ["compound id", "label", "target_sequence", "warhead_smiles",
               "linker_smiles", "e3_ligase_smiles"]
        extra = (full[key + ["piden_bin", "piden", "split", "uniprot", "E3 Ligase"]]
                 .drop_duplicates(subset=key))
        df = te.merge(extra, on=key, how="left")
        note = ("rows of data/test.csv: the held-out tenth of the random 80/10/10 "
                "split that main.py actually trains against, i.e. the set the "
                "shipped checkpoint was selected on.")
    else:
        raise ValueError(f"unknown eval set {name!r}")
    meta = {"eval_set": name, "note": note, "n_rows": int(len(df)),
            "pos_rate": round(float(df["label"].mean()), 4),
            "contamination": _contamination(df, repo)}
    return df, meta


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="/mnt/e/Protac/SE3KHUB2/SE3-protacs",
                    help="vendored clone of drugparadigm/SE3-protacs")
    ap.add_argument("--eval-set", default="both",
                    choices=["published", "identity", "both"])
    ap.add_argument("--out", default="reports/baseline_se3_protacs.json")
    ap.add_argument("--pred-dir", default="reports",
                    help="where per-row predictions CSVs are written")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None,
                    help="score only the first N rows (smoke test)")
    ap.add_argument("--verify-upstream", action="store_true", default=True)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    repo = Path(args.repo)

    report: dict = {
        "baseline": "SE(3)-PROTACs",
        "source": "https://github.com/drugparadigm/SE3-protacs",
        "repo_path": str(repo),
        "reproduction_status": "pending",
        "claimed_by_authors": {
            "readme_reports_no_metrics": True,
            "note": ("The repository README and the vendored source report no "
                     "numeric performance for the shipped checkpoint, and no paper "
                     "numbers were available offline. The checkpoint's own stored "
                     "validation AUROC is reported under 'model' below; it is the "
                     "only author-produced number available here."),
        },
    }

    try:
        if args.verify_upstream:
            report["upstream_source_check"] = verify_upstream(repo)
        model, model_meta = load_model(repo, args.device)
        report["model"] = model_meta
        esm = ESMEmbedder(device=args.device)
    except Exception as exc:  # noqa: BLE001 -- a failure here IS the result
        import traceback
        report["reproduction_status"] = "failed"
        report["failure"] = {"stage": "load", "error": repr(exc),
                             "traceback": traceback.format_exc()}
        _write(report, args.out)
        log.error("reproduction failed at load: %r", exc)
        return 1

    names = ["published", "identity"] if args.eval_set == "both" else [args.eval_set]
    report["eval_sets"] = {}
    for name in names:
        df, meta = load_eval_set(name, repo)
        if args.limit:
            df = df.head(args.limit)
            meta["limited_to"] = args.limit
        log.info("scoring eval set %r (%d rows)", name, len(df))
        try:
            scored = score_rows(df, repo, model=model, esm=esm,
                                device=args.device, batch_size=args.batch_size)
        except Exception as exc:  # noqa: BLE001
            import traceback
            meta["status"] = "failed"
            meta["failure"] = {"error": repr(exc), "traceback": traceback.format_exc()}
            report["eval_sets"][name] = meta
            log.error("eval set %r failed: %r", name, exc)
            continue
        pred_path = Path(args.pred_dir) / f"se3_protacs_preds_{name}.csv"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        keep = [c for c in ["compound id", "uniprot", "E3 Ligase", "piden", "piden_bin",
                            "split", "label", "y_score", "y_pred"] if c in scored.columns]
        scored[keep].to_csv(pred_path, index=False)
        meta["status"] = "ok"
        meta["predictions_csv"] = str(pred_path)
        meta["metrics"] = evaluate(scored)
        report["eval_sets"][name] = meta

    ok = [n for n, m in report["eval_sets"].items() if m.get("status") == "ok"]
    report["reproduction_status"] = "ok" if len(ok) == len(names) else (
        "partial" if ok else "failed")
    _write(report, args.out)
    return 0 if ok else 1


def _write(report: dict, out: str) -> None:
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2))
    log.info("wrote %s", p)


if __name__ == "__main__":
    raise SystemExit(main())
