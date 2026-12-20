"""
manifest.py -- provenance record for every experiment run.

A reported number is only reproducible if you can recover exactly what produced it:
which data (by content, not by filename), which code, which config, which seed, which
library versions. The old tree got this half-right once -- GIN/checkpoints/eval_report.json
hashed its split files -- and nowhere else.

Usage:

    from manifest import Manifest
    m = Manifest.begin("benchmark", config=vars(args), seed=args.seed)
    m.add_input("data/curated.csv")
    ...
    m.finish(outputs=["reports/full_summary.csv"], metrics={"auroc": 0.878})
    m.write("reports/full_manifest.json")

Two runs of the same config against the same data must produce the same
`inputs_digest`. If they don't, something unrecorded changed.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def frame_sha256(df) -> str:
    """
    Content hash of a DataFrame, independent of row order and column order.

    Row order is not part of a dataset's identity, but it does change a naive hash,
    so a reordered file would otherwise look like different data.
    """
    import pandas as pd  # local import: keeps manifest importable without pandas

    ordered = df.reindex(sorted(df.columns), axis=1)
    as_text = ordered.astype("string").fillna("<NA>")
    row_hashes = sorted(
        hashlib.sha256("|".join(row).encode("utf-8")).hexdigest()
        for row in as_text.itertuples(index=False, name=None)
    )
    h = hashlib.sha256()
    h.update(",".join(sorted(ordered.columns)).encode("utf-8"))
    for rh in row_hashes:
        h.update(rh.encode("ascii"))
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def git_state() -> dict:
    """Commit and cleanliness. A dirty tree is recorded, not hidden."""
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
        "dirty_files": [ln[3:] for ln in (status or "").splitlines()][:40] or None,
    }


def library_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "pandas", "sklearn", "rdkit", "lightgbm", "xgboost", "scipy"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[name] = None
    return out


@dataclass
class Manifest:
    kind: str
    config: dict = field(default_factory=dict)
    seed: int | None = None
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    git: dict = field(default_factory=git_state)
    libraries: dict = field(default_factory=library_versions)

    @classmethod
    def begin(cls, kind: str, config: dict | None = None, seed: int | None = None) -> "Manifest":
        return cls(kind=kind, config=dict(config or {}), seed=seed)

    def add_input(self, path: str | Path) -> "Manifest":
        p = Path(path)
        self.inputs[str(p).replace("\\", "/")] = file_sha256(p) if p.is_file() else "MISSING"
        return self

    def add_frame(self, name: str, df) -> "Manifest":
        """Record a DataFrame that was built in memory rather than read from disk."""
        self.inputs[f"frame:{name}"] = frame_sha256(df)
        return self

    def note(self, text: str) -> "Manifest":
        self.notes.append(text)
        return self

    @property
    def inputs_digest(self) -> str:
        """One hash over every input, for quick run-to-run comparison."""
        joined = json.dumps(self.inputs, sort_keys=True)
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()

    def finish(self, outputs: list[str | Path] | None = None,
               metrics: dict | None = None) -> "Manifest":
        self.finished_at = time.time()
        for path in outputs or []:
            p = Path(path)
            self.outputs[str(p).replace("\\", "/")] = file_sha256(p) if p.is_file() else "MISSING"
        if metrics:
            self.metrics.update(metrics)
        return self

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "seed": self.seed,
            "config": self.config,
            "git": self.git,
            "libraries": self.libraries,
            "inputs": self.inputs,
            "inputs_digest": self.inputs_digest,
            "outputs": self.outputs,
            "metrics": self.metrics,
            "notes": self.notes or None,
            "started_at": self.started_at,
            "duration_sec": None if self.finished_at is None
            else round(self.finished_at - self.started_at, 2),
        }

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p
