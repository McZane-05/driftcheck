"""User settings, including the single global random seed."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Settings:
    """All options that affect results. Saved with every session."""

    seed: int = 42
    alpha: float = 0.05
    psi_bins: int = 10
    psi_threshold: float = 0.2
    mmd_permutations: int = 200
    mmd_max_rows: int = 1000
    classifier_folds: int = 5
    auc_threshold: float = 0.6

    def save(self, path: str | Path) -> None:
        """Write the settings to a JSON file."""
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Settings":
        """Read settings from a JSON file written by save()."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
