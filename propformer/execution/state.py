"""Atomic JSON state and CSV trade log."""
from __future__ import annotations

import csv
from dataclasses import fields
from pathlib import Path

from ..types import Trade
from ..utils import atomic_write_json, get_logger, read_json

log = get_logger(__name__)


class StateStore:
    """One JSON file, written atomically (a crash never leaves a half-written file)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> dict:
        try:
            d = read_json(self.path, default={})
        except ValueError as e:  # corrupt JSON: refuse to silently start from scratch
            raise RuntimeError(f"state file {self.path} is corrupt ({e}); fix or remove it") from e
        return d or {}

    def save(self, d: dict) -> None:
        atomic_write_json(self.path, d)

    def exists(self) -> bool:
        return self.path.exists()


class TradeLog:
    """Append-only CSV of closed trades."""

    COLUMNS = [f.name for f in fields(Trade)]

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, trade: Trade) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists() or self.path.stat().st_size == 0
        row = trade.to_dict()
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=self.COLUMNS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k) for k in self.COLUMNS})

    def read(self):
        import pandas as pd

        if not self.path.exists():
            return pd.DataFrame(columns=self.COLUMNS)
        return pd.read_csv(self.path)
