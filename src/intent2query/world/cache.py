"""Lightweight scene cache (jsonl/pickle). Parquet is intentionally optional."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterable

from intent2query.world.schemas import Scene


def save_scenes_pickle(scenes: Iterable[Scene], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        pickle.dump(list(scenes), f)


def load_scenes_pickle(path: str | Path) -> list[Scene]:
    with Path(path).open("rb") as f:
        return pickle.load(f)
