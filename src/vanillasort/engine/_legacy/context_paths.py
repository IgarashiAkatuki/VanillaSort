"""Self-contained path and JSON helpers for VanillaSort engine."""
from __future__ import annotations

import json
from pathlib import Path

from vanillasort.checkpoints import DEFAULT_EVENT_POLICY, default_scorer_weights_path

HERE = default_scorer_weights_path().parent
OLD = HERE


def obj(path):
    p = Path(path)
    if p.name == "freeze.json" and not p.exists():
        return {"policy": list(DEFAULT_EVENT_POLICY)}
    return json.loads(p.read_text(encoding="utf-8-sig"))


def write(path, value):
    import numpy as np

    def plain(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, default=plain, allow_nan=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)
