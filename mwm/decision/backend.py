"""Decision backend loading helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from mwm.decision.model import DecisionModel
from mwm.decision.neural_model import NeuralDecisionModel

logger = logging.getLogger(__name__)


def detect_decision_backend(path: str | Path) -> Optional[str]:
    """Detect the serialized decision backend in a model directory."""
    path = Path(path)
    meta_path = path / "decision_meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        backend = meta.get("backend")
        if backend in {"lightgbm", "neural"}:
            return backend

    if (path / "neural_decision.pt").exists():
        return "neural"

    if any((path / f"{head}.txt").exists() for head in DecisionModel.HEAD_NAMES):
        return "lightgbm"

    return None


def load_decision_backend(
    path: str | Path,
    backend: str = "auto",
    device: str = "cpu",
):
    """Load the configured decision backend from disk."""
    path = Path(path)
    resolved = detect_decision_backend(path) if backend == "auto" else backend

    if resolved == "neural":
        model = NeuralDecisionModel()
        model.load(path, device=device)
        return model

    if resolved == "lightgbm":
        model = DecisionModel()
        model.load(path)
        return model

    if resolved is None:
        logger.warning(
            "No serialized decision backend found at %s; using untrained neural fallback",
            path,
        )
        return NeuralDecisionModel()

    raise ValueError(f"Unsupported decision backend: {resolved}")
