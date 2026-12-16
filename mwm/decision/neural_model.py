"""Neural decision backend for MWM.

This keeps the runtime decision contract stable while replacing the separate
LightGBM stack with one small multi-head neural model.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mwm.decision.model import DecisionOutput

logger = logging.getLogger(__name__)


@dataclass
class NeuralDecisionModelConfig:
    """Configuration for the neural decision backend."""

    input_dim: int = 162
    hidden_dims: List[int] = field(default_factory=lambda: [192, 96])
    dropout: float = 0.10
    activation: str = "gelu"
    threshold_confidence: float = 0.55
    threshold_tradability: float = 0.55
    threshold_utility: float = 0.0
    feature_names: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "NeuralDecisionModelConfig":
        allowed = cls.__dataclass_fields__.keys()
        filtered = {key: value for key, value in raw.items() if key in allowed}
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NeuralDecisionModel(nn.Module):
    """Small shared-trunk neural decision model.

    Heads:
    - direction_logit: probability market moves up over the horizon
    - magnitude: expected absolute move in ticks
    - tradability_logit: probability the move survives basic cost filters
    - utility: expected net edge after costs in ticks
    """

    REQUIRED_LABELS = ("direction", "magnitude", "tradability", "utility")

    def __init__(
        self,
        config: Optional[NeuralDecisionModelConfig] = None,
    ) -> None:
        super().__init__()
        self.config = config or NeuralDecisionModelConfig()
        self._training_info: Dict[str, Any] = {}
        self._is_trained = False

        self.input_norm = nn.LayerNorm(self.config.input_dim)
        self.trunk = self._build_trunk()
        last_dim = (
            self.config.hidden_dims[-1]
            if self.config.hidden_dims else self.config.input_dim
        )
        self.direction_head = nn.Linear(last_dim, 1)
        self.magnitude_head = nn.Linear(last_dim, 1)
        self.tradability_head = nn.Linear(last_dim, 1)
        self.utility_head = nn.Linear(last_dim, 1)
        self.eval()

    @property
    def is_trained(self) -> bool:
        """Whether the model has trained or loaded weights."""
        return self._is_trained

    @property
    def device(self) -> torch.device:
        """Device hosting model parameters."""
        return next(self.parameters()).device

    @property
    def feature_names(self) -> List[str]:
        """Ordered feature names used at training time."""
        return list(self.config.feature_names)

    def _build_trunk(self) -> nn.Module:
        dims = [self.config.input_dim, *self.config.hidden_dims]
        if len(dims) == 1:
            return nn.Identity()

        layers: List[nn.Module] = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.LayerNorm(out_dim))
            layers.append(_build_activation(self.config.activation))
            if self.config.dropout > 0.0:
                layers.append(nn.Dropout(self.config.dropout))
        return nn.Sequential(*layers)

    def forward_tensor(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass on tensor inputs."""
        if features.ndim == 1:
            features = features.unsqueeze(0)
        hidden = self.trunk(self.input_norm(features))
        return {
            "direction_logit": self.direction_head(hidden).squeeze(-1),
            "magnitude": F.softplus(self.magnitude_head(hidden).squeeze(-1)),
            "tradability_logit": self.tradability_head(hidden).squeeze(-1),
            "utility": self.utility_head(hidden).squeeze(-1),
        }

    def fit(
        self,
        train_features: np.ndarray,
        train_labels: Dict[str, np.ndarray],
        val_features: Optional[np.ndarray] = None,
        val_labels: Optional[Dict[str, np.ndarray]] = None,
        batch_size: int = 512,
        max_epochs: int = 40,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 8,
        device: str = "cpu",
        loss_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Fit the neural decision model."""
        _validate_label_dict(train_labels, self.REQUIRED_LABELS)
        if train_features.shape[1] != self.config.input_dim:
            raise ValueError(
                f"Feature dim {train_features.shape[1]} does not match model "
                f"input_dim {self.config.input_dim}"
            )
        if val_features is not None:
            _validate_label_dict(val_labels or {}, self.REQUIRED_LABELS)
            if val_features.shape[1] != self.config.input_dim:
                raise ValueError(
                    f"Validation feature dim {val_features.shape[1]} does not "
                    f"match model input_dim {self.config.input_dim}"
                )

        self.to(device)
        self.train()

        weights = {
            "direction": 1.0,
            "magnitude": 0.5,
            "tradability": 1.0,
            "utility": 1.0,
        }
        if loss_weights:
            weights.update(loss_weights)

        train_x = torch.as_tensor(train_features, dtype=torch.float32, device=device)
        train_y = _to_tensor_labels(train_labels, device=device)
        val_x = (
            torch.as_tensor(val_features, dtype=torch.float32, device=device)
            if val_features is not None else None
        )
        val_y = _to_tensor_labels(val_labels or {}, device=device) if val_labels else None

        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_val_loss = float("inf")
        best_epoch = -1
        stale_epochs = 0

        for epoch in range(max_epochs):
            permutation = torch.randperm(train_x.shape[0], device=device)
            epoch_loss = 0.0

            for start in range(0, train_x.shape[0], batch_size):
                batch_idx = permutation[start:start + batch_size]
                outputs = self.forward_tensor(train_x[batch_idx])
                batch_targets = {
                    key: value[batch_idx] for key, value in train_y.items()
                }
                loss, _ = self._compute_loss(outputs, batch_targets, weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach().cpu()) * len(batch_idx)

            train_loss = epoch_loss / max(train_x.shape[0], 1)
            metrics = {"train_loss": train_loss}

            if val_x is not None and val_y is not None:
                val_loss, val_parts = self.evaluate_loss(val_x, val_y, weights)
                metrics["val_loss"] = val_loss
                metrics.update({f"val_{k}": v for k, v in val_parts.items()})

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self.state_dict().items()
                    }
                    stale_epochs = 0
                else:
                    stale_epochs += 1

                logger.info(
                    "Neural decision epoch %d/%d: train_loss=%.4f val_loss=%.4f",
                    epoch + 1,
                    max_epochs,
                    train_loss,
                    val_loss,
                )

                if stale_epochs >= patience:
                    logger.info(
                        "Early stopping neural decision training at epoch %d",
                        epoch + 1,
                    )
                    break
            else:
                logger.info(
                    "Neural decision epoch %d/%d: train_loss=%.4f",
                    epoch + 1,
                    max_epochs,
                    train_loss,
                )

        if best_state is not None:
            self.load_state_dict(best_state)
        else:
            best_val_loss = train_loss
            best_epoch = epoch

        self.eval()
        self._is_trained = True
        self._training_info = {
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss),
            "epochs_trained": int(epoch + 1),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
        }
        return dict(self._training_info)

    @torch.no_grad()
    def evaluate_loss(
        self,
        features: torch.Tensor,
        labels: Dict[str, torch.Tensor],
        loss_weights: Optional[Dict[str, float]] = None,
    ) -> tuple[float, Dict[str, float]]:
        """Evaluate loss on already-tensorized inputs."""
        self.eval()
        outputs = self.forward_tensor(features)
        loss, loss_parts = self._compute_loss(
            outputs,
            labels,
            loss_weights or {
                "direction": 1.0,
                "magnitude": 0.5,
                "tradability": 1.0,
                "utility": 1.0,
            },
        )
        return float(loss.detach().cpu()), loss_parts

    def _compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        loss_weights: Dict[str, float],
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        direction_loss = F.binary_cross_entropy_with_logits(
            outputs["direction_logit"],
            targets["direction"],
        )
        magnitude_loss = F.smooth_l1_loss(
            outputs["magnitude"],
            targets["magnitude"],
        )
        tradability_loss = F.binary_cross_entropy_with_logits(
            outputs["tradability_logit"],
            targets["tradability"],
        )
        utility_loss = F.smooth_l1_loss(
            outputs["utility"],
            targets["utility"],
        )

        total = (
            loss_weights["direction"] * direction_loss
            + loss_weights["magnitude"] * magnitude_loss
            + loss_weights["tradability"] * tradability_loss
            + loss_weights["utility"] * utility_loss
        )
        parts = {
            "direction": float(direction_loss.detach().cpu()),
            "magnitude": float(magnitude_loss.detach().cpu()),
            "tradability": float(tradability_loss.detach().cpu()),
            "utility": float(utility_loss.detach().cpu()),
        }
        return total, parts

    @torch.no_grad()
    def predict(
        self,
        features: np.ndarray,
        threshold_confidence: Optional[float] = None,
        threshold_tradability: Optional[float] = None,
        threshold_novelty: float = float("inf"),
        novelty_scores: Optional[np.ndarray] = None,
        threshold_utility: Optional[float] = None,
    ) -> List[DecisionOutput]:
        """Predict `DecisionOutput` objects from feature vectors."""
        if not self.is_trained:
            raise RuntimeError("Neural decision model not trained.")

        raw = self.predict_raw(features)
        threshold_confidence = (
            self.config.threshold_confidence
            if threshold_confidence is None else threshold_confidence
        )
        threshold_tradability = (
            self.config.threshold_tradability
            if threshold_tradability is None else threshold_tradability
        )
        threshold_utility = (
            self.config.threshold_utility
            if threshold_utility is None else threshold_utility
        )

        results: List[DecisionOutput] = []
        n = len(raw["direction"])
        novelty = novelty_scores if novelty_scores is not None else np.zeros(n)
        for i in range(n):
            direction_prob = float(raw["direction"][i])
            direction = 1 if direction_prob >= 0.5 else -1
            magnitude = float(max(0.0, raw["magnitude"][i]))
            confidence = float(raw["confidence"][i])
            tradability = float(raw["tradability"][i])
            utility = float(raw["utility"][i])
            should_abstain = (
                confidence < threshold_confidence
                or tradability < threshold_tradability
                or utility < threshold_utility
                or novelty[i] > threshold_novelty
            )
            results.append(DecisionOutput(
                direction=direction,
                magnitude=magnitude,
                confidence=confidence,
                tradability=tradability,
                abstention=bool(should_abstain),
                raw_scores={
                    "direction": direction_prob,
                    "magnitude": magnitude,
                    "confidence": confidence,
                    "tradability": tradability,
                    "abstention": float(should_abstain),
                    "utility": utility,
                },
            ))
        return results

    @torch.no_grad()
    def predict_raw(self, features: np.ndarray) -> Dict[str, np.ndarray]:
        """Predict raw arrays from feature vectors."""
        if not self.is_trained:
            raise RuntimeError("Neural decision model not trained.")

        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[1] != self.config.input_dim:
            raise ValueError(
                f"Feature dim {x.shape[1]} does not match model input_dim "
                f"{self.config.input_dim}"
            )

        tensor = torch.from_numpy(x).to(self.device)
        outputs = self.forward_tensor(tensor)
        direction_prob = torch.sigmoid(outputs["direction_logit"]).cpu().numpy()
        tradability_prob = torch.sigmoid(outputs["tradability_logit"]).cpu().numpy()
        magnitude = outputs["magnitude"].cpu().numpy()
        utility = outputs["utility"].cpu().numpy()
        confidence = np.abs(direction_prob - 0.5) * 2.0
        abstention = (
            (confidence < self.config.threshold_confidence)
            | (tradability_prob < self.config.threshold_tradability)
            | (utility < self.config.threshold_utility)
        ).astype(np.float32)
        return {
            "direction": direction_prob.astype(np.float64),
            "magnitude": magnitude.astype(np.float64),
            "confidence": confidence.astype(np.float64),
            "tradability": tradability_prob.astype(np.float64),
            "abstention": abstention.astype(np.float64),
            "utility": utility.astype(np.float64),
        }

    def count_parameters(self) -> Dict[str, int]:
        """Count trainable parameters per component."""
        counts = {
            "trunk": sum(
                param.numel()
                for name, param in self.named_parameters()
                if name.startswith("input_norm") or name.startswith("trunk")
            ),
            "direction": sum(param.numel() for param in self.direction_head.parameters()),
            "magnitude": sum(param.numel() for param in self.magnitude_head.parameters()),
            "tradability": sum(
                param.numel() for param in self.tradability_head.parameters()
            ),
            "utility": sum(param.numel() for param in self.utility_head.parameters()),
        }
        counts["total"] = int(sum(counts.values()))
        return {key: int(value) for key, value in counts.items()}

    def save(self, path: str | Path) -> None:
        """Save model weights and metadata."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "training_info": self._training_info,
            },
            path / "neural_decision.pt",
        )
        with open(path / "neural_decision_config.json", "w") as f:
            json.dump(self.config.to_dict(), f, indent=2)
        with open(path / "decision_meta.json", "w") as f:
            json.dump(
                {
                    "backend": "neural",
                    "feature_names": self.feature_names,
                    "training_info": self._training_info,
                    "parameter_counts": self.count_parameters(),
                },
                f,
                indent=2,
            )
        logger.info("Saved neural decision model to %s", path)

    def load(self, path: str | Path, device: str = "cpu") -> None:
        """Load model weights and metadata from disk."""
        path = Path(path)
        config_path = path / "neural_decision_config.json"
        checkpoint_path = path / "neural_decision.pt"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing neural decision config: {config_path}")
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing neural decision checkpoint: {checkpoint_path}")

        with open(config_path) as f:
            config = NeuralDecisionModelConfig.from_dict(json.load(f))

        self.__init__(config=config)
        payload = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
        state_dict = payload["state_dict"] if "state_dict" in payload else payload
        self.load_state_dict(state_dict)
        self._training_info = payload.get("training_info", {})
        self._is_trained = True
        self.to(device)
        self.eval()
        logger.info("Loaded neural decision model from %s", path)


def _build_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    return nn.GELU()


def _validate_label_dict(labels: Dict[str, np.ndarray], required: tuple[str, ...]) -> None:
    missing = [name for name in required if name not in labels]
    if missing:
        raise ValueError(f"Missing required labels: {missing}")


def _to_tensor_labels(
    labels: Dict[str, np.ndarray],
    device: str,
) -> Dict[str, torch.Tensor]:
    return {
        key: torch.as_tensor(value, dtype=torch.float32, device=device)
        for key, value in labels.items()
    }
