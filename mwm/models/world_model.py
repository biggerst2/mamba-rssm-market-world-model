"""MWM v2.1 — Mamba-RSSM World Model.

Implements the DreamerV3-style Recurrent State-Space Model for learning orderbook
dynamics in latent space. Operates entirely on frozen perception representations
(r_t sequences from the perception model).

Architecture:
    Deterministic path:  h_t = GRUCell(h_{t-1}, MLP(concat(z_{t-1}, r_t, c)))
    Posterior:           z_t ~ q(z | h_t, r_t)   [with observation]
    Prior:               z_t ~ p(z | h_t)         [imagination]
    Prediction:          r_{t+1} ~ N(mu, sigma | h_t, z_t)

The recurrent cell is a GRU following DreamerV3's RSSM pattern. The input to the
GRU is preprocessed through Mamba-style gated projections to capture the selective
state-space flavor while maintaining efficient step-by-step recurrence.

State representation:
    h_t in R^h_dim        — deterministic (GRU hidden state)
    z_t: z_cat x z_cls    — stochastic categorical latent (DreamerV3 style)
    s_t = concat(h_t, flatten(z_t))  — combined state for predictions

CRITICAL: This model NEVER sees returns or raw price data. All training is on
r_t sequences from the frozen perception model.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

logger = logging.getLogger(__name__)


# ===================================================================
# Configuration
# ===================================================================


@dataclass
class WorldModelConfig:
    """Configuration for the Mamba-RSSM world model."""

    # State dimensions
    h_dim: int = 256
    z_categories: int = 32
    z_classes: int = 32
    r_dim: int = 128
    c_dim: int = 0

    # GRU recurrent cell
    gru_layers: int = 1

    # Input preprocessing (Mamba-style gating)
    n_input_layers: int = 2
    expand_factor: int = 2
    dropout: float = 0.1

    # Prior / posterior networks
    prior_hidden: int = 256
    posterior_hidden: int = 256

    # Representation predictor
    predictor_hidden: int = 256

    # Categorical latent settings
    unimix_ratio: float = 0.01

    # Symlog
    use_symlog: bool = True

    # Legacy fields kept for config compat (Mamba backbone params)
    n_mamba_layers: int = 4
    d_state: int = 32
    d_conv: int = 4

    @property
    def z_dim(self) -> int:
        """Flattened dimension of stochastic latent z_t."""
        return self.z_categories * self.z_classes

    @property
    def state_dim(self) -> int:
        """Combined state dimension: h_t + flatten(z_t)."""
        return self.h_dim + self.z_dim

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WorldModelConfig":
        """Load config from YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        model_cfg = raw.get("model", {})
        return cls(
            h_dim=model_cfg.get("h_dim", 256),
            z_categories=model_cfg.get("z_categories", 32),
            z_classes=model_cfg.get("z_classes", 32),
            r_dim=model_cfg.get("r_dim", 128),
            c_dim=model_cfg.get("c_dim", 0),
            n_mamba_layers=model_cfg.get("n_mamba_layers", 4),
            d_state=model_cfg.get("d_state", 32),
            d_conv=model_cfg.get("d_conv", 4),
            expand_factor=model_cfg.get("expand_factor", 2),
            dropout=model_cfg.get("dropout", 0.1),
            prior_hidden=model_cfg.get("prior_hidden", 256),
            posterior_hidden=model_cfg.get("posterior_hidden", 256),
            predictor_hidden=model_cfg.get("predictor_hidden", 256),
            unimix_ratio=model_cfg.get("unimix_ratio", 0.01),
            use_symlog=model_cfg.get("use_symlog", True),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "h_dim": self.h_dim,
            "z_categories": self.z_categories,
            "z_classes": self.z_classes,
            "r_dim": self.r_dim,
            "c_dim": self.c_dim,
            "n_mamba_layers": self.n_mamba_layers,
            "d_state": self.d_state,
            "d_conv": self.d_conv,
            "expand_factor": self.expand_factor,
            "dropout": self.dropout,
            "prior_hidden": self.prior_hidden,
            "posterior_hidden": self.posterior_hidden,
            "predictor_hidden": self.predictor_hidden,
            "unimix_ratio": self.unimix_ratio,
            "use_symlog": self.use_symlog,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "WorldModelConfig":
        """Build a config from a loose dict.

        Checkpoints in this repo are not fully uniform. Some training scripts
        save only model fields, others persist extra trainer-only fields, and
        the newer v8 experiments use `expand` instead of `expand_factor`.
        This helper filters to the dataclass surface so artifact loading stays
        centralized instead of re-implementing ad hoc key munging in scripts.
        """
        data = dict(raw)
        if "expand" in data and "expand_factor" not in data:
            data["expand_factor"] = data["expand"]

        allowed = cls.__dataclass_fields__.keys()
        filtered = {key: value for key, value in data.items() if key in allowed}
        return cls(**filtered)


# ===================================================================
# Symlog / Symexp transforms (DreamerV3)
# ===================================================================


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithm: sign(x) * ln(|x| + 1).

    Compresses the scale of targets to improve gradient dynamics for
    predictions that span many orders of magnitude.
    """
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1)."""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


# ===================================================================
# State container
# ===================================================================


class WorldModelState(NamedTuple):
    """Container for the world model state at a single timestep.

    Attributes:
        h: (B, h_dim) — deterministic recurrent state.
        z: (B, z_categories, z_classes) — stochastic categorical latent
           (one-hot or soft probabilities per category).
        logits: (B, z_categories, z_classes) — raw logits used to sample z.
    """
    h: torch.Tensor
    z: torch.Tensor
    logits: torch.Tensor


# ===================================================================
# Gated input preprocessing (Mamba-style)
# ===================================================================


class GatedInputPreprocessor(nn.Module):
    """Mamba-style gated preprocessing for the recurrent cell input.

    Uses a SiLU-gated projection (similar to Mamba's dual-branch architecture)
    to preprocess the concatenated (z, r, c) input before feeding to the GRU.
    This captures the selective gating flavor of Mamba in an efficient cell form.

    Args:
        input_dim: Input feature dimension.
        output_dim: Output feature dimension.
        expand_factor: Internal expansion factor.
        n_layers: Number of gated layers.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        expand_factor: int = 2,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        d_inner = output_dim * expand_factor

        layers = []
        current_dim = input_dim
        for i in range(n_layers):
            is_last = i == n_layers - 1
            out = output_dim if is_last else d_inner
            layers.append(GatedLayer(current_dim, out, dropout))
            current_dim = out

        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (..., input_dim)

        Returns:
            (..., output_dim)
        """
        for layer in self.layers:
            x = layer(x)
        return x


class GatedLayer(nn.Module):
    """Single SiLU-gated layer (Mamba-style dual branch)."""

    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim * 2, bias=False)
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xz = self.linear(x)  # (..., 2 * output_dim)
        x_branch, z_branch = xz.chunk(2, dim=-1)
        return self.dropout(self.norm(x_branch * F.silu(z_branch)))


# ===================================================================
# Mamba-RSSM World Model
# ===================================================================


class MambaRSSM(nn.Module):
    """Mamba-RSSM world model (DreamerV3 architecture with gated preprocessing).

    The deterministic path uses a GRU cell with Mamba-style gated input
    preprocessing. The stochastic path uses categorical latents with 1% unimix
    and straight-through Gumbel-Softmax for differentiable sampling.

    Args:
        config: WorldModelConfig with all hyperparameters.
    """

    def __init__(self, config: WorldModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or WorldModelConfig()
        cfg = self.config

        # --- Input preprocessing for deterministic path (with observation) ---
        obs_input_dim = cfg.z_dim + cfg.r_dim + max(cfg.c_dim, 0)
        self.obs_preprocess = GatedInputPreprocessor(
            input_dim=obs_input_dim,
            output_dim=cfg.h_dim,
            expand_factor=cfg.expand_factor,
            n_layers=cfg.n_input_layers,
            dropout=cfg.dropout,
        )

        # --- Input preprocessing for deterministic path (imagination) ---
        img_input_dim = cfg.z_dim + max(cfg.c_dim, 0)
        self.img_preprocess = GatedInputPreprocessor(
            input_dim=img_input_dim,
            output_dim=cfg.h_dim,
            expand_factor=cfg.expand_factor,
            n_layers=cfg.n_input_layers,
            dropout=cfg.dropout,
        )

        # --- GRU recurrent cell for deterministic path ---
        self.gru = nn.GRUCell(cfg.h_dim, cfg.h_dim)

        # --- Prior network: p(z | h_t) ---
        self.prior_net = nn.Sequential(
            nn.Linear(cfg.h_dim, cfg.prior_hidden),
            nn.LayerNorm(cfg.prior_hidden),
            nn.SiLU(),
            nn.Linear(cfg.prior_hidden, cfg.z_categories * cfg.z_classes),
        )

        # --- Posterior network: q(z | h_t, r_t) ---
        self.posterior_net = nn.Sequential(
            nn.Linear(cfg.h_dim + cfg.r_dim, cfg.posterior_hidden),
            nn.LayerNorm(cfg.posterior_hidden),
            nn.SiLU(),
            nn.Linear(cfg.posterior_hidden, cfg.z_categories * cfg.z_classes),
        )

        # --- Representation predictor: predict r_{t+1} from (h_t, z_t) ---
        self.repr_predictor = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.predictor_hidden),
            nn.LayerNorm(cfg.predictor_hidden),
            nn.SiLU(),
            nn.Linear(cfg.predictor_hidden, cfg.predictor_hidden),
            nn.SiLU(),
        )
        self.repr_mean = nn.Linear(cfg.predictor_hidden, cfg.r_dim)
        self.repr_log_std = nn.Linear(cfg.predictor_hidden, cfg.r_dim)

        # --- Gumbel-Softmax temperature (managed externally via anneal) ---
        self.register_buffer("gumbel_tau", torch.tensor(1.0))

        self._frozen = False

    # ---------------------------------------------------------------
    # Categorical latent utilities
    # ---------------------------------------------------------------

    def _apply_unimix(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply 1% uniform mixing to categorical logits (DreamerV3).

        Args:
            logits: (..., z_categories * z_classes) raw logits.

        Returns:
            Mixed logits: (..., z_categories, z_classes).
        """
        cfg = self.config
        shape = logits.shape[:-1]
        logits = logits.view(*shape, cfg.z_categories, cfg.z_classes)

        probs = F.softmax(logits, dim=-1)  # (..., z_cat, z_cls)
        uniform = torch.ones_like(probs) / cfg.z_classes
        mixed = (1.0 - cfg.unimix_ratio) * probs + cfg.unimix_ratio * uniform

        return torch.log(mixed + 1e-8)  # (..., z_categories, z_classes)

    def _sample_z(
        self,
        logits: torch.Tensor,
        tau: Optional[float] = None,
    ) -> torch.Tensor:
        """Sample from categorical latent using straight-through Gumbel-Softmax.

        Args:
            logits: (..., z_categories, z_classes) — mixed logits per category.
            tau: Temperature override. If None, uses self.gumbel_tau.

        Returns:
            z: (..., z_categories, z_classes) — one-hot forward, soft backward.
        """
        if tau is None:
            tau = self.gumbel_tau.item()

        cfg = self.config
        leading = logits.shape[:-2]
        n = math.prod(leading) * cfg.z_categories

        if self.training:
            flat_logits = logits.reshape(n, cfg.z_classes)
            soft = F.gumbel_softmax(flat_logits, tau=tau, hard=True, dim=-1)
            z = soft.reshape(*leading, cfg.z_categories, cfg.z_classes)
        else:
            indices = logits.argmax(dim=-1)  # (..., z_categories)
            z = F.one_hot(indices, cfg.z_classes).float()

        return z

    def _flatten_z(self, z: torch.Tensor) -> torch.Tensor:
        """Flatten z from (..., z_categories, z_classes) to (..., z_dim)."""
        return z.reshape(*z.shape[:-2], -1)

    # ---------------------------------------------------------------
    # State initialization
    # ---------------------------------------------------------------

    def initial_state(
        self,
        batch_size: int,
        device: torch.device | None = None,
    ) -> WorldModelState:
        """Create zero-initialized state for sequence start.

        Args:
            batch_size: Number of sequences in the batch.
            device: Device for tensors.

        Returns:
            WorldModelState with zero h, uniform z, zero logits.
        """
        if device is None:
            device = next(self.parameters()).device
        cfg = self.config

        h = torch.zeros(batch_size, cfg.h_dim, device=device)
        z = torch.ones(
            batch_size, cfg.z_categories, cfg.z_classes, device=device
        ) / cfg.z_classes
        logits = torch.zeros(
            batch_size, cfg.z_categories, cfg.z_classes, device=device
        )

        return WorldModelState(h=h, z=z, logits=logits)

    # ---------------------------------------------------------------
    # Observe: single step
    # ---------------------------------------------------------------

    def observe_step(
        self,
        prev_state: WorldModelState,
        r_t: torch.Tensor,
        c: Optional[torch.Tensor] = None,
    ) -> Tuple[WorldModelState, Dict[str, torch.Tensor]]:
        """Single observation step with reality available.

        Args:
            prev_state: Previous WorldModelState (h_{t-1}, z_{t-1}).
            r_t: (B, r_dim) — current perception representation.
            c: Optional (B, c_dim) — context vector.

        Returns:
            new_state: Updated WorldModelState.
            info: Dict with prior_logits, posterior_logits.
        """
        cfg = self.config
        z_prev_flat = self._flatten_z(prev_state.z)  # (B, z_dim)

        # Build input
        parts = [z_prev_flat, r_t]
        if c is not None and cfg.c_dim > 0:
            parts.append(c)
        inp = torch.cat(parts, dim=-1)  # (B, obs_input_dim)

        # Preprocess and GRU step
        inp_proc = self.obs_preprocess(inp)  # (B, h_dim)
        h_t = self.gru(inp_proc, prev_state.h)  # (B, h_dim)

        # Posterior: q(z | h_t, r_t)
        post_input = torch.cat([h_t, r_t], dim=-1)
        post_logits_raw = self.posterior_net(post_input)
        post_logits = self._apply_unimix(post_logits_raw)

        # Prior: p(z | h_t)
        prior_logits_raw = self.prior_net(h_t)
        prior_logits = self._apply_unimix(prior_logits_raw)

        # Sample from posterior
        z_t = self._sample_z(post_logits)

        new_state = WorldModelState(h=h_t, z=z_t, logits=post_logits)
        info = {
            "prior_logits": prior_logits,
            "posterior_logits": post_logits,
        }
        return new_state, info

    # ---------------------------------------------------------------
    # Observe: full sequence
    # ---------------------------------------------------------------

    def observe_sequence(
        self,
        r_seq: torch.Tensor,
        c_seq: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Process a full sequence of observations (training mode).

        Args:
            r_seq: (B, T, r_dim) — perception representations.
            c_seq: Optional (B, T, c_dim) — context vectors.

        Returns:
            Dict with:
                h_seq: (B, T, h_dim)
                z_seq: (B, T, z_categories, z_classes)
                prior_logits: (B, T, z_categories, z_classes)
                posterior_logits: (B, T, z_categories, z_classes)
                state_seq: (B, T, state_dim)
        """
        B, T, _ = r_seq.shape
        device = r_seq.device

        state = self.initial_state(B, device)

        h_list = []
        z_list = []
        prior_list = []
        post_list = []

        for t in range(T):
            c_t = c_seq[:, t] if c_seq is not None else None
            state, info = self.observe_step(state, r_seq[:, t], c=c_t)

            h_list.append(state.h)
            z_list.append(state.z)
            prior_list.append(info["prior_logits"])
            post_list.append(info["posterior_logits"])

        h_seq = torch.stack(h_list, dim=1)  # (B, T, h_dim)
        z_seq = torch.stack(z_list, dim=1)  # (B, T, z_cat, z_cls)
        prior_logits = torch.stack(prior_list, dim=1)
        post_logits = torch.stack(post_list, dim=1)

        z_flat = z_seq.reshape(B, T, -1)  # (B, T, z_dim)
        state_seq = torch.cat([h_seq, z_flat], dim=-1)  # (B, T, state_dim)

        return {
            "h_seq": h_seq,
            "z_seq": z_seq,
            "prior_logits": prior_logits,
            "posterior_logits": post_logits,
            "state_seq": state_seq,
        }

    # ---------------------------------------------------------------
    # Imagine: single step
    # ---------------------------------------------------------------

    def imagine_step(
        self,
        prev_state: WorldModelState,
        c: Optional[torch.Tensor] = None,
    ) -> Tuple[WorldModelState, Dict[str, torch.Tensor]]:
        """Single imagination step (no observation).

        Args:
            prev_state: Previous WorldModelState.
            c: Optional (B, c_dim) — context vector.

        Returns:
            new_state: Updated WorldModelState (sampled from prior).
            info: Dict with prior_logits.
        """
        cfg = self.config
        z_prev_flat = self._flatten_z(prev_state.z)  # (B, z_dim)

        # Build input (no r_t)
        parts = [z_prev_flat]
        if c is not None and cfg.c_dim > 0:
            parts.append(c)
        inp = torch.cat(parts, dim=-1)  # (B, img_input_dim)

        # Preprocess and GRU step
        inp_proc = self.img_preprocess(inp)  # (B, h_dim)
        h_t = self.gru(inp_proc, prev_state.h)  # (B, h_dim)

        # Prior only
        prior_logits_raw = self.prior_net(h_t)
        prior_logits = self._apply_unimix(prior_logits_raw)

        z_t = self._sample_z(prior_logits)

        new_state = WorldModelState(h=h_t, z=z_t, logits=prior_logits)
        info = {"prior_logits": prior_logits}
        return new_state, info

    # ---------------------------------------------------------------
    # Imagine: multi-step rollout
    # ---------------------------------------------------------------

    def imagine_rollout(
        self,
        initial_state: WorldModelState,
        n_steps: int,
        c_seq: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Generate n_steps of imagined rollout.

        Args:
            initial_state: Starting WorldModelState.
            n_steps: Number of imagination steps.
            c_seq: Optional (B, n_steps, c_dim) — context per step.

        Returns:
            Dict with h_seq, z_seq, prior_logits, state_seq,
            r_pred_mean, r_pred_std — all (B, n_steps, ...).
        """
        h_list = []
        z_list = []
        prior_list = []
        r_mean_list = []
        r_std_list = []

        state = initial_state

        for t in range(n_steps):
            c_t = c_seq[:, t] if c_seq is not None else None
            state, info = self.imagine_step(state, c=c_t)

            h_list.append(state.h)
            z_list.append(state.z)
            prior_list.append(info["prior_logits"])

            r_mean, r_std = self.predict_r(state)
            r_mean_list.append(r_mean)
            r_std_list.append(r_std)

        B = initial_state.h.shape[0]

        h_seq = torch.stack(h_list, dim=1)
        z_seq = torch.stack(z_list, dim=1)
        prior_logits = torch.stack(prior_list, dim=1)
        r_mean_seq = torch.stack(r_mean_list, dim=1)
        r_std_seq = torch.stack(r_std_list, dim=1)

        z_flat = z_seq.reshape(B, n_steps, -1)
        state_seq = torch.cat([h_seq, z_flat], dim=-1)

        return {
            "h_seq": h_seq,
            "z_seq": z_seq,
            "prior_logits": prior_logits,
            "state_seq": state_seq,
            "r_pred_mean": r_mean_seq,
            "r_pred_std": r_std_seq,
        }

    # ---------------------------------------------------------------
    # Prediction heads
    # ---------------------------------------------------------------

    def predict_r(
        self,
        state: WorldModelState,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict r_{t+1} from current state.

        Args:
            state: WorldModelState with h and z.

        Returns:
            mean: (B, r_dim) — predicted mean of r_{t+1}.
            std: (B, r_dim) — predicted std (always positive).
        """
        z_flat = self._flatten_z(state.z)  # (B, z_dim)
        s = torch.cat([state.h, z_flat], dim=-1)  # (B, state_dim)

        hidden = self.repr_predictor(s)  # (B, predictor_hidden)
        mean = self.repr_mean(hidden)  # (B, r_dim)
        log_std = self.repr_log_std(hidden)  # (B, r_dim)

        log_std = torch.clamp(log_std, min=-10.0, max=2.0)
        std = torch.exp(log_std)

        return mean, std

    def predict_r_from_combined(
        self,
        state_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict r_{t+1} from pre-computed combined state tensor.

        Args:
            state_seq: (B, T, state_dim) — concatenated h and z_flat.

        Returns:
            mean: (B, T, r_dim)
            std: (B, T, r_dim)
        """
        hidden = self.repr_predictor(state_seq)
        mean = self.repr_mean(hidden)
        log_std = self.repr_log_std(hidden)

        log_std = torch.clamp(log_std, min=-10.0, max=2.0)
        std = torch.exp(log_std)

        return mean, std

    # ---------------------------------------------------------------
    # Freeze / save / load
    # ---------------------------------------------------------------

    def freeze(self) -> None:
        """Freeze all parameters for downstream use."""
        self._frozen = True
        for param in self.parameters():
            param.requires_grad = False
        self.eval()
        logger.info(
            "World model frozen. %d parameters, all requires_grad=False.",
            sum(p.numel() for p in self.parameters()),
        )

    def save_frozen(self, path: str | Path) -> None:
        """Save frozen model weights + config."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        torch.save(self.state_dict(), path / "world_model.pt")
        torch.save(self.state_dict(), path / "frozen_world_model.pt")
        with open(path / "world_model_config.json", "w") as f:
            json.dump(self.config.to_dict(), f, indent=2)

        logger.info(
            "Saved frozen world model to %s (%d parameters)",
            path,
            sum(p.numel() for p in self.parameters()),
        )

    @classmethod
    def load_frozen(
        cls,
        path: str | Path,
        device: str = "cpu",
    ) -> "MambaRSSM":
        """Load a frozen world model from a directory or checkpoint file.

        Supported inputs:
        - Artifact directory containing `world_model_config.json` plus
          `world_model.pt` or `frozen_world_model.pt`
        - Raw checkpoint file containing `model_state_dict` + `config`
        - Raw state-dict file colocated with `world_model_config.json`
        """
        path = Path(path)

        if path.is_dir():
            config_path = path / "world_model_config.json"
            weight_path = None
            for candidate in ("world_model.pt", "frozen_world_model.pt"):
                candidate_path = path / candidate
                if candidate_path.exists():
                    weight_path = candidate_path
                    break
            if weight_path is None:
                raise FileNotFoundError(
                    f"No world model weights found in {path}; expected "
                    "`world_model.pt` or `frozen_world_model.pt`."
                )

            with open(config_path) as f:
                config_dict = json.load(f)
            config = WorldModelConfig.from_dict(config_dict)
            state_obj = torch.load(weight_path, map_location=device, weights_only=False)
            state_dict = state_obj.get("model_state_dict", state_obj) if isinstance(state_obj, dict) else state_obj
        else:
            state_obj = torch.load(path, map_location=device, weights_only=False)
            if isinstance(state_obj, dict) and "model_state_dict" in state_obj:
                config = WorldModelConfig.from_dict(state_obj.get("config", {}))
                state_dict = state_obj["model_state_dict"]
            else:
                config_path = path.parent / "world_model_config.json"
                if not config_path.exists():
                    raise FileNotFoundError(
                        f"Checkpoint {path} does not contain an inline config and "
                        f"{config_path} was not found."
                    )
                with open(config_path) as f:
                    config_dict = json.load(f)
                config = WorldModelConfig.from_dict(config_dict)
                state_dict = state_obj

        if any(key.startswith("mamba_layers.") for key in state_dict.keys()):
            raise NotImplementedError(
                "This checkpoint uses the experimental v8 Mamba backbone, but the "
                "installed package backend is the consolidated package model. "
                "Load a packaged frozen artifact directory instead of a raw v8 "
                "training checkpoint in this environment."
            )

        model = cls(config)
        model.load_state_dict(state_dict)
        model.freeze()
        model.to(device)
        return model

    # ---------------------------------------------------------------
    # Parameter counting
    # ---------------------------------------------------------------

    def count_parameters(self) -> Dict[str, int]:
        """Count parameters by component."""
        counts = {
            "obs_preprocess": sum(p.numel() for p in self.obs_preprocess.parameters()),
            "img_preprocess": sum(p.numel() for p in self.img_preprocess.parameters()),
            "gru": sum(p.numel() for p in self.gru.parameters()),
            "prior_net": sum(p.numel() for p in self.prior_net.parameters()),
            "posterior_net": sum(p.numel() for p in self.posterior_net.parameters()),
            "repr_predictor": sum(p.numel() for p in self.repr_predictor.parameters()),
            "repr_mean": sum(p.numel() for p in self.repr_mean.parameters()),
            "repr_log_std": sum(p.numel() for p in self.repr_log_std.parameters()),
        }
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts

    def set_gumbel_tau(self, tau: float) -> None:
        """Update the Gumbel-Softmax temperature."""
        self.gumbel_tau.fill_(tau)
