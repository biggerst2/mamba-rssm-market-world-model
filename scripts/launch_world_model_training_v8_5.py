#!/usr/bin/env python3
"""MWM v8: Mamba-backbone world model on raw 128-dim r_t.

Key changes from v7.1r:
    - True Mamba backbone (4 layers, d_model=512, d_state=64) replaces GRU
    - Operates on RAW 128-dim r_t (no PCA) with built-in standardization buffers
    - Residual decoder: r_pred = f_h(h_t) + f_z(z_flat)
      * f_z does NOT see h_t — forces z_t to carry unique information
      * f_z final layer initialized with gain=0.1 (starts near zero)
    - h_dim=512 (Mamba d_model), z=16x16=256
    - Mamba step() for autoregressive imagination with proper SSM state
    - Everything else (KL, scheduled sampling, overshooting, multistep) from v7.1r
"""

import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as scipy_stats

sys.path.insert(0, ".")  # run from the repository root

import mamba_ssm.modules.mamba_simple as mamba_module
from mamba_ssm import Mamba

from mwm.models.world_model import WorldModelState
from mwm.training.losses_world import categorical_kl_divergence
from mwm.training.train_world_model import (
    seed_everything,
    get_gumbel_tau,
    get_lr_scheduler,
)


class FlushFileHandler(logging.FileHandler):
    """FileHandler that flushes after every emit."""
    def emit(self, record):
        super().emit(record)
        self.flush()


LOG_DIR = Path("mwm/logs/world_model")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(sys.stderr),
        FlushFileHandler(str(LOG_DIR / "training_v8_5.log")),
    ],
    force=True,
)
logger = logging.getLogger(__name__)


# ===================================================================
# Paths
# ===================================================================

RT_DIR = Path("mwm/data/r_t_sequences/500ms")
SPLIT_DIR = Path("mwm/data/processed")
ARTIFACTS_DIR = Path("mwm/artifacts/world_model")
RESULTS_DIR = Path("results")
CKPT_DIR = Path("mwm/checkpoints/world_model")
STATS_PATH = Path("mwm/artifacts/world_model/rt_train_stats.npz")
PROBE_WEIGHTS_PATH = Path("mwm/artifacts/probes/probe_weights.npz")


# ===================================================================
# v8 Hyperparameters
# ===================================================================

R_DIM = 128
H_DIM = 512           # Mamba d_model
Z_CATEGORIES = 16
Z_CLASSES = 16
Z_DIM = Z_CATEGORIES * Z_CLASSES  # 256

# Mamba backbone
N_MAMBA_LAYERS = 4
D_STATE = 64
D_CONV = 4
EXPAND = 2

BATCH_SIZE = 128      # 256 OOM'd during overshooting (mamba cache alloc)
SEQ_LEN = 64
MAX_EPOCHS = 150
PATIENCE = 30         # longer patience for lower LR
LR = 1e-4             # v8 was 3e-4, scaled down for 8.7M params
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
WARMUP_STEPS = 1000   # fixed 1000 steps linear warmup 1e-5 → 1e-4
MAX_STEPS_PER_EPOCH = 200

# Loss
BETA_DYN = 1.0
BETA_REP = 0.05
FREE_BITS = 0.05
W_RECON = 1.0
W_KL = 1.0

# Multi-step prediction
W_NORMAL = 0.7
W_MULTISTEP = 0.3
K_MAX = 20

# Latent overshooting
OVERSHOOT_D = 8
OVERSHOOT_W_START = 0.1
OVERSHOOT_W_END = 0.5

# Scheduled sampling
SCHED_SAMP_MAX = 0.5

# Gumbel-Softmax annealing
GUMBEL_TAU_START = 1.0
GUMBEL_TAU_MIN = 0.1
GUMBEL_ANNEAL_STEPS = 50000


# ===================================================================
# Model: MambaWorldModelV8
# ===================================================================


class MambaWorldModelV8(nn.Module):
    """Mamba-backbone RSSM world model operating on raw 128-dim r_t.

    Architecture:
        - Input standardization via frozen buffers (mean/std from training data)
        - 4x Mamba layers with LayerNorm + residual as the deterministic backbone
        - Prior/posterior nets produce 16x16 categorical z_t
        - Residual decoder: r_pred = f_h(h_t) + f_z(z_flat)
          where f_z NEVER sees h_t (critical for z utilization)
        - Mamba step() for stateful autoregressive imagination
    """

    def __init__(
        self,
        r_mean: np.ndarray,
        r_std: np.ndarray,
    ):
        super().__init__()

        # --- Frozen standardization buffers ---
        self.register_buffer("r_mean", torch.from_numpy(r_mean).float())  # (128,)
        self.register_buffer("r_std", torch.from_numpy(r_std).float())    # (128,)

        # --- Input projection (v8.2: r_t only, no z_{t-1} into Mamba) ---
        self.r_proj = nn.Linear(R_DIM, 256)               # 128 -> 256
        self.input_proj = nn.Linear(256, H_DIM)            # 256 -> 512 (no z)

        # --- Mamba backbone (4 layers) ---
        self.mamba_layers = nn.ModuleList()
        self.mamba_norms = nn.ModuleList()
        for i in range(N_MAMBA_LAYERS):
            self.mamba_layers.append(
                Mamba(d_model=H_DIM, d_state=D_STATE, d_conv=D_CONV, expand=EXPAND, layer_idx=i)
            )
            self.mamba_norms.append(nn.LayerNorm(H_DIM))

        # --- Prior net: h_t -> z logits ---
        self.prior_net = nn.Sequential(
            nn.Linear(H_DIM, 256),
            nn.SiLU(),
            nn.Linear(256, Z_DIM),  # 256 = 16*16
        )

        # --- Posterior net: concat(h_t, r_proj(r_{t+1})) -> z logits ---
        self.posterior_net = nn.Sequential(
            nn.Linear(H_DIM + 256, 256),
            nn.SiLU(),
            nn.Linear(256, Z_DIM),
        )

        # --- Residual decoder ---
        # f_h: h_t -> base prediction (512 -> 128)
        self.f_h = nn.Sequential(
            nn.Linear(H_DIM, 512), nn.SiLU(),
            nn.Linear(512, 256), nn.SiLU(),
            nn.Linear(256, R_DIM),
        )
        # f_z: z_flat -> residual correction (256 -> 128)
        # CRITICAL: f_z does NOT see h_t
        self.f_z = nn.Sequential(
            nn.Linear(Z_DIM, 256), nn.SiLU(),
            nn.Linear(256, 128), nn.SiLU(),
            nn.Linear(128, R_DIM),
        )
        # Initialize f_z final layer with small gain
        nn.init.xavier_uniform_(self.f_z[-1].weight, gain=0.1)
        nn.init.zeros_(self.f_z[-1].bias)

        # v8.5: log_std head for beta-NLL (predicts per-dim uncertainty)
        # Takes concat(h_t, z_flat) — both paths inform uncertainty
        self.log_std_head = nn.Sequential(
            nn.Linear(H_DIM + Z_DIM, 256), nn.SiLU(),
            nn.Linear(256, R_DIM),
        )
        # Initialize to predict log_std ≈ 0 (std ≈ 1)
        nn.init.zeros_(self.log_std_head[-1].weight)
        nn.init.zeros_(self.log_std_head[-1].bias)

        # --- Gumbel-Softmax temperature ---
        self._gumbel_tau = 1.0

        # --- Check if Mamba step() needs fallback ---
        # Force pure-PyTorch fallback for step() to avoid Triton issues
        self._use_step_fallback = True

    def set_gumbel_tau(self, tau: float) -> None:
        self._gumbel_tau = tau

    def _standardize(self, r: torch.Tensor) -> torch.Tensor:
        """Standardize raw r_t using frozen buffers. (*, 128) -> (*, 128)"""
        return ((r - self.r_mean) / self.r_std).clamp(-5.0, 5.0)

    def _sample_z(
        self, logits: torch.Tensor, tau: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample categorical z from logits with Gumbel-Softmax + 1% unimix.

        Args:
            logits: (B, Z_DIM) raw logits, will be reshaped to (B, 16, 16)
            tau: temperature override

        Returns:
            z: (B, 16, 16) sampled (one-hot in hard mode, soft in soft mode)
            logits_reshaped: (B, 16, 16) logits after unimix
        """
        if tau is None:
            tau = self._gumbel_tau

        # Reshape to (B, z_categories, z_classes)
        B = logits.shape[0]
        logits = logits.view(B, Z_CATEGORIES, Z_CLASSES)  # (B, 16, 16)

        # 1% unimix: mix 99% softmax + 1% uniform
        probs = F.softmax(logits, dim=-1)  # (B, 16, 16)
        uniform = torch.ones_like(probs) / Z_CLASSES
        probs = 0.99 * probs + 0.01 * uniform

        # Convert back to logits for Gumbel-Softmax
        logits_mixed = torch.log(probs + 1e-8)

        if self.training:
            # Gumbel-Softmax with straight-through
            z_soft = F.gumbel_softmax(logits_mixed, tau=tau, hard=False, dim=-1)
            z_hard = F.one_hot(z_soft.argmax(dim=-1), Z_CLASSES).float()
            z = z_hard - z_soft.detach() + z_soft  # straight-through
        else:
            # Argmax during eval
            z = F.one_hot(logits_mixed.argmax(dim=-1), Z_CLASSES).float()

        return z, logits_mixed  # both (B, 16, 16)

    def _mamba_forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Run full sequence through Mamba backbone with LayerNorm + residual.

        Args:
            x: (B, T, H_DIM)

        Returns:
            h: (B, T, H_DIM) — deterministic hidden states
        """
        for norm, mamba in zip(self.mamba_norms, self.mamba_layers):
            residual = x
            x = norm(x)
            x = mamba(x)  # (B, T, H_DIM)
            x = x + residual
        return x

    def _allocate_mamba_cache(self, batch_size: int, device: torch.device) -> List:
        """Allocate inference cache for all Mamba layers.

        Returns:
            List of (conv_state, ssm_state) tuples, one per layer.
        """
        cache = []
        for mamba in self.mamba_layers:
            conv_state, ssm_state = mamba.allocate_inference_cache(
                batch_size=batch_size, max_seqlen=1
            )
            conv_state = conv_state.to(device)
            ssm_state = ssm_state.to(device)
            cache.append((conv_state, ssm_state))
        return cache

    def _mamba_step_single(self, mamba, x_t, conv_state, ssm_state):
        """Grad-safe single Mamba layer step WITHOUT in-place ops.

        Reimplements mamba.step() logic but uses functional ops (no .copy_())
        so autograd can backprop through temporal state.

        Args:
            mamba: Mamba module
            x_t: (B, d_model) input for this timestep
            conv_state: (B, d_inner, d_conv)
            ssm_state: (B, d_inner, d_state)

        Returns:
            out: (B, d_model), new_conv_state, new_ssm_state
        """
        from einops import rearrange

        xz = mamba.in_proj(x_t)  # (B, 2*d_inner)
        x_in, z = xz.chunk(2, dim=-1)  # (B, d_inner) each

        # Conv step — shift left, append new input (no in-place)
        new_conv = torch.cat([conv_state[:, :, 1:], x_in.unsqueeze(-1)], dim=-1)
        x_conv = (new_conv * rearrange(mamba.conv1d.weight, 'd 1 w -> d w')).sum(dim=-1)
        if mamba.conv1d.bias is not None:
            x_conv = x_conv + mamba.conv1d.bias
        x_conv = F.silu(x_conv)

        # SSM step
        x_db = mamba.x_proj(x_conv)  # (B, dt_rank + 2*d_state)
        dt, B_mat, C = torch.split(x_db, [mamba.dt_rank, mamba.d_state, mamba.d_state], dim=-1)
        dt = F.linear(dt, mamba.dt_proj.weight)  # (B, d_inner)
        A = -torch.exp(mamba.A_log.float())  # (d_inner, d_state)

        dt = F.softplus(dt + mamba.dt_proj.bias)
        dA = torch.exp(torch.einsum('bd,dn->bdn', dt, A))
        dB = torch.einsum('bd,bn->bdn', dt, B_mat)
        new_ssm = ssm_state * dA + rearrange(x_conv, 'b d -> b d 1') * dB  # functional, no in-place
        y = torch.einsum('bdn,bn->bd', new_ssm, C)
        y = y + mamba.D * x_conv
        y = y * F.silu(z)  # (B, d_inner)

        out = mamba.out_proj(y)  # (B, d_model)
        return out, new_conv, new_ssm

    def _mamba_forward_stateful(self, x: torch.Tensor, mamba_cache: List) -> Tuple[torch.Tensor, List]:
        """Single timestep through full Mamba backbone with stateful SSM.

        Autograd-safe (no in-place ops). Maintains temporal state across calls.

        Args:
            x: (B, H_DIM)
            mamba_cache: list of (conv_state, ssm_state) per layer

        Returns:
            h: (B, H_DIM)
            new_cache: updated list of (conv_state, ssm_state)
        """
        new_cache = []
        for i, (norm, mamba) in enumerate(zip(self.mamba_norms, self.mamba_layers)):
            residual = x
            x_normed = norm(x)
            conv_state, ssm_state = mamba_cache[i]
            x_out, new_conv, new_ssm = self._mamba_step_single(mamba, x_normed, conv_state, ssm_state)
            x = x_out + residual
            new_cache.append((new_conv, new_ssm))
        return x, new_cache

    @torch.no_grad()
    def _mamba_step_inference(
        self, x: torch.Tensor, mamba_cache: List
    ) -> Tuple[torch.Tensor, List]:
        """Single-step through Mamba backbone using step() with SSM state.

        Only for inference (no_grad). Uses mamba.step() which maintains SSM
        state across calls for proper autoregressive generation.

        Args:
            x: (B, H_DIM)
            mamba_cache: list of (conv_state, ssm_state) per layer

        Returns:
            h: (B, H_DIM)
            new_cache: updated list of (conv_state, ssm_state)
        """
        x_seq = x.unsqueeze(1)  # (B, 1, H_DIM)
        new_cache = []

        # Force pure-PyTorch fallback for step() to avoid Triton issues
        orig_ssu = mamba_module.selective_state_update
        orig_ccu = mamba_module.causal_conv1d_update
        mamba_module.selective_state_update = None
        mamba_module.causal_conv1d_update = None

        try:
            for i, (norm, mamba) in enumerate(zip(self.mamba_norms, self.mamba_layers)):
                residual = x_seq
                x_normed = norm(x_seq)

                conv_state, ssm_state = mamba_cache[i]
                out, new_conv, new_ssm = mamba.step(x_normed, conv_state, ssm_state)

                x_seq = out + residual
                new_cache.append((new_conv, new_ssm))
        finally:
            mamba_module.selective_state_update = orig_ssu
            mamba_module.causal_conv1d_update = orig_ccu

        return x_seq.squeeze(1), new_cache

    def initial_state(self, batch_size: int, device: torch.device, with_cache: bool = False) -> Dict[str, Any]:
        """Create zero-initialized state dict.

        Args:
            batch_size: batch size
            device: device
            with_cache: if True, include mamba_cache for inference-mode rollouts
        """
        state = {
            "h": torch.zeros(batch_size, H_DIM, device=device),
            "z": torch.zeros(batch_size, Z_CATEGORIES, Z_CLASSES, device=device),
            "logits": torch.zeros(batch_size, Z_CATEGORIES, Z_CLASSES, device=device),
        }
        if with_cache:
            state["mamba_cache"] = self._allocate_mamba_cache(batch_size, device)
        return state

    def observe_sequence(self, r_seq: torch.Tensor) -> Dict[str, Any]:
        """v8.2: Full-sequence Mamba + per-step RSSM.

        Mamba processes entire sequence in one CUDA kernel call (fast).
        Prior/posterior loop runs per-step on the resulting h_seq (cheap MLPs).

        Args:
            r_seq: (B, T, 128) raw r_t sequence

        Returns:
            dict with h_seq, z_seq, prior_logits, posterior_logits, state_seq
        """
        B, T, _ = r_seq.shape
        device = r_seq.device

        # Standardize + project all r_t at once
        r_normed = self._standardize(r_seq)        # (B, T, 128)
        r_projected = self.r_proj(r_normed)         # (B, T, 256)

        # Full-sequence Mamba forward (ONE call, uses CUDA kernel)
        mamba_input = self.input_proj(r_projected)  # (B, T, 512)
        h_seq = mamba_input
        for norm, mamba in zip(self.mamba_norms, self.mamba_layers):
            residual = h_seq
            h_seq = norm(h_seq)
            h_seq = mamba(h_seq)  # full sequence through CUDA SSM kernel
            h_seq = h_seq + residual
        # h_seq: (B, T, 512)

        # Per-step RSSM: prior/posterior/sampling (cheap MLPs)
        z_list = []
        prior_logits_list = []
        post_logits_list = []

        for t in range(T):
            h_t = h_seq[:, t]           # (B, 512)
            r_t_proj = r_projected[:, t] # (B, 256)

            # Prior: p(z | h_t)
            prior_logits_raw = self.prior_net(h_t)
            _, prior_logits = self._sample_z(prior_logits_raw)

            # Posterior: q(z | h_t, r_t)
            post_input = torch.cat([h_t, r_t_proj], dim=-1)  # (B, 768)
            post_logits_raw = self.posterior_net(post_input)
            z_t, post_logits = self._sample_z(post_logits_raw)

            z_list.append(z_t)
            prior_logits_list.append(prior_logits)
            post_logits_list.append(post_logits)

        z_seq = torch.stack(z_list, dim=1)                      # (B, T, 16, 16)
        prior_logits_seq = torch.stack(prior_logits_list, dim=1) # (B, T, 16, 16)
        post_logits_seq = torch.stack(post_logits_list, dim=1)   # (B, T, 16, 16)

        z_flat_seq = z_seq.reshape(B, T, Z_DIM)
        state_seq = torch.cat([h_seq, z_flat_seq], dim=-1)  # (B, T, 768)

        return {
            "h_seq": h_seq,
            "z_seq": z_seq,
            "prior_logits": prior_logits_seq,
            "posterior_logits": post_logits_seq,
            "state_seq": state_seq,
        }

    def observe_step(
        self,
        state: Dict[str, Any],
        r_t: torch.Tensor,
        c: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Single observation step.

        Args:
            state: dict with 'h', 'z', 'logits'
            r_t: (B, 128) current observation (raw)
            c: ignored, for future use

        Returns:
            new_state, info_dict
        """
        B = r_t.shape[0]

        # Standardize and project (v8.2: no z in Mamba input)
        r_normed = self._standardize(r_t)          # (B, 128)
        r_proj = self.r_proj(r_normed)              # (B, 256)

        # Mamba input: only r, no z
        mamba_input = self.input_proj(r_proj)       # (B, 512)

        # Stateful Mamba step (grad-safe)
        device = r_t.device
        mamba_cache = state.get("mamba_cache", self._allocate_mamba_cache(B, device))
        h_t, new_cache = self._mamba_forward_stateful(mamba_input, mamba_cache)

        # Prior
        prior_logits_raw = self.prior_net(h_t)
        _, prior_logits = self._sample_z(prior_logits_raw)

        # Posterior (uses current observation)
        post_input = torch.cat([h_t, r_proj], dim=-1)  # (B, 768)
        post_logits_raw = self.posterior_net(post_input)
        z_t, post_logits = self._sample_z(post_logits_raw)

        new_state = {
            "h": h_t,
            "z": z_t,
            "logits": post_logits,
            "mamba_cache": new_cache,
        }

        info = {
            "prior_logits": prior_logits,
            "posterior_logits": post_logits,
        }

        return new_state, info

    def imagine_step(
        self,
        state: Dict[str, Any],
        c: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Single imagination step (no observation, sample from prior).

        Uses grad-safe stateful Mamba step — maintains temporal context.

        Args:
            state: dict with 'h', 'z', 'logits', 'mamba_cache'
            c: ignored

        Returns:
            new_state, info_dict
        """
        B = state["h"].shape[0]
        device = state["h"].device

        # v8.2: no r_t during imagination — zeros through input_proj
        r_proj_zeros = torch.zeros(B, 256, device=device)
        mamba_input = self.input_proj(r_proj_zeros)  # (B, 512)

        # Always use inference step for imagination (no grad through Mamba temporal state)
        # Grads flow through prior_net, f_h, f_z — not through Mamba SSM state
        mamba_cache = state.get("mamba_cache", self._allocate_mamba_cache(B, device))
        with torch.no_grad():
            h_t_detached, new_cache = self._mamba_step_inference(mamba_input, mamba_cache)
        h_t = h_t_detached.detach().requires_grad_(False)

        # Prior only (no observation)
        prior_logits_raw = self.prior_net(h_t)
        z_t, prior_logits = self._sample_z(prior_logits_raw)

        new_state = {
            "h": h_t,
            "z": z_t,
            "logits": prior_logits,
            "mamba_cache": new_cache,
        }

        info = {
            "prior_logits": prior_logits,
        }

        return new_state, info

    def imagine_rollout(
        self, state: Dict[str, Any], horizon: int
    ) -> Dict[str, Any]:
        """Roll forward horizon steps from state using prior only.

        During inference (no_grad), uses stateful Mamba step() for proper
        autoregressive generation. During training, uses stateless forward.

        Args:
            state: initial state dict (may contain 'mamba_cache' for inference)
            horizon: number of steps to imagine

        Returns:
            dict with r_pred_mean (B, horizon, 128)
        """
        # Check if we have mamba_cache for inference-mode rollouts
        use_inference = "mamba_cache" in state and not torch.is_grad_enabled()

        preds = []
        for _ in range(horizon):
            if use_inference:
                state, _ = self._imagine_step_inference(state)
            else:
                state, _ = self.imagine_step(state)
            r_mean, _ = self.predict_r(state)
            preds.append(r_mean)

        return {
            "r_pred_mean": torch.stack(preds, dim=1),  # (B, horizon, 128)
        }

    @torch.no_grad()
    def _imagine_step_inference(
        self, state: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Imagination step using stateful Mamba step() for proper autoregressive generation.

        Only for inference (no_grad).
        """
        B = state["h"].shape[0]

        r_proj_zeros = torch.zeros(B, 256, device=state["h"].device)
        mamba_input = self.input_proj(r_proj_zeros)  # (B, 512) — no r_t, no z

        h_t, new_cache = self._mamba_step_inference(mamba_input, state["mamba_cache"])

        prior_logits_raw = self.prior_net(h_t)
        z_t, prior_logits = self._sample_z(prior_logits_raw)

        new_state = {
            "h": h_t,
            "z": z_t,
            "logits": prior_logits,
            "mamba_cache": new_cache,
        }

        return new_state, {"prior_logits": prior_logits}

    @torch.no_grad()
    def build_mamba_cache(self, r_seq: torch.Tensor) -> List:
        """Build mamba_cache by replaying a context sequence through step().

        Used for eval: observe_sequence runs full-sequence Mamba (no cache),
        then this builds the cache for subsequent imagine_rollout.

        Args:
            r_seq: (B, T, 128) raw context sequence

        Returns:
            mamba_cache for use in imagine_rollout
        """
        B, T, _ = r_seq.shape
        device = r_seq.device
        r_normed = self._standardize(r_seq)
        r_projected = self.r_proj(r_normed)  # (B, T, 256)
        cache = self._allocate_mamba_cache(B, device)
        for t in range(T):
            mamba_input = self.input_proj(r_projected[:, t])  # (B, 512)
            _, cache = self._mamba_step_inference(mamba_input, cache)
        return cache

    def predict_r(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict r_{t+1} from state using residual decoder.

        r_pred = f_h(h_t) + f_z(z_flat)
        f_z does NOT see h_t.

        Args:
            state: dict with 'h' (B, 512), 'z' (B, 16, 16)

        Returns:
            (mean, std) — std is ones (API compat)
        """
        h_t = state["h"]                       # (B, 512)
        z_flat = state["z"].reshape(-1, Z_DIM)  # (B, 256)

        mu = self.f_h(h_t)      # (B, 128)
        eps = self.f_z(z_flat)   # (B, 128) — f_z NEVER sees h_t
        r_pred = mu * (1 + eps)  # (B, 128) — multiplicative gating

        log_std = self.log_std_head(torch.cat([h_t, z_flat], dim=-1))  # (B, 128)
        log_std = torch.clamp(log_std, min=-4.0, max=2.0)
        std = torch.exp(log_std)

        return r_pred, std

    def predict_r_from_combined(
        self, state_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict r from concatenated state [h_t; z_flat].

        Args:
            state_seq: (B, T, 768) = concat(h_t, z_flat)

        Returns:
            (mean, std)
        """
        h = state_seq[..., :H_DIM]      # (B, T, 512)
        z_flat = state_seq[..., H_DIM:]  # (B, T, 256)

        mu = self.f_h(h)       # (B, T, 128)
        eps = self.f_z(z_flat)  # (B, T, 128) — no h_t leakage
        r_pred = mu * (1 + eps)  # multiplicative gating

        log_std = self.log_std_head(torch.cat([h, z_flat], dim=-1))  # (B, T, 128)
        log_std = torch.clamp(log_std, min=-4.0, max=2.0)
        std = torch.exp(log_std)

        return r_pred, std

    def f_z_norm(self, z_seq: torch.Tensor) -> float:
        """Compute mean |eps| for monitoring.

        Args:
            z_seq: (B, T, 16, 16) or (N, 256) flattened z

        Returns:
            Mean absolute value of f_z output.
        """
        with torch.no_grad():
            z_flat = z_seq.reshape(-1, Z_DIM)
            eps = self.f_z(z_flat)
            return eps.abs().mean().item()

    def count_parameters(self) -> Dict[str, int]:
        """Count parameters by component."""
        def _count(module):
            return sum(p.numel() for p in module.parameters())

        counts = {
            "r_proj": _count(self.r_proj),
            "input_proj": _count(self.input_proj),
            "mamba_backbone": sum(_count(m) for m in self.mamba_layers) + sum(_count(n) for n in self.mamba_norms),
            "prior_net": _count(self.prior_net),
            "posterior_net": _count(self.posterior_net),
            "f_h": _count(self.f_h),
            "f_z": _count(self.f_z),
        }
        counts["total"] = sum(counts.values())
        counts["total_trainable"] = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        return counts


# ===================================================================
# Loss functions (from v7.1r, adapted for v8)
# ===================================================================


def dreamerv3_kl_loss_v5(
    posterior_logits: torch.Tensor,
    prior_logits: torch.Tensor,
    beta_dyn: float = 1.0,
    beta_rep: float = 0.05,
    free_bits: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """DreamerV3 KL loss with explicit beta_dyn / beta_rep split.

    Free bits applied PER CATEGORY before summing.

    Args:
        posterior_logits: (B, T, 16, 16)
        prior_logits: (B, T, 16, 16)
    """
    kl_dyn = categorical_kl_divergence(
        posterior_logits.detach(), prior_logits,
    )  # (B, T, 16)

    kl_rep = categorical_kl_divergence(
        posterior_logits, prior_logits.detach(),
    )  # (B, T, 16)

    kl_raw = categorical_kl_divergence(
        posterior_logits, prior_logits,
    )  # (B, T, 16)

    kl_dyn_free = torch.clamp(kl_dyn, min=free_bits).sum(dim=-1)   # (B, T)
    kl_rep_free = torch.clamp(kl_rep, min=free_bits).sum(dim=-1)   # (B, T)
    kl_raw_sum = kl_raw.sum(dim=-1)                                 # (B, T)

    kl_dyn_mean = kl_dyn_free.mean()
    kl_rep_mean = kl_rep_free.mean()
    kl_raw_mean = kl_raw_sum.mean()

    kl_loss = beta_dyn * kl_dyn_mean + beta_rep * kl_rep_mean

    return {
        "kl_loss": kl_loss,
        "kl_dynamics": kl_dyn_mean,
        "kl_representation": kl_rep_mean,
        "kl_raw": kl_raw_mean,
    }


def reconstruction_loss_v8(
    r_pred_mean: torch.Tensor,
    r_pred_std: torch.Tensor,
    r_target: torch.Tensor,
    beta: float = 0.5,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Beta-NLL loss. Model predicts mean + std, loss weighted by detached confidence.

    L = detach(1/sigma^2)^beta * [0.5 * ((target - mean) / sigma)^2 + log(sigma)]
    beta=0.5: geometric mean of MSE and NLL weighting.
    """
    var = r_pred_std ** 2 + 1e-8                                    # (B, T, 128)
    nll = 0.5 * ((r_target - r_pred_mean) ** 2 / var) + torch.log(r_pred_std + 1e-8)  # (B, T, 128)

    # Beta-NLL: weight by detached inverse variance
    weight = (1.0 / var).detach() ** beta                           # (B, T, 128)
    weighted_nll = (weight * nll).mean(dim=-1)                      # (B, T)

    if mask is not None:
        weighted_nll = weighted_nll * mask.float()
        recon_loss = weighted_nll.sum() / mask.float().sum().clamp(min=1.0)
    else:
        recon_loss = weighted_nll.mean()

    mse = F.mse_loss(r_pred_mean, r_target)

    return {
        "recon_loss": recon_loss,
        "recon_mse": mse,
        "mean_std": r_pred_std.mean().item(),
    }


def compute_total_loss_v8(
    model: MambaWorldModelV8,
    obs_result: Dict[str, Any],
    batch_normed: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute 1-step loss: reconstruction + DreamerV3 KL.

    Args:
        model: MambaWorldModelV8.
        obs_result: Dict from observe_sequence.
        batch_normed: (B, T, 128) standardized r_t sequences.
    """
    B, T, r_dim = batch_normed.shape

    state_seq = obs_result["state_seq"][:, :-1]  # (B, T-1, 768)
    r_target = batch_normed[:, 1:]               # (B, T-1, 128)

    r_pred_mean, r_pred_std = model.predict_r_from_combined(state_seq)

    recon = reconstruction_loss_v8(r_pred_mean, r_pred_std, r_target)
    kl = dreamerv3_kl_loss_v5(
        obs_result["posterior_logits"][:, :-1],
        obs_result["prior_logits"][:, :-1],
        beta_dyn=BETA_DYN,
        beta_rep=BETA_REP,
        free_bits=FREE_BITS,
    )

    total = W_RECON * recon["recon_loss"] + W_KL * kl["kl_loss"]

    info = {
        "total": total.item(),
        "recon_loss": recon["recon_loss"].item(),
        "recon_mse": recon["recon_mse"].item(),
        "kl_loss": kl["kl_loss"].item(),
        "kl_dynamics": kl["kl_dynamics"].item(),
        "kl_representation": kl["kl_representation"].item(),
        "kl_raw": kl["kl_raw"].item(),
        "mean_std": recon.get("mean_std", 1.0),
    }

    return total, info


# ===================================================================
# Latent overshooting (from v7.1r, adapted for v8 state dicts)
# ===================================================================


def compute_latent_overshooting_loss(
    model: MambaWorldModelV8,
    obs_result: Dict[str, Any],
    batch_normed: torch.Tensor,
    D: int = 8,
    free_bits: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Latent overshooting: forces prior to be accurate at multiple horizons."""
    B, T, _ = batch_normed.shape
    device = batch_normed.device

    h_seq = obs_result["h_seq"]
    z_seq = obs_result["z_seq"]
    post_logits = obs_result["posterior_logits"]

    max_start = T - D - 1
    if max_start < 1:
        return torch.tensor(0.0, device=device, requires_grad=True), {"overshoot_loss": 0.0, "overshoot_steps": 0}

    total_kl = torch.tensor(0.0, device=device)
    n_kl = 0

    n_starts = min(max_start, 4)
    start_positions = sorted(random.sample(range(1, max_start + 1), n_starts))

    for start_t in start_positions:
        h_t = h_seq[:, start_t]
        z_t = z_seq[:, start_t]
        logits_t = post_logits[:, start_t]

        state = {
            "h": h_t,
            "z": z_t,
            "logits": logits_t,
        }

        for d in range(D):
            future_t = start_t + d + 1
            if future_t >= T:
                break

            state, img_info = model.imagine_step(state)
            prior_logits_d = img_info["prior_logits"]

            real_post_logits = post_logits[:, future_t]

            kl_per_cat = categorical_kl_divergence(
                real_post_logits.detach(),
                prior_logits_d,
            )

            kl_clamped = torch.clamp(kl_per_cat, min=free_bits).sum(dim=-1)
            total_kl = total_kl + kl_clamped.mean()
            n_kl += 1

    if n_kl > 0:
        avg_kl = total_kl / n_kl
    else:
        avg_kl = torch.tensor(0.0, device=device, requires_grad=True)

    return avg_kl, {"overshoot_loss": avg_kl.item(), "overshoot_steps": n_kl}


# ===================================================================
# Multi-step prediction loss (from v7.1r, adapted for v8)
# ===================================================================


def get_multistep_K(epoch: int) -> int:
    """K anneals from 5 to K_MAX=20 over training."""
    return min(K_MAX, 5 + epoch // 5)


def compute_multistep_loss(
    model: MambaWorldModelV8,
    obs_result: Dict,
    batch_normed: torch.Tensor,
    K: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-step prediction loss with gradient flow through imagination."""
    B, T, r_dim = batch_normed.shape
    device = batch_normed.device

    start_t = max(1, T - K - 1)
    available_K = T - start_t - 1
    effective_K = min(K, available_K)

    if effective_K < 1:
        return torch.tensor(0.0, device=device, requires_grad=True), {"multistep_K": 0}

    h_start = obs_result["h_seq"][:, start_t]
    z_start = obs_result["z_seq"][:, start_t]
    logits_start = obs_result["posterior_logits"][:, start_t]

    state = {
        "h": h_start,
        "z": z_start,
        "logits": logits_start,
    }
    r_future = batch_normed[:, start_t + 1: start_t + 1 + effective_K]  # (B, K, 128)

    total_mse = torch.tensor(0.0, device=device)
    step_mses = []

    for k in range(effective_K):
        state, _ = model.imagine_step(state)
        r_pred_mean, _ = model.predict_r(state)
        r_real = r_future[:, k]

        step_mse = F.mse_loss(r_pred_mean, r_real)
        total_mse = total_mse + step_mse
        step_mses.append(step_mse.item())

    avg_mse = total_mse / effective_K

    return avg_mse, {
        "multistep_K": effective_K,
        "multistep_avg_mse": avg_mse.item(),
        "multistep_step_mses": step_mses,
    }


# ===================================================================
# Scheduled sampling (adapted for v8)
# ===================================================================


def observe_with_scheduled_sampling(
    model: MambaWorldModelV8,
    batch: torch.Tensor,
    p_replace: float,
) -> Dict[str, Any]:
    """Observe sequence with scheduled sampling.

    With probability p_replace, replaces real r_t with model's own prediction.

    Args:
        batch: (B, T, 128) RAW r_t sequences
        p_replace: probability of replacing at each step
    """
    B, T, _ = batch.shape
    device = batch.device

    state = model.initial_state(B, device)
    h_list, z_list, prior_list, post_list = [], [], [], []
    n_replaced = 0

    for t in range(T):
        r_real = batch[:, t]  # (B, 128) raw

        if t > 0 and p_replace > 0.0 and random.random() < p_replace:
            # Use model's own prediction (in standardized space, unstandardize)
            with torch.no_grad():
                r_pred_normed, _ = model.predict_r(state)
                # Unstandardize to raw space
                r_input = r_pred_normed * model.r_std + model.r_mean
            r_input = r_input.detach()
            n_replaced += 1
        else:
            r_input = r_real

        state, info = model.observe_step(state, r_input)

        h_list.append(state["h"])
        z_list.append(state["z"])
        prior_list.append(info["prior_logits"])
        post_list.append(info["posterior_logits"])

    h_seq = torch.stack(h_list, dim=1)
    z_seq = torch.stack(z_list, dim=1)
    prior_logits = torch.stack(prior_list, dim=1)
    post_logits = torch.stack(post_list, dim=1)

    z_flat = z_seq.reshape(B, T, -1)
    state_seq = torch.cat([h_seq, z_flat], dim=-1)

    return {
        "h_seq": h_seq,
        "z_seq": z_seq,
        "prior_logits": prior_logits,
        "posterior_logits": post_logits,
        "state_seq": state_seq,
        "n_replaced": n_replaced,
    }


# ===================================================================
# Data loading
# ===================================================================


def load_rt_sequences(
    dates: List[str],
    rt_dir: Path,
    max_seq_len: int = 0,
    r_dim: int = 128,
) -> Tuple[torch.Tensor, int]:
    """Load raw r_t sequences from npz files.

    Args:
        dates: List of date strings (YYYYMMDD).
        rt_dir: Directory containing YYYYMMDD_rt.npz files.
        max_seq_len: If > 0, split long sequences into chunks (50% overlap).
        r_dim: Expected r_t dimension.

    Returns:
        (sequences, n_loaded) where sequences is (N, T, r_dim) tensor.
    """
    all_seqs = []
    n_loaded = 0

    for date_str in dates:
        path = rt_dir / f"{date_str}_rt.npz"
        if not path.exists():
            continue

        data = np.load(path)
        r_t = data["r_t"]  # (W, r_dim)

        if len(r_t) < 2:
            continue

        if r_t.shape[1] != r_dim:
            logger.warning("Skipping %s: expected dim %d, got %d", date_str, r_dim, r_t.shape[1])
            continue

        if max_seq_len > 0:
            for start in range(0, len(r_t) - max_seq_len + 1, max_seq_len // 2):
                chunk = r_t[start: start + max_seq_len]
                if len(chunk) == max_seq_len:
                    all_seqs.append(chunk)
        else:
            all_seqs.append(r_t)

        n_loaded += 1

    if not all_seqs:
        return torch.empty(0, 0, r_dim), 0

    if max_seq_len > 0:
        stacked = np.stack(all_seqs, axis=0)
    else:
        max_len = max(len(s) for s in all_seqs)
        padded = np.zeros((len(all_seqs), max_len, r_dim), dtype=np.float32)
        for i, s in enumerate(all_seqs):
            padded[i, :len(s)] = s
        stacked = padded

    return torch.from_numpy(stacked).float(), n_loaded


# ===================================================================
# Diagnostics
# ===================================================================


@torch.no_grad()
def posterior_collapse_test(
    model: MambaWorldModelV8,
    val_data: torch.Tensor,
    n_samples: int = 200,
) -> Dict[str, Any]:
    """Measure posterior entropy per z-slot to detect collapse."""
    model.eval()
    device = next(model.parameters()).device

    n = min(len(val_data), n_samples)
    batch = val_data[:n].to(device)

    obs_result = model.observe_sequence(batch)
    post_logits = obs_result["posterior_logits"]  # (n, T, 16, 16)

    probs = F.softmax(post_logits, dim=-1)
    log_probs = F.log_softmax(post_logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)  # nats
    entropy_bits = entropy / math.log(2)

    slot_entropy = entropy_bits.mean(dim=(0, 1))  # (16,)
    max_entropy_bits = math.log2(Z_CLASSES)
    collapsed_slots = (slot_entropy < 0.5).sum().item()
    healthy_slots = (slot_entropy > 1.5).sum().item()

    results = {
        "slot_entropies": slot_entropy.cpu().tolist(),
        "mean_entropy_bits": slot_entropy.mean().item(),
        "min_entropy_bits": slot_entropy.min().item(),
        "max_entropy_bits_theoretical": max_entropy_bits,
        "collapsed_slots": collapsed_slots,
        "healthy_slots": healthy_slots,
        "total_slots": Z_CATEGORIES,
    }

    logger.info("Posterior collapse test:")
    logger.info("  Mean entropy: %.3f bits (max theoretical: %.3f)",
                results["mean_entropy_bits"], max_entropy_bits)
    logger.info("  Min entropy: %.3f bits", results["min_entropy_bits"])
    logger.info("  Collapsed slots (<0.5 bits): %d/%d", collapsed_slots, Z_CATEGORIES)
    logger.info("  Healthy slots (>1.5 bits): %d/%d", healthy_slots, Z_CATEGORIES)

    return results


@torch.no_grad()
def horizon_breakdown_test(
    model: MambaWorldModelV8,
    val_data: torch.Tensor,
    n_context: int = 32,
    horizons: Optional[List[int]] = None,
    n_samples: int = 200,
) -> Dict[str, float]:
    """Measure rollout quality at multiple prediction horizons."""
    if horizons is None:
        horizons = [1, 2, 3, 5, 8, 10, 15, 20, 30]

    model.eval()
    device = next(model.parameters()).device

    N, T, r_dim = val_data.shape
    max_horizon = max(horizons)
    min_T = n_context + max_horizon
    if T < min_T:
        horizons = [h for h in horizons if h <= T - n_context]
        max_horizon = max(horizons) if horizons else 0
        if max_horizon == 0:
            return {}

    n = min(N, n_samples)
    r_batch = val_data[:n].to(device)

    results = {}

    # Observe context + build mamba_cache for rollout
    r_context = r_batch[:, :n_context]
    obs_result = model.observe_sequence(r_context)
    mamba_cache = model.build_mamba_cache(r_context)

    h_final = obs_result["h_seq"][:, -1]
    z_final = obs_result["z_seq"][:, -1]
    final_logits = obs_result["posterior_logits"][:, -1]
    initial_state = {
        "h": h_final,
        "z": z_final,
        "logits": final_logits,
        "mamba_cache": mamba_cache,
    }

    rollout = model.imagine_rollout(initial_state, max_horizon)
    r_imagined = rollout["r_pred_mean"]  # (n, H, 128) — standardized predictions

    # Standardize real data for comparison
    r_real_raw = r_batch[:, n_context: n_context + max_horizon]  # raw
    r_real = model._standardize(r_real_raw)  # standardized

    for h in horizons:
        pred_h = r_imagined[:, h - 1]
        real_h = r_real[:, h - 1]

        pred_flat = pred_h.cpu().numpy().flatten()
        real_flat = real_h.cpu().numpy().flatten()

        r_val, p_val = scipy_stats.pearsonr(pred_flat, real_flat)
        results[f"horizon_{h}"] = float(r_val)
        results[f"horizon_{h}_pvalue"] = float(p_val)

        dim_corrs = []
        for d in range(r_dim):
            p_d = pred_h[:, d].cpu().numpy()
            r_d = real_h[:, d].cpu().numpy()
            if p_d.std() > 1e-8 and r_d.std() > 1e-8:
                c = np.corrcoef(p_d, r_d)[0, 1]
                if not np.isnan(c):
                    dim_corrs.append(c)
        results[f"horizon_{h}_mean_dim_corr"] = float(np.mean(dim_corrs)) if dim_corrs else 0.0

        mse_h = ((pred_h - real_h) ** 2).mean().item()
        results[f"horizon_{h}_mse"] = mse_h

        # Compute std ratio: std(pred) / std(real) per dim
        pred_std = pred_h.std(dim=0)  # (128,)
        real_std = real_h.std(dim=0)
        std_ratio = (pred_std / real_std.clamp(min=1e-8)).mean().item()
        results[f"horizon_{h}_std_ratio"] = std_ratio

        logger.info(
            "Horizon %2d: r=%.4f (p=%.2e), dim_corr=%.4f, mse=%.4f, std_ratio=%.3f",
            h, r_val, p_val, results[f"horizon_{h}_mean_dim_corr"], mse_h, std_ratio,
        )

    return results


@torch.no_grad()
def full_diagnostics(
    model: MambaWorldModelV8,
    val_data: torch.Tensor,
    n_samples: int = 200,
) -> Dict[str, Any]:
    """Run full diagnostic battery on trained model."""
    model.eval()
    device = next(model.parameters()).device

    n = min(len(val_data), n_samples)
    batch = val_data[:n].to(device)

    obs_result = model.observe_sequence(batch)

    diag = {}

    # 1. h_t participation ratio
    h_seq = obs_result["h_seq"]  # (n, T, 512)
    h_flat = h_seq.reshape(-1, H_DIM)
    h_var = h_flat.var(dim=0)  # (512,)
    h_pr = (h_var.sum() ** 2) / (h_var ** 2).sum()
    diag["h_participation_ratio"] = h_pr.item()
    logger.info("h_t participation ratio: %.1f / %d", h_pr.item(), H_DIM)

    # 2. z_t contribution: D8 zeroed test
    z_seq = obs_result["z_seq"]  # (n, T, 16, 16)
    state_seq = obs_result["state_seq"][:, :-1]  # (n, T-1, 768)

    # Standardize batch for target comparison
    batch_normed = model._standardize(batch)
    r_target = batch_normed[:, 1:]  # (n, T-1, 128)

    r_pred_full, _ = model.predict_r_from_combined(state_seq)
    mse_full = F.mse_loss(r_pred_full, r_target).item()

    # Zero out z in state_seq
    state_seq_zeroed = state_seq.clone()
    state_seq_zeroed[..., H_DIM:] = 0.0
    r_pred_zeroed, _ = model.predict_r_from_combined(state_seq_zeroed)
    mse_zeroed = F.mse_loss(r_pred_zeroed, r_target).item()

    z_contribution = (mse_zeroed - mse_full) / max(mse_zeroed, 1e-8)
    diag["mse_full"] = mse_full
    diag["mse_z_zeroed"] = mse_zeroed
    diag["z_contribution_pct"] = z_contribution * 100
    logger.info("z_t contribution: MSE full=%.5f, z-zeroed=%.5f, delta=%.1f%%",
                mse_full, mse_zeroed, z_contribution * 100)

    # 3. f_h and f_z output statistics
    h_flat_pred = obs_result["h_seq"][:, :-1].reshape(-1, H_DIM)
    z_flat_pred = z_seq[:, :-1].reshape(-1, Z_DIM)

    mu = model.f_h(h_flat_pred)   # (N, 128)
    eps = model.f_z(z_flat_pred)  # (N, 128)

    diag["f_h_mean"] = mu.mean().item()
    diag["f_h_std"] = mu.std().item()
    diag["f_z_mean"] = eps.mean().item()
    diag["f_z_std"] = eps.std().item()
    diag["f_z_abs_mean"] = eps.abs().mean().item()
    diag["mu_eps_ratio"] = mu.abs().mean().item() / max(eps.abs().mean().item(), 1e-8)

    logger.info("f_h output: mean=%.4f, std=%.4f", diag["f_h_mean"], diag["f_h_std"])
    logger.info("f_z output: mean=%.4f, std=%.4f, |eps|=%.4f", diag["f_z_mean"], diag["f_z_std"], diag["f_z_abs_mean"])
    logger.info("mu/eps ratio: %.2f", diag["mu_eps_ratio"])

    # 4. Lazy decoder test: per-dim correlation of f_h output vs target
    mu_2d = mu.cpu().numpy()     # (N, 128)
    target_2d = r_target.reshape(-1, R_DIM).cpu().numpy()

    dim_corrs_fh = []
    for d in range(R_DIM):
        if mu_2d[:, d].std() > 1e-8 and target_2d[:, d].std() > 1e-8:
            c = np.corrcoef(mu_2d[:, d], target_2d[:, d])[0, 1]
            if not np.isnan(c):
                dim_corrs_fh.append(c)
    dim_corrs_fh = sorted(dim_corrs_fh)
    diag["lazy_decoder_top10_corr"] = float(np.mean(dim_corrs_fh[-10:])) if len(dim_corrs_fh) >= 10 else 0.0
    diag["lazy_decoder_bot10_corr"] = float(np.mean(dim_corrs_fh[:10])) if len(dim_corrs_fh) >= 10 else 0.0
    diag["lazy_decoder_mean_corr"] = float(np.mean(dim_corrs_fh)) if dim_corrs_fh else 0.0
    logger.info("Lazy decoder (f_h only): top10=%.4f, bot10=%.4f, mean=%.4f",
                diag["lazy_decoder_top10_corr"], diag["lazy_decoder_bot10_corr"],
                diag["lazy_decoder_mean_corr"])

    # 5. Probe-based std_ratio (128-dim probes)
    if PROBE_WEIGHTS_PATH.exists():
        probe_data = np.load(str(PROBE_WEIGHTS_PATH), allow_pickle=True)
        probe_names = ["spread", "depth", "flow", "volatility", "imbalance", "cancel_rate"]
        logger.info("Probe-based std_ratio diagnostics (128-dim):")
        for name in probe_names:
            w_key = f"{name}_weight"
            b_key = f"{name}_bias"
            if w_key in probe_data and b_key in probe_data:
                W = torch.from_numpy(probe_data[w_key].astype(np.float32)).to(device)  # (out, 128)
                b = torch.from_numpy(probe_data[b_key].astype(np.float32)).to(device)  # (out,)

                # Apply probe to predictions and targets
                pred_probe = r_pred_full.reshape(-1, R_DIM) @ W.T + b  # (N, out)
                real_probe = r_target.reshape(-1, R_DIM) @ W.T + b

                pred_std = pred_probe.std(dim=0)
                real_std = real_probe.std(dim=0)
                sr = (pred_std / real_std.clamp(min=1e-8)).mean().item()
                diag[f"probe_{name}_std_ratio"] = sr
                logger.info("  %s: std_ratio=%.3f", name, sr)
    else:
        logger.warning("No 128-dim probe weights found at %s", PROBE_WEIGHTS_PATH)

    return diag


# ===================================================================
# Main
# ===================================================================


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s", device)
    if device == "cuda":
        logger.info("GPU: %s, VRAM: %.1f GB",
                    torch.cuda.get_device_name(),
                    torch.cuda.get_device_properties(0).total_memory / 1e9)

    logger.info("=" * 70)
    logger.info("WORLD MODEL TRAINING v8 — Mamba Backbone + Residual Decoder")
    logger.info("=" * 70)
    logger.info("Architecture: 4x Mamba(d_model=%d, d_state=%d) + residual decoder", H_DIM, D_STATE)
    logger.info("Data: RAW 128-dim r_t (no PCA), built-in standardization")
    logger.info("z: %dx%d, KL: beta_dyn=%.2f, beta_rep=%.3f, free_bits=%.3f",
                Z_CATEGORIES, Z_CLASSES, BETA_DYN, BETA_REP, FREE_BITS)
    logger.info("Multi-step K=5->%d, overshooting D=%d, sched_samp=0->%.1f",
                K_MAX, OVERSHOOT_D, SCHED_SAMP_MAX)

    # Create output dirs
    for d in [LOG_DIR, CKPT_DIR, RESULTS_DIR, ARTIFACTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # Load date splits
    with open(SPLIT_DIR / "split_train.txt") as f:
        train_dates = [l.strip() for l in f if l.strip()]
    with open(SPLIT_DIR / "split_val.txt") as f:
        val_dates = [l.strip() for l in f if l.strip()]
    with open(SPLIT_DIR / "split_test.txt") as f:
        test_dates = [l.strip() for l in f if l.strip()]

    logger.info("Train dates: %d, Val dates: %d, Test dates: %d",
                len(train_dates), len(val_dates), len(test_dates))

    available_raw = set(p.stem.replace("_rt", "") for p in RT_DIR.glob("*_rt.npz"))
    train_available = [d for d in train_dates if d in available_raw]
    val_available = [d for d in val_dates if d in available_raw]

    logger.info("Available: train=%d/%d, val=%d/%d",
                len(train_available), len(train_dates),
                len(val_available), len(val_dates))

    if len(train_available) < 5:
        logger.error("Not enough training data. Need >= 5 days, got %d", len(train_available))
        return 1

    # Load standardization stats
    if not STATS_PATH.exists():
        logger.error("Standardization stats not found at %s", STATS_PATH)
        return 1
    stats = np.load(str(STATS_PATH))
    r_mean = stats["mean"]   # (128,)
    r_std = stats["std"]     # (128,)
    logger.info("Loaded standardization stats: mean range [%.3f, %.3f], std range [%.3f, %.3f]",
                r_mean.min(), r_mean.max(), r_std.min(), r_std.max())

    # Load data (raw 128-dim)
    logger.info("Loading raw training sequences (128-dim)...")
    train_data, n_train = load_rt_sequences(train_available, RT_DIR, max_seq_len=SEQ_LEN, r_dim=R_DIM)
    logger.info("Training data: %s from %d days (%d sequences)", train_data.shape, n_train, len(train_data))

    logger.info("Loading raw validation sequences (128-dim)...")
    val_data, n_val = load_rt_sequences(val_available, RT_DIR, max_seq_len=SEQ_LEN, r_dim=R_DIM)
    logger.info("Validation data: %s from %d days (%d sequences)", val_data.shape, n_val, len(val_data))

    # Sanity check
    sample_mean = train_data[:100].mean().item()
    sample_std = train_data[:100].std().item()
    logger.info("Raw data sanity: mean=%.4f, std=%.4f (these are RAW, not standardized)", sample_mean, sample_std)

    if len(train_data) == 0:
        logger.error("No training sequences loaded!")
        return 1

    train_data = train_data.to(device)
    # Keep val data on CPU to save GPU memory, move batches on demand
    val_data = val_data.pin_memory() if device == "cuda" else val_data
    logger.info("Data: train on GPU=%.2fGB, val on CPU=%.2fGB (pinned)",
                train_data.element_size() * train_data.nelement() / 1e9,
                val_data.element_size() * val_data.nelement() / 1e9)

    # Build model
    model = MambaWorldModelV8(r_mean=r_mean, r_std=r_std)
    model = model.to(device)
    torch.backends.cudnn.benchmark = True

    param_counts = model.count_parameters()
    logger.info("v8 model parameters:")
    for k, v in param_counts.items():
        logger.info("  %s: %s", k, f"{v:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
    )

    original_steps = max(len(train_data) // BATCH_SIZE, 1)
    steps_per_epoch = min(original_steps, MAX_STEPS_PER_EPOCH)
    total_steps = steps_per_epoch * MAX_EPOCHS
    warmup_steps = WARMUP_STEPS  # fixed 1000 steps
    # Custom: warmup 1e-5 → 1e-4 (1000 steps), then cosine decay to 1e-5
    def lr_lambda_v81(step):
        min_ratio = 0.1  # 1e-5 / 1e-4
        if step < warmup_steps:
            return min_ratio + (1.0 - min_ratio) * step / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_v81)

    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    amp_dtype = torch.float16 if device == "cuda" else torch.float32

    logger.info("Training: batch_size=%d, seq_len=%d, steps/epoch=%d, total_steps=%d",
                BATCH_SIZE, SEQ_LEN, steps_per_epoch, total_steps)

    # Training loop
    seed_everything(42)
    global_step = 0
    best_val_loss = float("inf")
    patience_counter = 0

    history = {
        "train_loss": [], "val_loss": [], "kl_raw": [], "recon_mse": [],
        "kl_dynamics": [], "kl_representation": [],
        "multistep_loss": [], "multistep_K": [],
        "overshoot_loss": [], "p_replace": [], "f_z_norm": [],
    }

    start_time = time.time()

    for epoch in range(MAX_EPOCHS):
        epoch_losses: Dict[str, float] = {}
        epoch_start = time.time()

        K = get_multistep_K(epoch)

        # Overshoot weight ramps from 0.1 to 0.5
        overshoot_progress = min(epoch / max(MAX_EPOCHS * 0.5, 1), 1.0)
        overshoot_w = OVERSHOOT_W_START + (OVERSHOOT_W_END - OVERSHOOT_W_START) * overshoot_progress

        # Scheduled sampling probability
        p_replace = min(epoch / max(MAX_EPOCHS - 1, 1), 1.0) * SCHED_SAMP_MAX

        # Track f_z norm over epoch
        epoch_fz_norms = []

        for step_in_epoch in range(steps_per_epoch):
            model.train()

            # Sample batch
            N_train = len(train_data)
            indices = torch.randint(0, N_train, (BATCH_SIZE,), device=device)
            batch = train_data[indices]  # (B, T, 128) raw

            # Random temporal crop
            T_data = batch.shape[1]
            if T_data > SEQ_LEN:
                start = random.randint(0, T_data - SEQ_LEN)
                batch = batch[:, start: start + SEQ_LEN]

            B, T, r_dim = batch.shape

            # Update Gumbel temperature
            tau = get_gumbel_tau(global_step, GUMBEL_TAU_START, GUMBEL_TAU_MIN, GUMBEL_ANNEAL_STEPS)
            model.set_gumbel_tau(tau)

            # Forward pass
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                # v8.2: full-sequence Mamba — no step-by-step scheduled sampling
                # (scheduled sampling incompatible with full-sequence processing)
                obs_result = model.observe_sequence(batch)
                obs_result["n_replaced"] = 0

                # Standardize batch for loss computation
                batch_normed = model._standardize(batch)

                # 1-step loss
                normal_loss, normal_info = compute_total_loss_v8(model, obs_result, batch_normed)

                # Multi-step prediction loss
                multistep_loss, multistep_info = compute_multistep_loss(
                    model, obs_result, batch_normed, K=K,
                )

                # Latent overshooting loss
                overshoot_loss, overshoot_info = compute_latent_overshooting_loss(
                    model, obs_result, batch_normed, D=OVERSHOOT_D, free_bits=FREE_BITS,
                )

                # Combined loss
                total_loss = (
                    W_NORMAL * normal_loss
                    + W_MULTISTEP * multistep_loss
                    + overshoot_w * overshoot_loss
                )

            # Backward
            optimizer.zero_grad()
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1

            # f_z norm tracking
            fz_n = model.f_z_norm(obs_result["z_seq"])
            epoch_fz_norms.append(fz_n)

            # Accumulate
            step_result = {
                "total_combined": total_loss.item(),
                "normal_loss": normal_loss.item(),
                "multistep_loss": multistep_loss.item(),
                "overshoot_loss": overshoot_loss.item(),
                **{f"normal_{k}": v for k, v in normal_info.items()},
                "multistep_K": multistep_info["multistep_K"],
                "overshoot_steps": overshoot_info["overshoot_steps"],
                "p_replace": p_replace,
            }

            for k, v in step_result.items():
                if isinstance(v, (int, float)):
                    epoch_losses[k] = epoch_losses.get(k, 0.0) + v

        # Average epoch losses
        for k in epoch_losses:
            epoch_losses[k] /= steps_per_epoch

        avg_fz_norm = sum(epoch_fz_norms) / len(epoch_fz_norms) if epoch_fz_norms else 0.0

        # Validation
        model.eval()
        val_losses: Dict[str, float] = {}
        n_val_batches = max(len(val_data) // BATCH_SIZE, 1)
        for _ in range(min(n_val_batches, 20)):
            v_indices = torch.randint(0, len(val_data), (BATCH_SIZE,))
            v_batch = val_data[v_indices].to(device, non_blocking=True)
            T_data = v_batch.shape[1]
            if T_data > SEQ_LEN:
                start = random.randint(0, T_data - SEQ_LEN)
                v_batch = v_batch[:, start: start + SEQ_LEN]

            with torch.no_grad():
                v_obs = model.observe_sequence(v_batch)
                v_batch_normed = model._standardize(v_batch)
                v_loss, v_info = compute_total_loss_v8(model, v_obs, v_batch_normed)

            for k, v in v_info.items():
                val_losses[k] = val_losses.get(k, 0.0) + v

        for k in val_losses:
            val_losses[k] /= min(n_val_batches, 20)

        val_loss = val_losses.get("total", 0.0)
        epoch_time = time.time() - epoch_start

        # Log epoch
        logger.info(
            "Epoch %d/%d | comb=%.4f | norm=%.4f | ms=%.4f (K=%d) | os=%.4f (w=%.2f) | "
            "val=%.4f | kl_r=%.3f | kl_d=%.3f | kl_p=%.3f | mse=%.5f | "
            "tau=%.3f | p=%.2f | fz=%.4f | std=%.3f | %.1fs",
            epoch + 1, MAX_EPOCHS,
            epoch_losses.get("total_combined", 0),
            epoch_losses.get("normal_loss", 0),
            epoch_losses.get("multistep_loss", 0), K,
            epoch_losses.get("overshoot_loss", 0), overshoot_w,
            val_loss,
            val_losses.get("kl_raw", 0),
            val_losses.get("kl_dynamics", 0),
            val_losses.get("kl_representation", 0),
            val_losses.get("recon_mse", 0),
            tau, p_replace, avg_fz_norm,
            epoch_losses.get("normal_mean_std", 1.0),
            epoch_time,
        )

        if avg_fz_norm < 0.01:
            logger.warning("WARNING: f_z norm %.6f is below 0.01 — z_t may not be utilized!", avg_fz_norm)

        # Flush logs
        for handler in logging.root.handlers:
            handler.flush()
        sys.stdout.flush()

        # History
        history["train_loss"].append(epoch_losses.get("total_combined", 0))
        history["val_loss"].append(val_loss)
        history["kl_raw"].append(val_losses.get("kl_raw", 0))
        history["kl_dynamics"].append(val_losses.get("kl_dynamics", 0))
        history["kl_representation"].append(val_losses.get("kl_representation", 0))
        history["recon_mse"].append(val_losses.get("recon_mse", 0))
        history["multistep_loss"].append(epoch_losses.get("multistep_loss", 0))
        history["multistep_K"].append(K)
        history["overshoot_loss"].append(epoch_losses.get("overshoot_loss", 0))
        history["p_replace"].append(p_replace)
        history["f_z_norm"].append(avg_fz_norm)

        # Checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            ckpt_path = CKPT_DIR / "world_model_best_v8_5.pt"
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "epoch": epoch,
                "config": {
                    "version": "v8",
                    "h_dim": H_DIM,
                    "z_categories": Z_CATEGORIES,
                    "z_classes": Z_CLASSES,
                    "r_dim": R_DIM,
                    "n_mamba_layers": N_MAMBA_LAYERS,
                    "d_state": D_STATE,
                    "d_conv": D_CONV,
                    "expand": EXPAND,
                },
            }, ckpt_path)
            logger.info("  Saved best checkpoint (val=%.4f)", best_val_loss)
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            logger.info("Early stopping after %d epochs without improvement.", PATIENCE)
            break

        if (epoch + 1) % 10 == 0:
            torch.save({
                "model_state_dict": model.state_dict(),
                "global_step": global_step,
                "epoch": epoch,
                "config": {
                    "version": "v8",
                    "h_dim": H_DIM,
                    "z_categories": Z_CATEGORIES,
                    "z_classes": Z_CLASSES,
                    "r_dim": R_DIM,
                    "n_mamba_layers": N_MAMBA_LAYERS,
                    "d_state": D_STATE,
                    "d_conv": D_CONV,
                    "expand": EXPAND,
                },
            }, CKPT_DIR / f"world_model_v8_5_epoch_{epoch + 1}.pt")

    # Save final
    torch.save({
        "model_state_dict": model.state_dict(),
        "global_step": global_step,
        "epoch": epoch,
    }, CKPT_DIR / "world_model_final_v8.pt")

    elapsed = time.time() - start_time
    logger.info("=" * 70)
    logger.info("Training complete in %.1f minutes", elapsed / 60)
    logger.info("Best val loss: %.4f", best_val_loss)
    logger.info("Total epochs: %d, Total steps: %d", epoch + 1, global_step)

    # ===== Post-training diagnostics =====
    logger.info("=" * 70)
    logger.info("Loading best checkpoint for evaluation...")
    ckpt = torch.load(CKPT_DIR / "world_model_best_v8_5.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Test 1: Posterior collapse
    logger.info("=" * 70)
    logger.info("TEST 1: Posterior collapse")
    collapse_results = posterior_collapse_test(model, val_data, n_samples=200)

    # Test 2: Horizon breakdown
    logger.info("=" * 70)
    logger.info("TEST 2: Horizon breakdown")

    # Try to load longer val sequences for horizon test
    val_long, _ = load_rt_sequences(val_available, RT_DIR, max_seq_len=0, r_dim=R_DIM)

    target_horizons = [1, 2, 3, 5, 8, 10, 15, 20, 30]
    if val_long.shape[1] >= 62:
        horizon_results = horizon_breakdown_test(
            model, val_long, n_context=32, horizons=target_horizons, n_samples=200,
        )
    else:
        max_h = min(30, val_data.shape[1] - 32)
        horizons_trimmed = [h for h in target_horizons if h <= max_h]
        horizon_results = horizon_breakdown_test(
            model, val_data, n_context=32, horizons=horizons_trimmed, n_samples=200,
        )

    # Test 3: Full diagnostics
    logger.info("=" * 70)
    logger.info("TEST 3: Full diagnostics (h_t PR, z_t contribution, f_h/f_z stats, probes)")
    diag_results = full_diagnostics(model, val_data, n_samples=200)

    # Save all results
    all_results = {
        "version": "v8_mamba_backbone",
        "config": {
            "h_dim": H_DIM,
            "z_categories": Z_CATEGORIES,
            "z_classes": Z_CLASSES,
            "r_dim": R_DIM,
            "n_mamba_layers": N_MAMBA_LAYERS,
            "d_state": D_STATE,
            "d_conv": D_CONV,
            "expand": EXPAND,
            "beta_dyn": BETA_DYN,
            "beta_rep": BETA_REP,
            "free_bits": FREE_BITS,
            "overshoot_D": OVERSHOOT_D,
            "K_max": K_MAX,
            "sched_samp_max": SCHED_SAMP_MAX,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
        },
        "training": {
            "best_val_loss": best_val_loss,
            "total_epochs": epoch + 1,
            "total_steps": global_step,
            "elapsed_minutes": elapsed / 60,
            "param_counts": param_counts,
        },
        "posterior_collapse": collapse_results,
        "horizon_breakdown": horizon_results,
        "diagnostics": diag_results,
        "history": history,
    }

    results_path = RESULTS_DIR / "world_model_v8_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("Results saved to %s", results_path)

    # Summary
    logger.info("=" * 70)
    logger.info("v8.1 RESULTS SUMMARY:")
    logger.info("  Parameters: %s", f"{param_counts['total']:,}")
    logger.info("  Posterior collapse: %d/%d healthy slots (>1.5 bits), mean=%.3f bits",
                collapse_results["healthy_slots"], collapse_results["total_slots"],
                collapse_results["mean_entropy_bits"])

    for h in [1, 5, 10, 20, 30]:
        key = f"horizon_{h}_mean_dim_corr"
        sr_key = f"horizon_{h}_std_ratio"
        if key in horizon_results:
            logger.info("  Horizon %2d: dim_corr=%.4f, std_ratio=%.3f",
                        h, horizon_results[key], horizon_results.get(sr_key, 0))

    logger.info("  h_t PR: %.1f / %d", diag_results.get("h_participation_ratio", 0), H_DIM)
    logger.info("  z_t contribution: %.1f%%", diag_results.get("z_contribution_pct", 0))
    logger.info("  f_z |eps|: %.4f", diag_results.get("f_z_abs_mean", 0))
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
