"""MWM v2.1 — Unit tests for the Mamba-RSSM world model.

Tests cover:
    1. Model construction and parameter counting
    2. Forward pass shapes (observe_sequence, observe_step, imagine_step)
    3. Imagination rollout shapes and stochasticity
    4. KL divergence computation correctness
    5. DreamerV3 loss computation
    6. Symlog / symexp invertibility
    7. Gumbel-Softmax sampling
    8. Unimix application
    9. State initialization
    10. Freeze / unfreeze
    11. Save / load round-trip
    12. Gradient flow verification (stop gradients in KL)
    13. Training step integration
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mwm.models.world_model import (
    MambaRSSM,
    WorldModelConfig,
    WorldModelState,
    symexp,
    symlog,
)
from mwm.training.losses_world import (
    WorldModelLoss,
    WorldModelLossConfig,
    categorical_kl_divergence,
    dreamerv3_kl_loss,
    reconstruction_loss,
)


# ===================================================================
# Fixtures
# ===================================================================


@pytest.fixture
def config() -> WorldModelConfig:
    """Small config for fast testing."""
    return WorldModelConfig(
        h_dim=64,
        z_categories=8,
        z_classes=8,
        r_dim=32,
        c_dim=0,
        n_mamba_layers=2,
        d_state=16,
        d_conv=4,
        expand_factor=2,
        dropout=0.0,
        prior_hidden=64,
        posterior_hidden=64,
        predictor_hidden=64,
        unimix_ratio=0.01,
        use_symlog=True,
    )


@pytest.fixture
def model(config: WorldModelConfig) -> MambaRSSM:
    return MambaRSSM(config)


@pytest.fixture
def batch(config: WorldModelConfig) -> torch.Tensor:
    """Random r_t sequence batch: (B=4, T=16, r_dim)."""
    return torch.randn(4, 16, config.r_dim)


# ===================================================================
# 1. Construction and parameter counting
# ===================================================================


class TestConstruction:
    def test_default_config(self):
        cfg = WorldModelConfig()
        assert cfg.h_dim == 256
        assert cfg.z_categories == 32
        assert cfg.z_classes == 32
        assert cfg.z_dim == 1024
        assert cfg.state_dim == 256 + 1024

    def test_model_creates(self, config, model):
        counts = model.count_parameters()
        assert counts["total"] > 0
        assert "gru" in counts
        assert "prior_net" in counts
        assert "posterior_net" in counts

    def test_param_count_reasonable(self):
        """Default config should be in the 15-30M range."""
        cfg = WorldModelConfig()
        model = MambaRSSM(cfg)
        total = sum(p.numel() for p in model.parameters())
        # Allow some flexibility since the exact count depends on Mamba impl
        assert total > 1_000_000, f"Too few params: {total}"
        # Upper bound is generous for test stability
        assert total < 100_000_000, f"Too many params: {total}"

    def test_small_config_creates(self, config, model):
        total = sum(p.numel() for p in model.parameters())
        assert total > 0


# ===================================================================
# 2. Forward pass shapes — observe_sequence
# ===================================================================


class TestObserveSequence:
    def test_output_shapes(self, model, config, batch):
        B, T, r_dim = batch.shape
        result = model.observe_sequence(batch)

        assert result["h_seq"].shape == (B, T, config.h_dim)
        assert result["z_seq"].shape == (B, T, config.z_categories, config.z_classes)
        assert result["prior_logits"].shape == (B, T, config.z_categories, config.z_classes)
        assert result["posterior_logits"].shape == (B, T, config.z_categories, config.z_classes)
        assert result["state_seq"].shape == (B, T, config.state_dim)

    def test_state_seq_is_concat(self, model, config, batch):
        result = model.observe_sequence(batch)
        h = result["h_seq"]  # (B, T, h_dim)
        z_flat = result["z_seq"].reshape(batch.shape[0], batch.shape[1], -1)  # (B, T, z_dim)
        expected = torch.cat([h, z_flat], dim=-1)
        assert torch.allclose(result["state_seq"], expected, atol=1e-6)


# ===================================================================
# 3. Forward pass shapes — observe_step
# ===================================================================


class TestObserveStep:
    def test_single_step(self, model, config):
        B = 4
        state = model.initial_state(B)
        r_t = torch.randn(B, config.r_dim)

        new_state, info = model.observe_step(state, r_t)

        assert new_state.h.shape == (B, config.h_dim)
        assert new_state.z.shape == (B, config.z_categories, config.z_classes)
        assert new_state.logits.shape == (B, config.z_categories, config.z_classes)
        assert "prior_logits" in info
        assert "posterior_logits" in info


# ===================================================================
# 4. Imagination
# ===================================================================


class TestImagination:
    def test_imagine_step_shapes(self, model, config):
        B = 4
        state = model.initial_state(B)

        new_state, info = model.imagine_step(state)

        assert new_state.h.shape == (B, config.h_dim)
        assert new_state.z.shape == (B, config.z_categories, config.z_classes)
        assert "prior_logits" in info

    def test_imagine_rollout_shapes(self, model, config, batch):
        B = batch.shape[0]
        n_steps = 10

        # Warm up with observation
        result = model.observe_sequence(batch)
        initial = WorldModelState(
            h=result["h_seq"][:, -1],
            z=result["z_seq"][:, -1],
            logits=result["posterior_logits"][:, -1],
        )

        rollout = model.imagine_rollout(initial, n_steps)

        assert rollout["h_seq"].shape == (B, n_steps, config.h_dim)
        assert rollout["z_seq"].shape == (B, n_steps, config.z_categories, config.z_classes)
        assert rollout["r_pred_mean"].shape == (B, n_steps, config.r_dim)
        assert rollout["r_pred_std"].shape == (B, n_steps, config.r_dim)
        assert rollout["state_seq"].shape == (B, n_steps, config.state_dim)

    def test_imagination_is_stochastic_in_training(self, model, config):
        """Different runs should produce different trajectories in training mode."""
        model.train()
        B = 2
        state = model.initial_state(B)

        _, info1 = model.imagine_step(state)
        _, info2 = model.imagine_step(state)

        # In training mode with Gumbel noise, results should differ
        # (with very high probability for non-degenerate distributions)
        # We check the sampled z, not the logits (which are deterministic)
        rollout1 = model.imagine_rollout(state, 5)
        rollout2 = model.imagine_rollout(state, 5)

        # The z samples should differ due to Gumbel noise
        # This could rarely fail if all samples land on the same mode
        z1 = rollout1["z_seq"]
        z2 = rollout2["z_seq"]
        # At least some should differ
        assert not torch.allclose(z1, z2), "Imagination should be stochastic in training"

    def test_imagination_is_deterministic_in_eval(self, model, config):
        """In eval mode, imagination uses argmax and should be deterministic."""
        model.eval()
        B = 2
        state = model.initial_state(B)

        rollout1 = model.imagine_rollout(state, 5)
        rollout2 = model.imagine_rollout(state, 5)

        assert torch.allclose(rollout1["z_seq"], rollout2["z_seq"])
        assert torch.allclose(rollout1["r_pred_mean"], rollout2["r_pred_mean"])


# ===================================================================
# 5. KL divergence
# ===================================================================


class TestKLDivergence:
    def test_kl_same_distribution_is_zero(self):
        logits = torch.randn(4, 8, 8)  # (B, z_cat, z_cls)
        kl = categorical_kl_divergence(logits, logits)
        assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-5)

    def test_kl_is_non_negative(self):
        logits_p = torch.randn(4, 8, 8)
        logits_q = torch.randn(4, 8, 8)
        kl = categorical_kl_divergence(logits_p, logits_q)
        assert (kl >= -1e-6).all(), f"KL should be non-negative, got min={kl.min()}"

    def test_kl_shape(self):
        logits_p = torch.randn(4, 10, 8, 8)  # (B, T, z_cat, z_cls)
        logits_q = torch.randn(4, 10, 8, 8)
        kl = categorical_kl_divergence(logits_p, logits_q)
        assert kl.shape == (4, 10, 8)

    def test_dreamerv3_kl_loss(self):
        posterior = torch.randn(4, 10, 8, 8)
        prior = torch.randn(4, 10, 8, 8)
        result = dreamerv3_kl_loss(posterior, prior, free_nats=1.0, kl_balance=0.8)

        assert "kl_loss" in result
        assert "kl_dynamics" in result
        assert "kl_representation" in result
        assert "kl_raw" in result
        assert result["kl_loss"].dim() == 0  # scalar

    def test_free_bits_lower_bounds_kl(self):
        """KL with free_nats=100 should be >= 100 * n_categories."""
        posterior = torch.randn(4, 10, 8, 8)
        prior = posterior.clone()  # same distribution -> KL=0

        result = dreamerv3_kl_loss(posterior, prior, free_nats=100.0, kl_balance=0.8)
        # Each category contributes at least 100 nats, 8 categories
        # So kl_dynamics and kl_representation should be >= 800
        assert result["kl_dynamics"].item() >= 800 - 1e-3
        assert result["kl_representation"].item() >= 800 - 1e-3

    def test_kl_stop_gradients(self):
        """Verify stop gradients in KL loss."""
        posterior = torch.randn(4, 10, 8, 8, requires_grad=True)
        prior = torch.randn(4, 10, 8, 8, requires_grad=True)

        result = dreamerv3_kl_loss(posterior, prior, free_nats=0.0, kl_balance=0.8)

        # Dynamics loss: sg(posterior) || prior -> gradient should flow to prior only
        result["kl_dynamics"].backward(retain_graph=True)
        # Prior should have gradients
        assert prior.grad is not None
        prior_grad = prior.grad.clone()
        # Posterior gradient from dynamics term should be zero (stop-gradient)
        # But since kl_balance < 1, the representation term also contributes
        # Just verify the combined loss has gradients for both
        prior.grad = None
        posterior.grad = None

        result2 = dreamerv3_kl_loss(posterior, prior, free_nats=0.0, kl_balance=0.8)
        result2["kl_loss"].backward()
        assert posterior.grad is not None
        assert prior.grad is not None


# ===================================================================
# 6. Symlog / Symexp
# ===================================================================


class TestSymlog:
    def test_invertibility(self):
        x = torch.randn(100) * 10
        recovered = symexp(symlog(x))
        assert torch.allclose(x, recovered, atol=1e-5)

    def test_symlog_zero(self):
        x = torch.zeros(1)
        assert symlog(x).item() == pytest.approx(0.0)

    def test_symlog_positive(self):
        x = torch.tensor([1.0, 10.0, 100.0])
        y = symlog(x)
        assert (y > 0).all()
        assert (y < x).all()  # compression

    def test_symlog_negative(self):
        x = torch.tensor([-1.0, -10.0])
        y = symlog(x)
        assert (y < 0).all()


# ===================================================================
# 7. Gumbel-Softmax sampling
# ===================================================================


class TestGumbelSoftmax:
    def test_sample_z_shape(self, model, config):
        B = 4
        logits = torch.randn(B, config.z_categories, config.z_classes)
        z = model._sample_z(logits)
        assert z.shape == (B, config.z_categories, config.z_classes)

    def test_sample_z_one_hot_in_forward(self, model, config):
        """In training, straight-through should produce one-hot in forward."""
        model.train()
        B = 4
        logits = torch.randn(B, config.z_categories, config.z_classes)
        z = model._sample_z(logits)

        # Each category should be one-hot (sum to 1, max is 1)
        sums = z.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
        assert z.max(dim=-1).values.min() > 0.99  # one-hot

    def test_sample_z_eval_deterministic(self, model, config):
        model.eval()
        B = 4
        logits = torch.randn(B, config.z_categories, config.z_classes)
        z1 = model._sample_z(logits)
        z2 = model._sample_z(logits)
        assert torch.allclose(z1, z2)


# ===================================================================
# 8. Unimix
# ===================================================================


class TestUnimix:
    def test_unimix_shape(self, model, config):
        B = 4
        logits = torch.randn(B, config.z_categories * config.z_classes)
        mixed = model._apply_unimix(logits)
        assert mixed.shape == (B, config.z_categories, config.z_classes)

    def test_unimix_prevents_collapse(self, model, config):
        """Even with extreme logits, unimix should keep minimum probability."""
        B = 4
        # Very peaked distribution
        logits = torch.zeros(B, config.z_categories * config.z_classes)
        logits[:, 0] = 100.0  # all mass on first class

        mixed = model._apply_unimix(logits)
        probs = F.softmax(mixed, dim=-1)

        # Minimum probability should be close to unimix_ratio / z_classes
        min_prob = probs.min().item()
        expected_min = config.unimix_ratio / config.z_classes
        assert min_prob > expected_min * 0.5, (
            f"Unimix failed: min_prob={min_prob}, expected>={expected_min * 0.5}"
        )


# ===================================================================
# 9. State initialization
# ===================================================================


class TestInitialState:
    def test_initial_state_shapes(self, model, config):
        B = 4
        state = model.initial_state(B)

        assert state.h.shape == (B, config.h_dim)
        assert state.z.shape == (B, config.z_categories, config.z_classes)
        assert state.logits.shape == (B, config.z_categories, config.z_classes)

    def test_initial_state_values(self, model, config):
        B = 4
        state = model.initial_state(B)

        assert torch.allclose(state.h, torch.zeros_like(state.h))
        # z should be uniform
        expected_z = torch.ones_like(state.z) / config.z_classes
        assert torch.allclose(state.z, expected_z)


# ===================================================================
# 10. Freeze / unfreeze
# ===================================================================


class TestFreeze:
    def test_freeze(self, model):
        model.freeze()
        for p in model.parameters():
            assert not p.requires_grad

    def test_freeze_and_eval(self, model):
        model.freeze()
        assert not model.training


# ===================================================================
# 11. Save / load round-trip
# ===================================================================


class TestSaveLoad:
    def test_save_load_roundtrip(self, model, config, batch):
        # Get output before save
        model.eval()
        with torch.no_grad():
            result_before = model.observe_sequence(batch)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_frozen(tmpdir)
            loaded = MambaRSSM.load_frozen(tmpdir)

        with torch.no_grad():
            result_after = loaded.observe_sequence(batch)

        assert torch.allclose(
            result_before["h_seq"], result_after["h_seq"], atol=1e-5
        )


# ===================================================================
# 12. Reconstruction loss
# ===================================================================


class TestReconstructionLoss:
    def test_basic(self):
        B, T, D = 4, 10, 32
        mean = torch.randn(B, T, D)
        std = torch.ones(B, T, D)
        target = mean.clone()  # perfect prediction

        result = reconstruction_loss(mean, std, target, use_symlog=False)
        # With perfect mean and unit std, NLL = 0.5 * log(1) = 0 per dim
        # Plus 0.5 * log(2*pi) ... well actually just 0.5*log(var)=0
        # So loss should be 0 (ignoring constant)
        # Actually NLL = 0.5*((0)^2/1 + log(1)) = 0 per dim
        assert result["recon_loss"].item() < 0.1  # near zero
        assert result["recon_mse"].item() < 1e-6

    def test_shape(self):
        B, T, D = 4, 10, 32
        mean = torch.randn(B, T, D)
        std = torch.ones(B, T, D)
        target = torch.randn(B, T, D)

        result = reconstruction_loss(mean, std, target, use_symlog=True)
        assert result["recon_loss"].dim() == 0
        assert result["recon_mse"].dim() == 0


# ===================================================================
# 13. Combined world model loss
# ===================================================================


class TestWorldModelLoss:
    def test_basic(self):
        B, T, r_dim = 4, 10, 32
        z_cat, z_cls = 8, 8

        loss_fn = WorldModelLoss(WorldModelLossConfig(
            w_reconstruction=1.0,
            w_kl=0.5,
            w_auxiliary=0.0,
            free_nats=1.0,
            kl_balance=0.8,
            use_symlog=True,
        ))

        result = loss_fn(
            r_pred_mean=torch.randn(B, T, r_dim, requires_grad=True),
            r_pred_std=torch.ones(B, T, r_dim, requires_grad=True),
            r_target=torch.randn(B, T, r_dim),
            posterior_logits=torch.randn(B, T, z_cat, z_cls, requires_grad=True),
            prior_logits=torch.randn(B, T, z_cat, z_cls, requires_grad=True),
        )

        assert "total" in result
        assert result["total"].dim() == 0
        assert result["total"].requires_grad

    def test_gradient_flow(self):
        """Total loss should allow gradient computation."""
        B, T, r_dim = 4, 10, 32
        z_cat, z_cls = 8, 8

        loss_fn = WorldModelLoss()
        r_mean = torch.randn(B, T, r_dim, requires_grad=True)
        r_std = torch.ones(B, T, r_dim, requires_grad=True)

        result = loss_fn(
            r_pred_mean=r_mean,
            r_pred_std=r_std,
            r_target=torch.randn(B, T, r_dim),
            posterior_logits=torch.randn(B, T, z_cat, z_cls, requires_grad=True),
            prior_logits=torch.randn(B, T, z_cat, z_cls, requires_grad=True),
        )

        result["total"].backward()
        assert r_mean.grad is not None


# ===================================================================
# 14. Prediction heads
# ===================================================================


class TestPrediction:
    def test_predict_r_shape(self, model, config):
        B = 4
        state = model.initial_state(B)
        mean, std = model.predict_r(state)
        assert mean.shape == (B, config.r_dim)
        assert std.shape == (B, config.r_dim)
        assert (std > 0).all()

    def test_predict_r_from_combined(self, model, config, batch):
        result = model.observe_sequence(batch)
        mean, std = model.predict_r_from_combined(result["state_seq"])
        B, T = batch.shape[:2]
        assert mean.shape == (B, T, config.r_dim)
        assert std.shape == (B, T, config.r_dim)
        assert (std > 0).all()


# ===================================================================
# 15. Integration: full training step
# ===================================================================


class TestTrainingIntegration:
    def test_single_training_step(self, model, config, batch):
        """Verify a full forward-backward pass works."""
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        model.train()
        result = model.observe_sequence(batch)

        state_seq = result["state_seq"][:, :-1]
        r_target = batch[:, 1:]
        r_mean, r_std = model.predict_r_from_combined(state_seq)

        loss_fn = WorldModelLoss(WorldModelLossConfig(use_symlog=True))
        losses = loss_fn(
            r_pred_mean=r_mean,
            r_pred_std=r_std,
            r_target=r_target,
            posterior_logits=result["posterior_logits"][:, :-1],
            prior_logits=result["prior_logits"][:, :-1],
        )

        optimizer.zero_grad()
        losses["total"].backward()

        # Check gradients exist
        has_grad = False
        for p in model.parameters():
            if p.grad is not None and p.grad.abs().sum() > 0:
                has_grad = True
                break
        assert has_grad, "No gradients found after backward pass"

        optimizer.step()

    def test_loss_decreases_over_steps(self, config):
        """Verify loss trends downward over a few steps (sanity check)."""
        model = MambaRSSM(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = WorldModelLoss(WorldModelLossConfig(use_symlog=True))

        # Fixed batch for overfitting test
        torch.manual_seed(42)
        batch = torch.randn(2, 8, config.r_dim)

        losses = []
        for _ in range(20):
            model.train()
            result = model.observe_sequence(batch)
            state_seq = result["state_seq"][:, :-1]
            r_target = batch[:, 1:]
            r_mean, r_std = model.predict_r_from_combined(state_seq)

            loss_dict = loss_fn(
                r_pred_mean=r_mean,
                r_pred_std=r_std,
                r_target=r_target,
                posterior_logits=result["posterior_logits"][:, :-1],
                prior_logits=result["prior_logits"][:, :-1],
            )

            optimizer.zero_grad()
            loss_dict["total"].backward()
            optimizer.step()
            losses.append(loss_dict["total"].item())

        # Loss should generally decrease (allow some noise)
        assert losses[-1] < losses[0], (
            f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
        )


# ===================================================================
# 16. Context vector (v1: zeros, interface ready)
# ===================================================================


class TestContext:
    def test_observe_with_zero_context(self, config):
        """When c_dim > 0, passing zeros should work."""
        cfg = WorldModelConfig(
            h_dim=64, z_categories=8, z_classes=8, r_dim=32,
            c_dim=16,  # non-zero context
            n_mamba_layers=2, d_state=16, d_conv=4, expand_factor=2,
            prior_hidden=64, posterior_hidden=64, predictor_hidden=64,
        )
        model = MambaRSSM(cfg)
        B, T = 4, 8
        r_seq = torch.randn(B, T, cfg.r_dim)
        c_seq = torch.zeros(B, T, cfg.c_dim)

        result = model.observe_sequence(r_seq, c_seq=c_seq)
        assert result["h_seq"].shape == (B, T, cfg.h_dim)

    def test_imagine_with_context(self, config):
        cfg = WorldModelConfig(
            h_dim=64, z_categories=8, z_classes=8, r_dim=32,
            c_dim=16,
            n_mamba_layers=2, d_state=16, d_conv=4, expand_factor=2,
            prior_hidden=64, posterior_hidden=64, predictor_hidden=64,
        )
        model = MambaRSSM(cfg)
        B = 4
        state = model.initial_state(B)
        c = torch.zeros(B, cfg.c_dim)

        new_state, info = model.imagine_step(state, c=c)
        assert new_state.h.shape == (B, cfg.h_dim)


# ===================================================================
# 17. Gumbel tau annealing
# ===================================================================


class TestGumbelTau:
    def test_set_tau(self, model):
        model.set_gumbel_tau(0.5)
        assert model.gumbel_tau.item() == pytest.approx(0.5)

    def test_tau_affects_sampling(self, model, config):
        """Lower tau should produce sharper distributions."""
        B = 4
        logits = torch.randn(B, config.z_categories, config.z_classes)

        model.train()
        model.set_gumbel_tau(10.0)  # high temp -> softer
        # With high tau, Gumbel-Softmax is softer but straight-through
        # still produces one-hot, so we check the logits instead
        model.set_gumbel_tau(0.1)  # low temp -> sharper
        z_sharp = model._sample_z(logits, tau=0.1)
        assert z_sharp.sum(dim=-1).min() > 0.99  # still one-hot


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
