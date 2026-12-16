# mamba-rssm-market-world-model

A DreamerV3-style latent world model for order-book dynamics, with a Mamba state-space backbone as its recurrent core. It learns to predict and "imagine" forward the 128-dimensional state `r_t` that the perception model in [mamba-order-book-perception](https://github.com/biggerst2/mamba-order-book-perception) extracts every 500 ms from the market-by-order event stream of the Nasdaq-100 E-mini future (CME). The `mwm/engine` and `mwm/decision` subpackages hold what sat on top of it: a divergence engine that turns the gap between imagined and real states into features, interpretable linear probes, and LightGBM and neural decision heads. I built it in March 2026 and went through sixteen training versions in about a week.

The outcome, plainly: the world model works as a piece of machine learning and the signal it was built to find was not there. The divergence features had an information coefficient of -0.0011, the decision heads were at coin-flip level, my project register closes the line with "no live edge", and a later screen against a separate strategy was killed. What remains worth showing is the engineering and the record of how each failure was diagnosed.

## Architecture (final version, v8.5)

Main tree: `scripts/launch_world_model_training_v8_5.py`, class `MambaWorldModelV8`. Facts from the code and from `results/world_model_v8_results.json`:

- **Input**: raw 128-dimensional `r_t` from the frozen perception model, standardised with fixed buffers computed on the training days.
- **Deterministic path** `h_t`: `r_t` projected 128 -> 256 -> 512, then 4 Mamba layers (d_model 512, d_state 64, d_conv 4, expand 2), each with LayerNorm and a residual connection. For imagination the model calls Mamba's recurrent `step()` with an explicit convolution and SSM cache; for training through time the script re-implements that step functionally so gradients flow through the temporal state.
- **Stochastic latent** `z_t`: 16 categorical variables with 16 classes each (straight-through Gumbel-softmax with 1% uniform mixing). Prior network `p(z | h)`, posterior network `q(z | h, r)`.
- **Decoder**: `r_pred = f_h(h_t) * (1 + f_z(z_t))`, where `f_z` never sees `h_t`. This forces the latent to carry information of its own. A further head predicts a per-dimension standard deviation from `[h_t, z_t]`.
- **Loss**: beta-NLL reconstruction (beta 0.5) plus KL balancing (beta_dyn 1.0, beta_rep 0.05, free bits 0.05), multi-step prediction with the horizon annealed from 5 to 20, latent overshooting to depth 8, and scheduled sampling up to 0.5.
- **Parameters**: r projection 33,024; input projection 131,584; Mamba backbone 7,372,800; prior 197,120; posterior 262,656; f_h 426,880; f_z 115,200; plus the std head, 8,769,024 trainable in total.
- **Training**: batch 128, sequences of 64 steps (32 s), 30,000 steps, 195 minutes on one RTX 4090.

`mwm/models/world_model.py` (`MambaRSSM`) is the earlier packaged model used by v1 to v4 and by the downstream scripts. Despite its name, its recurrent cell is a GRU; "Mamba" there refers only to gated input projections. The real Mamba backbone starts at v8.

## What I ran and what happened

**Data.** `r_t` sequences from 58 training days (September to November 2025) and 16 validation days (December 2025), 247,433 training sequences and 67,569 validation sequences of 64 steps. A further 40 days (January and February 2026) were reserved as test.

**Diagnostics I used.** Rollout correlation between imagined and real `r_t` per dimension at horizons 1 to 30; the ratio of imagined to real standard deviation (does imagination keep the market's variance or collapse to the mean); entropy per latent slot (posterior collapse); `z_t` contribution (how much worse the reconstruction gets when `z` is zeroed); and the participation ratio of `h_t` (how many dimensions the deterministic state really uses). Each version's numbers are in `results/training_log_excerpts.txt`.

**Version history.** Each row is one training run; the change column comes from the run header in the log or a diff of the scripts.

| version | change | what the log shows |
|---|---|---|
| v1 | GRU RSSM, h 256, z 32x32, 4.30M parameters | Rollout correlation about 0.02 while the built-in gate still printed PASS. The gate threshold was too lax. |
| v2 | KL weight 0.5 -> 1.0, free nats 1.0 -> 0.1, scheduled sampling | Pooled one-step correlation 0.94, but mean per-dimension correlation 0.60 at one step, 0.04 at ten, below zero at twenty. The pooled figure flattered the model. |
| v3, v4 | KL balancing, multi-step loss, z-scored `r_t` | v3's log was overwritten. v4 stopped at epoch 10; the next version's header names its purpose as fixing total posterior collapse. |
| v5 | PCA 128 -> 64, h 128, z 16x16, spectral norm, beta_dyn/beta_rep split, overshooting, free bits 0.5 | 10 of 16 latent slots healthy; per-dimension correlation 0.31 at 20 steps. |
| v6 | free bits 0.1 | 16 of 16 slots healthy, but zeroing `z` changed the reconstruction by 0.25%. The latent had entropy and the decoder ignored it. |
| v7 | PCA 96, two-hot loss over 255 bins, FiLM conditioning | z contribution 0.4%, `h_t` participation ratio 1.1: the deterministic state had collapsed to about one dimension. Three changes at once, so no single cause. |
| v7.1, v7.1r | one change (two-hot loss), then a rerun of v6 | Same collapse: participation ratio 1.08, z contribution 0, imagined variance 0.2% of real. |
| v8 | real Mamba backbone, raw 128-d input, residual decoder `f_h + f_z`, 8.67M parameters | `h_t` came alive (participation ratio 314 of 512), but 0 of 16 slots healthy and z contribution 1.4%. |
| v8.1, v8.1r | lower learning rate, Mamba cache warm-up for rollouts | Evaluation returned zero variance at every horizon; the restart was stopped after 5 epochs with `f_z` warnings. |
| v8.2 | `z_{t-1}` removed from the Mamba input, gradients through the recurrent state, batch 128 | First healthy run: 16 of 16 slots (3.8 bits), z contribution 45.6%, per-dimension correlation 0.76 at 1 step and 0.33 at 30. |
| v8.3 | auxiliary loss on `f_z` variance | Slots collapsed again (0 of 16, 0.2 bits). Reverted. |
| v8.4 | multiplicative decoder `f_h * (1 + f_z)` | 16 of 16 slots (4.0 bits), correlation 0.81 at 1 step and 0.38 at 30, z contribution 15%. This checkpoint fed the PPO agents and a surprise analysis. |
| v8.5 | beta-NLL with a learned per-dimension standard deviation | z contribution 58.8%, but every slot ended near-deterministic (0.11 bits of 4): latent-slot collapse again, in a new form. Correlation 0.76 at 1 step and 0.30 at 30. |

`results/v8_rollout_diagnostics.png` plots the v8 family. The pattern that never went away: imagined trajectories track the real mean for a few steps, but their spread shrinks fast. At 30 steps (15 s), the best runs keep only 3 to 5% of the real standard deviation. Imagination is much smoother than the market.

A separate branch on 29 and 30 March (a 13.2M-parameter model with decoders for price change, spread, depth and volume) kept only 0 to 3 of 32 latent slots healthy. Its code is not included.

**Downstream: divergence engine and decision heads** (`mwm/engine`, `mwm/decision`, `scripts/downstream`).

- The divergence engine fits a PCA on 67,569 surprise vectors (real minus predicted `r_t`, divided by the predicted standard deviation). 12 components explain 81% of the variance, and 10 clusters plus a 24-dimensional channel feed the decision layer. Linear probes add an interpretable channel (`results/divergence_engine_fit.json`).
- Combinatorial purged cross-validation (5 groups, 2 test groups, 60-minute embargo, 10-second horizon, `results/cpcv_validation.json`): the divergence features had a mean IC of -0.0011 and a probability of backtest overfitting of 0.8. The full 126-feature set had -0.0007. `h_t` alone had 0.0028 (t = 5.0), statistically non-zero but far too small to pay costs.
- LightGBM decision model: direction AUC 0.514 (validation) and 0.518 (test), IC 0.012.
- Neural decision head (`NeuralDecisionModel`: 798 inputs, LayerNorm, hidden layers 192 and 96 with GELU, four heads, 174,496 parameters, trained in 286 s): direction accuracy 0.521. The tradability head predicted "tradable" 99.997% of the time, and at the saved thresholds it abstained from every trade. The head was degenerate.

**Conclusion.** The divergence thesis was falsified by its own validation, the line was closed, and no trading result from this repository is claimed. The world model taught me something real instead. At one-second scale this market has a few predictable state variables (spread, volatility, flow, imbalance, activity), and a latent model mostly learns to carry those forward.

## Repository layout

```
scripts/
  launch_world_model_training_v8_5.py    final version: model, losses, training loop, diagnostics
  history/launch_world_model_training_v8_4.py   checkpoint used by the PPO agents
  downstream/
    fit_divergence_engine.py              surprise vectors, PCA, clusters
    build_feature_matrix.py               feature assembly for the decision layer
    train_decision_model.py               LightGBM decision heads
    train_neural_decision_model.py        neural decision head
    cpcv_validation.py                    combinatorial purged CV with PBO
mwm/
  models/world_model.py                   packaged GRU RSSM (v1 to v4)
  training/                               packaged trainer, KL and reconstruction losses, two-hot
  engine/                                 divergence engine, linear probes, surprise decomposition, signals
  decision/                               features, triple-barrier labels, thresholds, LightGBM and neural heads, CPCV/PBO/DSR validation
  data/rt_sequences.py                    loading r_t sequences and splits
  configs/                                world_model.yaml, engine.yaml, decision.yaml
tests/                                    unit tests for world model, divergence engine and decision layer
results/                                  result JSONs, per-version log excerpts, rollout figure
```

The sixteen launch scripts were largely copies of one another (the v8 family is about 1,800 lines each). I kept the final one and the one used downstream; the table above records what changed in between.

## How to run

```
pip install -r requirements.txt
python -m pytest tests          # synthetic tensors, no market data needed
```

Training needs the `r_t` sequences produced by the perception model, which in turn needs CME market-by-order data for NQ. That data is licensed: it must be obtained from the vendor under your own licence, and no data, derived arrays or checkpoints are included here. With `mwm/data/r_t_sequences/500ms/`, the split files in `mwm/data/processed/` and the training standardisation statistics in place, run from the repository root:

```
python scripts/launch_world_model_training_v8_5.py
```

The v8 scripts need a CUDA GPU and the `mamba-ssm` package. Paths are relative to the repository root.

## Limitations

- One instrument and about four months of data. All world-model diagnostics above are on the 16 December validation days; the reserved January and February days were not used to evaluate the world model itself.
- Imagination loses most of the real variance within 15 seconds in every version, so the model is not a usable market simulator.
- No version had a healthy latent and a high z contribution at the same time; v8.5's z contribution comes with near-deterministic slots.
- Several runs changed more than one thing at once (v5, v7), and two runs ended without a clean summary (v4, v8.1r), so the history does not isolate every cause.
- The downstream feature path and the neural head used different feature sets (162 versus 798 inputs); the neural head result above is for the 798-input checkpoint.
- The v8.5 log prints 8,539,264 parameters because its summary omits the new standard-deviation head; the trainable count is 8,769,024.
