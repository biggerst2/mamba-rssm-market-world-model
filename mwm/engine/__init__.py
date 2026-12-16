"""MWM v2.1 — Divergence engine and interpretable probes.

This package implements Component 3 of the MWM architecture: the mechanical
divergence engine with zero trainable parameters at inference. It computes
two channels of surprise signal:

    Channel A: Native divergence in learned representation space (primary)
    Channel B: Interpretable linear probe divergence (audit)

All computation is pure numpy at inference. PyTorch is used only for probe
training (ProbeTrainer).
"""

from mwm.engine.divergence import DivergenceEngine, DivergenceResult
from mwm.engine.probes import LinearProbe, ProbeBank, ProbeDeviation, ProbeTrainer
from mwm.engine.signals import SignalAggregator, SignalSnapshot
from mwm.engine.surprise import SurpriseDecomposer

__all__ = [
    "DivergenceEngine",
    "DivergenceResult",
    "LinearProbe",
    "ProbeBank",
    "ProbeDeviation",
    "ProbeTrainer",
    "SignalAggregator",
    "SignalSnapshot",
    "SurpriseDecomposer",
]
