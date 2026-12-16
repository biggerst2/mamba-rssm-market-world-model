"""DreamerV3-style two-hot encoding for continuous values.

Maps continuous scalar values to soft categorical targets over a fixed
set of uniformly spaced bins. Used to replace Gaussian NLL with
distributional cross-entropy loss for world model prediction.

Parameters (fixed for v7.1):
    num_bins = 255
    low = -5.0, high = 5.0 (data is z-scored and clipped +/-5 sigma)
    use_symlog = True
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class TwoHotEncoder:
    """DreamerV3-style two-hot encoding for continuous values."""

    def __init__(
        self,
        num_bins: int = 255,
        low: float = -5.0,
        high: float = 5.0,
        use_symlog: bool = True,
    ) -> None:
        self.num_bins = num_bins
        self.low = low
        self.high = high
        self.use_symlog = use_symlog
        # Uniformly spaced bin centers
        self.bin_centers = torch.linspace(low, high, num_bins)

    def symlog(self, x: torch.Tensor) -> torch.Tensor:
        """Symmetric log: sign(x) * ln(|x| + 1)."""
        return torch.sign(x) * torch.log1p(torch.abs(x))

    def symexp(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse of symlog: sign(x) * (exp(|x|) - 1)."""
        return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode continuous values as two-hot targets.

        Args:
            x: (...,) continuous values.

        Returns:
            (..., num_bins) two-hot targets (sums to 1.0).
        """
        if self.use_symlog:
            x = self.symlog(x)

        x = torch.clamp(x, self.low, self.high)

        bin_centers = self.bin_centers.to(x.device)
        # Width between bins
        bin_width = (self.high - self.low) / (self.num_bins - 1)

        # Find lower bin index
        idx = ((x - self.low) / bin_width).floor().long()
        idx = torch.clamp(idx, 0, self.num_bins - 2)

        # Linear interpolation weight
        lower_val = bin_centers[idx]
        weight_upper = (x - lower_val) / bin_width
        weight_upper = torch.clamp(weight_upper, 0.0, 1.0)
        weight_lower = 1.0 - weight_upper

        # Build two-hot vector
        target = torch.zeros(*x.shape, self.num_bins, device=x.device)
        target.scatter_(-1, idx.unsqueeze(-1), weight_lower.unsqueeze(-1))
        target.scatter_(-1, (idx + 1).unsqueeze(-1), weight_upper.unsqueeze(-1))

        return target

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        """Decode logits to continuous values via expectation under softmax.

        Args:
            logits: (..., num_bins) raw logits.

        Returns:
            (...,) decoded continuous values.
        """
        bin_centers = self.bin_centers.to(logits.device)
        probs = F.softmax(logits, dim=-1)
        decoded = (probs * bin_centers).sum(dim=-1)

        if self.use_symlog:
            decoded = self.symexp(decoded)

        return decoded
