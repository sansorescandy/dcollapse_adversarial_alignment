"""Spectral geometry diagnostics and adversarial domain adaptation framework."""

from .metrics import (
    compute_effective_rank,
    compute_discriminative_ratio,
    compute_ffi,
    diagnose_feature_flattening,
)

__all__ = [
    "compute_effective_rank",
    "compute_discriminative_ratio",
    "compute_ffi",
    "diagnose_feature_flattening",
]
