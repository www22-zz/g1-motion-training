"""Tensor-only contact penalty; usable without a simulator."""


def weighted_mismatch(actual, target, weight):
    """Fixed two-foot denominator; unknown labels contribute exactly zero."""
    return (weight * (actual.to(weight.dtype)-target).abs()).mean(dim=-1)
