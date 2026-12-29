"""Paired, stratified bootstrap intervals for two response-surface tasks."""

import numpy as np


RESAMPLES = 200_000
FAMILY_ALPHA = 0.001


def paired(delta: np.ndarray, seed: int) -> list[list[float]]:
    """Return two intervals for the equally weighted mean improvement per task.

    Axes are batch, task, material-by-clock cell, and matched condition.
    Condition indices must align across the four cells within each batch.
    The envelope covers both independent batches and fully matched batches.
    """
    values = np.asarray(delta)
    if values.ndim != 4 or values.shape[:3] != (2, 2, 4) or values.shape[3] < 2:
        raise ValueError("delta must have shape (2, 2, 4, N) with N >= 2")
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("delta must contain finite real numbers")

    # Averaging the four cells first is equivalent to resampling them together.
    blocks = values.mean(axis=2, dtype=np.float64)
    conditions = blocks.shape[-1]
    rng = np.random.default_rng(seed)
    draws = np.empty((2, 2, RESAMPLES))
    for start in range(0, RESAMPLES, 512):
        stop = min(start + 512, RESAMPLES)
        shape = (stop - start, conditions)
        first = rng.integers(conditions, size=shape)
        second = rng.integers(conditions, size=shape)
        left = blocks[0][:, first].mean(axis=-1)
        right_independent = blocks[1][:, second].mean(axis=-1)
        right_matched = blocks[1][:, first].mean(axis=-1)
        draws[0, :, start:stop] = left * 0.5 + right_independent * 0.5
        draws[1, :, start:stop] = left * 0.5 + right_matched * 0.5

    # Bonferroni for two task intervals, split again across the two tails.
    tail = FAMILY_ALPHA / (2 * values.shape[1])
    lower = np.quantile(draws, tail, axis=-1, method="lower").min(axis=0)
    upper = np.quantile(draws, 1 - tail, axis=-1, method="higher").max(axis=0)
    return np.column_stack((lower, upper)).tolist()
