"""Deterministic NumPy baselines for three-input scalar response surfaces.

Prediction uses the supplied observations only. Acquisition returns row
indices and never requests labels, evaluates an oracle, or changes its inputs.
"""

import numpy as np


__all__ = ["predict", "strong", "acquire"]

_CENTER = np.array([1.0, 1.0, 0.5])
_SCALE = np.array([0.32, 0.32, 0.5])
_RIDGE = 1e-4
_NUGGET = 1e-5
_POLYNOMIAL_WEIGHT = 0.15
_LENGTHS = (0.45, 0.90, 1.80)
_METRICS = ((1.0, 1.0, 1.0), (1.4, 1.4, 0.6))
_DEFAULT = (_LENGTHS[1], _METRICS[0])


def _points(values, name):
    data = np.asarray(values, dtype=float)
    if data.ndim != 2 or data.shape[1] != 3 or not np.isfinite(data).all():
        raise ValueError(f"{name} must be a finite (N, 3) array")
    return (data - _CENTER) / _SCALE


def _training(x, y):
    points = _points(x, "x")
    labels = np.asarray(y, dtype=float)
    if labels.ndim == 2 and labels.shape == (len(points), 1):
        labels = labels[:, 0]
    if labels.shape != (len(points),) or not np.isfinite(labels).all():
        raise ValueError("y must have one finite scalar label per row of x")
    return points, labels


def _quadratic(points):
    a, b, e = points.T
    return np.column_stack((
        np.ones(len(points)), a, b, e, a*a, b*b, e*e, a*b, a*e, b*e,
    ))


def predict(x, y, query):
    """Fit a fixed quadratic ridge with an unpenalized intercept."""
    points, labels = _training(x, y)
    targets = _points(query, "query")
    if not len(points):
        raise ValueError("prediction requires at least one label")
    features = _quadratic(points)
    gram = features.T @ features
    gram.flat[::len(gram) + 1] += _RIDGE
    gram[0, 0] -= _RIDGE
    coefficients = np.linalg.solve(gram, features.T @ labels)
    return _quadratic(targets) @ coefficients


def _covariance(left, right, config):
    length, profile = config
    scale = np.asarray(profile) * length
    dist = np.linalg.norm((left[:, None] - right[None]) / scale, axis=2)
    r = np.sqrt(5.0) * dist
    matern = (1.0 + r + r*r/3.0) * np.exp(-r)
    polynomial = _quadratic(left)[:, 1:] @ _quadratic(right)[:, 1:].T
    return matern + _POLYNOMIAL_WEIGHT * polynomial


def _diagonal(points):
    features = _quadratic(points)[:, 1:]
    return 1.0 + _POLYNOMIAL_WEIGHT * np.sum(features*features, axis=1)


def _factor(points, config):
    gram = _covariance(points, points, config)
    gram.flat[::len(gram) + 1] += _NUGGET
    return np.linalg.cholesky(gram)


def _loo_error(points, labels, config):
    lower = _factor(points, config)
    inverse_lower = np.linalg.solve(lower, np.eye(len(points)))
    whitened_ones = inverse_lower.sum(axis=1)
    normalizer = whitened_ones @ whitened_ones
    precision_ones = inverse_lower.T @ whitened_ones
    whitened_labels = inverse_lower @ (labels - labels.mean())
    mean = (whitened_ones @ whitened_labels) / normalizer
    alpha = inverse_lower.T @ (whitened_labels - mean*whitened_ones)
    # The constant mean is re-estimated on each held-out subset. Project
    # its uncertainty out of the precision before applying the LOO identity.
    precision_diagonal = (inverse_lower*inverse_lower).sum(axis=0)
    precision_diagonal -= precision_ones**2 / normalizer
    return float(np.mean(np.abs(alpha / precision_diagonal)))


def _configuration(points, labels):
    if len(points) < 4 or np.all(labels == labels[0]):
        return _DEFAULT
    configs = [_DEFAULT] + [
        (length, profile) for length in _LENGTHS for profile in _METRICS
        if (length, profile) != _DEFAULT
    ]
    return min(configs, key=lambda config: _loo_error(points, labels, config))


def strong(x, y, query):
    """Ordinary kriging with Matérn-5/2 plus quadratic covariance."""
    points, labels = _training(x, y)
    targets = _points(query, "query")
    if not len(points):
        raise ValueError("prediction requires at least one label")
    config = _configuration(points, labels)
    lower = _factor(points, config)
    ones = np.linalg.solve(lower, np.ones(len(points)))
    values = np.linalg.solve(lower, labels - labels.mean())
    mean = (ones @ values) / (ones @ ones)
    projected = np.linalg.solve(lower, _covariance(points, targets, config))
    return labels.mean() + mean + (values - mean*ones) @ projected


def _variance(points, targets, config, diagonal):
    if not len(points):
        return diagonal
    lower = _factor(points, config)
    packed = np.column_stack((_covariance(points, targets, config), np.ones(len(points))))
    whitened = np.linalg.solve(lower, packed)
    projected, ones = whitened[:, :-1], whitened[:, -1]
    base = diagonal - np.sum(projected*projected, axis=0)
    unknown_mean = (1.0 - ones @ projected)**2 / (ones @ ones)
    return np.maximum(0.0, base + unknown_mean)


def acquire(x, y, pool, count):
    """Greedily select distinct original row indices by posterior variance.

    Equal scores prefer the earlier pool row. Prefer previously unmeasured
    coordinates and exhaust distinct locations before using duplicate entries.
    """
    points, labels = _training(x, y)
    targets = _points(pool, "pool")
    if (isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer)) or not 0 <= count <= len(targets)):
        raise ValueError("count must be an integer between zero and len(pool)")
    selected = np.empty(count, dtype=np.intp)
    if count == 0:
        return selected

    config = _configuration(points, labels)
    diagonal = _diagonal(targets)
    unused = np.ones(len(targets), dtype=bool)
    seen = set(map(tuple, points))
    unseen = np.array([tuple(point) not in seen for point in targets], dtype=bool)
    for step in range(count):
        scores = _variance(points, targets, config, diagonal)
        available = unused & unseen
        if not available.any():
            available = unused
        best = scores[available].max()
        tied = available & np.isclose(scores, best, rtol=1e-12, atol=1e-14)
        index = int(np.flatnonzero(tied)[0])
        selected[step] = index
        unused[index] = False
        unseen &= np.any(targets != targets[index], axis=1)
        points = np.vstack((points, targets[index]))
    return selected
