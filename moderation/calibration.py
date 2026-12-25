"""Make scores behave like probabilities: 0.9 should be right about 90% of the time."""
import numpy as np


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(y, p) -> tuple[float, float]:
    """Platt scaling: learn a stretch and a shift on validation data. Ranking is unchanged."""
    from scipy.optimize import minimize  # not needed when serving

    x, y = _logit(p), np.asarray(y, dtype=float)

    def loss(w):
        z = np.exp(w[0]) * x + w[1]  # exp keeps the stretch positive
        return np.mean(np.logaddexp(0, z) - y * z)

    w = minimize(loss, [0.0, 0.0]).x
    return float(np.exp(w[0])), float(w[1])


def apply(p, ab):
    return 1 / (1 + np.exp(-(ab[0] * _logit(p) + ab[1])))


def error(y, p, bins=10) -> float:
    """Expected calibration error: average gap between score and reality (0 is perfect)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p)
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[which == b].mean() - p[which == b].mean()) * (which == b).mean() for b in set(which)))
