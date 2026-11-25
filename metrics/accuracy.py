import numpy as np


def _clean_pair(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    return y_true[mask], y_pred[mask]


def mae(y_true, y_pred):
    t, p = _clean_pair(y_true, y_pred)
    if len(t) == 0:
        return float('nan')
    return float(np.mean(np.abs(t - p)))


def rmse(y_true, y_pred):
    t, p = _clean_pair(y_true, y_pred)
    if len(t) == 0:
        return float('nan')
    return float(np.sqrt(np.mean((t - p) ** 2)))