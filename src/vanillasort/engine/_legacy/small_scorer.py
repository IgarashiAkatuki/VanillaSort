"""Compact two-head residual MLP. Only numpy/scipy are required for inference."""

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits


def scaling(x):
    q = np.quantile(x, [0.20, 0.50, 0.80], axis=0).astype(np.float32)
    span = np.maximum(q[2] - q[0], 0.08)
    return q[1], 1.0 / span


def encode(x, kind, center, inverse_scale):
    out = np.zeros((len(x), 29), np.float32)
    out[:, : x.shape[1]] = np.clip((x - center) * inverse_scale, -6.0, 6.0)
    out[:, 28] = kind
    return out


def predict(x, kind, weights):
    keys = ("center" + str(kind), "scale" + str(kind))
    with threadpool_limits(1):
        batches = []
        for start in range(0, len(x), 8192):
            batch = encode(x[start : start + 8192], kind, weights[keys[0]], weights[keys[1]])
            hidden = np.maximum(0.0, batch @ weights["w1"] + weights["b1"])
            cross = np.maximum(0.0, hidden @ weights["w2"] + weights["b2"])
            z = (
                batch @ weights["ws"][:, kind]
                + hidden @ weights["wh"][:, kind]
                + cross @ weights["wo"][:, kind]
                + weights["bias"][kind]
            )
            batches.append(expit(z))
    return np.concatenate(batches) if batches else np.empty(0, np.float32)
