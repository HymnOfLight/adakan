"""ESTIMATE: residual-attribution indicators.

For each edge ``e = (l, i, j)`` whose knot vector partitions its domain into
intervals ``{I_{e,k}}``, the indicator attributes the PDE residual of each
collocation point to the spline interval that point actually activates on that
edge:

    eta_{e,k}^2 = ( 1 / (|S_{e,k}| + eps) ) * sum_{x in S_{e,k}} w(x) r(x)^2,
    S_{e,k} = { x : z_e(x) in I_{e,k} },

where ``z_e(x)`` is the pre-activation of edge ``e`` (the squashed input fed to
that edge's spline), obtained from the network's stored activations.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

__all__ = ["residual_indicators", "flatten_indicators"]

EdgeKey = Tuple[int, int, int]


def residual_indicators(network, params, X, residuals, weights=None,
                        eps: float = 1e-12) -> Dict[EdgeKey, np.ndarray]:
    """Compute ``eta_{e,k}^2`` for every edge.

    Parameters
    ----------
    network:
        A :class:`~adakan.models.network.KANNetwork`.
    params:
        Current parameters.
    X:
        Collocation points, shape ``(N, d)``.
    residuals:
        PDE residual value ``r(x)`` at each collocation point, shape ``(N,)``.
    weights:
        Optional saliency weights ``w(x)``, shape ``(N,)`` (default ``1``).

    Returns
    -------
    indicators:
        Mapping ``(l, i, j) -> array`` of squared indicators, one entry per
        interval of that edge.
    """
    residuals = np.asarray(residuals, dtype=float)
    r2 = residuals ** 2
    if weights is not None:
        r2 = r2 * np.asarray(weights, dtype=float)

    _, activations = network.forward_with_activations(params, X)
    activations = [np.asarray(a) for a in activations]

    indicators: Dict[EdgeKey, np.ndarray] = {}
    for l in range(network.n_layers):
        z_layer = activations[l]  # (N, in_dim)
        for i in range(network.sizes[l]):
            z = z_layer[:, i]
            for j in range(network.sizes[l + 1]):
                n_int = network.num_intervals(l, i, j)
                idx = network.interval_of(l, i, j, z)
                num = np.zeros(n_int)
                cnt = np.zeros(n_int)
                np.add.at(num, idx, r2)
                np.add.at(cnt, idx, 1.0)
                indicators[(l, i, j)] = num / (cnt + eps)
    return indicators


def flatten_indicators(indicators: Dict[EdgeKey, np.ndarray]):
    """Flatten to a list of ``((l, i, j), interval, eta2)`` records."""
    flat = []
    for key, arr in indicators.items():
        for k, val in enumerate(arr):
            flat.append((key, int(k), float(val)))
    return flat
