"""Gradient-norm based loss-weight balancing.

When several loss terms are combined (residual, Neumann, interface, soft
Dirichlet), their gradients can differ by orders of magnitude, biasing
training toward whichever term dominates.  Following Wang et al. (2021), we
rescale the weights so that each term contributes a comparable gradient norm,
and update the running weights with an exponential moving average.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = ["grad_norm_weights"]


def _global_norm(grads) -> float:
    leaves = jax.tree_util.tree_leaves(grads)
    sq = sum(jnp.sum(jnp.square(g)) for g in leaves)
    return jnp.sqrt(sq)


def grad_norm_weights(loss_terms, params, prev_weights=None, alpha: float = 0.9,
                      eps: float = 1e-8):
    """Compute balanced weights from a dict of scalar loss-term functions.

    Parameters
    ----------
    loss_terms:
        Mapping ``name -> fn(params) -> scalar``.
    params:
        Current parameters (the point at which gradients are measured).
    prev_weights:
        Optional previous weights for EMA smoothing.
    alpha:
        EMA decay (``new = alpha*prev + (1-alpha)*target``).

    Returns
    -------
    weights:
        Mapping ``name -> float`` whose target normalises each term's gradient
        norm to the mean gradient norm across terms.
    """
    norms = {}
    for name, fn in loss_terms.items():
        g = jax.grad(fn)(params)
        norms[name] = float(_global_norm(g))

    mean_norm = sum(norms.values()) / max(len(norms), 1)
    target = {name: mean_norm / (n + eps) for name, n in norms.items()}

    if prev_weights is None:
        return target
    return {name: alpha * prev_weights.get(name, 1.0) + (1.0 - alpha) * target[name]
            for name in target}
