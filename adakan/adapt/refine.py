"""REFINE: apply lossless Boehm insertion to marked edges + migrate optimizer state.

Because Boehm insertion is lossless, the network output -- and therefore the
loss -- is unchanged across a refinement step.  Optimizer moments for *unrefined*
edges are carried over untouched; moments for a refined edge are reset to zero
(the new and reshaped coefficients have no meaningful history), to be re-warmed
by the short learning-rate reheat in the training loop.
"""

from __future__ import annotations

from collections import defaultdict

import jax
import jax.numpy as jnp

__all__ = ["apply_refinement", "apply_uniform_refinement", "zeros_like_params"]


def zeros_like_params(params):
    return jax.tree_util.tree_map(jnp.zeros_like, params)


def _migrate_moment(old_moment, network, new_params, changed):
    new_coeffs = []
    for l in range(network.n_layers):
        layer = []
        for i in range(network.sizes[l]):
            row = []
            for j in range(network.sizes[l + 1]):
                if (l, i, j) in changed:
                    row.append(jnp.zeros_like(new_params["coeffs"][l][i][j]))
                else:
                    row.append(old_moment["coeffs"][l][i][j])
            layer.append(row)
        new_coeffs.append(layer)
    new_wb = [old_moment["wb"][l] for l in range(network.n_layers)]
    return {"coeffs": new_coeffs, "wb": new_wb}


def apply_refinement(network, params, opt_state, marks):
    """Insert knots at the marked intervals' midpoints.

    Returns ``(new_params, new_opt_state, info)`` where ``info`` records the
    number of edges touched and knots inserted.
    """
    if not marks:
        return params, opt_state, {"n_inserted": 0, "n_edges": 0}

    # Precompute insertion points from the *current* knot vectors so that
    # multiple insertions into the same edge are order-independent.
    per_edge = defaultdict(list)
    for (l, i, j), interval in marks:
        u = network.edge_interval_midpoint(l, i, j, interval)
        per_edge[(l, i, j)].append(u)

    changed = set()
    n_inserted = 0
    for (l, i, j), us in per_edge.items():
        for u in us:
            params, _, _ = network.refine_edge(params, l, i, j, u)
            n_inserted += 1
        changed.add((l, i, j))

    if opt_state is not None:
        new_m = _migrate_moment(opt_state.m, network, params, changed)
        new_v = _migrate_moment(opt_state.v, network, params, changed)
        opt_state = opt_state.replace(m=new_m, v=new_v)

    return params, opt_state, {"n_inserted": n_inserted, "n_edges": len(changed)}


def apply_uniform_refinement(network, params, opt_state):
    """Global *uniform* grid extension: insert a knot in the middle of every
    interval of every edge.

    This is the jaxKAN-style baseline against which AdaKAN's *local* refinement
    is compared (the only difference between the two is uniform vs. local).
    """
    changed = set()
    n_inserted = 0
    for l in range(network.n_layers):
        for i in range(network.sizes[l]):
            for j in range(network.sizes[l + 1]):
                # Midpoints from the current knot vector, then insert all.
                us = network.all_interval_midpoints(l, i, j)
                for u in us:
                    params, _, _ = network.refine_edge(params, l, i, j, u)
                    n_inserted += 1
                changed.add((l, i, j))

    if opt_state is not None:
        new_m = _migrate_moment(opt_state.m, network, params, changed)
        new_v = _migrate_moment(opt_state.v, network, params, changed)
        opt_state = opt_state.replace(m=new_m, v=new_v)

    return params, opt_state, {"n_inserted": n_inserted, "n_edges": len(changed)}
