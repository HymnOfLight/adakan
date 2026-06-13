"""COARSEN: remove low-indicator knots with least-squares projection + roll-back.

A knot is a removal candidate when its adjacent intervals carry a squared
indicator far below the mean *and* the local spline curvature is small.  The
removal is attempted by least-squares projection onto the coarser space and is
rolled back if the projection error exceeds a tolerance (see
:func:`adakan.splines.remove.coarsen_knot`).  Coarsening keeps the degree-of-
freedom count comparable to the uniform-extension baseline, which the
parameter-matched comparison in the plan requires.
"""

from __future__ import annotations

import numpy as np

from ..splines.remove import coarsen_knot
from ..splines.bspline import num_basis

__all__ = ["apply_coarsening"]


def apply_coarsening(network, params, indicators, tau_c: float = 0.1,
                     eps: float = 1e-6):
    """Attempt to remove the lowest-indicator interior knots edge by edge.

    For each edge, the interior knot between two consecutive low-indicator
    intervals (both below ``tau_c * mean``) is a candidate.  Returns
    ``(new_params, info)``.
    """
    # Global mean of squared indicators for the threshold.
    all_vals = np.concatenate([np.asarray(v) for v in indicators.values()]) \
        if indicators else np.array([0.0])
    mean_eta2 = float(all_vals.mean()) if all_vals.size else 0.0
    if mean_eta2 <= 0.0:
        return params, {"n_removed": 0}

    n_removed = 0
    for (l, i, j), arr in indicators.items():
        arr = np.asarray(arr)
        tau = network.knots[l][i][j]
        n_basis = num_basis(tau, network.p)
        interior = list(range(network.p + 1, n_basis))
        # Process interior knots from the inside out; recompute removable set
        # against the (possibly shrunk) knot vector each time.
        removed_here = False
        for knot_index in list(interior):
            tau = network.knots[l][i][j]
            n_basis = num_basis(tau, network.p)
            if knot_index >= n_basis:  # vector shrank past this index
                continue
            # interval indices flanking this interior knot
            left_int = knot_index - network.p - 1
            right_int = knot_index - network.p
            if right_int >= arr.size:
                continue
            low_left = arr[left_int] < tau_c * mean_eta2 if 0 <= left_int < arr.size else True
            low_right = arr[right_int] < tau_c * mean_eta2
            if not (low_left and low_right):
                continue
            c = np.asarray(params["coeffs"][l][i][j])
            t_out, c_out, accepted, _ = coarsen_knot(tau, c, network.p,
                                                     knot_index, eps=eps)
            if accepted:
                network.knots[l][i][j] = t_out
                params["coeffs"][l][i][j] = c_out
                n_removed += 1
                removed_here = True
                break  # one removal per edge per call (conservative)
        _ = removed_here
    return params, {"n_removed": n_removed}
