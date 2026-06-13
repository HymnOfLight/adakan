"""Knot removal via least-squares projection (COARSEN).

Unlike insertion, removing an interior knot is generally *not* lossless: the
reduced spline space cannot represent every function of the finer space.  We
therefore project the current spline onto the coarser space by least squares
on a dense sample of the domain, and report the resulting sup-norm error so the
caller can roll the step back when the loss of fidelity is unacceptable
(``coarsen_knot``).
"""

from __future__ import annotations

import numpy as np

from .bspline import bspline_basis_matrix, eval_spline, num_basis, knot_domain

__all__ = ["remove_knot_lsq", "coarsen_knot"]


def _interior_knot_indices(t, p: int):
    """Indices of removable interior knots (strictly inside the domain)."""
    n = num_basis(t, p)
    return list(range(p + 1, n))


def remove_knot_lsq(t, c, p: int, knot_index: int, n_samples: int = 512):
    """Remove the knot at ``knot_index`` and refit by least squares.

    Returns ``(t_red, c_red, err)`` where ``err`` is the sup-norm difference
    between the original and projected splines on a dense sample.
    """
    t = np.asarray(t, dtype=float)
    c = np.asarray(c, dtype=float)

    interior = _interior_knot_indices(t, p)
    if knot_index not in interior:
        raise ValueError(
            f"knot_index {knot_index} is not a removable interior knot "
            f"(removable: {interior})"
        )

    t_red = np.delete(t, knot_index)

    lo, hi = knot_domain(t, p)
    xs = np.linspace(lo, hi, n_samples)
    target = np.asarray(eval_spline(t, c, p, xs))
    B = np.asarray(bspline_basis_matrix(t_red, p, xs))
    c_red, *_ = np.linalg.lstsq(B, target, rcond=None)
    approx = B @ c_red
    err = float(np.max(np.abs(approx - target)))
    return t_red, c_red, err


def coarsen_knot(t, c, p: int, knot_index: int, eps: float = 1e-6,
                 n_samples: int = 512):
    """Attempt to remove a knot; roll back if the projection error exceeds ``eps``.

    Returns ``(t_out, c_out, accepted, err)``.  When ``accepted`` is ``False``
    the original ``(t, c)`` are returned unchanged.
    """
    t_red, c_red, err = remove_knot_lsq(t, c, p, knot_index, n_samples=n_samples)
    if err <= eps:
        return t_red, c_red, True, err
    return np.asarray(t, dtype=float), np.asarray(c, dtype=float), False, err
