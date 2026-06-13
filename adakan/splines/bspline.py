"""Core non-uniform B-spline evaluation and differentiation.

All evaluation routines are written in JAX so that they are ``jit``-able and
differentiable with respect to both the evaluation point ``x`` and the control
coefficients ``c``.  The spline *degree* ``p`` is treated as a static Python
integer (it controls the length of the unrolled Cox--de~Boor recursion).

Conventions
-----------
A spline of degree ``p`` is defined by

* a non-decreasing knot vector ``t`` of length ``L``;
* ``n = L - p - 1`` control coefficients ``c``.

For a clamped/open knot vector the spline is defined on the parametric domain
``[t[p], t[n]]``.
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp

__all__ = [
    "open_uniform_knots",
    "knot_domain",
    "num_basis",
    "bspline_basis_matrix",
    "eval_spline",
    "eval_spline_deriv",
]


def num_basis(t, p: int) -> int:
    """Number of B-spline basis functions for knot vector ``t`` and degree ``p``."""
    return len(t) - p - 1


def open_uniform_knots(p: int, n_intervals: int, a: float = -1.0, b: float = 1.0):
    """Build a clamped (open uniform) knot vector.

    Parameters
    ----------
    p:
        Spline degree (``p = 3`` for the cubic default of the plan).
    n_intervals:
        Number of equal sub-intervals (``G`` in the plan) on ``[a, b]``.  The
        resulting spline has ``n_intervals + p`` basis functions.
    a, b:
        Domain endpoints.
    """
    if n_intervals < 1:
        raise ValueError("n_intervals must be >= 1")
    interior = np.linspace(a, b, n_intervals + 1)[1:-1]
    t = np.concatenate([np.full(p + 1, a, dtype=float), interior,
                        np.full(p + 1, b, dtype=float)])
    return t


def knot_domain(t, p: int):
    """Return the parametric domain ``(t[p], t[n])`` of a clamped spline."""
    n = num_basis(t, p)
    return float(t[p]), float(t[n])


def bspline_basis_matrix(t, p: int, x):
    """Collocation matrix ``B[k, i] = N_{i,p}(x_k)`` via the Cox--de~Boor recursion.

    Parameters
    ----------
    t:
        Knot vector, shape ``(L,)``.
    p:
        Spline degree (static).
    x:
        Evaluation points, shape ``(m,)``.

    Returns
    -------
    B:
        Array of shape ``(m, n)`` with ``n = L - p - 1``.

    Notes
    -----
    The recursion is evaluated in a numerically safe way: any basis term whose
    denominator vanishes (repeated knots) contributes zero.  Points that fall
    exactly on the right domain end are folded into the last non-degenerate
    knot span so that the basis sums to one there as well (right-endpoint
    correction for clamped knot vectors).
    """
    t = jnp.asarray(t)
    x = jnp.atleast_1d(jnp.asarray(x))
    L = t.shape[0]
    n = L - p - 1

    t_left = t[:-1]
    t_right = t[1:]
    B = ((x[:, None] >= t_left[None, :]) & (x[:, None] < t_right[None, :]))
    B = B.astype(x.dtype)

    # Right-endpoint correction: x == t[n] belongs to the last span [t[n-1], t[n]].
    right_end = t[n]
    at_right = jnp.isclose(x, right_end)
    cols = jnp.arange(L - 1)
    last_span = n - 1
    correction = (at_right[:, None] & (cols[None, :] == last_span)).astype(x.dtype)
    # Overwrite (not add) so that a point exactly at the endpoint has a single
    # active degree-0 basis function.
    B = jnp.where(correction > 0, 1.0, B)

    for deg in range(1, p + 1):
        num_b = L - deg - 1
        ti = t[0:num_b]
        ti_deg = t[deg:deg + num_b]
        denom_left = ti_deg - ti
        left = jnp.where(
            denom_left[None, :] > 0,
            (x[:, None] - ti[None, :]) / jnp.where(denom_left[None, :] > 0, denom_left[None, :], 1.0),
            0.0,
        ) * B[:, :num_b]

        ti1 = t[1:1 + num_b]
        ti_deg1 = t[deg + 1:deg + 1 + num_b]
        denom_right = ti_deg1 - ti1
        right = jnp.where(
            denom_right[None, :] > 0,
            (ti_deg1[None, :] - x[:, None]) / jnp.where(denom_right[None, :] > 0, denom_right[None, :], 1.0),
            0.0,
        ) * B[:, 1:1 + num_b]

        B = left + right

    return B


def eval_spline(t, c, p: int, x):
    """Evaluate spline ``sum_i c_i N_{i,p}(x)`` at points ``x``."""
    c = jnp.asarray(c)
    B = bspline_basis_matrix(t, p, x)
    return B @ c


def _derivative_cp(t, c, p: int):
    """Return ``(t2, c2)``: knot vector / coefficients of the derivative spline.

    The derivative of a degree-``p`` spline is a degree ``p-1`` spline with
    control coefficients ``c2_i = p (c_{i+1} - c_i) / (t_{i+p+1} - t_{i+1})``
    and the first and last knots of ``t`` removed.
    """
    t = jnp.asarray(t)
    c = jnp.asarray(c)
    n = c.shape[0]
    denom = t[p + 1:p + 1 + (n - 1)] - t[1:1 + (n - 1)]
    fac = jnp.where(denom > 0, p / jnp.where(denom > 0, denom, 1.0), 0.0)
    c2 = fac * (c[1:] - c[:-1])
    t2 = t[1:-1]
    return t2, c2


def eval_spline_deriv(t, c, p: int, x, nu: int = 1):
    """Evaluate the ``nu``-th derivative of a spline at points ``x``.

    Uses the analytic derivative-control-point recursion, so the result is
    exact (up to floating point) rather than a finite-difference approximation.
    """
    if nu < 0:
        raise ValueError("derivative order nu must be >= 0")
    if nu == 0:
        return eval_spline(t, c, p, x)
    tt = jnp.asarray(t)
    cc = jnp.asarray(c)
    pp = p
    for _ in range(nu):
        if pp <= 0:
            x = jnp.atleast_1d(jnp.asarray(x))
            return jnp.zeros_like(x)
        tt, cc = _derivative_cp(tt, cc, pp)
        pp -= 1
    B = bspline_basis_matrix(tt, pp, x)
    return B @ cc
