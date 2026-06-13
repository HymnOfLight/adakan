"""Boehm single-knot insertion (lossless refinement).

Inserting a knot ``u`` into a B-spline leaves the represented function
*pointwise unchanged* while adding one control coefficient.  This losslessness
is the mechanism by which AdaKAN avoids the "grid-update loss spike" that
grid-extension PIKANs must mitigate with explicit state transitions: after a
``REFINE`` step the spline -- and therefore the loss -- is identical, so
training resumes from exactly where it stopped.

These routines operate on NumPy arrays (the knot topology is a discrete object
that does not participate in gradient descent).
"""

from __future__ import annotations

import numpy as np

__all__ = ["insert_knot", "find_span"]


def find_span(t, p: int, u: float) -> int:
    """Return the knot span index ``k`` with ``t[k] <= u < t[k+1]``.

    The index is clamped to the valid range ``[p, n-1]`` where ``n`` is the
    number of control points, matching the convention used by Boehm's
    algorithm for clamped knot vectors.
    """
    t = np.asarray(t, dtype=float)
    n = len(t) - p - 1
    k = int(np.searchsorted(t, u, side="right") - 1)
    return int(np.clip(k, p, n - 1))


def insert_knot(t, c, p: int, u: float):
    """Insert knot ``u`` into ``(t, c)`` using Boehm's algorithm.

    Parameters
    ----------
    t:
        Knot vector, shape ``(L,)``.
    c:
        Control coefficients, shape ``(n, ...)`` (extra trailing axes are
        carried through, so this also works for vector-valued / batched
        coefficients).
    p:
        Spline degree.
    u:
        Knot to insert; must lie in the parametric domain ``[t[p], t[n]]``.

    Returns
    -------
    (t_new, c_new):
        Knot vector of length ``L + 1`` and coefficients of length ``n + 1``
        representing exactly the same spline.
    """
    t = np.asarray(t, dtype=float)
    c = np.asarray(c, dtype=float)
    n = c.shape[0]
    domain_lo, domain_hi = t[p], t[n]
    if not (domain_lo - 1e-12 <= u <= domain_hi + 1e-12):
        raise ValueError(
            f"insertion point u={u} outside domain [{domain_lo}, {domain_hi}]"
        )

    k = find_span(t, p, u)

    c_new = np.empty((n + 1,) + c.shape[1:], dtype=float)
    for i in range(n + 1):
        if i <= k - p:
            c_new[i] = c[i]
        elif i >= k + 1:
            c_new[i] = c[i - 1]
        else:
            denom = t[i + p] - t[i]
            alpha = (u - t[i]) / denom if denom > 0 else 0.0
            c_new[i] = (1.0 - alpha) * c[i - 1] + alpha * c[i]

    t_new = np.insert(t, k + 1, u)
    return t_new, c_new
