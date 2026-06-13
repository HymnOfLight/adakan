"""MARK: Doerfler bulk marking.

Select the smallest set of intervals ``M`` whose squared indicators account for
a fraction ``theta_D`` of the total:

    sum_{(e,k) in M} eta_{e,k}^2 >= theta_D * sum_{(e,k)} eta_{e,k}^2 .
"""

from __future__ import annotations

from .estimate import flatten_indicators

__all__ = ["dorfler_mark"]


def dorfler_mark(indicators, theta: float = 0.4, max_marks=None):
    """Return the Doerfler-marked intervals as ``[((l, i, j), interval), ...]``.

    Parameters
    ----------
    indicators:
        Mapping from :func:`adakan.adapt.estimate.residual_indicators`.
    theta:
        Bulk-marking fraction ``theta_D in (0, 1)``.
    max_marks:
        Optional hard cap on the number of marks per call (controls how fast
        the model grows).
    """
    if not (0.0 < theta <= 1.0):
        raise ValueError("theta must be in (0, 1]")

    flat = flatten_indicators(indicators)
    flat.sort(key=lambda rec: rec[2], reverse=True)

    total = sum(rec[2] for rec in flat)
    if total <= 0.0:
        return []

    target = theta * total
    marked = []
    acc = 0.0
    for key, interval, val in flat:
        marked.append((key, interval))
        acc += val
        if max_marks is not None and len(marked) >= max_marks:
            break
        if acc >= target:
            break
    return marked
