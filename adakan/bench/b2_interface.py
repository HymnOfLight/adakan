r"""B2: circular interface with discontinuous coefficient (analytic).

Domain ``Omega = (-1, 1)^2``, interface ``Gamma = {r = r0}`` (``r0 = 0.5``),
coefficient ``a = a1`` for ``r < r0`` and ``a = a2`` for ``r > r0``, ``c = 0``.
The exact solution is

    u1 = r^3 / a1                                   (r <= r0)
    u2 = r^3 / a2 + r0^3 (1/a1 - 1/a2)              (r >  r0)

with source ``f = -9 r`` on the whole domain.

Verification (also checked symbolically in :mod:`adakan.bench.symbolic`):

* continuity  ``[u]_Gamma = u1(r0) - u2(r0) = 0``;
* flux continuity ``[a du/dn]_Gamma = a1 u1'(r0) - a2 u2'(r0) = 0`` since
  ``a_i du_i/dr = 3 r^2`` on both sides;
* in 2D ``Delta r^3 = 9 r`` so ``-a_i Delta u_i = -9 r = f`` on each side.
"""

from __future__ import annotations

import numpy as np

R0 = 0.5


def exact_solution(x, y, a1: float, a2: float, r0: float = R0):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.hypot(x, y)
    u_in = r ** 3 / a1
    u_out = r ** 3 / a2 + r0 ** 3 * (1.0 / a1 - 1.0 / a2)
    return np.where(r <= r0, u_in, u_out)


def coefficient(x, y, a1: float, a2: float, r0: float = R0):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.hypot(x, y)
    return np.where(r <= r0, a1, a2)


def source(x, y, r0: float = R0):
    """``f = -9 r`` on the whole domain (independent of a1, a2)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.hypot(x, y)
    return -9.0 * r


def exact_gradient(x, y, a1: float, a2: float, r0: float = R0):
    """Cartesian gradient of the exact solution (radial: u_r = 3 r^2 / a_i)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.hypot(x, y)
    a = np.where(r <= r0, a1, a2)
    u_r = 3.0 * r ** 2 / a
    with np.errstate(invalid="ignore", divide="ignore"):
        ux = np.where(r > 0, u_r * x / r, 0.0)
        uy = np.where(r > 0, u_r * y / r, 0.0)
    return ux, uy


def flux_jump(a1: float, a2: float, r0: float = R0) -> float:
    """``[a du/dr]_Gamma`` -- analytically zero (returns the numeric value)."""
    inner = a1 * (3.0 * r0 ** 2 / a1)
    outer = a2 * (3.0 * r0 ** 2 / a2)
    return float(inner - outer)


def solution_jump(a1: float, a2: float, r0: float = R0) -> float:
    """``[u]_Gamma`` -- analytically zero (returns the numeric value)."""
    u_in = r0 ** 3 / a1
    u_out = r0 ** 3 / a2 + r0 ** 3 * (1.0 / a1 - 1.0 / a2)
    return float(u_in - u_out)
