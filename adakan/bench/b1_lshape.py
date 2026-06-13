r"""B1: L-shape domain corner singularity.

Domain ``Omega = (-1, 1)^2 \ ([0,1) x (-1,0])`` with a reentrant corner of
interior angle ``3*pi/2`` at the origin.  We solve the Laplace equation
``-Delta u = 0`` with Dirichlet data from the exact solution

    u(r, theta) = r^{2/3} sin(2*theta/3),    theta in [0, 3*pi/2],

which lies in ``H^{1+2/3-eps}(Omega)`` -- the canonical corner-singularity
benchmark.  The polar angle is measured from the positive ``x``-axis going
counter-clockwise; the reentrant wedge occupies the fourth quadrant.
"""

from __future__ import annotations

import numpy as np

ALPHA = 2.0 / 3.0  # singularity exponent


def _polar(x, y):
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    # Map theta into [0, 2*pi); the solid material occupies [0, 3*pi/2].
    theta = np.mod(theta, 2.0 * np.pi)
    return r, theta


def exact_solution(x, y):
    """Exact solution ``u = r^{2/3} sin(2 theta / 3)``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r, theta = _polar(x, y)
    with np.errstate(invalid="ignore"):
        u = np.power(r, ALPHA) * np.sin(ALPHA * theta)
    return u


def exact_gradient(x, y):
    """Analytic gradient ``(du/dx, du/dy)`` of the exact solution.

    Using ``u = r^a sin(a*theta)`` (harmonic), the gradient in polar form is
    ``u_r = a r^{a-1} sin(a theta)``, ``u_theta / r = a r^{a-1} cos(a theta)``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r, theta = _polar(x, y)
    a = ALPHA
    rm = np.power(r, a - 1.0)
    u_r = a * rm * np.sin(a * theta)
    u_t_over_r = a * rm * np.cos(a * theta)
    # Convert (u_r, u_theta/r) to Cartesian.
    ct, st = np.cos(theta), np.sin(theta)
    ux = u_r * ct - u_t_over_r * st
    uy = u_r * st + u_t_over_r * ct
    return ux, uy


def source(x, y):
    """Right-hand side of ``-Delta u = f``.  The exact solution is harmonic."""
    x = np.asarray(x, dtype=float)
    return np.zeros_like(x)


def in_domain(x, y, tol: float = 0.0):
    """Boolean mask: points inside the L-shape (fourth-quadrant wedge removed)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    inside_square = (x >= -1 - tol) & (x <= 1 + tol) & (y >= -1 - tol) & (y <= 1 + tol)
    removed = (x > tol) & (y < -tol)
    return inside_square & (~removed)
