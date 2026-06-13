r"""B1 driver: L-shape corner singularity (2-D), reusing the elliptic driver.

Domain ``Omega = (-1,1)^2 \ ([0,1) x (-1,0])`` (fourth-quadrant wedge removed),
``-Delta u = 0`` with Dirichlet data from the exact solution
``u = r^{2/3} sin(2 theta/3)``.  The interesting question (claim C1/C3) is
whether residual-driven local refinement clusters knots toward the reentrant
corner at the origin.
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from ..bench import b1_lshape as b1
from . import elliptic2d
from .metrics import all_metrics

__all__ = ["sample_interior", "sample_boundary", "solve", "corner_knot_fraction"]


def sample_interior(n: int, rng):
    """Uniformly sample ``n`` interior points of the L-shape (rejection)."""
    pts = []
    while len(pts) < n:
        m = 2 * (n - len(pts)) + 16
        cand = rng.uniform(-1.0, 1.0, size=(m, 2))
        keep = b1.in_domain(cand[:, 0], cand[:, 1], tol=-1e-3)
        pts.extend(cand[keep].tolist())
    return np.asarray(pts[:n])


def sample_boundary(n_per_edge: int):
    """Sample the six straight edges of the L-shape boundary."""
    s = np.linspace(0.0, 1.0, n_per_edge)
    edges = [
        # outer square minus the removed wedge: trace the L boundary
        (np.full_like(s, -1.0), -1.0 + 2.0 * s),     # left   x=-1, y:-1->1
        (-1.0 + 2.0 * s, np.full_like(s, 1.0)),      # top    y=1,  x:-1->1
        (np.full_like(s, 1.0), 1.0 - s),             # right  x=1,  y:1->0
        (1.0 - s, np.zeros_like(s)),                 # inner horizontal y=0, x:1->0
        (np.zeros_like(s), -s),                      # inner vertical   x=0, y:0->-1
        (-s, np.full_like(s, -1.0)),                 # bottom y=-1, x:0->-1
    ]
    xs = np.concatenate([e[0] for e in edges])
    ys = np.concatenate([e[1] for e in edges])
    return np.stack([xs, ys], axis=1)


def _f_callable(Xb):
    Xb = np.atleast_2d(np.asarray(Xb))
    return jnp.zeros(Xb.shape[0])  # Laplace: f = 0


def corner_knot_fraction(net, radius: float = 0.3):
    """Fraction of first-layer interior knots within ``radius`` of the corner.

    First-layer edges take raw ``x`` or ``y``; an interior knot near 0 means
    resolution is being placed near the reentrant corner at the origin.
    """
    p = net.p
    near = 0
    total = 0
    for i in range(net.sizes[0]):
        for j in range(net.sizes[1]):
            tau = np.asarray(net.knots[0][i][j])
            interior = tau[p + 1:len(tau) - p - 1]
            total += len(interior)
            near += int(np.sum(np.abs(interior) < radius))
    return (near / total) if total else 0.0


def solve(n_int: int = 1200, n_bnd_per_edge: int = 60, width: int = 5,
          n_intervals: int = 4, outer_cycles: int = 5, inner_steps: int = 200,
          lr: float = 3e-3, theta: float = 0.5, max_marks: int = 8,
          reheat_steps: int = 30, lambda_bc: float = 20.0, adapt_mode: str = "local",
          seed: int = 0, verbose: bool = False):
    rng = np.random.default_rng(seed)
    X_int = sample_interior(n_int, rng)
    f_int = np.zeros(X_int.shape[0])
    X_bnd = sample_boundary(n_bnd_per_edge)
    g_bnd = b1.exact_solution(X_bnd[:, 0], X_bnd[:, 1])
    probe_X = sample_interior(800, np.random.default_rng(seed + 1))

    # evaluation grid (dense interior sample)
    X_eval = sample_interior(4000, np.random.default_rng(seed + 7))
    u_ex = b1.exact_solution(X_eval[:, 0], X_eval[:, 1])
    gx, gy = b1.exact_gradient(X_eval[:, 0], X_eval[:, 1])
    grad_ex = np.stack([gx, gy], axis=1)

    res = elliptic2d.solve_poisson(
        X_int, f_int, X_bnd, g_bnd, _f_callable, probe_X,
        width=width, n_intervals=n_intervals, outer_cycles=outer_cycles,
        inner_steps=inner_steps, lr=lr, theta=theta, max_marks=max_marks,
        reheat_steps=reheat_steps, lambda_bc=lambda_bc, adapt_mode=adapt_mode,
        key=seed, verbose=verbose)

    net, u_fn, params = res["net"], res["u_fn"], res["params"]
    u_pred = elliptic2d.predict(net, u_fn, params, X_eval)
    grad_pred = elliptic2d.predict_grad(net, u_fn, params, X_eval)
    metrics = all_metrics(u_pred, u_ex, grad_pred, grad_ex, a=np.ones(len(u_ex)))

    res["metrics"] = metrics
    res["corner_knot_fraction"] = corner_knot_fraction(net)
    return res
