r"""1-D singular Poisson benchmark and AdaKAN driver.

Problem (the 1-D theory anchor of the plan):

    -u''(x) = f(x)  on (0, 1),   u(0) = 0,  u(1) = 1,
    exact   u(x) = x^{alpha},    alpha = 1.5,
    so       f(x) = -alpha (alpha - 1) x^{alpha - 2}.

For ``alpha = 1.5`` the solution is only ``H^{2-eps}`` near ``x = 0``: ``u''``
blows up like ``x^{-1/2}`` there, so a uniform knot vector wastes resolution
while a residual-driven adaptive one should cluster knots toward the origin.
This module builds the network, loss and residual functions and exposes a
``solve`` convenience that runs the adaptive loop.
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from ..models.network import KANNetwork
from ..losses.bc import HardDirichlet1D
from ..losses.operators import poisson_residual
from ..adapt.loop import AdaKANSolver

ALPHA = 1.5
DOMAIN = (0.0, 1.0)


def exact_solution(x):
    x = np.asarray(x, dtype=float)
    return np.power(np.clip(x, 0.0, None), ALPHA)


def source(x):
    """``f(x) = -alpha (alpha-1) x^{alpha-2}`` (singular at 0)."""
    x = jnp.asarray(x)
    return -ALPHA * (ALPHA - 1.0) * jnp.power(x, ALPHA - 2.0)


def _source_np(x):
    x = np.asarray(x, dtype=float)
    return -ALPHA * (ALPHA - 1.0) * np.power(x, ALPHA - 2.0)


def build(n_intervals: int = 4, p: int = 3, key: int = 0, init_scale: float = 0.05):
    """Construct the ``[1,1]`` KAN, the hard-BC wrapped field and loss/residual."""
    net = KANNetwork([1, 1], p=p, n_intervals=n_intervals,
                     input_domain=DOMAIN, key=key, init_scale=init_scale)
    bc = HardDirichlet1D(DOMAIN[0], DOMAIN[1], ga=0.0, gb=1.0)

    def raw(params, x):
        return net.forward(params, x.reshape(1, 1))[0, 0]

    u_hat = bc.wrap(raw)

    def residual_fn(params, X):
        X = jnp.atleast_2d(jnp.asarray(X))
        fv = source(X[:, 0])
        return poisson_residual(u_hat, params, X, fv)

    return net, u_hat, residual_fn


def make_loss(residual_fn, X_coll):
    X_coll = jnp.atleast_2d(jnp.asarray(X_coll))

    def loss_fn(params):
        r = residual_fn(params, X_coll)
        return jnp.mean(r ** 2)

    return loss_fn


def collocation_points(n: int = 256, x_min: float = 5e-3):
    """Collocation points clustered slightly toward the (singular) left end."""
    # mild geometric clustering near x_min to resolve the singular source
    s = np.linspace(0.0, 1.0, n)
    xs = x_min + (DOMAIN[1] - x_min) * s ** 1.5
    return xs.reshape(-1, 1)


def relative_l2_error(net, u_hat, params, n: int = 2000, x_min: float = 1e-3):
    xs = np.linspace(x_min, DOMAIN[1], n)
    X = xs.reshape(-1, 1)
    u_pred = np.array([float(u_hat(params, jnp.asarray([x]))) for x in xs])
    u_ex = exact_solution(xs)
    num = np.sqrt(np.mean((u_pred - u_ex) ** 2))
    den = np.sqrt(np.mean(u_ex ** 2))
    return float(num / den)


def interior_knots(net, l: int = 0, i: int = 0, j: int = 0):
    """Distinct interior knots of an edge (excludes the clamped end repeats)."""
    tau = np.asarray(net.knots[l][i][j])
    p = net.p
    return tau[p + 1:len(tau) - p - 1]


def solve(n_intervals: int = 4, p: int = 3, outer_cycles: int = 6,
          inner_steps: int = 300, theta: float = 0.5, lr: float = 5e-3,
          reheat_steps: int = 50, n_coll: int = 256, key: int = 0,
          max_marks: int = 2, verbose: bool = False):
    """Run an adaptive AdaKAN solve of the 1-D singular Poisson problem."""
    net, u_hat, residual_fn = build(n_intervals=n_intervals, p=p, key=key)
    X_coll = collocation_points(n_coll)
    loss_fn = make_loss(residual_fn, X_coll)
    solver = AdaKANSolver(net, loss_fn, residual_fn=residual_fn, lr=lr)

    probe_X = collocation_points(512)
    params = net.init_params()

    def cb(p):
        return {"rel_l2": relative_l2_error(net, u_hat, p)}

    params, state, history = solver.run(
        params, probe_X, outer_cycles=outer_cycles, inner_steps=inner_steps,
        theta=theta, max_marks=max_marks, reheat_steps=reheat_steps,
        callback=cb, verbose=verbose)

    return {
        "net": net,
        "u_hat": u_hat,
        "params": params,
        "history": history,
        "rel_l2": relative_l2_error(net, u_hat, params),
        "interior_knots": interior_knots(net),
    }
