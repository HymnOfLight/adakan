r"""Generic 2-D elliptic AdaKAN driver.

Solves ``-Delta u = f`` (Laplace/Poisson; the divergence-form / interface cases
have their own drivers) on a 2-D domain with **soft** Dirichlet boundary
conditions, using a single :class:`~adakan.models.network.KANNetwork` and the
:class:`~adakan.adapt.loop.AdaKANSolver`.

The driver is agnostic to the geometry: the caller supplies interior
collocation points, boundary points and their Dirichlet data, and the forcing
``f``.  Both refinement modes (``"local"`` = AdaKAN, ``"uniform"`` = baseline)
are exposed so the parameter-matched comparison of the plan can be run by
flipping a single argument.
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from ..models.network import KANNetwork
from ..losses.operators import poisson_residual, grad_scalar
from ..adapt.loop import AdaKANSolver

__all__ = ["build_poisson", "make_loss", "solve_poisson", "predict", "predict_grad"]


def build_poisson(width: int = 6, p: int = 3, n_intervals: int = 4,
                  input_domain=(-1.0, 1.0), key: int = 0, init_scale: float = 0.1,
                  depth: int = 2):
    """Build a ``[2, width, ..., 1]`` KAN and the residual function for ``-Delta u = f``.

    ``f`` is supplied later (to :func:`make_loss` / :func:`solve_poisson`).
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    sizes = [2] + [width] * (depth - 1) + [1] if depth >= 1 else [2, 1]
    if depth == 1:
        sizes = [2, 1]
    net = KANNetwork(sizes, p=p, n_intervals=n_intervals,
                     input_domain=input_domain, hidden_domain=(-1.0, 1.0),
                     key=key, init_scale=init_scale)

    def u_fn(params, xy):
        return net.forward(params, xy.reshape(1, -1))[0, 0]

    return net, u_fn


def make_loss(net, u_fn, X_int, f_int, X_bnd, g_bnd, lambda_bc: float = 10.0):
    """Assemble the soft-BC PINN loss and the residual function for ESTIMATE."""
    X_int = jnp.asarray(X_int)
    f_int = jnp.asarray(f_int)
    X_bnd = jnp.asarray(X_bnd)
    g_bnd = jnp.asarray(g_bnd)

    # ESTIMATE needs the residual at arbitrary probe points; for the analytic
    # benchmarks ``f`` is a known closure, so it is supplied here directly.
    def residual_with_f(f_callable):
        def rfn(params, X):
            X = jnp.atleast_2d(jnp.asarray(X))
            return poisson_residual(u_fn, params, X, f_callable)
        return rfn

    def loss_fn(params):
        r = poisson_residual(u_fn, params, X_int, f_int)
        u_b = net.forward(params, X_bnd)[:, 0]  # batched (vectorised over boundary)
        bc = u_b - g_bnd
        return jnp.mean(r ** 2) + lambda_bc * jnp.mean(bc ** 2)

    return loss_fn, residual_with_f


def predict(net, u_fn, params, X):
    X = np.atleast_2d(np.asarray(X))
    return np.asarray(net.forward(params, jnp.asarray(X))[:, 0])


def predict_grad(net, u_fn, params, X):
    X = jnp.atleast_2d(jnp.asarray(X))
    return np.asarray(grad_scalar(u_fn, params, X))


def solve_poisson(X_int, f_int, X_bnd, g_bnd, f_callable, probe_X,
                  width: int = 6, p: int = 3, n_intervals: int = 4, depth: int = 2,
                  outer_cycles: int = 5, inner_steps: int = 200, lr: float = 3e-3,
                  theta: float = 0.5, max_marks: int = 6, reheat_steps: int = 30,
                  lambda_bc: float = 10.0, adapt_mode: str = "local", key: int = 0,
                  callback=None, verbose: bool = False):
    """Run a full 2-D Poisson solve; returns a result dict."""
    net, u_fn = build_poisson(width=width, p=p, n_intervals=n_intervals,
                              depth=depth, key=key)
    loss_fn, residual_with_f = make_loss(net, u_fn, X_int, f_int, X_bnd, g_bnd,
                                         lambda_bc=lambda_bc)
    residual_fn = residual_with_f(f_callable)
    solver = AdaKANSolver(net, loss_fn, residual_fn=residual_fn, lr=lr)
    params = net.init_params()

    params, state, history = solver.run(
        params, probe_X, outer_cycles=outer_cycles, inner_steps=inner_steps,
        theta=theta, max_marks=max_marks, reheat_steps=reheat_steps,
        adapt_mode=adapt_mode, callback=callback, verbose=verbose)

    return {"net": net, "u_fn": u_fn, "params": params, "history": history}
