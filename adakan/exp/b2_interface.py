r"""B2 driver: circular interface with discontinuous coefficient (piecewise KAN).

This is the plan's main interface scheme (method A): one KAN per subdomain,
coupled through transmission conditions sampled on the interface.

    Omega = (-1,1)^2,  interface Gamma = {r = r0},  r0 = 0.5,
    a = a1 (r < r0),  a = a2 (r > r0),  c = 0,  f = -9 r,
    transmission:  [u]_Gamma = 0,   [a du/dn]_Gamma = 0.

The combined loss is

    L = mean(r1^2) + mean(r2^2)
        + lam_if * ( mean([u]^2) + mean([a du/dn]^2) )
        + lam_bc * mean( (u2|_bndry - g)^2 ).

Within each subdomain ``a`` is constant, so the residual is the constant-
coefficient form ``r_i = -a_i Δu_i - f``.  Each subdomain network can be
refined independently by the residual-indicator loop (``adapt_mode='local'``).
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from ..bench import b2_interface as b2
from ..models.network import KANNetwork
from ..losses.operators import laplacian, normal_derivative
from ..adapt.estimate import residual_indicators
from ..adapt.mark import dorfler_mark
from ..adapt.refine import apply_refinement, apply_uniform_refinement
from ..adapt.loop import AdamState, zeros_like_params
from .metrics import all_metrics

__all__ = ["sample", "build", "solve"]

R0 = b2.R0


def sample(n_int: int, n_if: int, n_bnd: int, rng):
    """Sample interior (split by subdomain), interface, and outer-boundary points."""
    pts = rng.uniform(-1.0, 1.0, size=(n_int, 2))
    r = np.hypot(pts[:, 0], pts[:, 1])
    X1 = pts[r < R0]
    X2 = pts[r >= R0]

    phi = rng.uniform(0.0, 2 * np.pi, size=n_if)
    Xif = np.stack([R0 * np.cos(phi), R0 * np.sin(phi)], axis=1)
    normals = Xif / R0  # outward radial unit normals

    s = rng.uniform(-1.0, 1.0, size=n_bnd)
    side = rng.integers(0, 4, size=n_bnd)
    bx = np.where(side == 0, -1.0, np.where(side == 1, 1.0, s))
    by = np.where(side == 2, -1.0, np.where(side == 3, 1.0, s))
    Xb = np.stack([bx, by], axis=1)
    return X1, X2, Xif, normals, Xb


def build(width: int = 4, p: int = 3, n_intervals: int = 4, key: int = 0,
          init_scale: float = 0.1):
    net1 = KANNetwork([2, width, 1], p=p, n_intervals=n_intervals,
                      input_domain=(-1.0, 1.0), key=key, init_scale=init_scale)
    net2 = KANNetwork([2, width, 1], p=p, n_intervals=n_intervals,
                      input_domain=(-1.0, 1.0), key=key + 100, init_scale=init_scale)

    def u1(params, xy):
        return net1.forward(params["p1"], xy.reshape(1, -1))[0, 0]

    def u2(params, xy):
        return net2.forward(params["p2"], xy.reshape(1, -1))[0, 0]

    return net1, net2, u1, u2


def _residual_subdomain(u, params, X, a, f):
    lap = laplacian(u, params, X)
    return -a * lap - f


def solve(a1: float = 1.0, a2: float = 10.0, width: int = 4, n_intervals: int = 4,
          n_int: int = 1500, n_if: int = 200, n_bnd: int = 200,
          outer_cycles: int = 4, inner_steps: int = 150, lr: float = 3e-3,
          theta: float = 0.5, max_marks: int = 6, reheat_steps: int = 20,
          lam_if: float = 20.0, lam_bc: float = 20.0, adapt_mode: str = "local",
          seed: int = 0, verbose: bool = False):
    rng = np.random.default_rng(seed)
    X1, X2, Xif, normals, Xb = sample(n_int, n_if, n_bnd, rng)
    f1 = jnp.asarray(b2.source(X1[:, 0], X1[:, 1]))
    f2 = jnp.asarray(b2.source(X2[:, 0], X2[:, 1]))
    fif = jnp.asarray(b2.source(Xif[:, 0], Xif[:, 1]))
    gb = jnp.asarray(b2.exact_solution(Xb[:, 0], Xb[:, 1], a1, a2))

    net1, net2, u1, u2 = build(width=width, n_intervals=n_intervals, key=seed)
    X1j, X2j, Xifj, nj, Xbj = map(jnp.asarray, (X1, X2, Xif, normals, Xb))

    def loss_fn(params):
        r1 = _residual_subdomain(u1, params, X1j, a1, f1)
        r2 = _residual_subdomain(u2, params, X2j, a2, f2)
        u1_if = net1.forward(params["p1"], Xifj)[:, 0]
        u2_if = net2.forward(params["p2"], Xifj)[:, 0]
        jump_u = u1_if - u2_if
        dn1 = normal_derivative(u1, params, Xifj, nj)
        dn2 = normal_derivative(u2, params, Xifj, nj)
        jump_flux = a1 * dn1 - a2 * dn2
        u2_b = net2.forward(params["p2"], Xbj)[:, 0]
        return (jnp.mean(r1 ** 2) + jnp.mean(r2 ** 2)
                + lam_if * (jnp.mean(jump_u ** 2) + jnp.mean(jump_flux ** 2))
                + lam_bc * jnp.mean((u2_b - gb) ** 2))

    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    params = {"p1": net1.init_params(), "p2": net2.init_params()}

    def adam_run(params, n_steps, lr_, state):
        b1c, b2c, eps = 0.9, 0.999, 1e-8
        last = None
        for _ in range(n_steps):
            loss, grads = value_and_grad(params)
            t = state["t"] + 1
            state["m"] = jax.tree_util.tree_map(lambda m, g: b1c * m + (1 - b1c) * g, state["m"], grads)
            state["v"] = jax.tree_util.tree_map(lambda v, g: b2c * v + (1 - b2c) * g * g, state["v"], grads)
            mhat_div = 1 - b1c ** t
            vhat_div = 1 - b2c ** t
            params = jax.tree_util.tree_map(
                lambda p, m, v: p - lr_ * (m / mhat_div) / (jnp.sqrt(v / vhat_div) + eps),
                params, state["m"], state["v"])
            state["t"] = t
            last = float(loss)
        return params, state, last

    def fresh_state(params):
        return {"m": zeros_like_params(params), "v": zeros_like_params(params), "t": 0}

    state = fresh_state(params)
    history = []
    probe1, probe2, _, pn, _ = sample(1200, 1, 1, np.random.default_rng(seed + 3))

    for cycle in range(outer_cycles):
        params, state, loss = adam_run(params, inner_steps, lr, state)

        if adapt_mode != "none" and cycle < outer_cycles - 1:
            subdomains = [(net1, "p1", u1, probe1, a1),
                          (net2, "p2", u2, probe2, a2)]
            for net, key_p, u_fn, Xp, a in subdomains:
                if Xp.shape[0] == 0:
                    continue
                Xpj = jnp.asarray(Xp)
                fp = np.asarray(b2.source(Xp[:, 0], Xp[:, 1]))
                res = -a * np.asarray(laplacian(u_fn, params, Xpj)) - fp
                if adapt_mode == "uniform":
                    new_p, _, _ = apply_uniform_refinement(net, params[key_p], None)
                else:
                    ind = residual_indicators(net, params[key_p], Xpj, res)
                    marks = dorfler_mark(ind, theta=theta, max_marks=max_marks)
                    new_p, _, _ = apply_refinement(net, params[key_p], None, marks)
                params[key_p] = new_p
            state = fresh_state(params)  # structures changed: reset moments
            if reheat_steps:
                params, state, loss = adam_run(params, reheat_steps, lr, state)

        n_params = net1.num_params(params["p1"]) + net2.num_params(params["p2"])
        history.append({"cycle": cycle, "loss": float(loss), "num_params": n_params})
        if verbose:
            print(history[-1])

    # evaluation
    Xe = rng.uniform(-1.0, 1.0, size=(5000, 2))
    re = np.hypot(Xe[:, 0], Xe[:, 1])
    u_pred = np.where(re < R0,
                      net1.forward(params["p1"], jnp.asarray(Xe))[:, 0],
                      net2.forward(params["p2"], jnp.asarray(Xe))[:, 0])
    u_ex = b2.exact_solution(Xe[:, 0], Xe[:, 1], a1, a2)
    a_vals = b2.coefficient(Xe[:, 0], Xe[:, 1], a1, a2)
    metrics = all_metrics(np.asarray(u_pred), u_ex, a=a_vals)

    return {"net1": net1, "net2": net2, "params": params, "history": history,
            "metrics": metrics}
