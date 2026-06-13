"""The AdaKAN driver: SOLVE (Adam) tied to ESTIMATE -> MARK -> REFINE -> COARSEN.

A small hand-rolled Adam keeps the dependency surface minimal and -- crucially --
gives full control over optimizer-moment migration across refinement (see
:mod:`adakan.adapt.refine`).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .estimate import residual_indicators
from .mark import dorfler_mark
from .refine import apply_refinement, apply_uniform_refinement, zeros_like_params
from .coarsen import apply_coarsening

__all__ = ["AdamState", "AdaKANSolver"]


@dataclass
class AdamState:
    m: Any
    v: Any
    t: int

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


class AdaKANSolver:
    """Train a :class:`~adakan.models.network.KANNetwork` with an adaptive loop.

    Parameters
    ----------
    network:
        The KAN whose knot vectors will be adapted.
    loss_fn:
        ``loss_fn(params) -> scalar`` used by SOLVE.
    residual_fn:
        ``residual_fn(params, X) -> (N,)`` PDE residual used by ESTIMATE.
    lr, b1, b2, eps:
        Adam hyper-parameters.
    """

    def __init__(self, network, loss_fn: Callable, residual_fn: Optional[Callable] = None,
                 lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.network = network
        self.loss_fn = loss_fn
        self.residual_fn = residual_fn
        self.lr = lr
        self.b1, self.b2, self.eps = b1, b2, eps
        self._value_and_grad = jax.jit(jax.value_and_grad(loss_fn))

    def init_state(self, params) -> AdamState:
        return AdamState(m=zeros_like_params(params), v=zeros_like_params(params), t=0)

    def _adam_update(self, params, state: AdamState, lr: float):
        loss, grads = self._value_and_grad(params)
        t = state.t + 1
        b1, b2, eps = self.b1, self.b2, self.eps
        new_m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, state.m, grads)
        new_v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, state.v, grads)
        bc1 = 1 - b1 ** t
        bc2 = 1 - b2 ** t
        new_params = jax.tree_util.tree_map(
            lambda p, m, v: p - lr * (m / bc1) / (jnp.sqrt(v / bc2) + eps),
            params, new_m, new_v,
        )
        return new_params, AdamState(m=new_m, v=new_v, t=t), float(loss)

    def train_inner(self, params, state: AdamState, n_steps: int, lr=None):
        lr = self.lr if lr is None else lr
        last = None
        for _ in range(n_steps):
            params, state, last = self._adam_update(params, state, lr)
        return params, state, last

    def run(self, params, probe_X, outer_cycles: int = 6, inner_steps: int = 200,
            theta: float = 0.4, max_marks=None, reheat_steps: int = 0, reheat_lr=None,
            coarsen_every: int = 0, tau_c: float = 0.1, adapt_mode: str = "local",
            callback=None, verbose: bool = False):
        """Run the full adaptive solve and return ``(params, state, history)``.

        ``adapt_mode``:

        * ``"local"`` -- residual-indicator-driven Dörfler-marked local
          refinement (AdaKAN, the proposed method);
        * ``"uniform"`` -- global uniform grid extension every cycle (the
          jaxKAN-style baseline);
        * ``"none"`` -- no refinement (fixed grid).
        """
        if adapt_mode not in ("local", "uniform", "none"):
            raise ValueError("adapt_mode must be 'local', 'uniform' or 'none'")
        state = self.init_state(params)
        history = []
        probe_X = jnp.atleast_2d(jnp.asarray(probe_X))

        for cycle in range(outer_cycles):
            params, state, loss = self.train_inner(params, state, inner_steps)

            do_adapt = adapt_mode != "none" and cycle < outer_cycles - 1
            if do_adapt and adapt_mode == "uniform":
                params, state, info = apply_uniform_refinement(self.network, params, state)
                if reheat_steps:
                    params, state, loss = self.train_inner(
                        params, state, reheat_steps, lr=reheat_lr or self.lr)
            elif do_adapt and self.residual_fn is not None:
                r = np.asarray(self.residual_fn(params, probe_X))
                indicators = residual_indicators(self.network, params, probe_X, r)
                marks = dorfler_mark(indicators, theta=theta, max_marks=max_marks)
                params, state, info = apply_refinement(self.network, params, state, marks)
                if reheat_steps and marks:
                    params, state, loss = self.train_inner(
                        params, state, reheat_steps, lr=reheat_lr or self.lr)
                if coarsen_every and (cycle + 1) % coarsen_every == 0:
                    params, cinfo = apply_coarsening(self.network, params, indicators, tau_c=tau_c)
                    info = {**info, **cinfo}
                    state = self.init_state(params)  # structure changed: reset moments
            else:
                info = {"n_inserted": 0, "n_edges": 0}

            rec = {
                "cycle": cycle,
                "loss": float(loss),
                "num_params": self.network.num_params(params),
                **info,
            }
            if callback is not None:
                rec.update(callback(params) or {})
            history.append(rec)
            if verbose:
                print(rec)

        return params, state, history
