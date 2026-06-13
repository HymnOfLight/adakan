"""A trainable spline-KAN network with per-edge knot vectors.

Unlike :class:`~adakan.models.kan.SplineKANLayer` (which shares one knot vector
across a layer), :class:`KANNetwork` gives **every edge its own knot vector**.
This is what the AdaKAN adaptive loop needs: residual indicators mark
individual ``(layer, i, j, interval)`` triples and refinement inserts a knot
into *that edge only*.

Design
------
* The differentiable parameters are a pytree
  ``{"coeffs": coeffs, "wb": wb}`` where

  - ``coeffs[l][i][j]`` is a JAX array of spline coefficients for the edge from
    input node ``i`` to output node ``j`` of layer ``l`` (its length can differ
    between edges after refinement);
  - ``wb[l]`` is a ``(in_dim, out_dim)`` JAX array of SiLU-branch weights.

* The knot vectors ``self.knots[l][i][j]`` are NumPy arrays held *outside* the
  parameter pytree: they are the discrete topology that the adaptive loop edits
  and that does **not** participate in gradient descent.

The forward pass loops over edges in Python.  For the small KANs used on these
elliptic benchmarks this is perfectly adequate and keeps per-edge refinement
trivial; it is ``jit``-compatible (it retraces only when an edge's coefficient
count changes, i.e. once per refinement cycle).
"""

from __future__ import annotations

from typing import List

import numpy as np
import jax.numpy as jnp

from ..splines.bspline import open_uniform_knots, bspline_basis_matrix, num_basis
from ..splines.insert import insert_knot, find_span
from .edge import silu

__all__ = ["KANNetwork"]


class KANNetwork:
    def __init__(self, sizes: List[int], p: int = 3, n_intervals: int = 8,
                 input_domain=(-1.0, 1.0), hidden_domain=(-1.0, 1.0),
                 key=0, init_scale: float = 0.1):
        if len(sizes) < 2:
            raise ValueError("sizes must contain at least input and output dims")
        self.sizes = [int(s) for s in sizes]
        self.p = int(p)
        self.n_layers = len(sizes) - 1
        self.input_domain = (float(input_domain[0]), float(input_domain[1]))
        self.hidden_domain = (float(hidden_domain[0]), float(hidden_domain[1]))

        rng = key if isinstance(key, np.random.Generator) else np.random.default_rng(key)

        # Per-edge knot vectors.
        self.knots = []
        coeffs = []
        wb = []
        for l in range(self.n_layers):
            in_d, out_d = self.sizes[l], self.sizes[l + 1]
            dom = self.input_domain if l == 0 else self.hidden_domain
            layer_knots = [[open_uniform_knots(p, n_intervals, dom[0], dom[1])
                            for _ in range(out_d)] for _ in range(in_d)]
            n = num_basis(layer_knots[0][0], p)
            layer_coeffs = [[jnp.asarray(init_scale * rng.standard_normal(n))
                             for _ in range(out_d)] for _ in range(in_d)]
            self.knots.append(layer_knots)
            coeffs.append(layer_coeffs)
            wb.append(jnp.asarray(init_scale * rng.standard_normal((in_d, out_d))))

        self._init_params = {"coeffs": coeffs, "wb": wb}

    # ------------------------------------------------------------------ params
    def init_params(self):
        """Return a fresh copy of the initial parameter pytree."""
        coeffs = [[[jnp.asarray(self._init_params["coeffs"][l][i][j])
                    for j in range(self.sizes[l + 1])]
                   for i in range(self.sizes[l])]
                  for l in range(self.n_layers)]
        wb = [jnp.asarray(self._init_params["wb"][l]) for l in range(self.n_layers)]
        return {"coeffs": coeffs, "wb": wb}

    @property
    def num_edges(self) -> int:
        return sum(self.sizes[l] * self.sizes[l + 1] for l in range(self.n_layers))

    def num_params(self, params) -> int:
        total = 0
        for l in range(self.n_layers):
            for i in range(self.sizes[l]):
                for j in range(self.sizes[l + 1]):
                    total += int(params["coeffs"][l][i][j].shape[0])
            total += int(params["wb"][l].size)
        return total

    # ----------------------------------------------------------------- squash
    def _squash(self, A, layer):
        if layer == 0:
            lo, hi = self.input_domain
            return jnp.clip(A, lo, hi)
        lo, hi = self.hidden_domain
        # tanh maps to (-1, 1); affine-rescale to the hidden knot domain.
        t = jnp.tanh(A)
        return lo + 0.5 * (t + 1.0) * (hi - lo)

    # ---------------------------------------------------------------- forward
    def forward(self, params, X):
        out, _ = self.forward_with_activations(params, X)
        return out

    def forward_with_activations(self, params, X):
        """Forward pass returning ``(output, activations)``.

        ``activations[l]`` is the (squashed) input fed to layer ``l``'s splines,
        shape ``(batch, sizes[l])`` -- exactly the pre-activations ``z_e`` the
        residual indicator needs.
        """
        X = jnp.atleast_2d(jnp.asarray(X))
        coeffs, wb = params["coeffs"], params["wb"]
        A = X
        activations = []
        for l in range(self.n_layers):
            A = self._squash(A, l)
            activations.append(A)
            in_d, out_d = self.sizes[l], self.sizes[l + 1]
            out = jnp.zeros((A.shape[0], out_d))
            for i in range(in_d):
                xi = A[:, i]
                si = silu(xi)
                for j in range(out_d):
                    tau = self.knots[l][i][j]
                    B = bspline_basis_matrix(tau, self.p, xi)
                    contrib = B @ coeffs[l][i][j] + wb[l][i, j] * si
                    out = out.at[:, j].add(contrib)
            A = out
        return A, activations

    def __call__(self, params, X):
        return self.forward(params, X)

    # ----------------------------------------------------------------- refine
    def refine_edge(self, params, l: int, i: int, j: int, u: float):
        """Insert knot ``u`` into edge ``(l, i, j)`` (lossless Boehm).

        Mutates ``self.knots`` and returns a **new** parameter pytree with the
        refined coefficient array; all other edges share their arrays with the
        input pytree.  Returns ``(new_params, old_len, new_len)``.
        """
        tau = self.knots[l][i][j]
        c = np.asarray(params["coeffs"][l][i][j])
        old_len = c.shape[0]
        tau_new, c_new = insert_knot(tau, c, self.p, u)
        self.knots[l][i][j] = tau_new

        new_coeffs = [[[params["coeffs"][ll][ii][jj]
                        for jj in range(self.sizes[ll + 1])]
                       for ii in range(self.sizes[ll])]
                      for ll in range(self.n_layers)]
        new_coeffs[l][i][j] = jnp.asarray(c_new)
        new_params = {"coeffs": new_coeffs, "wb": list(params["wb"])}
        return new_params, old_len, c_new.shape[0]

    def all_interval_midpoints(self, l: int, i: int, j: int):
        """Midpoints of *every* interval of edge ``(l, i, j)`` (for uniform refinement)."""
        return [self.edge_interval_midpoint(l, i, j, k)
                for k in range(self.num_intervals(l, i, j))]

    def edge_interval_midpoint(self, l: int, i: int, j: int, interval: int) -> float:
        """Parametric midpoint of interval ``interval`` of edge ``(l, i, j)``.

        Intervals are indexed by knot span; ``interval`` corresponds to the
        span ``[tau[p + interval], tau[p + interval + 1])``.
        """
        tau = self.knots[l][i][j]
        a = tau[self.p + interval]
        b = tau[self.p + interval + 1]
        return 0.5 * (float(a) + float(b))

    def num_intervals(self, l: int, i: int, j: int) -> int:
        tau = self.knots[l][i][j]
        n = num_basis(tau, self.p)
        return n - self.p  # number of non-empty knot spans on the domain

    def interval_of(self, l: int, i: int, j: int, z):
        """Return the interval index (0-based span) that values ``z`` fall in."""
        tau = self.knots[l][i][j]
        z = np.asarray(z, dtype=float)
        # span index k in [p, n-1] -> interval k - p in [0, n-1-p]
        k = np.searchsorted(tau, z, side="right") - 1
        k = np.clip(k, self.p, num_basis(tau, self.p) - 1)
        return k - self.p
