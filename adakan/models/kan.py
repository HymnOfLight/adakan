"""A minimal spline-KAN layer.

This layer exists to demonstrate that :class:`~adakan.models.edge.SplineEdge`
composes into a standard KAN forward pass.  For simplicity all edges of a layer
share a single knot vector (per-edge / residual-driven knot refinement -- the
core research contribution -- is layered on top of this in the ``adapt``
module, which is the next milestone of the plan).
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from ..splines.bspline import open_uniform_knots, bspline_basis_matrix, num_basis
from .edge import silu

__all__ = ["SplineKANLayer"]


class SplineKANLayer:
    """Fully-connected KAN layer ``y_j = sum_i phi_{i,j}(x_i)``.

    Parameters
    ----------
    in_dim, out_dim:
        Input/output dimensions.
    p:
        Spline degree.
    n_intervals:
        Number of knot-vector intervals (shared across all edges).
    domain:
        ``(a, b)`` parametric domain of the shared knot vector.
    key:
        Optional NumPy ``Generator`` (or seed) for coefficient initialisation.
    """

    def __init__(self, in_dim: int, out_dim: int, p: int = 3,
                 n_intervals: int = 8, domain=(-1.0, 1.0), key=None):
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.p = int(p)
        self.domain = (float(domain[0]), float(domain[1]))
        self.knots = open_uniform_knots(p, n_intervals, domain[0], domain[1])
        n = num_basis(self.knots, p)
        rng = key if isinstance(key, np.random.Generator) else np.random.default_rng(key)
        scale = 1.0 / np.sqrt(self.in_dim)
        self.coeffs = scale * rng.standard_normal((self.in_dim, n, self.out_dim))
        self.w_b = scale * rng.standard_normal((self.in_dim, self.out_dim))

    @property
    def num_params(self) -> int:
        return int(self.coeffs.size + self.w_b.size)

    def _squash(self, x):
        a, b = self.domain
        # Keep inputs inside the spline domain (KAN 2.0 convention uses tanh).
        return jnp.clip(x, a, b)

    def __call__(self, X):
        X = jnp.atleast_2d(jnp.asarray(X))
        if X.shape[1] != self.in_dim:
            raise ValueError(f"expected input dim {self.in_dim}, got {X.shape[1]}")
        Xs = self._squash(X)
        out = jnp.zeros((X.shape[0], self.out_dim))
        for i in range(self.in_dim):
            xi = Xs[:, i]
            B = bspline_basis_matrix(self.knots, self.p, xi)  # (batch, n)
            out = out + B @ jnp.asarray(self.coeffs[i])       # (batch, out_dim)
            out = out + silu(xi)[:, None] * jnp.asarray(self.w_b[i])[None, :]
        return out
