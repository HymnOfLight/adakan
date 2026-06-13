"""A single KAN edge function over a (non-uniform) B-spline basis."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import jax.numpy as jnp

from ..splines.bspline import eval_spline, eval_spline_deriv, num_basis, knot_domain
from ..splines.insert import insert_knot
from ..splines.remove import coarsen_knot

__all__ = ["SplineEdge", "silu"]


def silu(x):
    """SiLU / swish activation ``x * sigmoid(x)``."""
    x = jnp.asarray(x)
    return x * (1.0 / (1.0 + jnp.exp(-x)))


def _silu_deriv(x, nu: int):
    """Analytic derivative of SiLU; only ``nu in {0,1,2}`` are needed here."""
    x = jnp.asarray(x)
    s = 1.0 / (1.0 + jnp.exp(-x))
    if nu == 0:
        return x * s
    if nu == 1:
        return s + x * s * (1.0 - s)
    if nu == 2:
        return s * (1.0 - s) * (2.0 + x * (1.0 - 2.0 * s))
    raise NotImplementedError("silu derivative implemented for nu in {0,1,2}")


@dataclass(frozen=True)
class SplineEdge:
    """KAN edge ``phi(t) = w_b * silu(t) + sum_i c_i B_{i,p}(t; tau)``.

    Attributes
    ----------
    knots:
        Knot vector ``tau`` (NumPy array; the discrete topology of the edge).
    coeffs:
        Spline control coefficients (length ``len(knots) - p - 1``).
    degree:
        Spline degree ``p``.
    w_b:
        Weight of the SiLU residual branch.
    """

    knots: np.ndarray
    coeffs: np.ndarray
    degree: int = 3
    w_b: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "knots", np.asarray(self.knots, dtype=float))
        object.__setattr__(self, "coeffs", np.asarray(self.coeffs, dtype=float))
        expected = num_basis(self.knots, self.degree)
        if self.coeffs.shape[0] != expected:
            raise ValueError(
                f"coeffs has length {self.coeffs.shape[0]} but knot vector / "
                f"degree imply {expected} basis functions"
            )

    @classmethod
    def uniform(cls, p: int, n_intervals: int, a: float = -1.0, b: float = 1.0,
                coeffs=None, w_b: float = 0.0):
        """Construct an edge on a clamped uniform knot vector."""
        from ..splines.bspline import open_uniform_knots

        knots = open_uniform_knots(p, n_intervals, a, b)
        n = num_basis(knots, p)
        if coeffs is None:
            coeffs = np.zeros(n)
        return cls(knots=knots, coeffs=np.asarray(coeffs, dtype=float),
                   degree=p, w_b=float(w_b))

    @property
    def num_coeffs(self) -> int:
        return int(self.coeffs.shape[0])

    @property
    def domain(self):
        return knot_domain(self.knots, self.degree)

    def __call__(self, x):
        return self.eval(x)

    def eval(self, x):
        spline = eval_spline(self.knots, self.coeffs, self.degree, x)
        return self.w_b * silu(x) + spline

    def deriv(self, x, nu: int = 1):
        spline = eval_spline_deriv(self.knots, self.coeffs, self.degree, x, nu)
        return self.w_b * _silu_deriv(x, nu) + spline

    def refine(self, u: float) -> "SplineEdge":
        """Return a refined edge with knot ``u`` inserted (lossless)."""
        t_new, c_new = insert_knot(self.knots, self.coeffs, self.degree, u)
        return replace(self, knots=t_new, coeffs=c_new)

    def coarsen(self, knot_index: int, eps: float = 1e-6):
        """Attempt to remove an interior knot.

        Returns ``(new_edge, accepted, err)``.  The SiLU branch is untouched.
        """
        t_out, c_out, accepted, err = coarsen_knot(
            self.knots, self.coeffs, self.degree, knot_index, eps=eps
        )
        return replace(self, knots=t_out, coeffs=c_out), accepted, err
