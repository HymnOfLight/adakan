"""Non-uniform B-spline primitives for AdaKAN.

The spline core is deliberately small and dependency-light (JAX + NumPy):

* :func:`open_uniform_knots` / :func:`knot_domain` -- knot-vector helpers.
* :func:`bspline_basis_matrix` -- collocation matrix of B-spline basis
  functions on an arbitrary (non-uniform) knot vector.
* :func:`eval_spline` / :func:`eval_spline_deriv` -- evaluate a spline and its
  derivatives of arbitrary order (analytic, via derivative control points).
* :func:`insert_knot` -- Boehm single-knot insertion (lossless).
* :func:`remove_knot_lsq` / :func:`coarsen_knot` -- least-squares knot removal
  with a roll-back guard.
"""

from .bspline import (
    open_uniform_knots,
    knot_domain,
    num_basis,
    bspline_basis_matrix,
    eval_spline,
    eval_spline_deriv,
)
from .insert import insert_knot, find_span
from .remove import remove_knot_lsq, coarsen_knot

__all__ = [
    "open_uniform_knots",
    "knot_domain",
    "num_basis",
    "bspline_basis_matrix",
    "eval_spline",
    "eval_spline_deriv",
    "insert_knot",
    "find_span",
    "remove_knot_lsq",
    "coarsen_knot",
]
