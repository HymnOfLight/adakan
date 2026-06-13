"""KAN models built on the spline core.

* :class:`SplineEdge` -- a single KAN edge function
  ``phi(t) = w_b * silu(t) + sum_i c_i B_{i,p}(t; tau)`` with analytic
  derivatives and a lossless :meth:`SplineEdge.refine` (Boehm insertion).
* :class:`SplineKANLayer` -- a minimal fully-connected KAN layer sharing a
  knot vector across edges, used to validate that the spline edge composes
  into a network forward pass.
"""

from .edge import SplineEdge, silu
from .kan import SplineKANLayer
from .network import KANNetwork

__all__ = ["SplineEdge", "silu", "SplineKANLayer", "KANNetwork"]
