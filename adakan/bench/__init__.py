"""Exact-solution benchmarks for AdaKAN.

* :mod:`adakan.bench.b1_lshape` -- B1, L-shape corner singularity
  ``u = r^{2/3} sin(2 theta / 3)`` (Laplace).
* :mod:`adakan.bench.b2_interface` -- B2, circular interface with
  discontinuous coefficient and analytic piecewise solution.
* :mod:`adakan.bench.symbolic` -- SymPy verification that the closed-form
  solutions satisfy their PDEs / jump conditions (anti-fabrication check).
"""

from . import b1_lshape, b2_interface, symbolic

__all__ = ["b1_lshape", "b2_interface", "symbolic"]
