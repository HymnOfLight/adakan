"""AdaKAN: residual-driven free-knot adaptive spline KAN-PINN solver.

This package implements the infrastructure described in the project plan
``topic1_adakan_plan.tex``: a B-spline Kolmogorov--Arnold network whose
internal knot vectors are refined/coarsened by an AFEM-style
SOLVE--ESTIMATE--MARK--REFINE--COARSEN loop driven by PDE residual indicators.

Currently implemented (foundation / W3--W6 of the plan):

* :mod:`adakan.splines` -- non-uniform B-spline evaluation, analytic
  derivatives of arbitrary order, lossless Boehm knot insertion, and
  least-squares knot removal.
* :mod:`adakan.models` -- a single spline edge (KAN edge function) and a
  minimal spline-KAN layer built on top of the spline core.
* :mod:`adakan.bench` -- exact-solution benchmark definitions (B1 L-shape
  corner singularity, B2 circular interface) with SymPy symbolic
  verification.
"""

from . import splines, models, bench, losses, adapt, exp

__all__ = ["splines", "models", "bench", "losses", "adapt", "exp"]
__version__ = "0.0.2"
