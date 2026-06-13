"""Experiment definitions and drivers for AdaKAN.

Currently provides :mod:`adakan.exp.poisson1d`, a 1-D singular Poisson problem
that exercises the full adaptive loop end to end and demonstrates that residual
indicators drive knot clustering toward the singularity (the 1-D theory anchor
of the plan, claim C3).
"""

from . import poisson1d, metrics, elliptic2d, b1_lshape, b2_interface

__all__ = ["poisson1d", "metrics", "elliptic2d", "b1_lshape", "b2_interface"]
