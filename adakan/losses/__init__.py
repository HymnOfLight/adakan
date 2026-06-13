"""PINN loss building blocks for AdaKAN.

* :mod:`adakan.losses.operators` -- differential operators (gradient,
  Laplacian, divergence-form elliptic operator) obtained by JAX autodiff
  through the network, plus the strong-form PDE residual.
* :mod:`adakan.losses.bc` -- exact (hard) Dirichlet imposition via distance
  functions, following Sukumar--Srivastava.
* :mod:`adakan.losses.balance` -- gradient-norm based loss-weight balancing.
"""

from .operators import (
    grad_scalar,
    laplacian,
    second_derivs,
    poisson_residual,
    divergence_form_residual,
)
from .bc import HardDirichlet1D, HardDirichletBox
from .balance import grad_norm_weights

__all__ = [
    "grad_scalar",
    "laplacian",
    "second_derivs",
    "poisson_residual",
    "divergence_form_residual",
    "HardDirichlet1D",
    "HardDirichletBox",
    "grad_norm_weights",
]
