"""The AdaKAN adaptive loop: ESTIMATE -> MARK -> REFINE -> COARSEN.

* :mod:`adakan.adapt.estimate` -- residual-attribution indicators ``eta_{e,j}``.
* :mod:`adakan.adapt.mark` -- Doerfler bulk marking.
* :mod:`adakan.adapt.refine` -- apply (lossless) Boehm insertion to the marked
  edges and migrate optimizer state.
* :mod:`adakan.adapt.coarsen` -- remove low-indicator knots with roll-back.
* :mod:`adakan.adapt.loop` -- the :class:`AdaKANSolver` driver tying SOLVE
  (Adam training) to the adaptive cycle.
"""

from .estimate import residual_indicators, flatten_indicators
from .mark import dorfler_mark
from .refine import apply_refinement, apply_uniform_refinement, zeros_like_params
from .coarsen import apply_coarsening
from .loop import AdaKANSolver, AdamState

__all__ = [
    "residual_indicators",
    "flatten_indicators",
    "dorfler_mark",
    "apply_refinement",
    "apply_uniform_refinement",
    "zeros_like_params",
    "apply_coarsening",
    "AdaKANSolver",
    "AdamState",
]
