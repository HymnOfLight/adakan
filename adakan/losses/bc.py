"""Exact (hard) Dirichlet imposition via distance functions.

Following Sukumar--Srivastava, a Dirichlet condition ``u = g_D`` on the
boundary is imposed exactly by writing

    u_hat(x) = G(x) + phi_D(x) * u_theta(x),

where ``G`` is a smooth lift matching the boundary data and ``phi_D`` is an
(approximate) distance function that vanishes on the Dirichlet boundary.  The
network then never has to learn the boundary condition, removing one loss term
and the associated weight-balancing difficulty.
"""

from __future__ import annotations

import jax.numpy as jnp

__all__ = ["HardDirichlet1D", "HardDirichletBox"]


class HardDirichlet1D:
    """Hard Dirichlet wrapper on an interval ``[a, b]`` with ``u(a)=ga, u(b)=gb``.

    Lift ``G(x) = ga + (gb - ga) (x - a)/(b - a)`` (linear) and distance
    ``phi_D(x) = (x - a)(b - x)`` which vanishes at both ends.
    """

    def __init__(self, a: float, b: float, ga: float, gb: float):
        self.a, self.b = float(a), float(b)
        self.ga, self.gb = float(ga), float(gb)

    def lift(self, x):
        x = jnp.asarray(x)
        return self.ga + (self.gb - self.ga) * (x - self.a) / (self.b - self.a)

    def distance(self, x):
        x = jnp.asarray(x)
        return (x - self.a) * (self.b - x)

    def wrap(self, raw):
        """Wrap a raw field ``raw(params, x)->scalar`` into a BC-satisfying field.

        ``x`` is a coordinate array of shape ``(1,)`` (1-D problem).
        """
        def u_hat(params, x):
            x0 = x[0]
            return self.lift(x0) + self.distance(x0) * raw(params, x)
        return u_hat


class HardDirichletBox:
    """Hard Dirichlet on the full boundary of a box ``[ax,bx] x [ay,by]``.

    Uses the product distance ``phi_D = (x-ax)(bx-x)(y-ay)(by-y)`` and a
    user-supplied smooth lift ``G(x, y)`` matching the boundary data (default
    ``G = 0`` for homogeneous conditions).
    """

    def __init__(self, ax, bx, ay, by, lift=None):
        self.ax, self.bx, self.ay, self.by = map(float, (ax, bx, ay, by))
        self._lift = lift

    def lift(self, xy):
        if self._lift is None:
            return jnp.asarray(0.0)
        return self._lift(xy)

    def distance(self, xy):
        x, y = xy[0], xy[1]
        return (x - self.ax) * (self.bx - x) * (y - self.ay) * (self.by - y)

    def wrap(self, raw):
        def u_hat(params, xy):
            return self.lift(xy) + self.distance(xy) * raw(params, xy)
        return u_hat
