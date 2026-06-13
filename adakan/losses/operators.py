"""Differential operators and strong-form PDE residuals via JAX autodiff.

A *field* here is any callable ``u(params, x) -> scalar`` where ``x`` is a
1-D array of spatial coordinates (shape ``(d,)``).  The operators below
differentiate such fields with respect to ``x`` and are vectorised over a batch
of points with ``jax.vmap``.

Second derivatives use the forward-over-reverse composition
(``jvp`` of ``grad``) recommended in the plan, computing ``d^2u/dx_k^2`` one
axis at a time rather than forming the full Hessian.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = [
    "grad_scalar",
    "second_derivs",
    "laplacian",
    "normal_derivative",
    "poisson_residual",
    "divergence_form_residual",
]


def grad_scalar(u, params, X):
    """Gradient ``∇u`` at each point of ``X`` (shape ``(N, d)`` -> ``(N, d)``)."""
    g = jax.grad(lambda x: u(params, x))
    return jax.vmap(g)(X)


def _second_deriv_axis(u, params, x, axis):
    """``∂²u/∂x_axis²`` at a single point ``x`` via forward-over-reverse."""
    g = jax.grad(lambda y: u(params, y))
    d = x.shape[0]
    e = jnp.zeros((d,)).at[axis].set(1.0)
    _, hv = jax.jvp(g, (x,), (e,))
    return hv[axis]


def second_derivs(u, params, X):
    """Per-axis second derivatives, shape ``(N, d)`` with column ``k`` = ``∂²u/∂x_k²``."""
    X = jnp.atleast_2d(X)
    d = X.shape[1]

    def per_point(x):
        return jnp.stack([_second_deriv_axis(u, params, x, k) for k in range(d)])

    return jax.vmap(per_point)(X)


def laplacian(u, params, X):
    """``Δu = Σ_k ∂²u/∂x_k²`` at each point (shape ``(N,)``)."""
    return jnp.sum(second_derivs(u, params, X), axis=1)


def normal_derivative(u, params, X, normals):
    """Directional derivative ``∂u/∂n = ∇u · n`` at each point of ``X``.

    ``normals`` has shape ``(N, d)`` (need not be normalised; the caller
    supplies unit normals when a true normal derivative is wanted).
    """
    g = grad_scalar(u, params, X)
    return jnp.sum(g * jnp.asarray(normals), axis=1)


def poisson_residual(u, params, X, f):
    """Strong-form residual of ``-Δu = f``: ``r = -Δu - f``.

    ``f`` may be a callable ``f(X) -> (N,)`` or an array of values at ``X``.
    """
    X = jnp.atleast_2d(X)
    lap = laplacian(u, params, X)
    fv = f(X) if callable(f) else jnp.asarray(f)
    return -lap - fv


def divergence_form_residual(u, params, X, a, grad_a, c, f):
    """Residual of ``-∇·(a ∇u) + c u - f`` for *smooth* ``a``.

    ``-∇·(a∇u) = -a Δu - ∇a·∇u``.  Pass ``a``, ``grad_a`` (shape ``(N, d)``),
    ``c``, ``f`` either as callables of ``X`` or as arrays.  This routine is for
    smooth-coefficient regions; discontinuous interfaces are handled piecewise
    (one field per subdomain) by the interface driver.
    """
    X = jnp.atleast_2d(X)

    def _val(q):
        return q(X) if callable(q) else jnp.asarray(q)

    av = _val(a)
    cv = _val(c)
    fv = _val(f)
    ga = grad_a(X) if callable(grad_a) else jnp.asarray(grad_a)

    lap = laplacian(u, params, X)
    gu = grad_scalar(u, params, X)
    div_au = av * lap + jnp.sum(ga * gu, axis=1)
    uvals = jax.vmap(lambda x: u(params, x))(X)
    return -div_au + cv * uvals - fv
