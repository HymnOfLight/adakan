import numpy as np
import jax.numpy as jnp

from adakan.losses.operators import (
    grad_scalar,
    second_derivs,
    laplacian,
    poisson_residual,
    divergence_form_residual,
)


def test_second_derivative_of_quadratic():
    # u = x0^2 + 3 x1^2  -> d2/dx0^2 = 2, d2/dx1^2 = 6
    def u(params, x):
        return x[0] ** 2 + 3.0 * x[1] ** 2

    X = np.array([[0.1, 0.2], [-0.5, 0.7]])
    d2 = np.asarray(second_derivs(u, None, X))
    assert np.allclose(d2[:, 0], 2.0)
    assert np.allclose(d2[:, 1], 6.0)


def test_laplacian_harmonic_is_zero():
    # u = x0^2 - x1^2 is harmonic.
    def u(params, x):
        return x[0] ** 2 - x[1] ** 2

    X = np.array([[0.3, 0.4], [1.0, -2.0]])
    lap = np.asarray(laplacian(u, None, X))
    assert np.allclose(lap, 0.0, atol=1e-10)


def test_gradient_matches_analytic():
    def u(params, x):
        return jnp.sin(x[0]) * x[1]

    X = np.array([[0.3, 2.0], [1.1, -0.5]])
    g = np.asarray(grad_scalar(u, None, X))
    expected = np.stack([np.cos(X[:, 0]) * X[:, 1], np.sin(X[:, 0])], axis=1)
    assert np.allclose(g, expected, atol=1e-8)


def test_poisson_residual_zero_for_exact():
    # u = sin(pi x0) sin(pi x1); -Delta u = 2 pi^2 u = f
    def u(params, x):
        return jnp.sin(jnp.pi * x[0]) * jnp.sin(jnp.pi * x[1])

    X = np.array([[0.25, 0.25], [0.5, 0.5], [0.3, 0.8]])

    def f(Xb):
        Xb = np.asarray(Xb)
        return 2 * np.pi ** 2 * np.sin(np.pi * Xb[:, 0]) * np.sin(np.pi * Xb[:, 1])

    r = np.asarray(poisson_residual(u, None, X, f))
    assert np.max(np.abs(r)) < 1e-8


def test_divergence_form_residual_constant_coeff():
    # a const -> -a Delta u + c u - f, check with manufactured solution.
    a0, c0 = 2.0, 1.5

    def u(params, x):
        return x[0] ** 2 + x[1] ** 2  # Delta u = 4

    X = np.array([[0.2, 0.3], [0.7, -0.1]])
    uvals = X[:, 0] ** 2 + X[:, 1] ** 2

    def f(Xb):
        Xb = np.asarray(Xb)
        return -a0 * 4.0 + c0 * (Xb[:, 0] ** 2 + Xb[:, 1] ** 2)

    r = np.asarray(divergence_form_residual(
        u, None, X, a=a0, grad_a=np.zeros_like(X), c=c0, f=f))
    assert np.max(np.abs(r)) < 1e-8
