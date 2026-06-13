import numpy as np
import pytest

from adakan.splines import (
    open_uniform_knots,
    knot_domain,
    num_basis,
    bspline_basis_matrix,
    eval_spline,
    eval_spline_deriv,
)


@pytest.mark.parametrize("p", [1, 2, 3, 4])
@pytest.mark.parametrize("n_intervals", [1, 4, 8])
def test_partition_of_unity(p, n_intervals):
    t = open_uniform_knots(p, n_intervals, -1.0, 2.0)
    lo, hi = knot_domain(t, p)
    xs = np.linspace(lo, hi, 257)
    B = np.asarray(bspline_basis_matrix(t, p, xs))
    assert B.shape == (xs.size, num_basis(t, p))
    sums = B.sum(axis=1)
    assert np.max(np.abs(sums - 1.0)) < 1e-12


@pytest.mark.parametrize("p", [2, 3])
def test_basis_nonnegative(p):
    t = open_uniform_knots(p, 6, 0.0, 1.0)
    xs = np.linspace(*knot_domain(t, p), 200)
    B = np.asarray(bspline_basis_matrix(t, p, xs))
    assert B.min() >= -1e-12


def test_constant_reproduction():
    # A spline with all coefficients equal reproduces that constant exactly.
    p = 3
    t = open_uniform_knots(p, 5, -1.0, 1.0)
    n = num_basis(t, p)
    c = np.full(n, 2.5)
    xs = np.linspace(*knot_domain(t, p), 123)
    y = np.asarray(eval_spline(t, c, p, xs))
    assert np.max(np.abs(y - 2.5)) < 1e-12


@pytest.mark.parametrize("p", [3, 4])
def test_first_derivative_matches_finite_difference(p):
    t = open_uniform_knots(p, 7, 0.0, 1.0)
    n = num_basis(t, p)
    rng = np.random.default_rng(p)
    c = rng.standard_normal(n)
    xs = np.linspace(0.05, 0.95, 60)
    h = 1e-6
    analytic = np.asarray(eval_spline_deriv(t, c, p, xs, 1))
    fd = (np.asarray(eval_spline(t, c, p, xs + h))
          - np.asarray(eval_spline(t, c, p, xs - h))) / (2 * h)
    assert np.max(np.abs(analytic - fd)) < 1e-6


def test_second_derivative_matches_finite_difference():
    p = 3
    t = open_uniform_knots(p, 7, 0.0, 1.0)
    n = num_basis(t, p)
    rng = np.random.default_rng(1)
    c = rng.standard_normal(n)
    xs = np.linspace(0.1, 0.9, 50)
    h = 1e-4
    analytic = np.asarray(eval_spline_deriv(t, c, p, xs, 2))
    fd = (np.asarray(eval_spline(t, c, p, xs + h))
          - 2 * np.asarray(eval_spline(t, c, p, xs))
          + np.asarray(eval_spline(t, c, p, xs - h))) / h ** 2
    assert np.max(np.abs(analytic - fd)) < 1e-3


def test_derivative_above_degree_is_zero():
    p = 2
    t = open_uniform_knots(p, 4, 0.0, 1.0)
    n = num_basis(t, p)
    c = np.random.default_rng(0).standard_normal(n)
    xs = np.linspace(*knot_domain(t, p), 30)
    d = np.asarray(eval_spline_deriv(t, c, p, xs, p + 1))
    assert np.max(np.abs(d)) < 1e-10
