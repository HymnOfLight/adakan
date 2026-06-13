import numpy as np
import pytest

from adakan.splines import (
    open_uniform_knots,
    knot_domain,
    num_basis,
    eval_spline,
    eval_spline_deriv,
    insert_knot,
    find_span,
)


@pytest.mark.parametrize("p", [1, 2, 3, 4])
@pytest.mark.parametrize("u", [0.013, 0.37, 0.5, 0.831, 0.999])
def test_insertion_is_lossless(p, u):
    """Core guarantee: Boehm insertion leaves the function pointwise unchanged."""
    t = open_uniform_knots(p, 6, 0.0, 1.0)
    n = num_basis(t, p)
    rng = np.random.default_rng(int(u * 1000) + p)
    c = rng.standard_normal(n)

    t2, c2 = insert_knot(t, c, p, u)

    # Knot vector grew by exactly one; coefficient count grew by one.
    assert len(t2) == len(t) + 1
    assert c2.shape[0] == c.shape[0] + 1

    xs = np.linspace(*knot_domain(t, p), 401)
    y0 = np.asarray(eval_spline(t, c, p, xs))
    y1 = np.asarray(eval_spline(t2, c2, p, xs))
    assert np.max(np.abs(y0 - y1)) < 1e-12


@pytest.mark.parametrize("p", [2, 3])
def test_insertion_preserves_derivatives(p):
    t = open_uniform_knots(p, 5, -1.0, 1.0)
    n = num_basis(t, p)
    c = np.random.default_rng(7).standard_normal(n)
    t2, c2 = insert_knot(t, c, p, 0.21)
    xs = np.linspace(-0.95, 0.95, 200)
    d0 = np.asarray(eval_spline_deriv(t, c, p, xs, 1))
    d1 = np.asarray(eval_spline_deriv(t2, c2, p, xs, 1))
    assert np.max(np.abs(d0 - d1)) < 1e-10


def test_repeated_insertion_lossless():
    p = 3
    t = open_uniform_knots(p, 4, 0.0, 1.0)
    n = num_basis(t, p)
    c = np.random.default_rng(3).standard_normal(n)
    xs = np.linspace(*knot_domain(t, p), 300)
    y0 = np.asarray(eval_spline(t, c, p, xs))
    for u in [0.1, 0.55, 0.92, 0.33, 0.78]:
        t, c = insert_knot(t, c, p, u)
    y1 = np.asarray(eval_spline(t, c, p, xs))
    assert np.max(np.abs(y0 - y1)) < 1e-11


def test_find_span_bounds():
    p = 3
    t = open_uniform_knots(p, 6, 0.0, 1.0)
    n = num_basis(t, p)
    for u in np.linspace(0.0, 1.0, 25):
        k = find_span(t, p, u)
        assert p <= k <= n - 1


def test_insert_outside_domain_raises():
    p = 3
    t = open_uniform_knots(p, 4, 0.0, 1.0)
    c = np.zeros(num_basis(t, p))
    with pytest.raises(ValueError):
        insert_knot(t, c, p, 1.5)
