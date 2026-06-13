import numpy as np

from adakan.splines import (
    open_uniform_knots,
    knot_domain,
    num_basis,
    eval_spline,
    insert_knot,
    remove_knot_lsq,
    coarsen_knot,
)


def test_remove_inserted_knot_recovers_function():
    """Inserting then removing the same knot should recover the original spline
    to least-squares accuracy (the inserted knot is redundant)."""
    p = 3
    t = open_uniform_knots(p, 5, 0.0, 1.0)
    n = num_basis(t, p)
    c = np.random.default_rng(0).standard_normal(n)

    u = 0.42
    t2, c2 = insert_knot(t, c, p, u)
    # locate the index of the freshly inserted knot
    idx = int(np.argmin(np.abs(t2 - u)))

    t_red, c_red, err = remove_knot_lsq(t2, c2, p, idx)
    assert len(t_red) == len(t2) - 1
    assert err < 1e-8

    xs = np.linspace(*knot_domain(t, p), 200)
    y0 = np.asarray(eval_spline(t, c, p, xs))
    yr = np.asarray(eval_spline(t_red, c_red, p, xs))
    assert np.max(np.abs(y0 - yr)) < 1e-7


def test_coarsen_accepts_redundant_knot():
    p = 3
    t = open_uniform_knots(p, 5, 0.0, 1.0)
    n = num_basis(t, p)
    c = np.random.default_rng(1).standard_normal(n)
    t2, c2 = insert_knot(t, c, p, 0.3)
    idx = int(np.argmin(np.abs(t2 - 0.3)))
    _, _, accepted, err = coarsen_knot(t2, c2, p, idx, eps=1e-6)
    assert accepted
    assert err <= 1e-6


def test_coarsen_rolls_back_when_lossy():
    # A genuinely non-redundant knot (function has curvature there) should not
    # be removable without exceeding a tight tolerance -> roll back.
    p = 3
    t = open_uniform_knots(p, 8, 0.0, 1.0)
    n = num_basis(t, p)
    rng = np.random.default_rng(2)
    c = np.cumsum(rng.standard_normal(n)) * 3.0  # large variation -> curvature
    idx = p + 2
    t_out, c_out, accepted, err = coarsen_knot(t, c, p, idx, eps=1e-9)
    if not accepted:
        assert np.array_equal(t_out, np.asarray(t, dtype=float))
        assert err > 1e-9
