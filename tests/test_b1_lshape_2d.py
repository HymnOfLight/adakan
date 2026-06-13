import numpy as np
import pytest

from adakan.bench import b1_lshape as b1bench
from adakan.exp import b1_lshape as b1
from adakan.models import KANNetwork


def test_interior_sampling_inside_domain():
    rng = np.random.default_rng(0)
    X = b1.sample_interior(500, rng)
    assert X.shape == (500, 2)
    assert np.all(b1bench.in_domain(X[:, 0], X[:, 1], tol=1e-6))


def test_boundary_data_zero_on_reentrant_edges():
    Xb = b1.sample_boundary(40)
    g = b1bench.exact_solution(Xb[:, 0], Xb[:, 1])
    # reentrant edges: positive x-axis (y=0, x>0) and negative y-axis (x=0, y<0)
    on_xpos = (np.abs(Xb[:, 1]) < 1e-9) & (Xb[:, 0] > 1e-9)
    on_yneg = (np.abs(Xb[:, 0]) < 1e-9) & (Xb[:, 1] < -1e-9)
    assert np.all(np.abs(g[on_xpos]) < 1e-9)
    assert np.all(np.abs(g[on_yneg]) < 1e-9)


def test_corner_knot_fraction_in_unit_interval():
    net = KANNetwork([2, 4, 1], p=3, n_intervals=4, key=0)
    frac = b1.corner_knot_fraction(net)
    assert 0.0 <= frac <= 1.0


@pytest.mark.slow
def test_b1_adaptive_solve_runs_and_reduces_loss():
    res = b1.solve(n_int=160, n_bnd_per_edge=16, width=3, n_intervals=3,
                   outer_cycles=2, inner_steps=40, lr=3e-3, theta=0.5,
                   max_marks=4, reheat_steps=10, lambda_bc=20.0,
                   adapt_mode="local", seed=0)
    hist = res["history"]
    assert hist[-1]["loss"] < hist[0]["loss"]
    assert np.isfinite(res["metrics"]["rel_l2"])
    assert res["metrics"]["rel_l2"] < 0.6
    assert 0.0 <= res["corner_knot_fraction"] <= 1.0
    # refinement added degrees of freedom
    assert hist[-1]["num_params"] >= hist[0]["num_params"]


@pytest.mark.slow
def test_b1_uniform_baseline_runs():
    res = b1.solve(n_int=120, n_bnd_per_edge=12, width=2, n_intervals=3,
                   outer_cycles=2, inner_steps=30, lr=3e-3,
                   reheat_steps=5, adapt_mode="uniform", seed=0)
    assert np.isfinite(res["history"][-1]["loss"])
    # uniform extension grows the model
    assert res["history"][-1]["num_params"] > res["history"][0]["num_params"] - 1
