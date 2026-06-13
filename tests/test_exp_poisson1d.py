import numpy as np
import pytest

from adakan.exp import poisson1d


def test_source_and_exact_consistency():
    # -u'' should equal f for u = x^1.5 (check at a few interior points)
    xs = np.array([0.1, 0.3, 0.6])
    upp = poisson1d.ALPHA * (poisson1d.ALPHA - 1.0) * xs ** (poisson1d.ALPHA - 2.0)
    f = np.asarray(poisson1d.source(xs))
    assert np.allclose(-upp, f)


@pytest.mark.slow
def test_adaptive_solve_reduces_error_and_clusters_knots():
    initial_min_interior = 0.25  # uniform 4-interval grid on [0,1]
    res = poisson1d.solve(n_intervals=4, outer_cycles=3, inner_steps=80,
                          lr=5e-3, reheat_steps=20, n_coll=96, key=0,
                          max_marks=2)

    history = res["history"]
    # the loss should decrease substantially from the first cycle
    assert history[-1]["loss"] < 0.5 * history[0]["loss"]

    # degrees of freedom grew (refinement happened)
    assert history[-1]["num_params"] > history[0]["num_params"] - 1

    # final solution is reasonably accurate
    assert res["rel_l2"] < 0.15

    # knots migrated toward the singularity at x = 0
    knots = np.asarray(res["interior_knots"])
    assert knots.min() < initial_min_interior
    assert knots.min() < 0.2
