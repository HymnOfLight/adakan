import numpy as np
import pytest
import jax.numpy as jnp

from adakan.bench import b2_interface as b2bench
from adakan.exp import b2_interface as b2
from adakan.losses.operators import laplacian


def _exact_field(a1, a2):
    def u(params, xy):
        x, y = xy[0], xy[1]
        r = jnp.sqrt(x * x + y * y)
        return jnp.where(r <= b2bench.R0, r ** 3 / a1,
                         r ** 3 / a2 + b2bench.R0 ** 3 * (1 / a1 - 1 / a2))
    return u


def test_b2_interior_residual_zero_for_exact_solution():
    """The piecewise residual -a_i Δu_i - f must vanish on the exact solution."""
    a1, a2 = 1.0, 10.0
    u = _exact_field(a1, a2)
    rng = np.random.default_rng(0)
    P = rng.uniform(-1, 1, size=(3000, 2))
    r = np.hypot(P[:, 0], P[:, 1])
    X1 = P[(r < b2bench.R0) & (r > 0.05)]
    X2 = P[r > b2bench.R0]

    res1 = -a1 * np.asarray(laplacian(u, None, jnp.asarray(X1))) \
        - np.asarray(b2bench.source(X1[:, 0], X1[:, 1]))
    res2 = -a2 * np.asarray(laplacian(u, None, jnp.asarray(X2))) \
        - np.asarray(b2bench.source(X2[:, 0], X2[:, 1]))
    assert np.max(np.abs(res1)) < 1e-8
    assert np.max(np.abs(res2)) < 1e-8


def test_b2_sampling_partition_and_normals():
    rng = np.random.default_rng(1)
    X1, X2, Xif, normals, Xb = b2.sample(2000, 100, 100, rng)
    r1 = np.hypot(X1[:, 0], X1[:, 1])
    r2 = np.hypot(X2[:, 0], X2[:, 1])
    assert np.all(r1 < b2bench.R0)
    assert np.all(r2 >= b2bench.R0)
    # interface points lie on r = r0, normals are unit
    assert np.allclose(np.hypot(Xif[:, 0], Xif[:, 1]), b2bench.R0)
    assert np.allclose(np.hypot(normals[:, 0], normals[:, 1]), 1.0)


@pytest.mark.slow
def test_b2_adaptive_solve_runs_and_reduces_loss():
    res = b2.solve(a1=1.0, a2=10.0, width=2, n_intervals=3, n_int=400, n_if=50,
                   n_bnd=50, outer_cycles=2, inner_steps=30, lr=3e-3,
                   reheat_steps=10, adapt_mode="local", seed=0)
    hist = res["history"]
    assert hist[-1]["loss"] < hist[0]["loss"]
    assert np.isfinite(res["metrics"]["rel_l2"])
