import numpy as np
import jax.numpy as jnp

from adakan.losses.bc import HardDirichlet1D, HardDirichletBox


def test_hard_dirichlet_1d_satisfies_endpoints():
    bc = HardDirichlet1D(0.0, 1.0, ga=0.0, gb=1.0)

    def raw(params, x):
        return jnp.asarray(3.7)  # arbitrary nonzero field

    u = bc.wrap(raw)
    assert abs(float(u(None, jnp.array([0.0]))) - 0.0) < 1e-12
    assert abs(float(u(None, jnp.array([1.0]))) - 1.0) < 1e-12
    # interior is lift + distance * raw, both nonzero
    assert float(u(None, jnp.array([0.5]))) != 0.5


def test_hard_dirichlet_box_homogeneous_on_boundary():
    bc = HardDirichletBox(0.0, 1.0, 0.0, 1.0)

    def raw(params, xy):
        return jnp.asarray(2.0)

    u = bc.wrap(raw)
    for xy in [[0.0, 0.5], [1.0, 0.3], [0.4, 0.0], [0.6, 1.0]]:
        assert abs(float(u(None, jnp.array(xy)))) < 1e-12
    assert abs(float(u(None, jnp.array([0.5, 0.5])))) > 0.0
