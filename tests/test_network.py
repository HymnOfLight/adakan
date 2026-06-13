import numpy as np
import jax.numpy as jnp

from adakan.models import KANNetwork


def test_forward_shapes_and_activations():
    net = KANNetwork([2, 3, 1], p=3, n_intervals=6, key=0)
    params = net.init_params()
    X = np.array([[0.1, -0.2], [0.5, 0.5], [-0.9, 0.9]])
    out, acts = net.forward_with_activations(params, X)
    assert out.shape == (3, 1)
    assert len(acts) == 2
    assert acts[0].shape == (3, 2)
    assert acts[1].shape == (3, 3)
    assert np.all(np.isfinite(np.asarray(out)))


def test_refine_edge_is_lossless():
    net = KANNetwork([1, 1], p=3, n_intervals=5, input_domain=(0.0, 1.0),
                     key=1, init_scale=0.5)
    params = net.init_params()
    X = np.linspace(0.0, 1.0, 200).reshape(-1, 1)
    y0 = np.asarray(net.forward(params, X))

    n0 = net.num_params(params)
    new_params, old_len, new_len = net.refine_edge(params, 0, 0, 0, 0.37)
    assert new_len == old_len + 1
    assert net.num_params(new_params) == n0 + 1

    y1 = np.asarray(net.forward(new_params, X))
    assert np.max(np.abs(y0 - y1)) < 1e-11


def test_interval_helpers_consistent():
    net = KANNetwork([1, 1], p=3, n_intervals=4, input_domain=(0.0, 1.0), key=0)
    n_int = net.num_intervals(0, 0, 0)
    assert n_int == 4
    # midpoints of the 4 uniform intervals on [0,1]
    mids = [net.edge_interval_midpoint(0, 0, 0, k) for k in range(n_int)]
    assert np.allclose(mids, [0.125, 0.375, 0.625, 0.875])
    # interval_of maps points back to the right interval
    z = np.array([0.1, 0.3, 0.6, 0.9])
    idx = net.interval_of(0, 0, 0, z)
    assert list(idx) == [0, 1, 2, 3]
