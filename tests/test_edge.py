import numpy as np

from adakan.models import SplineEdge, SplineKANLayer, silu


def test_edge_refine_lossless_with_silu_branch():
    p = 3
    rng = np.random.default_rng(0)
    n_intervals = 6
    edge = SplineEdge.uniform(p, n_intervals, 0.0, 1.0,
                              coeffs=rng.standard_normal(n_intervals + p),
                              w_b=0.7)
    refined = edge.refine(0.41)
    assert refined.num_coeffs == edge.num_coeffs + 1

    xs = np.linspace(*edge.domain, 300)
    y0 = np.asarray(edge.eval(xs))
    y1 = np.asarray(refined.eval(xs))
    assert np.max(np.abs(y0 - y1)) < 1e-12

    d0 = np.asarray(edge.deriv(xs, 1))
    d1 = np.asarray(refined.deriv(xs, 1))
    assert np.max(np.abs(d0 - d1)) < 1e-10


def test_edge_derivative_matches_finite_difference():
    p = 3
    rng = np.random.default_rng(1)
    n_intervals = 5
    edge = SplineEdge.uniform(p, n_intervals, -1.0, 1.0,
                              coeffs=rng.standard_normal(n_intervals + p),
                              w_b=0.4)
    xs = np.linspace(-0.9, 0.9, 80)
    h = 1e-6
    analytic = np.asarray(edge.deriv(xs, 1))
    fd = (np.asarray(edge.eval(xs + h)) - np.asarray(edge.eval(xs - h))) / (2 * h)
    assert np.max(np.abs(analytic - fd)) < 1e-6


def test_silu_values():
    x = np.array([0.0, 1.0, -1.0])
    expected = x * (1.0 / (1.0 + np.exp(-x)))
    got = np.asarray(silu(x))
    assert np.allclose(got, expected)


def test_kan_layer_forward_shape_and_finiteness():
    layer = SplineKANLayer(in_dim=2, out_dim=3, p=3, n_intervals=8, key=0)
    X = np.array([[0.1, -0.2], [0.5, 0.5], [-0.9, 0.9]])
    out = np.asarray(layer(X))
    assert out.shape == (3, 3)
    assert np.all(np.isfinite(out))
    assert layer.num_params > 0
