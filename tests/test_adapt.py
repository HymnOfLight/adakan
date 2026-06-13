import numpy as np

from adakan.models import KANNetwork
from adakan.adapt import (
    residual_indicators,
    flatten_indicators,
    dorfler_mark,
    apply_refinement,
)
from adakan.adapt.loop import AdamState, zeros_like_params


def _net():
    return KANNetwork([1, 1], p=3, n_intervals=4, input_domain=(0.0, 1.0), key=0)


def test_indicator_concentrates_where_residual_large():
    net = _net()
    params = net.init_params()
    X = np.linspace(0.005, 1.0, 400).reshape(-1, 1)
    # residual decays away from x=0 -> indicator should peak in interval 0
    residual = 1.0 / (X[:, 0] + 0.02)
    ind = residual_indicators(net, params, X, residual)
    eta2 = ind[(0, 0, 0)]
    assert eta2.shape[0] == net.num_intervals(0, 0, 0)
    assert int(np.argmax(eta2)) == 0
    assert eta2[0] > eta2[-1]


def test_dorfler_selects_minimal_high_indicator_set():
    # one dominant interval should be selected first and satisfy theta alone
    indicators = {(0, 0, 0): np.array([100.0, 1.0, 1.0, 1.0])}
    marks = dorfler_mark(indicators, theta=0.5)
    assert marks == [((0, 0, 0), 0)]
    # small theta still returns at least one mark
    assert len(dorfler_mark(indicators, theta=0.01)) >= 1
    # empty / zero indicators -> no marks
    assert dorfler_mark({(0, 0, 0): np.zeros(4)}, theta=0.5) == []


def test_flatten_indicators_roundtrip():
    indicators = {(0, 0, 0): np.array([2.0, 5.0]), (0, 0, 1): np.array([1.0])}
    flat = flatten_indicators(indicators)
    assert (((0, 0, 0), 1, 5.0) in flat)
    assert len(flat) == 3


def test_apply_refinement_is_lossless_and_migrates_state():
    net = _net()
    params = net.init_params()
    state = AdamState(m=zeros_like_params(params), v=zeros_like_params(params), t=5)
    # give the (only) edge nonzero moments so we can check migration
    state.m["coeffs"][0][0][0] = state.m["coeffs"][0][0][0] + 1.0

    X = np.linspace(0.0, 1.0, 150).reshape(-1, 1)
    y0 = np.asarray(net.forward(params, X))

    marks = [((0, 0, 0), 0)]
    new_params, new_state, info = apply_refinement(net, params, state, marks)

    assert info["n_inserted"] == 1
    y1 = np.asarray(net.forward(new_params, X))
    assert np.max(np.abs(y0 - y1)) < 1e-11

    # moments for the refined edge are reset to zero and reshaped to match
    m_edge = np.asarray(new_state.m["coeffs"][0][0][0])
    assert m_edge.shape == np.asarray(new_params["coeffs"][0][0][0]).shape
    assert np.allclose(m_edge, 0.0)
    assert new_state.t == 5
