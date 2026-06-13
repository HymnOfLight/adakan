import numpy as np

from adakan.models import KANNetwork
from adakan.adapt import apply_uniform_refinement


def test_uniform_refinement_grows_every_edge_losslessly():
    net = KANNetwork([2, 3, 1], p=3, n_intervals=4, key=0, init_scale=0.3)
    params = net.init_params()
    X = np.random.default_rng(0).uniform(-1, 1, size=(120, 2))
    y0 = np.asarray(net.forward(params, X))

    counts0 = {(l, i, j): params["coeffs"][l][i][j].shape[0]
               for l in range(net.n_layers)
               for i in range(net.sizes[l])
               for j in range(net.sizes[l + 1])}

    new_params, _, info = apply_uniform_refinement(net, params, None)

    # every edge gained exactly n_intervals knots (4)
    for (l, i, j), c0 in counts0.items():
        assert new_params["coeffs"][l][i][j].shape[0] == c0 + 4
    assert info["n_inserted"] == net.num_edges * 4

    # refinement is lossless
    y1 = np.asarray(net.forward(new_params, X))
    assert np.max(np.abs(y0 - y1)) < 1e-10
