import numpy as np

from adakan.exp.metrics import (
    relative_l2,
    relative_h1_seminorm,
    relative_energy,
    all_metrics,
)


def test_relative_l2_zero_for_exact():
    u = np.array([1.0, 2.0, 3.0])
    assert relative_l2(u, u) < 1e-15


def test_relative_l2_known_value():
    u_ex = np.array([3.0, 4.0])      # ||u_ex|| = 5
    u_pred = np.array([3.0, 0.0])    # error = (0,4) -> ||e|| = 4
    assert abs(relative_l2(u_pred, u_ex) - 4.0 / 5.0) < 1e-12


def test_relative_h1_zero_for_exact():
    g = np.array([[1.0, 0.0], [0.0, 2.0]])
    assert relative_h1_seminorm(g, g) < 1e-15


def test_relative_energy_scales_with_coefficient():
    grad_ex = np.array([[1.0, 0.0], [1.0, 0.0]])
    grad_pred = np.array([[0.0, 0.0], [0.0, 0.0]])  # 100% gradient error
    a = np.array([2.0, 2.0])
    # error == exact in energy norm -> relative energy = 1
    assert abs(relative_energy(grad_pred, grad_ex, a) - 1.0) < 1e-12


def test_all_metrics_keys():
    u = np.array([1.0, 2.0])
    g = np.array([[1.0, 1.0], [0.0, 1.0]])
    a = np.array([1.0, 1.0])
    m = all_metrics(u, u, g, g, a=a)
    assert set(m) == {"rel_l2", "rel_h1", "rel_energy"}
