import numpy as np

from adakan.bench import b1_lshape, b2_interface, symbolic


def test_symbolic_verifications_pass():
    results = symbolic.run_all()
    assert all(results.values()), results


def test_b1_is_harmonic_numerically():
    # -Delta u = 0 away from the corner: check with a 5-point stencil.
    h = 1e-3
    pts = np.array([[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.3, 0.8]])
    for x, y in pts:
        lap = (b1_lshape.exact_solution(x + h, y)
               + b1_lshape.exact_solution(x - h, y)
               + b1_lshape.exact_solution(x, y + h)
               + b1_lshape.exact_solution(x, y - h)
               - 4 * b1_lshape.exact_solution(x, y)) / h ** 2
        assert abs(float(lap)) < 1e-3


def test_b1_gradient_matches_finite_difference():
    h = 1e-6
    x, y = 0.4, 0.6
    ux, uy = b1_lshape.exact_gradient(x, y)
    fx = (b1_lshape.exact_solution(x + h, y) - b1_lshape.exact_solution(x - h, y)) / (2 * h)
    fy = (b1_lshape.exact_solution(x, y + h) - b1_lshape.exact_solution(x, y - h)) / (2 * h)
    assert abs(float(ux) - float(fx)) < 1e-5
    assert abs(float(uy) - float(fy)) < 1e-5


def test_b1_domain_mask():
    # Removed wedge is the fourth quadrant (x>0, y<0).
    assert not bool(b1_lshape.in_domain(0.5, -0.5))
    assert bool(b1_lshape.in_domain(-0.5, -0.5))
    assert bool(b1_lshape.in_domain(0.5, 0.5))


def test_b2_jump_conditions_zero():
    for a1, a2 in [(1.0, 10.0), (1.0, 100.0), (2.0, 2000.0)]:
        assert abs(b2_interface.solution_jump(a1, a2)) < 1e-12
        assert abs(b2_interface.flux_jump(a1, a2)) < 1e-12


def test_b2_pde_residual_numerically():
    # -a Delta u - f = 0 on each side (away from interface), 5-point stencil.
    a1, a2 = 1.0, 100.0
    h = 1e-4
    for x, y in [(0.2, 0.1), (0.8, 0.0), (0.0, 0.7)]:
        u = lambda xx, yy: b2_interface.exact_solution(xx, yy, a1, a2)
        lap = (u(x + h, y) + u(x - h, y) + u(x, y + h) + u(x, y - h) - 4 * u(x, y)) / h ** 2
        a = float(b2_interface.coefficient(x, y, a1, a2))
        f = float(b2_interface.source(x, y))
        residual = -a * float(lap) - f
        assert abs(residual) < 1e-2


def test_b2_gradient_matches_finite_difference():
    a1, a2 = 1.0, 50.0
    h = 1e-6
    for x, y in [(0.2, 0.1), (0.7, 0.1)]:
        ux, uy = b2_interface.exact_gradient(x, y, a1, a2)
        u = lambda xx, yy: b2_interface.exact_solution(xx, yy, a1, a2)
        fx = (u(x + h, y) - u(x - h, y)) / (2 * h)
        fy = (u(x, y + h) - u(x, y - h)) / (2 * h)
        assert abs(float(ux) - float(fx)) < 1e-4
        assert abs(float(uy) - float(fy)) < 1e-4
