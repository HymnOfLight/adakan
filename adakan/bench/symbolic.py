r"""Symbolic verification of the benchmark exact solutions (anti-fabrication).

The plan mandates that every closed-form benchmark solution be machine-checked
with a computer-algebra system before it is trusted.  This module uses SymPy to
confirm, symbolically, that:

* B1 ``u = r^{2/3} sin(2 theta / 3)`` is harmonic (``Delta u = 0``);
* B2 ``u_i`` satisfies ``-a_i Delta u_i = -9 r = f`` in each region and meets
  the transmission conditions ``[u] = 0`` and ``[a du/dn] = 0`` on ``r = r0``.

Each public function returns ``True`` on success; :func:`run_all` returns a
dictionary of all checks so it can be used both in tests and as a script.
"""

from __future__ import annotations

import sympy as sp


def _polar_laplacian(expr, r, theta):
    """2D Laplacian in polar coordinates of ``expr(r, theta)``."""
    return (sp.diff(r * sp.diff(expr, r), r) / r
            + sp.diff(expr, theta, 2) / r ** 2)


def verify_b1_harmonic() -> bool:
    r, theta = sp.symbols("r theta", positive=True)
    a = sp.Rational(2, 3)
    u = r ** a * sp.sin(a * theta)
    lap = sp.simplify(_polar_laplacian(u, r, theta))
    return lap == 0


def verify_b2_pde() -> bool:
    """``-a_i Delta u_i = f = -9 r`` on each side of the interface."""
    r = sp.symbols("r", positive=True)
    a1, a2, r0 = sp.symbols("a1 a2 r0", positive=True)
    theta = sp.symbols("theta")

    u1 = r ** 3 / a1
    u2 = r ** 3 / a2 + r0 ** 3 * (1 / a1 - 1 / a2)

    lap1 = sp.simplify(_polar_laplacian(u1, r, theta))
    lap2 = sp.simplify(_polar_laplacian(u2, r, theta))

    f = -9 * r
    ok1 = sp.simplify(-a1 * lap1 - f) == 0
    ok2 = sp.simplify(-a2 * lap2 - f) == 0
    return bool(ok1 and ok2)


def verify_b2_continuity() -> bool:
    """``[u]_Gamma = 0`` at ``r = r0``."""
    a1, a2, r0 = sp.symbols("a1 a2 r0", positive=True)
    u1 = r0 ** 3 / a1
    u2 = r0 ** 3 / a2 + r0 ** 3 * (1 / a1 - 1 / a2)
    return sp.simplify(u1 - u2) == 0


def verify_b2_flux() -> bool:
    """``[a du/dr]_Gamma = 0`` at ``r = r0``."""
    r = sp.symbols("r", positive=True)
    a1, a2, r0 = sp.symbols("a1 a2 r0", positive=True)
    u1 = r ** 3 / a1
    u2 = r ** 3 / a2
    flux1 = a1 * sp.diff(u1, r)
    flux2 = a2 * sp.diff(u2, r)
    jump = sp.simplify((flux1 - flux2).subs(r, r0))
    return jump == 0


def run_all() -> dict:
    return {
        "b1_harmonic": verify_b1_harmonic(),
        "b2_pde": verify_b2_pde(),
        "b2_continuity": verify_b2_continuity(),
        "b2_flux": verify_b2_flux(),
    }


if __name__ == "__main__":  # pragma: no cover
    results = run_all()
    for name, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(results.values()):
        raise SystemExit(1)
