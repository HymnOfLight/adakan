"""Error metrics for the AdaKAN benchmarks.

All metrics are *relative* and computed on a supplied sample of the domain.
For the analytic benchmarks the sample is a dense quadrature/Monte-Carlo grid;
ratios of mean-squares make the (constant) sampling measure cancel, so a simple
mean is used.

* relative L2 error           ``||u - u_h||_2 / ||u||_2``
* relative H1 seminorm error  ``||grad(u - u_h)||_2 / ||grad u||_2``
* relative energy-norm error  ``|||u - u_h|||_a / |||u|||_a`` with
  ``|||v|||_a^2 = int a |grad v|^2 + c v^2``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["relative_l2", "relative_h1_seminorm", "relative_energy", "all_metrics"]


def relative_l2(u_pred, u_exact, weights=None) -> float:
    u_pred = np.asarray(u_pred, dtype=float)
    u_exact = np.asarray(u_exact, dtype=float)
    w = 1.0 if weights is None else np.asarray(weights, dtype=float)
    num = np.sqrt(np.sum(w * (u_pred - u_exact) ** 2))
    den = np.sqrt(np.sum(w * u_exact ** 2))
    return float(num / den)


def relative_h1_seminorm(grad_pred, grad_exact, weights=None) -> float:
    grad_pred = np.asarray(grad_pred, dtype=float)
    grad_exact = np.asarray(grad_exact, dtype=float)
    w = 1.0 if weights is None else np.asarray(weights, dtype=float)[:, None]
    num = np.sqrt(np.sum(w * (grad_pred - grad_exact) ** 2))
    den = np.sqrt(np.sum(w * grad_exact ** 2))
    return float(num / den)


def relative_energy(grad_pred, grad_exact, a, u_pred=None, u_exact=None, c=None,
                    weights=None) -> float:
    grad_pred = np.asarray(grad_pred, dtype=float)
    grad_exact = np.asarray(grad_exact, dtype=float)
    a = np.asarray(a, dtype=float)
    w = np.ones(grad_pred.shape[0]) if weights is None else np.asarray(weights, dtype=float)

    err_grad2 = np.sum((grad_pred - grad_exact) ** 2, axis=1)
    ex_grad2 = np.sum(grad_exact ** 2, axis=1)
    num = np.sum(w * a * err_grad2)
    den = np.sum(w * a * ex_grad2)
    if c is not None and u_pred is not None and u_exact is not None:
        c = np.asarray(c, dtype=float)
        u_pred = np.asarray(u_pred, dtype=float)
        u_exact = np.asarray(u_exact, dtype=float)
        num = num + np.sum(w * c * (u_pred - u_exact) ** 2)
        den = den + np.sum(w * c * u_exact ** 2)
    return float(np.sqrt(num / den))


def all_metrics(u_pred, u_exact, grad_pred=None, grad_exact=None, a=None, c=None,
                weights=None) -> dict:
    out = {"rel_l2": relative_l2(u_pred, u_exact, weights)}
    if grad_pred is not None and grad_exact is not None:
        out["rel_h1"] = relative_h1_seminorm(grad_pred, grad_exact, weights)
        if a is not None:
            out["rel_energy"] = relative_energy(
                grad_pred, grad_exact, a, u_pred, u_exact, c, weights)
    return out
