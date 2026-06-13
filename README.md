# AdaKAN

Residual-driven **free-knot adaptive spline KAN–PINN** solver for 2D elliptic
problems with corner singularities and discontinuous-coefficient interfaces.

This repository implements the research plan in
[`topic1_adakan_plan.tex`](topic1_adakan_plan.tex). The central idea is to port
the adaptive-FEM loop

```
SOLVE → ESTIMATE → MARK → REFINE → COARSEN
```

onto the **internal knot vectors** of a spline Kolmogorov–Arnold network: PDE
residual indicators drive *local, non-uniform* knot insertion/deletion, in
contrast to the *global uniform* grid extension used by existing PIKANs. Knot
insertion uses **Boehm's algorithm**, which is *lossless* (the represented
function is pointwise unchanged), so refinement introduces no loss spike and
training resumes seamlessly.

## Status

The verified spline core (plan weeks W3–W6) and the **residual-driven adaptive
loop** (plan weeks W7–W11, the core algorithmic contribution) are implemented
and tested, together with an end-to-end 1-D demonstration showing knots
clustering toward a singularity.

| Module | Status | Contents |
| --- | --- | --- |
| `adakan.splines` | ✅ implemented + tested | non-uniform B-spline evaluation, analytic derivatives, Boehm lossless insertion, least-squares knot removal |
| `adakan.models` | ✅ implemented + tested | `SplineEdge`, `SplineKANLayer`, and trainable `KANNetwork` with per-edge knot vectors + lossless `refine_edge` |
| `adakan.bench` | ✅ implemented + tested | B1 (L-shape corner), B2 (circular interface) exact solutions + SymPy symbolic verification |
| `adakan.losses` | ✅ implemented + tested | autodiff differential operators, strong-form PDE residual, hard-Dirichlet (distance-function) wrappers, gradient-norm λ-balancing |
| `adakan.adapt` | ✅ implemented + tested | residual-attribution indicators (ESTIMATE), Dörfler marking (MARK), Boehm refinement with optimizer-moment migration (REFINE), least-squares coarsening (COARSEN), uniform-extension baseline, and the `AdaKANSolver` driver |
| `adakan.exp` | ✅ 1-D + 2-D drivers | `poisson1d` (singular Poisson), `metrics` (rel L²/H¹/energy), `elliptic2d` (generic 2-D Poisson driver, local vs. uniform modes), `b1_lshape` (corner singularity), `b2_interface` (piecewise interface). B3 holes harness + statistical protocol next |

### End-to-end demonstration (1-D singular Poisson)

`adakan.exp.poisson1d` solves `-u'' = f` on `(0,1)` with exact solution
`u = x^{1.5}` (so `u''` blows up like `x^{-1/2}` at the origin). Running the
adaptive loop:

```python
import jax; jax.config.update("jax_enable_x64", True)
from adakan.exp import poisson1d
res = poisson1d.solve(n_intervals=4, outer_cycles=4, inner_steps=120, verbose=True)
print(res["rel_l2"], res["interior_knots"])
```

drives the relative L² error from ~0.2 to ~8e-4 while the interior knots migrate
into a **geometric cascade toward the singularity**
(`[0.031, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.75]`) — the behaviour the plan's
1-D approximation-rate proposition (claim C3) predicts, obtained here purely
from the PDE residual indicator with no knowledge of where the singularity is.

### 2-D drivers (B1 corner, B2 interface)

`adakan.exp.elliptic2d` is a geometry-agnostic 2-D Poisson driver with soft
Dirichlet BCs and a single switch (`adapt_mode="local"` for AdaKAN vs.
`"uniform"` for the jaxKAN-style global-extension baseline), enabling the
parameter-matched comparison of the plan (claim C2).

* `adakan.exp.b1_lshape` solves the L-shape corner singularity
  `u = r^{2/3} sin(2θ/3)`. A representative adaptive run reaches
  `rel_l2 ≈ 0.03` and places ~60% of its first-layer interior knots within `0.3`
  of the reentrant corner — residual-driven clustering toward the corner.
* `adakan.exp.b2_interface` implements the plan's **piecewise interface scheme**
  (one KAN per subdomain coupled by `[u]=0`, `[a∂ₙu]=0` on the circular
  interface). The piecewise strong-form residual is verified to vanish
  (`< 1e-8`) on the analytic solution.

Both are tested by fast unit tests (sampling, geometry, residual correctness)
plus `slow`-marked end-to-end smoke solves.

## Installation

```bash
pip install -e ".[dev]"
```

Core dependencies are NumPy and JAX; SymPy and pytest are dev dependencies.

> **Precision note.** The losslessness guarantees require double precision.
> Enable it before creating any JAX array:
>
> ```python
> import jax; jax.config.update("jax_enable_x64", True)
> ```
>
> The test suite does this automatically in `tests/conftest.py`.

## Quick start

```python
import jax; jax.config.update("jax_enable_x64", True)
import numpy as np
from adakan.models import SplineEdge

# A cubic KAN edge on a uniform knot vector, then a lossless refinement.
edge = SplineEdge.uniform(p=3, n_intervals=6, a=0.0, b=1.0,
                          coeffs=np.random.randn(9), w_b=0.5)
refined = edge.refine(0.41)            # Boehm knot insertion at u = 0.41

xs = np.linspace(0, 1, 200)
print(np.max(np.abs(np.asarray(edge.eval(xs)) - np.asarray(refined.eval(xs)))))
# -> ~1e-16  (refinement is lossless)
```

Verify the benchmark exact solutions symbolically:

```bash
python -m adakan.bench.symbolic
```

## Tests

```bash
pytest                 # full suite (includes a ~40s end-to-end adaptive solve)
pytest -m "not slow"   # fast subset only
```

The suite covers, among others:

* **partition of unity** and non-negativity of the B-spline basis;
* analytic spline derivatives **cross-checked against finite differences**;
* **Boehm insertion losslessness** (`‖φ_before − φ_after‖∞ < 1e-12`), including
  repeated insertion and preservation of derivatives;
* knot-removal least-squares projection with roll-back;
* edge / network `refine` losslessness with the SiLU residual branch active;
* **symbolic** confirmation that B1 is harmonic and B2 satisfies its PDE and
  the `[u]=0`, `[a ∂ₙu]=0` transmission conditions;
* autodiff differential operators (gradient, Laplacian, residuals) against
  manufactured solutions; hard-Dirichlet boundary satisfaction;
* residual-attribution indicators concentrating where the residual is large,
  Dörfler bulk marking, refinement losslessness + optimizer-moment migration;
* an **end-to-end adaptive solve** asserting error reduction and knot clustering.

## Layout

```
adakan/
  splines/   bspline.py, insert.py, remove.py
  models/    edge.py, kan.py, network.py
  losses/    operators.py, bc.py, balance.py
  adapt/     estimate.py, mark.py, refine.py, coarsen.py, loop.py
  bench/     b1_lshape.py, b2_interface.py, symbolic.py
  exp/       poisson1d.py, metrics.py, elliptic2d.py, b1_lshape.py, b2_interface.py
tests/
```

## Honesty guardrails (from the plan)

The project does **not** claim to be the first KAN-in-PINN work, nor to beat
adaptive FEM in wall-clock terms. Approximation-rate claims are restricted to
the 1D settings where they are proved, and all benchmark solutions are
machine-verified before use.
