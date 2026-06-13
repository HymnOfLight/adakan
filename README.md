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

This commit lands the **foundation** (plan weeks W3–W6): a verified spline core,
the KAN edge built on it, the analytic benchmark definitions, and the mandatory
unit tests. The residual-driven adaptive loop (`adapt/`), PINN losses
(`losses/`), and the experiment harness (`exp/`) are the next milestones.

| Module | Status | Contents |
| --- | --- | --- |
| `adakan.splines` | ✅ implemented + tested | non-uniform B-spline evaluation, analytic derivatives, Boehm lossless insertion, least-squares knot removal |
| `adakan.models` | ✅ implemented + tested | `SplineEdge` (KAN edge with `refine`/`coarsen`), minimal `SplineKANLayer` |
| `adakan.bench` | ✅ implemented + tested | B1 (L-shape corner), B2 (circular interface) exact solutions + SymPy symbolic verification |
| `adakan.adapt` | ⏳ next | residual indicator, Dörfler marking, refiner, coarsener |
| `adakan.losses` | ⏳ next | strong-form / energy residual, hard-BC wrapper, λ-balancing |
| `adakan.exp` | ⏳ next | frozen configs, seeds, Pareto-curve harness |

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
pytest
```

The suite covers, among others:

* **partition of unity** and non-negativity of the B-spline basis;
* analytic spline derivatives **cross-checked against finite differences**;
* **Boehm insertion losslessness** (`‖φ_before − φ_after‖∞ < 1e-12`), including
  repeated insertion and preservation of derivatives;
* knot-removal least-squares projection with roll-back;
* edge `refine` losslessness with the SiLU residual branch active;
* **symbolic** confirmation that B1 is harmonic and B2 satisfies its PDE and
  the `[u]=0`, `[a ∂ₙu]=0` transmission conditions.

## Layout

```
adakan/
  splines/   bspline.py, insert.py, remove.py
  models/    edge.py, kan.py
  bench/     b1_lshape.py, b2_interface.py, symbolic.py
tests/
```

## Honesty guardrails (from the plan)

The project does **not** claim to be the first KAN-in-PINN work, nor to beat
adaptive FEM in wall-clock terms. Approximation-rate claims are restricted to
the 1D settings where they are proved, and all benchmark solutions are
machine-verified before use.
