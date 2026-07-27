# Efficiency findings

Measured on an Apple M-series laptop, 6 CPU threads, `BLAS.set_num_threads(1)` verified
explicitly. Every number here is reproducible from the scripts referenced.

## 1. Parallel message product — SHIPPED

`ReactiveMP.ParallelMessageProduct` (`src/message.jl`), a `fold_strategy` for
`MessageProductContext`. Opt-in, self-tuning, works on the **default Rocket backend** — no
backend change required.

```julia
context = ReactiveMP.MessageProductContext(;
    fold_strategy = ReactiveMP.ParallelMessageProduct()
)
options = ReactiveMP.RandomVariableActivationOptions(
    nothing, ReactiveMP.MessageProductContext(), context
)
```

End-to-end, Rocket backend, 6 threads:

| model | baseline | parallel | speedup | posterior delta |
|---|---:|---:|---:|---|
| `MvNormal` hub, degree 256, dim 64 | 10541 us | 3192 us | **3.30x** | 3.9e-18 |
| `MvNormal` hub, degree 512, dim 64 | 20813 us | 5605 us | **3.71x** | 0.0 |
| `MvNormal` hub, degree 256, dim 128 | 38352 us | 9771 us | **3.93x** | 3.9e-18 |
| structured VMP, n=256 (univariate) | 51.2 us | 51.8 us | 0.99x (falls back) | 0.0 |
| univariate hub, degree 4096 | 899 us | 899 us | 1.00x (falls back) | 0.0 |

### Why it works

For a high-degree variable, the marginal product is where the time is. Profiling the
`MvNormal` hub (degree 256, dim 64) by scheduled run:

```
len=256  CombineSourcesGate       1.0 us
len=256  CombineValuesGate        1.4 us
len=  1  CollectValuesGate     9764.5 us   <-- 99.98%
```

That single gate both forces every inbound `DeferredMessage` (running the `@rule`) and folds
the results. Parallelising it parallelises both.

### Scaling is governed by arithmetic intensity, not by degree

Degree 256, 6 threads, varying message dimension:

| dim | speedup | parallel efficiency | GC (serial/parallel) |
|---:|---:|---:|---|
| 16 | 1.22x | 20% | 0% / 0% |
| 32 | 1.91x | 32% | 0% / 0% |
| 64 | 4.36x | 73% | 0% / 0% |
| 128 | 4.30x | 72% | 5.5% / 13.8% |

A product is `O(d^3)` compute over `O(d^2)` data, so compute-per-byte grows with `d`. Below
`d ~ 32` the threads contend for memory bandwidth. It plateaus past 64 as bandwidth saturates
and GC appears. This is *not* a GC effect below dim 128 — GC is 0%.

Hence `minwork = 16`: the strategy inspects the first message's variate dimension and delegates
to the sequential fold when a product is too cheap to distribute. Without that guard the
structured univariate model measured 0.88x — a real regression.

### Correctness

Exponential-family products add natural parameters, so the fold is associative and a balanced
reduction is a legal reordering. Float addition is not associative, so results differ by
reassociation error (~1e-18 measured) rather than being bit-identical.

Valid only when `prod_constraint` is associative (default `GenericProd` is) and the form
constraint is applied once at the end (`FormConstraintCheckLast`, the default). A per-step form
constraint or a non-associative custom `prod` would be silently reordered.

## 2. Leave-one-out cavities — PROTOTYPED, NOT SHIPPED, has a real hazard

`EqualityChain` computes cavity messages with a prefix/suffix scan: `2N` products, strictly
sequential. But an exponential-family product is natural-parameter *addition*, which is
invertible, so `cavity_i = total - inbound_i` — one reduction plus `N` independent subtractions.

Standalone, serial vs serial (`scratchpad/loo.jl`):

| N | dim | scan | leave-one-out | speedup | max rel err |
|---:|---:|---:|---:|---:|---|
| 64 | 64 | 494 us | 151 us | **3.3x** | 1.1e-15 |
| 256 | 64 | 1453 us | 599 us | **2.4x** | 1.4e-15 |
| 256 | 128 | 8316 us | 2509 us | **3.3x** | 1.9e-15 |
| 1024 | 32 | 2094 us | 1061 us | **2.0x** | 2.9e-15 |

It also composes with finding 1: the total is exactly the reduction that parallelises 4x.

### The hazard — why this is not shipped

Catastrophic cancellation when one message dominates the total:

| case | relative error | precision matrix still PD? |
|---|---|---|
| well conditioned, equal scales | 1.7e-16 | yes |
| one message 1e6x others | 3.2e-11 | yes |
| one message 1e12x others | **9.1e-5** | yes |
| degree 2 | 0.0 (exact) | yes |

Eleven digits lost at a 1e12 scale ratio — **and the precision matrix stays positive definite,
so a properness check does not catch it.** Any deployment needs a magnitude guard on the
location parameter (e.g. fall back to the scan when `norm(xi_total - xi_i) < eps * norm(xi_i)`)
plus a fallback path. This is presumably why the scan exists.

## 3. Approaches that did NOT work

Recorded so nobody re-derives them.

- **Threading the static backend's dependency levels.** 0.61-0.87x versus serial across all
  models, with both per-index `Threads.@threads` and chunked `@spawn`. The parallelism is real
  (100% of a plate model's gates sit in provably independent wide levels) but the granularity is
  wrong: a gate carries ~80 ns of pointer-chasing. See the comment block in
  `src/backends/static/schedule.jl`. The previous acceleration attempt reached the same
  conclusion with a more optimized executor: 0.630 s on one thread, 0.613 s on six.
- **Parallel pre-forcing of `EqualityChain` inbound messages.** 0.82-1.21x. Bit-identical, but
  pointless: the marginal product has already forced those `DeferredMessage`s, so their caches
  are warm by the time the chain runs. Implemented, measured, and then **removed** as dead
  weight — do not reintroduce it without first checking whether the forcing is still on the
  critical path for the model in question.
- **Typed runs grouped by firing-order adjacency.** `mean_run_length = 1.0` — the order is
  depth-first so consecutive gates alternate type. Fixed by grouping per dependency *level*
  instead, which reached 171-683 for plate models, but that alone bought only ~7%.
- **Liveness pruning as a speed lever.** Deletes 45-85% of scheduled gates and is correct, but
  Rocket's `DeferredMessage` laziness already avoids the expensive part (the rule call), so the
  deleted gates were cheap. Requesting 1 posterior instead of 1024 from a chain already takes
  Rocket from 2942 us to 1118 us unaided.

## 4. Not attempted

- **Parallel prefix scan** (Blelloch) for the cavity chain: `O(log N)` depth instead of `O(N)`,
  at 2x the work. Bounded by ~3x at 6 threads and it breaks bit-identity. Finding 2 is strictly
  better where it is numerically safe.
- **Typed value planes / batched array ops.** The prerequisite for SIMD, GPU and any Reactant
  path, and the only route to reducing the per-gate constant. Large rewrite of the build layer;
  no measurement yet suggesting it clears parity.

## Reproducing

Scripts live in the session scratchpad, not the repo. The model builders they use are in
`test/execution/models.jl`; `mv_hub` is the multivariate plate that exposes finding 1.
