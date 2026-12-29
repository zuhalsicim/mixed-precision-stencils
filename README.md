# mixed-precision-stencils

<!-- answer:begin -->
Diffusing a 0.01 K perturbation on a 288 K background in float32 rounds away 84.5 % of updates and reaches 386 % error after 1000 steps; storing the perturbation T - 288 K in float32 brings that error down to 0.325 % of the scheme's own discretisation error.

<p align="center">
  <a href="https://zuhalsicimkaradavut.com/float32/">
    <img src="https://zuhalsicimkaradavut.com/thumbs/mixed-precision-stencils.webp" alt="Mixed precision climate stencil rounding failure and perturbation storage fix" />
  </a>
</p>

**Interactive browser demo:** [Float32 Underflow Microscope](https://zuhalsicimkaradavut.com/float32/) · **Visual trace lab:** [PhysDeck (`v1.2.0`)](https://zuhalsicimkaradavut.com/physdeck/) · **Project page & proof:** [zuhalsicimkaradavut.com/projects/mixed-precision-stencils](https://zuhalsicimkaradavut.com/projects/mixed-precision-stencils/) · **GPU follow-up:** [warp-mixed-precision](https://github.com/zuhalsicim/warp-mixed-precision) · **Author:** [Zuhal Karadavut](https://zuhalsicimkaradavut.com)

```bash
pip install -r requirements-dev.txt
python -m mpstencils.run --config configs/smoke.json --results smoke-results --no-readme
```

<p align="left">
  <a href="https://github.com/marketplace/actions/float-underflow-audit-gate">
    <img src="https://img.shields.io/badge/GitHub%20Marketplace-Float%20Underflow%20Audit%20Gate-orange?logo=github" alt="GitHub Marketplace" />
  </a>
  <a href="https://github.com/zuhalsicim/mixed-precision-stencils/actions/workflows/ci.yml">
    <img src="https://github.com/zuhalsicim/mixed-precision-stencils/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
  <a href="https://doi.org/10.5281/zenodo.24948705">
    <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24948705.svg" alt="DOI" />
  </a>
  <a href="https://colab.research.google.com/github/zuhalsicim/mixed-precision-stencils/blob/main/notebooks/quickstart.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" />
  </a>
  <a href="https://zuhalsicimkaradavut.com/float32/">
    <img src="https://img.shields.io/badge/Live%20Demo-float32-1d4ed8" alt="Live Demo" />
  </a>
  <a href="https://github.com/zuhalsicim/mixed-precision-stencils/releases/latest">
    <img src="https://img.shields.io/github/v/release/zuhalsicim/mixed-precision-stencils" alt="Latest Release" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-1B6B73.svg" alt="License: Apache-2.0" />
  </a>
  <a href="https://codecov.io/gh/zuhalsicim/mixed-precision-stencils"><img src="https://codecov.io/gh/zuhalsicim/mixed-precision-stencils/graph/badge.svg" alt="Codecov"></a>
  <a href="https://codespaces.new/zuhalsicim/mixed-precision-stencils"><img src="https://img.shields.io/badge/Open_in-GitHub_Codespaces-black?logo=github" alt="Open in GitHub Codespaces"></a>
</p>

Doing the step in float64 and storing the result in float32 does not help: it still lost 84.7 % of the updates. A tracer without a background is safe in float32. Every number in this file is recounted against [`results/`](results/) in [CI](https://github.com/zuhalsicim/mixed-precision-stencils/actions/workflows/ci.yml), which also checks the one gt4py kernel against NumPy.

To reproduce the full tables: `python -m mpstencils.run --config configs/full.json` reruns all three cases and rewrites the tables (CPU only; with 8 worker processes on a laptop: diffusion 51.8 s, advection 407 s, shallow water 245 s).
<!-- answer:end -->

<details>
<summary>Kurz auf Deutsch</summary>

**Kurz auf Deutsch.** Wo ist einfache Genauigkeit (float32) in einer Schablone, wie sie in Klimamodellen
vorkommt, unbedenklich, wo bricht sie, und welche Mixed-Precision-Variante stellt das float64-Ergebnis
wieder her? Drei Testfälle mit exakter Lösung: Advektion eines Tracers, Diffusion einer kleinen Störung
auf 288 K, Schwerewellen im Flachwassermodell. Gemessen wird gegen die exakte Lösung des diskreten
Schemas (pro Fourier-Mode berechnet), über viele zufällige Anfangsbedingungen, mit Bootstrap-Intervallen
und gepaarten Tests. Ein Kernel ist zusätzlich in gt4py geschrieben und gegen NumPy geprüft. Alle Zahlen
unten erzeugt `scripts/make_tables.py` aus den Dateien in `results/`. Läuft auf der CPU.

</details>

---

## What it is for

- **Weather and climate dynamical-core GPU porting:** Check each prognostic variable (`288 K` temperature, `1000 m` fluid depth, zero-background tracers) before casting state storage to `float32`, identifying where shifted perturbation storage `T - T_0` restores `float64` accuracy without `float64` memory bandwidth.
- **CFD and ocean finite-volume tendency accumulation:** Separate spatial stencil arithmetic from the state update `q + dq`, showing why `float64` tendency evaluation still stalls when rounded back into an unshifted `float32` state array.
- **Neural PDE rollout and hybrid solver pipelines:** Audit autoregressive surrogate or physics-residual updates where sub-half-ULP increments vanish into large background fields while aggregate short-step error looks small.
- **Stdlib-only CI lost-update gating:** Block pull requests in GitHub Actions via `stencil-underflow-audit` whenever `float32`, `float16`, or `bfloat16` ties-to-even rounding drops state increments beyond budget, without installing NumPy or PyTorch on the CI runner.

## How it compares to existing tools

| Approach | Measures rounding vs exact discrete Fourier symbol | Separates storage underflow from tendency precision | Catches shallow-water energy drift beyond RK4 damping | Runs stdlib CI gate without NumPy |
| :--- | :--- | :--- | :--- | :--- |
| Naive all-`float32` casting | No | Loses `84.5 %` of small updates on `288 K` | No (energy drift is about as large as scheme damping) | No |
| `float64` step stored into `float32` state | No | Still loses `84.7 %` at the final storage cast | No | No |
| Comparing `float32` against a `float64` run with `pytest.approx` | Conflates `float64` roundoff with discretisation error | Requires brittle manual tolerances per variable | Rarely checks semi-discrete energy budgets | `pytest` required |
| **`mixed-precision-stencils`** | **Yes (`P(dt L(k))^n` exact discrete reference)** | **Yes (six storage/compute variants + `f32-perturbation`)** | **Yes (paired bootstrap & exact sign tests)** | **Yes (`mpstencils.underflow_gate`)** |

## Drop into your codebase in 3 lines

```python
from mpstencils.underflow_gate import audit_lost_updates

report = audit_lost_updates(u=[288.0, 288.0, 288.0, 288.0], du=[1.0e-6, -1.0e-6, 1.0e-6, -1.0e-6], dtype="float32")
print(report.lost_update_fraction, report.relative_flux_loss)
```

Run the self-contained examples (`python examples/01_quickstart.py` and `python examples/02_custom_array_audit.py`), or use the unified [`invaria`](https://github.com/zuhalsicim/invaria) package (`22` deterministic gates across precision, physics conservation, geometry, optics, quantum, and statistical power) paired with visual trace replay in [`physdeck`](https://github.com/zuhalsicim/physdeck) (`v1.2.0`).

## The question

In a climate-model-type stencil, where is single precision safe, where does it break, and which
mixed-precision fix restores the double-precision answer, measured rather than assumed?

Three small cases, each with an exact answer, so that every error below is an error against something
known and not against another run:

1. **Tracer advection** on a doubly periodic square: a smooth bump carried by a constant wind, once as a
   pure tracer and once on a large constant background (288 K, like a temperature).
2. **Horizontal diffusion of a small perturbation on a large background**: 0.01 K on 288 K.
3. **Linear shallow-water gravity waves** on a doubly periodic f-plane, 1000 m mean depth.

## How it works

**Schemes.** All three are finite-volume or finite-difference stencils of the kind a dynamical core
applies every step (`mpstencils/advection.py`, `diffusion.py`, `shallow_water.py`):

| case | space | time | conserves in exact arithmetic |
|---|---|---|---|
| 1. advection | flux form, third-order upwind-biased face values | three-stage SSP Runge-Kutta | total tracer |
| 2. diffusion | flux form, second-order differences across faces | forward Euler | total temperature |
| 3. shallow water | Arakawa C grid, energy-neutral Coriolis average | classical RK4 | total mass; energy (semi-discrete) |

Every integrator is written in increment form, q(n+1) = q(n) + dq, so the one place where a small change
meets a large stored value is a single addition.

**Precision variants** (`mpstencils/engine.py`):

| variant | stored state | tendencies, stages, increment | the addition q + dq |
|---|---|---|---|
| `f64` | float64 | float64 | float64 |
| `f32` | float32 | float32 | float32 |
| `f32-state-f64-step` | float32 | float64 | in float64, rounded to float32 when stored |
| `f64-state-f32-tend` | float64 | float32, from a float32 copy of the state | float64 |
| `f32-kahan` | float32, plus a float32 compensation array | float32 | Kahan-compensated |
| `f32-perturbation` | float32 deviation from a constant reference state (288 K; depth 1000 m) | float32 | float32 |

**Reference.** All three cases are linear with constant coefficients on a periodic grid, so the spatial
operator is a convolution. Its symbol per wavenumber comes from its response to a unit impulse, and one
time step multiplies each Fourier mode by the integrator's stability polynomial of that symbol
(`mpstencils/reference.py`). Raised to the number of steps, this gives the answer the scheme would give in
exact arithmetic; the float64 run agrees with it to round-off (`tests/test_schemes.py`). Each variant's
**rounding error** is its difference from this reference. The exact solution of the equations themselves
(the translated bump, decaying Fourier modes, the matrix exponential of the continuous shallow-water
symbol) gives the scheme's **discretisation error**, the yardstick for how much rounding error matters.

**Verdict.** A variant is said to restore the float64 answer when the upper end of the 95 % interval of
its median rounding error is below 1 % of the discretisation error. For shallow water, where the
discretisation error grows large over the run, the same 1 % test is also applied to energy: the energy
change caused by rounding against the energy change of the scheme itself. The 1 % was set in
`configs/full.json` before the full run.

**Statistics** (`mpstencils/stats.py`). Many random initial conditions per case, the same ones for every
variant. Medians with 95 % percentile-bootstrap intervals (10,000 resamples). Paired comparisons case by
case: the exact two-sided sign test, the Wilcoxon signed-rank test, and the median ratio of the two
errors. All are in the result files; the tables show the sign test.

**Portability** (`mpstencils/portability.py`). The diffusion step of case 2 also as a
[gt4py](https://github.com/GridTools/gt4py) field operator, compared with the NumPy kernel after every
step.

## Results

Produced by `python -m mpstencils.run --config configs/full.json`, written to `results/*.json` (per-case
values in `results/cases/`), turned into the tables below by `python scripts/make_tables.py`. CI fails if
the tables and the files disagree.

<!-- results:begin -->
### Headline

- **Diffusion of 0.01 K on 288 K (case 2): float32 breaks.** Float32 numbers near 288 K are 3.05e-05 K apart; 84.5 % of the float32 updates were rounded away entirely. After 1000 steps all-float32 holds 4.60 times the perturbation the exact scheme holds; its error is 386 % of the perturbation. Storing T - 288 K in float32 brings the error to 1.48e-06 of the perturbation, 0.325 % of the scheme's own discretisation error.
- **A tracer without a background (case 1): float32 is safe.** After 10 domain crossings its rounding error is 5.59e-07 of the bump height, 2.82e-05 times the discretisation error. The same bump on 288 K: rounding error 3.36e-04, mass drift 0.174 % of the bump's mass; the perturbation form brings both back to the tracer's level.
- **Gravity waves on 1000 m depth (case 3): float32 changes the energy about as much as the scheme does.** Rounding moves the energy by a median 1.29 [0.773, 2.01] times the scheme's own RK4 damping (95 % interval in brackets); float64 state with float32 tendencies 0.161, Kahan 0.238, the perturbation form 0.00736.
- **Float64 arithmetic inside the step does not rescue a float32 state.** The loss happens where the increment is added to the stored value. Computing the step in float64 and rounding the sum to float32 lost 84.7 % of the updates in case 2 (all-float32: 84.5 %), and for the bump on 288 K its error was 3.06 times that of all-float32 (larger in 100 of 100 cases, p < 0.001).

### 0. The float64 schemes, verified

Error against the exact solution of each equation, grid and time step refined together. Observed order = log2(error on the coarser grid / error on this grid).

| case | grids | error on each grid | observed order | theory |
|---|---|---|---|---:|
| 1. advection (RMS, bump height 1) | 16, 32, 64, 128, 256 | 0.0204, 0.00393, 5.52e-04, 7.06e-05, 8.86e-06 | -, 2.38, 2.83, 2.97, 2.99 | 3 |
| 2. diffusion (RMS, amplitude 1) | 16, 32, 64, 128 | 0.00501, 0.00109, 2.68e-04, 6.65e-05 | -, 2.19, 2.03, 2.01 | 2 |
| 3. shallow water (energy norm, relative) | 16, 32, 64, 128 | 0.177, 0.0448, 0.0112, 0.00280 | -, 1.98, 2.00, 2.00 | 2 |

Conserved in exact arithmetic, measured in float64 over the run lengths of the study: total tracer, relative change 1.97e-16 (advection, 1600 steps); total temperature, 0 (diffusion, 1000 steps); mean depth, change 0 m (shallow water, 2000 steps); work done by the shallow-water operator, 2.67e-18 of the sum of its terms' sizes.

### 1. Tracer advection

100 random bumps (height 1, random centre, width and wind direction), 64 x 64 cells, Courant number 0.4, run for 1, 3, 10 domain crossings. Rounding error = RMS difference from the exact solution of the discrete scheme, in units of the bump height. Mass drift = change of the total tracer since the start, as a share of the bump's mass (size of the drift, median).

**A tracer with no background** (background 0).

| variant | rounding error after 1, 3, 10 crossings | at 10, 95 % interval | mass drift | updates lost | rounding / discretisation | restores float64 | against all float32 |
|---|---:|---:|---:|---:|---:|---|---|
| `f64` all float64 (reference) | 1.48e-15, 4.35e-15, 1.39e-14 | 1.39e-14 [1.27e-14, 1.52e-14] | 1.59e-16 | 0 % | 7.26e-13 | **yes** | smaller in 100 of 100, p < 0.001 |
| `f32` all float32 | 6.60e-08, 1.87e-07, 5.59e-07 | 5.59e-07 [4.76e-07, 6.03e-07] | 3.89e-08 | 2.21e-05 % | 2.82e-05 | **yes** | baseline |
| `f32-state-f64-step` float32 state, step in float64 | 1.20e-08, 1.47e-08, 1.84e-08 | 1.84e-08 [1.76e-08, 1.95e-08] | 3.36e-08 | 2.43e-05 % | 9.83e-07 | **yes** | smaller in 100 of 100, p < 0.001 |
| `f64-state-f32-tend` float64 state, tendencies in float32 | 6.52e-08, 1.86e-07, 5.68e-07 | 5.68e-07 [4.81e-07, 6.12e-07] | 3.07e-09 | 0 % | 2.87e-05 | **yes** | smaller in 14 of 100, p < 0.001 |
| `f32-kahan` float32 state, Kahan-compensated update | 6.54e-08, 1.86e-07, 5.67e-07 | 5.67e-07 [4.81e-07, 6.11e-07] | 3.23e-09 | - | 2.87e-05 | **yes** | smaller in 11 of 100, p < 0.001 |

Discretisation error of the scheme at 10 crossings: 0.0185 [0.0175, 0.0193] of the bump height.

**The same bump on 288 K** (background 288).

| variant | rounding error after 1, 3, 10 crossings | at 10, 95 % interval | mass drift | updates lost | rounding / discretisation | restores float64 | against all float32 |
|---|---:|---:|---:|---:|---:|---|---|
| `f64` all float64 (reference) | 6.66e-14, 8.17e-14, 1.05e-13 | 1.05e-13 [1.03e-13, 1.09e-13] | 1.67e-13 | 5.16e-04 % | 5.84e-12 | **yes** | smaller in 100 of 100, p < 0.001 |
| `f32` all float32 | 8.54e-05, 1.57e-04, 3.36e-04 | 3.36e-04 [3.20e-04, 3.58e-04] | 0.00174 | 33.7 % | 0.0180 | no | baseline |
| `f32-state-f64-step` float32 state, step in float64 | 2.64e-04, 5.43e-04, 9.42e-04 | 9.42e-04 [9.06e-04, 9.83e-04] | 0.00744 | 48.0 % | 0.0456 | no | smaller in 0 of 100, p < 0.001 |
| `f64-state-f32-tend` float64 state, tendencies in float32 | 5.95e-05, 9.81e-05, 1.70e-04 | 1.70e-04 [1.59e-04, 1.85e-04] | 1.72e-09 | 0 % | 0.00932 | no | smaller in 100 of 100, p < 0.001 |
| `f32-kahan` float32 state, Kahan-compensated update | 5.98e-05, 9.80e-05, 1.69e-04 | 1.69e-04 [1.56e-04, 1.84e-04] | 3.43e-06 | - | 0.00942 | no | smaller in 100 of 100, p < 0.001 |
| `f32-perturbation` float32 perturbation from the reference state | 6.60e-08, 1.87e-07, 5.59e-07 | 5.59e-07 [4.76e-07, 6.03e-07] | 3.89e-08 | 2.21e-05 % | 2.82e-05 | **yes** | smaller in 100 of 100, p < 0.001 |

Discretisation error of the scheme at 10 crossings: 0.0185 [0.0175, 0.0193] of the bump height.

### 2. Diffusion of a small perturbation on a large background

200 random perturbations, RMS 0.01 K on 288 K, 64 x 64 grid, diffusion number r = 0.1, 1000 forward-Euler steps. Error = RMS difference from the exact solution of the discrete scheme at the last step, as a share of the RMS of the exact perturbation then. Medians over the cases, 95 % bootstrap intervals in brackets. The last column compares each variant with all-float32 on the same cases (exact two-sided sign test).

Float32 spacing at 288 K: 3.05e-05 K, so any increment below 1.53e-05 K is lost when it is added. At the first step a median 12.2 % of the grid points have an increment that small (median increment 6.66e-05 K); as the perturbation decays, more of them fall below.

| variant | error, share of the perturbation | perturbation left, ratio to exact | updates lost | rounding / discretisation error | restores float64 | against all float32 |
|---|---:|---:|---:|---:|---|---|
| `f64` all float64 (reference) | 3.08e-10 [2.24e-10, 4.29e-10] | 1.00 | 2.08e-06 % | 4.82e-07 | **yes** | smaller in 200 of 200, p < 0.001 |
| `f32` all float32 | 3.86 [3.25, 6.71] | 4.60 | 84.5 % | 6250 | no | baseline |
| `f32-state-f64-step` float32 state, step in float64 | 3.87 [3.26, 6.71] | 4.60 | 84.7 % | 6250 | no | smaller in 63 of 200, p < 0.001 |
| `f64-state-f32-tend` float64 state, tendencies in float32 | 0.0131 [0.00886, 0.0264] | 1.00 | 0 % | 18.6 | no | smaller in 200 of 200, p < 0.001 |
| `f32-kahan` float32 state, Kahan-compensated update | 0.0249 [0.0165, 0.0503] | 1.00 | - | 35.6 | no | smaller in 200 of 200, p < 0.001 |
| `f32-perturbation` float32 perturbation from the reference state | 1.48e-06 [1.46e-06, 1.51e-06] | 1.00 | 3.05e-04 % | 0.00325 | **yes** | smaller in 200 of 200, p < 0.001 |

The scheme's own discretisation error (exact discrete solution against the exact solution of the heat equation) is 5.20e-04 [3.71e-04, 7.68e-04] of the perturbation. "Updates lost": nonzero increments after which the stored value did not change (not defined for the compensated variant, which keeps them in its compensation array).

**Where float32 becomes safe: the same run for other perturbation sizes** (50 cases each; error as a share of the perturbation, median).

| perturbation RMS | `f32` | `f64-state-f32-tend` | `f32-kahan` | `f32-perturbation` | discretisation error |
|---:|---:|---:|---:|---:|---:|
| 0.001 K | 11.7 | 0.0851 | 0.158 | 1.44e-06 | 3.92e-04 |
| 0.01 K | 3.11 | 0.00764 | 0.0142 | 1.46e-06 | 3.92e-04 |
| 0.1 K | 0.147 | 6.06e-04 | 0.00124 | 1.45e-06 | 3.92e-04 |
| 1 K | 0.00964 | 6.27e-05 | 1.28e-04 | 1.46e-06 | 3.92e-04 |
| 10 K | 9.31e-04 | 6.20e-06 | 1.31e-05 | 1.45e-06 | 3.92e-04 |

### 3. Shallow-water gravity waves

50 random height fields (RMS 0.1 m, at rest) on 1000 m mean depth, f = 0.0001 1/s, 64 x 64 C grid over 2000 km, 2000 RK4 steps (2.92 days). Float32 spacing at 1000 m: 6.10e-05 m. Error = difference from the exact solution of the discrete scheme in the energy norm, relative to the initial energy. Energy drift beyond the scheme = change of the energy minus the change the exact discrete solution has (RK4 damps a little), relative to the initial energy, by size.

| variant | error, energy norm | energy drift beyond the scheme | that drift / the scheme's damping | mean depth drift | updates lost | restores float64 (error; energy) | against all float32 (error) |
|---|---:|---:|---:|---:|---:|---|---|
| `f64` all float64 (reference) | 8.39e-12 [8.34e-12, 8.42e-12] | 2.21e-13 [1.58e-13, 2.57e-13] | 2.27e-09 [1.31e-09, 3.27e-09] | 0 m | 0 % | **yes**; **yes** | smaller in 50 of 50, p < 0.001 |
| `f32` all float32 | 0.00459 [0.00454, 0.00465] | 1.37e-04 [8.93e-05, 1.68e-04] | 1.29 [0.773, 2.01] | 7.14e-06 m | 0.112 % | **yes**; no | baseline |
| `f32-state-f64-step` float32 state, step in float64 | 0.00432 [0.00430, 0.00435] | 1.29e-04 [8.08e-05, 1.57e-04] | 1.31 [0.878, 1.73] | 5.61e-06 m | 0.117 % | **yes**; no | smaller in 50 of 50, p < 0.001 |
| `f64-state-f32-tend` float64 state, tendencies in float32 | 0.00273 [0.00273, 0.00274] | 1.46e-05 [8.31e-06, 1.95e-05] | 0.161 [0.0775, 0.248] | 1.41e-10 m | 0 % | **yes**; no | smaller in 50 of 50, p < 0.001 |
| `f32-kahan` float32 state, Kahan-compensated update | 0.00273 [0.00272, 0.00274] | 2.09e-05 [1.47e-05, 2.72e-05] | 0.238 [0.150, 0.303] | 1.56e-07 m | - | **yes**; no | smaller in 50 of 50, p < 0.001 |
| `f32-perturbation` float32 perturbation from the reference state | 1.44e-05 [1.33e-05, 1.64e-05] | 6.39e-07 [5.33e-07, 8.26e-07] | 0.00736 [0.00679, 0.00919] | 6.78e-10 m | 2.69e-05 % | **yes**; **yes** | smaller in 50 of 50, p < 0.001 |

The scheme's own energy change over the run, by size: 8.26e-05 [5.74e-05, 1.11e-04]; it is a loss in 50 of 50 cases. Its discretisation error against the exact solution of the continuous equations: 0.581 [0.504, 0.704] in the energy norm. By the error test alone every variant passes (rounding below 1.00 % of it); the energy budget is where the variants differ.

### 4. The diffusion kernel in gt4py

gt4py 1.2.6: the diffusion step of case 2 as a field operator with a one-cell periodic halo, 4 cases (64 x 64, 200 steps), compared with the NumPy kernel after every step. CPU time per step on one core, one case; the first call (which builds the program) is not timed.

| backend | precision | largest difference from NumPy | values identical to NumPy | largest change of the field | CPU time per step, gt4py | same, NumPy |
|---|---|---:|---:|---:|---:|---:|
| `embedded` | float64 | 0 K | 100 % | 0.0220 K | 1.02 ms | 0.0782 ms |
| `embedded` | float32 | 0 K | 100 % | 0.0218 K | 1.01 ms | 0.0695 ms |

Compiled backends tried on the same machine:

- `gtfn_cpu`: fails on Windows: after the CMake path fix in use_forward_slashes_for_cmake, MSVC stops with error C1083 on an object file whose path under the build folder is longer than 260 characters (gt4py's generated project names alone are about 270); not run.
- `dace_cpu`: fails on Windows: the DaCe build passes GCC flags (-fPIC -O3 -march=native -Wall -Wextra) to MSVC, which rejects them (error D8021); not run.

Run on AMD Ryzen 7 5800HS with Radeon Graphics, 16 logical cores, 8 worker processes, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1; wall time diffusion 51.8 s, advection 407 s, shallow water 245 s.
<!-- results:end -->

## What this means for porting a climate model to mixed precision

In these three cases the useful question was not "single or double" for a whole model but where a small
increment is added to a large stored value. A field without a large background, like the pure tracer,
kept its float32 rounding error far below the scheme's own discretisation error for the whole run. A
small signal riding on a large background, a temperature anomaly on 288 K or a wave on 1000 m of depth,
was damaged by float32 storage: the diffusion stalled, the advected bump's mass drifted, the shallow-water
energy changed by about as much as the time scheme's own damping. Doing the arithmetic of the step in float64
did not help while the result was still stored in float32. Storing the deviation from a constant
reference state restored the float64 answer by the criterion above in every case measured; keeping a
float64 state with float32 tendencies, or a Kahan compensation array, reduced the damage, in some
measures by orders of magnitude and in others only partly, without restoring the float64 answer by that
criterion. For a port, this points to a check per prognostic variable: compare its typical increment per
step with the spacing of floats at its stored magnitude, and store perturbations or accumulate in higher
precision where the increment is small. That is a conclusion from three linear test cases on a periodic
Cartesian grid, not a measurement of ICON or any other model.

## Limits

- **Linear cases, and one nonlinear product flux.** The three operators behind the tables are linear
  with constant coefficients and map a constant state to zero. That makes their perturbation form exact
  and the Fourier reference possible. A nonlinear product flux such as h u needs the reference state
  inside the flux. That flux is checked on an 8 x 8 doubly periodic grid against a manufactured discrete
  trajectory (`mpstencils/nonlinear.py`, `results/nonlinear_flux.json`). The perturbation form and the
  other storage choices are compared with that trajectory. A variable wind is outside this check.
  The linear FinQA-style claim in the answer at the top is unchanged.
- **One grid type.** Doubly periodic, uniform, Cartesian, two-dimensional; no vertical, no physics, no
  halo exchange between processes. ICON uses an icosahedral triangular C grid.
- **The order of operations is as written.** NumPy evaluates each expression as written, with no fused
  multiply-add and no reordering. A compiled model may round differently. The diffusion stencil computes
  face differences first, which float32 does exactly for neighbouring values, so its losses come from the
  addition to the state; a stencil written as a weighted sum of the five values loses more on the
  same float32 field (`tests/test_precision.py`). That test also checks that a NumPy multiply-add
  rounds like two operations, not like one fused rounding. The three linear cases are unchanged. The
  product flux on the 8 x 8 grid is checked against its manufactured discrete trajectory.
- **Kahan compensation covers the final update only**, not the Runge-Kutta stages.
- **`f32-state-f64-step` was worse than all-float32 for the bump on 288 K**, in every case. That is
  measured; the cause was not isolated.
- **Shallow water uses 50 initial conditions** (the other cases 100 and 200), to keep its run short on
  this machine (wall times at the end of the results). Its discretisation error at the end of the run is large (mostly phase
  error of the waves), so the error test passes for every variant there; the energy test separates them.
- **What the intervals cover.** The spread over random initial conditions from one distribution, at one
  grid size and one set of parameters. With every case pointing the same way the p-values become tiny;
  the sign test gives the direction, the ratio and the intervals give the size.
- **Portability.** Only gt4py's embedded backend ran, on Windows. It evaluates the field operator with
  NumPy arrays, so bit-for-bit agreement with the NumPy kernel shows that the gt4py program computes the
  same stencil in the same order; it does not test a compiled backend. Both compiled CPU backends failed
  to build on this Windows machine (reasons in the table). On Linux, the gt4py job in CI builds the
  compiled CPU backend (`gtfn_cpu`) and checks it against the NumPy kernel over a short run, to within two
  float spacings per value in float64 and float32; it passed in
  [this run](https://github.com/zuhalsicim/mixed-precision-stencils/actions/runs/46123842277). That job is
  a pass/fail check; its differences and timings are not in `results/`.
- **Timings are CPU timings** on one laptop core; no GPU was available, and nothing here is a statement
  about GPU performance.

## Float underflow audit gate

`mpstencils/underflow_gate.py` checks a state array `u` and increment array `du` for silent lost updates under IEEE-754 ties-to-even rounding in `float32`, `float16`, or `bfloat16`. It uses only the Python standard library, so the CLI and GitHub Action run without installing NumPy or PyTorch.

### Python API

```python
from mpstencils.underflow_gate import audit_lost_updates

report = audit_lost_updates(
    u=[288.0, 288.0, 288.0, 288.0],
    du=[1.0e-6, 1.0e-6, 1.0e-6, 1.0e-6],
    dtype="float32",
)
print(report.lost_update_fraction, report.relative_flux_loss)
```

`audit_lost_updates` accepts Python sequences and NumPy arrays and returns `total_count`, `nonzero_update_count`, `lost_update_count`, `lost_update_fraction`, `net_flux_exact`, `net_flux_rounded`, `relative_flux_loss`, and `min_abs_update_to_ulp_ratio`.

### CLI

Run the built-in climate stencil step near `300 K` or audit a JSON file containing `u`, `du`, and optional `dtype`:

```sh
python -m mpstencils.underflow_gate --demo
python -m mpstencils.underflow_gate --audit-json step.json --dtype float32 --max-lost-fraction 0.05 --max-flux-loss 0.01
python -m pip install --no-deps -e .
stencil-underflow-audit --audit-json step.json --json
```

`--demo` exits with status `0` unless `--fail-on-violation` is passed. `--audit-json` exits with status `1` when a threshold fails unless `--warn-only` is passed.

### GitHub Action

Add the composite action to a workflow to block pull requests when reduced precision drops stencil or ODE updates:

```yaml
- name: Audit float32 update underflow
  uses: zuhalsicim/mixed-precision-stencils@v1
  with:
    audit-json: artifacts/stencil-step.json
    dtype: float32
    max-lost-fraction: "0.05"
    max-flux-loss: "0.01"
    fail-on-violation: "true"
```

The action exposes `status`, `passed`, `dtype`, `lost_update_count`, `nonzero_update_count`, `lost_update_fraction`, `relative_flux_loss`, and `summary` as step outputs and appends a summary table to the workflow run summary.

## Run it

Python 3.12, CPU only.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt        # Windows: .venv\Scripts\pip
.venv/bin/python -m mpstencils.run --config configs/full.json
.venv/bin/python -m pytest -q
```

The one command runs the three cases, the float64 verification (`mpstencils/verify.py`) and, if gt4py is
installed, the gt4py check, then rewrites the tables above. One case at a time:
`python -m mpstencils.run --config configs/full.json --case advection --no-readme`. Summaries can be
rebuilt from the per-case files without simulating: `--summary-only`.

gt4py: `pip install -r requirements-gt4py.txt`. On the Windows machine of the results, the `dace` source
archive that gt4py 1.2.6 requires did not build (setuptools could not resolve its dynamic version); it
installed after the dynamic version in its `pyproject.toml` was replaced by the fixed version string. DaCe also pulls in
`pyreadline` on Windows, which breaks pytest on Python 3.12; uninstall it. The compiled backend needs a
C++ toolchain; on Windows, `scripts\msvc.bat` runs a command inside the Visual Studio environment.

CI (`.github/workflows/ci.yml`) runs lint, the tests, the README check and the recount of every number in
the README (`scripts/recount.py`), and a smoke run on a tiny config; a second job installs gt4py and
tests the kernel on the embedded and the compiled CPU backend.

## Literature

- F. Váňa, P. Düben, S. Lang, T. Palmer, M. Leutbecher, D. Salmond, G. Carver (2017). Single precision in
  weather forecasting models: an evaluation with the IFS. *Monthly Weather Review* 145(2), 495-502.
  [doi:10.1175/MWR-D-16-0228.1](https://doi.org/10.1175/MWR-D-16-0228.1)
  ([Oxford repository record](https://ora.ox.ac.uk/objects/uuid:98e3dd2c-c487-403a-91a5-5da9493e8b38)).
  Almost all real variables of ECMWF's IFS forecast model in 32 instead of 64 bits: no noticeable loss of
  accuracy, about 40 % more computational efficiency.
- F. Váňa et al. (2016). Single-precision IFS. *ECMWF Newsletter* 148.
  [ecmwf.int/node/16778](https://www.ecmwf.int/node/16778).
- P. D. Düben, J. Joven, A. Lingamneni, H. McNamara, G. De Micheli, K. V. Palem, T. N. Palmer (2014). On
  the use of inexact, pruned hardware in atmospheric modelling. *Philosophical Transactions of the Royal
  Society A* 372. [doi:10.1098/rsta.2013.0276](https://pmc.ncbi.nlm.nih.gov/articles/PMC4024232).
- M. Klöwer, P. D. Düben, T. N. Palmer (2020). Number formats, error mitigation, and scope for 16-bit
  arithmetics in weather and climate modeling analyzed with a shallow water model. *Journal of Advances
  in Modeling Earth Systems* 12(10), e2020MS002246.
  [doi:10.1029/2020MS002246](https://pmc.ncbi.nlm.nih.gov/articles/PMC7685161/). Keeps the prognostic
  variables in a wider format than the tendencies and names the addition of tendencies to the prognostic
  variables as the step most sensitive to rounding, the same place where the losses in this repository
  occur.
- X. Lapillonne, D. Hupp, F. Gessler et al. (2026). Operational numerical weather prediction with ICON
  on GPUs (version 2024.10). *Geoscientific Model Development* 19, 755-772.
  [doi:10.5194/gmd-19-755-2026](https://gmd.copernicus.org/articles/19/755/2026/gmd-19-755-2026.html).
  A mixed-precision version of ICON's dynamical core, with a limited number of fields in single precision
  chosen by scientific judgement, showed no impact on the meteorological scores in that paper.

## Architecture, Reproduce, and Scope/Limits

- **Architecture:** Five-layer `import-linter` package hierarchy (`engine` -> `reference | modes` -> `advection | diffusion | shallow_water | nonlinear | stats` -> `verify | portability` -> `run`) plus zero-dependency `underflow_gate.py`. See [ARCHITECTURE.md](ARCHITECTURE.md) and [DECISIONS.md](DECISIONS.md) for the dataflow diagram and design rationale.
- **Reproduce & Scope:** Full benchmark reproduction commands are in [Run it](#run-it); modelling boundaries (linear periodic Fourier references, manufactured `8 x 8` nonlinear product flux, single-update Kahan scope, and CPU timings) are documented in [Limits](#limits).

## Reading order

1. `mpstencils/engine.py`: the variants and the one addition they differ in.
2. `mpstencils/diffusion.py`, then `advection.py` and `shallow_water.py`: the three stencils.
3. `mpstencils/reference.py`: the exact discrete answer per Fourier mode.
4. `mpstencils/verify.py` and `tests/`: how the schemes and the float32 effects are checked.
5. `mpstencils/stats.py` and `mpstencils/run.py`: statistics and the order in which it all runs.
6. `mpstencils/portability.py`: the same diffusion step in gt4py.
7. `mpstencils/underflow_gate.py`: pure-stdlib lost-update detector, CLI, and GitHub Action entrypoint.

## Formal verification (Lean 4)

The half-ULP `float32` stagnation deadzone (including the `288 K` offset witness), `(base, delta)` shifted-perturbation preservation, and iterative defect-correction contraction are machine-checked constructively in [`Finitum/Precision.lean`](https://github.com/Scientia-finita/proofs/blob/main/Finitum/Precision.lean) (0 `sorry`, 0 `Classical.choice`).

Apache-2.0 license. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Related Verification & Scientific Computing Suites

- **Unified Gates & Visual Debugging:** [invaria](https://github.com/zuhalsicim/invaria) ([Interactive WASM Lab](https://zuhalsicimkaradavut.com/invaria/)) · [physdeck](https://github.com/zuhalsicim/physdeck) ([Live Browser Lab `v1.2.0`](https://zuhalsicimkaradavut.com/physdeck/))
- **Formal Verification (Lean 4 & Safe Rust):** [prob-consistency-guard](https://github.com/zuhalsicim/prob-consistency-guard) · [sql-rewrite-scorecard](https://github.com/zuhalsicim/sql-rewrite-scorecard) ([Interactive SQL 3VL Lab](https://zuhalsicimkaradavut.com/sql-null/)) · [clawvm-lean4-audit](https://github.com/zuhalsicim/clawvm-lean4-audit) · [when-tests-pass](https://github.com/zuhalsicim/when-tests-pass) ([Interactive WASM Mysteries](https://zuhalsicimkaradavut.com/when-tests-pass/)) · [Scientia Finita](https://scientia-finita.github.io)
- **Numerical Reliability & Physics Simulation:** [tunnel-taught](https://github.com/zuhalsicim/tunnel-taught) ([WebGPU Wind Tunnel](https://zuhalsicimkaradavut.com/tunnel-taught/)) · [sciml-precision-audit](https://github.com/zuhalsicim/sciml-precision-audit) · [mixed-precision-stencils](https://github.com/zuhalsicim/mixed-precision-stencils) ([Float32 Microscope](https://zuhalsicimkaradavut.com/float32/)) · [cooling-surrogate](https://github.com/zuhalsicim/cooling-surrogate) · [dynamics-release-gate](https://github.com/zuhalsicim/dynamics-release-gate)
- **Inverse Problems, CompBio & Scientific Imaging:** [differentiable-optics](https://github.com/zuhalsicim/differentiable-optics) · [sparse-tomography-lab](https://github.com/zuhalsicim/sparse-tomography-lab) · [inverse-uq-bench](https://github.com/zuhalsicim/inverse-uq-bench) · [geo-med-vision](https://github.com/zuhalsicim/geo-med-vision) · [esm2-precision-audit](https://github.com/zuhalsicim/esm2-precision-audit)
- **Database Security & Production Verification Gates:** [tenant-guard](https://github.com/zuhalsicim/tenant-guard) · [sim-tools-mcp](https://github.com/zuhalsicim/sim-tools-mcp) · [release-gate](https://github.com/zuhalsicim/release-gate) · [resumable-eval](https://github.com/zuhalsicim/resumable-eval) · [how-many-questions](https://github.com/zuhalsicim/how-many-questions)
