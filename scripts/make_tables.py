# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Write the results section of README.md from the files in results/.

    python scripts/make_tables.py          # rewrite the block between the markers
    python scripts/make_tables.py --check  # exit 1 if the README is out of date (run in CI)

Every number in the README's results section comes from here; none is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"

LABEL = {
    "f64": "all float64 (reference)",
    "f32": "all float32",
    "f32-state-f64-step": "float32 state, step in float64",
    "f64-state-f32-tend": "float64 state, tendencies in float32",
    "f32-kahan": "float32 state, Kahan-compensated update",
    "f32-perturbation": "float32 perturbation from the reference state",
}


def load(results: Path, name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((results / name).read_text(encoding="utf-8"))
    return data


def num(x: float) -> str:
    """Three significant digits; scientific notation outside 0.001 to 10,000."""
    if x == 0:
        return "0"
    r = float(f"{x:.3g}")  # round first, so that 0.9996 becomes 1.00 and not 1.000
    if 1e-3 <= abs(r) < 1e4:
        digits = max(0, 2 - int(np.floor(np.log10(abs(r)))))
        return f"{r:.{digits}f}"
    return f"{x:.2e}"


def g(x: float) -> str:
    """A setting from the config, printed as written there."""
    return f"{x:g}"


def yes(flag: bool) -> str:
    return "**yes**" if flag else "no"


def pct(x: float) -> str:
    return f"{num(100 * x)} %"


def ci(d: dict[str, Any], fmt: Callable[[float], str] = num) -> str:
    return f"{fmt(d['median'])} [{fmt(d['low'])}, {fmt(d['high'])}]"


def pval(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def vs(p: dict[str, Any] | None) -> str:
    if p is None:
        return "baseline"
    n = p["smaller"] + p["larger"] + p["ties"]
    return f"smaller in {p['smaller']} of {n}, {pval(p['sign_test_p'])}"


def name(v: str) -> str:
    return f"`{v}` {LABEL[v]}"


def headline(results: Path) -> list[str]:
    d, a, w = load(results, "diffusion.json"), load(results, "advection.json"), load(results, "shallow_water.json")
    df, cfg = d["final_step"], d["config"]
    f32 = d["variants"]["f32"]["steps"][df]
    pert = d["variants"]["f32-perturbation"]["steps"][df]
    tr, hot = a["runs"]["tracer"], a["runs"]["on_288"]
    af = tr["final_step"]
    ws = w["energy_drift_vs_scheme_damping"]
    hs = hot["paired_vs_f32"]["f32-state-f64-step"]
    t32, h32 = tr["variants"]["f32"]["steps"][af], hot["variants"]["f32"]["steps"][af]
    hot_bg, lost = g(a["config"]["backgrounds"]["on_288"]), d["variants"]
    return [
        "### Headline",
        "",
        f"- **Diffusion of {g(cfg['amplitude_k'])} K on {g(cfg['background_k'])} K (case 2): float32 breaks.** "
        f"Float32 numbers near {g(cfg['background_k'])} K are {num(d['first_step']['float32_spacing_at_background'])}"
        f" K apart; {pct(d['variants']['f32']['lost_share'])} of the float32 updates were rounded away entirely. "
        f"After {df} steps all-float32 holds {num(f32['perturbation_rms_ratio']['median'])} times the perturbation "
        f"the exact scheme holds; its error is {pct(f32['relative_error']['median'])} of the perturbation. "
        f"Storing T - {g(cfg['background_k'])} K in float32 brings the error to "
        f"{num(pert['relative_error']['median'])} of the perturbation, "
        f"{pct(d['rounding_vs_discretisation']['f32-perturbation']['median'])} of the scheme's own discretisation "
        "error.",
        f"- **A tracer without a background (case 1): float32 is safe.** After {g(t32['time'])} domain "
        f"crossings its rounding error is {num(t32['error_vs_exact_scheme']['median'])} of the bump height, "
        f"{num(tr['rounding_vs_discretisation']['f32']['median'])} times the discretisation error. "
        f"The same bump on {hot_bg} K: rounding error {num(h32['error_vs_exact_scheme']['median'])}, mass drift "
        f"{pct(h32['mass_drift']['median'])} of the bump's mass; the perturbation form brings both back to the "
        "tracer's level.",
        f"- **Gravity waves on {g(w['config']['depth_m'])} m depth (case 3): float32 changes the energy about "
        f"as much as the scheme does.** Rounding moves the energy by a median {ci(ws['f32'])} times the scheme's own "
        "RK4 damping (95 % interval in brackets); float64 state with float32 tendencies "
        f"{num(ws['f64-state-f32-tend']['median'])}, Kahan "
        f"{num(ws['f32-kahan']['median'])}, the perturbation form {num(ws['f32-perturbation']['median'])}.",
        "- **Float64 arithmetic inside the step does not rescue a float32 state.** The loss happens where the "
        "increment is added to the stored value. Computing the step in float64 and rounding the sum to float32 "
        f"lost {pct(lost['f32-state-f64-step']['lost_share'])} of the updates in case 2 (all-float32: "
        f"{pct(lost['f32']['lost_share'])}), and for the bump on {hot_bg} K "
        f"its error was {num(hs['ratio']['median'])} times that of all-float32 (larger in {hs['larger']} of "
        f"{hs['smaller'] + hs['larger'] + hs['ties']} cases, {pval(hs['sign_test_p'])}).",
        "",
    ]


def verification_section(results: Path) -> list[str]:
    v = load(results, "verification.json")
    out = [
        "### 0. The float64 schemes, verified",
        "",
        "Error against the exact solution of each equation, grid and time step refined together. Observed order "
        "= log2(error on the coarser grid / error on this grid).",
        "",
        "| case | grids | error on each grid | observed order | theory |",
        "|---|---|---|---|---:|",
    ]
    for case, key, label in (
        ("advection", "rms_error", "1. advection (RMS, bump height 1)"),
        ("diffusion", "rms_error", "2. diffusion (RMS, amplitude 1)"),
        ("shallow_water", "energy_norm_error", "3. shallow water (energy norm, relative)"),
    ):
        r = v[case]
        orders = ", ".join("-" if o is None else f"{o:.2f}" for o in r["order"])
        errs = ", ".join(num(e) for e in r[key])
        out.append(f"| {label} | {', '.join(map(str, r['grids']))} | {errs} | {orders} | {r['theory']} |")
    c = v["conservation_float64"]
    out += [
        "",
        "Conserved in exact arithmetic, measured in float64 over the run lengths of the study: total tracer, "
        f"relative change {num(c['advection_total_relative_change'])} (advection, 1600 steps); total temperature, "
        f"{num(c['diffusion_total_relative_change'])} (diffusion, 1000 steps); mean depth, change "
        f"{num(c['shallow_water_mean_depth_change_m'])} m (shallow water, 2000 steps); work done by the shallow-water "
        f"operator, {num(c['shallow_water_operator_work_relative'])} of the sum of its terms' sizes.",
        "",
    ]
    return out


def diffusion_section(results: Path) -> list[str]:
    d = load(results, "diffusion.json")
    cfg, f = d["config"], d["final_step"]
    fs = d["first_step"]
    yard = d["variants"]["f64"]["steps"][f]["discretisation_relative"]
    out = [
        "### 2. Diffusion of a small perturbation on a large background",
        "",
        f"{cfg['cases']} random perturbations, RMS {g(cfg['amplitude_k'])} K on {g(cfg['background_k'])} K, "
        f"{cfg['n']} x {cfg['n']} grid, diffusion number r = {g(cfg['r'])}, {f} forward-Euler steps. Error = RMS "
        "difference from the exact solution of the discrete scheme at the last step, as a share of the RMS of the "
        "exact perturbation then. Medians over the cases, 95 % bootstrap intervals in brackets. The last column "
        "compares each variant with all-float32 on the same cases (exact two-sided sign test).",
        "",
        f"Float32 spacing at {g(cfg['background_k'])} K: {num(fs['float32_spacing_at_background'])} K, so any "
        f"increment below {num(fs['float32_spacing_at_background'] / 2)} K is lost when it is added. At the first "
        f"step a median {pct(float(np.median(fs['share_below_half_spacing'])))} of the grid points have an increment "
        f"that small (median increment {num(float(np.median(fs['median_abs_increment_k'])))} K); as the "
        "perturbation decays, more of them fall below.",
        "",
        "| variant | error, share of the perturbation | perturbation left, ratio to exact | updates lost "
        "| rounding / discretisation error | restores float64 | against all float32 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for v, r in d["variants"].items():
        s = r["steps"][f]
        lost = "-" if r["lost_share"] is None else pct(r["lost_share"])
        rd = d["rounding_vs_discretisation"][v]
        out.append(
            f"| {name(v)} | {ci(s['relative_error'])} | {num(s['perturbation_rms_ratio']['median'])} | {lost} "
            f"| {num(rd['median'])} | {yes(rd['restores_float64'])} | {vs(d['paired_vs_f32'].get(v))} |"
        )
    out += [
        "",
        f"The scheme's own discretisation error (exact discrete solution against the exact solution of the heat "
        f'equation) is {ci(yard)} of the perturbation. "Updates lost": nonzero increments after which the stored '
        "value did not change (not defined for the compensated variant, which keeps them in its compensation "
        "array).",
        "",
        f"**Where float32 becomes safe: the same run for other perturbation sizes** ({d['sweep_config']['cases']} "
        "cases each; error as a share of the perturbation, median).",
        "",
        "| perturbation RMS | "
        + " | ".join(f"`{v}`" for v in d["sweep_config"]["variants"])
        + " | discretisation error |",
        "|---:|" + "---:|" * (len(d["sweep_config"]["variants"]) + 1),
    ]
    for amp, row in d["sweep"].items():
        cells = " | ".join(num(row[v]["median"]) for v in d["sweep_config"]["variants"])
        out.append(f"| {g(float(amp))} K | {cells} | {num(row['discretisation_relative']['median'])} |")
    out.append("")
    return out


def advection_section(results: Path) -> list[str]:
    a = load(results, "advection.json")
    cfg = a["config"]
    out = [
        "### 1. Tracer advection",
        "",
        f"{cfg['cases']} random bumps (height {g(cfg['amplitude'])}, random centre, width and wind direction), "
        f"{cfg['n']} x {cfg['n']} cells, Courant number {g(cfg['courant'])}, run for "
        f"{', '.join(g(t) for t in cfg['save_times'])} domain crossings. Rounding error = RMS difference from the "
        "exact solution of the discrete scheme, in units of the bump height. Mass drift = change of the total "
        "tracer since the start, as a share of the bump's mass (size of the drift, median).",
        "",
    ]
    for label, title in (("tracer", "A tracer with no background"), ("on_288", "The same bump on 288 K")):
        r = a["runs"][label]
        f = r["final_step"]
        steps = sorted(r["variants"]["f64"]["steps"], key=int)[1:]
        times = [g(r["variants"]["f64"]["steps"][s]["time"]) for s in steps]
        yard = r["variants"]["f64"]["steps"][f]["discretisation_error"]
        out += [
            f"**{title}** (background {g(cfg['backgrounds'][label])}).",
            "",
            f"| variant | rounding error after {', '.join(times)} crossings | at {times[-1]}, 95 % interval "
            "| mass drift | updates lost | rounding / discretisation | restores float64 | against all float32 |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for v, run in r["variants"].items():
            errs = ", ".join(num(run["steps"][s]["error_vs_exact_scheme"]["median"]) for s in steps)
            lost = "-" if run["lost_share"] is None else pct(run["lost_share"])
            out.append(
                f"| {name(v)} | {errs} | {ci(run['steps'][f]['error_vs_exact_scheme'])} "
                f"| {num(run['steps'][f]['mass_drift']['median'])} | {lost} "
                f"| {num(r['rounding_vs_discretisation'][v]['median'])} "
                f"| {yes(r['rounding_vs_discretisation'][v]['restores_float64'])} | {vs(r['paired_vs_f32'].get(v))} |"
            )
        out += ["", f"Discretisation error of the scheme at {times[-1]} crossings: {ci(yard)} of the bump height.", ""]
    return out


def shallow_water_section(results: Path) -> list[str]:
    w = load(results, "shallow_water.json")
    cfg, f = w["config"], w["final_step"]
    f64 = w["variants"]["f64"]["steps"][f]
    days = f64["time_s"] / 86400
    if all(r["restores_float64"] for r in w["rounding_vs_discretisation"].values()):
        error_test = (
            f"By the error test alone every variant passes (rounding below {pct(w['restore_threshold'])} of it); "
            "the energy budget is where the variants differ."
        )
    else:
        failing = [v for v, r in w["rounding_vs_discretisation"].items() if not r["restores_float64"]]
        error_test = "Variants failing the error test: " + ", ".join(f"`{v}`" for v in failing) + "."
    out = [
        "### 3. Shallow-water gravity waves",
        "",
        f"{cfg['cases']} random height fields (RMS {g(cfg['eta_rms_m'])} m, at rest) on {g(cfg['depth_m'])} m "
        f"mean depth, f = {g(cfg['coriolis'])} 1/s, {cfg['n']} x {cfg['n']} C grid over "
        f"{g(cfg['length_m'] / 1000)} km, {f} RK4 steps ({num(days)} days). Float32 spacing at "
        f"{g(cfg['depth_m'])} m: {num(w['float32_spacing_at_depth_m'])} m. Error = difference from the exact "
        "solution of the discrete scheme in the energy norm, relative to the initial energy. Energy drift beyond "
        "the scheme = change of the energy minus the change the exact discrete solution has (RK4 damps a little), "
        "relative to the initial energy, by size.",
        "",
        "| variant | error, energy norm | energy drift beyond the scheme | that drift / the scheme's damping "
        "| mean depth drift | updates lost | restores float64 (error; energy) | against all float32 (error) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for v, r in w["variants"].items():
        s = r["steps"][f]
        lost = "-" if r["lost_share"] is None else pct(r["lost_share"])
        out.append(
            f"| {name(v)} | {ci(s['error_energy_norm'])} | {ci(s['energy_drift_beyond_scheme'])} "
            f"| {ci(w['energy_drift_vs_scheme_damping'][v])} | {num(s['mean_depth_drift_m']['median'])} m | {lost} "
            f"| {yes(w['rounding_vs_discretisation'][v]['restores_float64'])}; "
            f"{yes(w['energy_drift_vs_scheme_damping'][v]['conserves_like_float64'])} "
            f"| {vs(w['paired_vs_f32'].get(v))} |"
        )
    out += [
        "",
        f"The scheme's own energy change over the run, by size: {ci(f64['scheme_energy_drift'])}; it is a loss in "
        f"{cfg['cases'] - f64['scheme_energy_drift']['positive']} of {cfg['cases']} cases. "
        f"Its discretisation error against the exact solution of the continuous equations: "
        f"{ci(f64['discretisation_error_energy_norm'])} in the energy norm. " + error_test,
        "",
    ]
    return out


def portability_section(results: Path) -> list[str]:
    p = load(results, "portability.json")
    out = [
        "### 4. The diffusion kernel in gt4py",
        "",
        f"gt4py {p['gt4py_version']}: the diffusion step of case 2 as a field operator with a one-cell periodic "
        f"halo, {p['cases']} cases ({p['n']} x {p['n']}, {p['steps']} steps), compared with the NumPy kernel after "
        "every step. CPU time per step on one core, one case; the first call (which builds the program) is not "
        "timed.",
        "",
        "| backend | precision | largest difference from NumPy | values identical to NumPy | largest change of the "
        "field | CPU time per step, gt4py | same, NumPy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in p["runs"]:
        out.append(
            f"| `{row['backend']}` | {row['dtype']} | {num(row['max_abs_diff_k'])} K | {pct(row['identical_share'])} "
            f"| {num(row['max_change_from_start_k'])} K | {num(row['seconds_per_step'] * 1000)} ms "
            f"| {num(row['numpy_seconds_per_step'] * 1000)} ms |"
        )
    out += ["", "Compiled backends tried on the same machine:", ""]
    out += [f"- `{b}`: {text}." for b, text in p["attempts"].items() if b != "embedded"]
    out.append("")
    return out


def environment_line(results: Path) -> list[str]:
    e = load(results, "environment.json")
    walls = ", ".join(f"{k.replace('_', ' ')} {num(v)} s" for k, v in e["wall_seconds"].items())
    return [
        f"Run on {e['cpu']}, {e['logical_cores']} logical cores, {e['workers']} worker processes, Python "
        f"{e['python']}, NumPy {e['numpy']}, SciPy {e['scipy']}; wall time {walls}.",
    ]


def block(results: Path) -> str:
    lines = [
        *headline(results),
        *verification_section(results),
        *advection_section(results),
        *diffusion_section(results),
        *shallow_water_section(results),
        *portability_section(results),
        *environment_line(results),
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--readme", default=str(ROOT / "README.md"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    readme = Path(args.readme)
    text = readme.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{BEGIN}\n{block(Path(args.results))}\n{END}{tail}"
    if args.check:
        if new != text:
            print("README.md results section is out of date; run python scripts/make_tables.py", file=sys.stderr)
            sys.exit(1)
        print("README.md results section matches results/")
        return
    readme.write_text(new, encoding="utf-8", newline="\n")
    print(f"wrote {readme}")


if __name__ == "__main__":
    main()
