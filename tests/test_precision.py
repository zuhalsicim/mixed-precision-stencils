# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""The float32 effects the study is about, reproduced on small cases, and the variants' mechanics."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from mpstencils import diffusion
from mpstencils.engine import F32, F64, VARIANTS, Run, integrate


def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a**2)))


def test_numpy_multiply_add_is_not_fused() -> None:
    """NumPy multiply-add matches two roundings, not one fused rounding of the exact product-sum."""
    a = np.float32(288.0)
    b = np.float32(0.1)
    c = np.float32(-28.8)
    separate = np.float32(a * b) + c
    fused = np.float32(np.float64(a) * np.float64(b) + np.float64(c))
    assert separate != fused
    assert a * b + c == separate


def test_weighted_sum_of_five_values_loses_more_than_face_differences() -> None:
    """Face differences of neighbouring float32 values are exact. A weighted sum of the five values is not."""
    rng = np.random.default_rng(0)
    n = 16
    r = 0.1
    perturbation = rng.normal(size=(n, n))
    perturbation *= 0.01 / np.sqrt(np.mean(perturbation**2))
    field = (288.0 + perturbation).astype(np.float32)
    neighbours = np.roll(field, -1, axis=-1)
    face = neighbours - field
    exact_face = neighbours.astype(np.float64) - field.astype(np.float64)
    np.testing.assert_array_equal(face.astype(np.float64), exact_face)

    stored = field.astype(np.float64)
    reference = diffusion.flux_step(stored, r)
    flux = diffusion.flux_step(field, r).astype(np.float64)
    weighted = diffusion.weighted_sum_step(field, r).astype(np.float64)
    np.testing.assert_allclose(diffusion.flux_step(stored, r), diffusion.weighted_sum_step(stored, r))
    op = diffusion.operator(np.dtype(np.float64), 1.0, 1.0)
    np.testing.assert_allclose(diffusion.flux_step(stored, r), stored + r * op(stored))
    assert _rms(weighted - reference) > _rms(flux - reference)


def test_float32_spacing_at_288_is_two_to_the_minus_15() -> None:
    assert np.spacing(np.float32(288.0)) == np.float32(2.0**-15)  # 3.05e-5 K
    assert np.float32(288.0) + np.float32(1.5e-5) == np.float32(288.0)  # below half the spacing: lost
    assert np.float32(288.0) + np.float32(1.6e-5) == np.float32(288.0) + np.float32(2.0**-15)


def _tiny_perturbation(amplitude: float) -> dict[str, Any]:
    cfg = {"n": 64, "r": 0.02, "cases": 4, "modes": 3, "kmax": 1, "amplitude_k": amplitude, "background_k": 288.0,
           "seed": 9}  # fmt: skip
    return diffusion.setup(cfg)


def _run(s: dict[str, Any], variant: str, steps: int = 300) -> Run:
    return integrate(
        lambda t: diffusion.operator(t, s["nu"], s["dx"]),
        "euler",
        s["background"],
        s["perturbation"],
        s["dt"],
        steps,
        VARIANTS[variant],
        [0, steps],
    )


def test_float32_swamping_freezes_a_small_perturbation_on_288_k() -> None:
    """Every increment is below half the spacing at 288 K, so float32 never changes the state at all."""
    s = _tiny_perturbation(0.01)
    dq = s["dt"] * diffusion.operator(F64, s["nu"], s["dx"])(s["background"] + s["perturbation"])
    assert np.abs(dq).max() < 2.0**-16  # the whole field is below the threshold
    run = _run(s, "f32")
    assert run.lost_share == 1.0
    np.testing.assert_array_equal(run.states[300], run.states[0])
    exact = _run(s, "f64")
    moved = np.abs(exact.states[300] - exact.states[0]).max()
    assert moved > 10 * 2.0**-15  # the true answer moved by many float32 spacings


def test_float64_arithmetic_inside_the_step_does_not_help_a_float32_state() -> None:
    s = _tiny_perturbation(0.01)
    run = _run(s, "f32-state-f64-step")
    assert run.lost_share == 1.0
    np.testing.assert_array_equal(run.states[300], run.states[0])


def test_perturbation_form_and_compensation_recover_the_decay() -> None:
    s = _tiny_perturbation(0.01)
    exact = _run(s, "f64").states[300]
    change = np.abs(exact - s["background"] - s["perturbation"]).max()
    for variant, tol in (("f32-perturbation", 1e-4), ("f32-kahan", 0.05), ("f64-state-f32-tend", 0.05)):
        err = np.abs(_run(s, variant).states[300] - exact).max()
        assert err < tol * change, (variant, err, change)


def test_kahan_keeps_what_the_addition_rounds_away() -> None:
    """Adding 1e-6 K to 288 K 100,000 times: plain float32 stays at 288, compensated summation reaches 288.1."""
    inc = np.float32(1e-6)
    plain = total = np.float32(288.0)
    comp = np.float32(0.0)
    for _ in range(100_000):
        plain = plain + inc
        y = inc - comp
        t = total + y
        comp = (t - total) - y
        total = t
    assert plain == np.float32(288.0)
    assert abs(float(total) - (288.0 + 100_000 * float(inc))) < 2.0**-15


def test_variants_store_in_the_dtype_they_claim() -> None:
    s = _tiny_perturbation(0.01)
    for name, v in VARIANTS.items():
        run = _run(s, name, steps=2)
        assert run.states[2].dtype == F64  # returned in float64 for comparison
        stored = run.states[2] - (s["background"] if v.perturbation else 0)
        if v.storage == F32:
            np.testing.assert_array_equal(stored.astype(F32).astype(F64), stored)


def test_decisions_matches_advection_on_288_results() -> None:
    root = Path(__file__).resolve().parents[1]
    advection = json.loads((root / "results" / "advection.json").read_text(encoding="utf-8"))
    paired = advection["runs"]["on_288"]["paired_vs_f32"]["f32-state-f64-step"]
    total = paired["smaller"] + paired["larger"] + paired["ties"]
    assert total == advection["config"]["cases"]

    decisions = (root / "DECISIONS.md").read_text(encoding="utf-8")
    ratio_text = f"{paired['ratio']['median']:.2f}x"
    counts_text = f"{paired['larger']} / {total}"
    assert ratio_text in decisions
    assert counts_text in decisions
    assert "cause was not isolated" in decisions
    assert "1.88x" not in decisions
    assert "198 / 200" not in decisions
    assert "dithering" not in decisions
