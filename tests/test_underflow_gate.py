# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Unit and CLI tests for the pure-stdlib float underflow audit gate."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mpstencils.underflow_gate import (
    SUPPORTED_DTYPES,
    audit_lost_updates,
    demo_stencil_step,
    dtype_ulp,
    evaluate_gate,
    main,
    round_to_dtype,
)


def test_float32_rounding_matches_numpy_and_ties_to_even() -> None:
    half_ulp_1 = 2.0**-24
    # Even mantissa LSB stays at 1.0; odd mantissa LSB rounds up.
    assert round_to_dtype(1.0 + half_ulp_1, "float32") == 1.0
    assert round_to_dtype(1.0 + 3.0 * half_ulp_1, "float32") == 1.0 + 2.0**-22

    # Subnormals, signed zero, overflow, inf, nan.
    min_sub = 2.0**-149
    assert round_to_dtype(0.5 * min_sub, "float32") == 0.0
    assert round_to_dtype(1.5 * min_sub, "float32") == 2.0 * min_sub
    assert math.copysign(1.0, round_to_dtype(-0.0, "float32")) == -1.0
    assert math.isinf(round_to_dtype(1.0e39, "float32")) and round_to_dtype(1.0e39, "float32") > 0.0
    assert math.isinf(round_to_dtype(-1.0e39, "float32")) and round_to_dtype(-1.0e39, "float32") < 0.0
    assert math.isnan(round_to_dtype(math.nan, "float32"))
    assert round_to_dtype(math.inf, "float32") == math.inf

    for val in (0.0, -0.0, 288.0, 288.0 + 1.5e-5, 288.0 + 1.6e-5, -123.456789, 1e-40):
        assert round_to_dtype(val, "float32") == float(np.float32(val))


def test_float16_rounding_matches_numpy_and_ties_to_even() -> None:
    half_ulp_1 = 2.0**-11
    assert round_to_dtype(1.0 + half_ulp_1, "float16") == 1.0
    assert round_to_dtype(1.0 + 3.0 * half_ulp_1, "float16") == 1.0 + 2.0**-9

    min_sub = 2.0**-24
    assert round_to_dtype(0.5 * min_sub, "float16") == 0.0
    assert round_to_dtype(1.5 * min_sub, "float16") == 2.0 * min_sub
    assert round_to_dtype(65504.0, "float16") == 65504.0
    assert round_to_dtype(65520.0, "float16") == math.inf
    assert round_to_dtype(-65520.0, "float16") == -math.inf
    assert math.isnan(round_to_dtype(math.nan, "float16"))
    assert round_to_dtype(-math.inf, "float16") == -math.inf

    for val in (0.0, -0.0, 1.0, 288.0, 288.125, 288.375, -0.0001, 2.0**-24):
        assert round_to_dtype(val, "float16") == float(np.float16(val))


def test_bfloat16_rounding_ties_to_even_and_no_double_rounding() -> None:
    ulp_1 = 2.0**-7
    half_ulp_1 = 2.0**-8

    # Exact ties go to even mantissa LSB.
    assert round_to_dtype(1.0 + half_ulp_1, "bfloat16") == 1.0
    assert round_to_dtype(1.0 + ulp_1 + half_ulp_1, "bfloat16") == 1.0 + 2.0 * ulp_1

    # Values just above or below a bfloat16 midpoint must not suffer binary32 double rounding.
    assert round_to_dtype(1.0 + half_ulp_1 + 2.0**-30, "bfloat16") == 1.0 + ulp_1
    assert round_to_dtype(1.0 + half_ulp_1 - 2.0**-30, "bfloat16") == 1.0
    assert round_to_dtype(1.0 + ulp_1 + half_ulp_1 - 2.0**-30, "bfloat16") == 1.0 + ulp_1

    # Subnormals, subnormal-to-normal carry, negative zero, overflow, inf, nan.
    min_sub = 2.0**-133
    assert round_to_dtype(0.5 * min_sub, "bfloat16") == 0.0
    assert round_to_dtype(0.5 * min_sub + 2.0**-145, "bfloat16") == min_sub
    assert round_to_dtype(1.5 * min_sub, "bfloat16") == 2.0 * min_sub
    assert round_to_dtype(127.5 * min_sub, "bfloat16") == 2.0**-126
    assert math.copysign(1.0, round_to_dtype(-0.0, "bfloat16")) == -1.0
    assert round_to_dtype((2.0 - 2.0**-8) * 2.0**127, "bfloat16") == math.inf
    assert round_to_dtype(-(2.0 - 2.0**-8) * 2.0**127, "bfloat16") == -math.inf
    assert round_to_dtype(1.0e39, "bfloat16") == math.inf
    assert math.isnan(round_to_dtype(math.nan, "bfloat16"))
    assert round_to_dtype(math.inf, "bfloat16") == math.inf


def test_dtype_ulp_values_and_validation() -> None:
    assert dtype_ulp(288.0, "float32") == 2.0**-15
    assert dtype_ulp(0.0, "float32") == 2.0**-149
    assert dtype_ulp(288.0, "float16") == 0.25
    assert dtype_ulp(0.0, "float16") == 2.0**-24
    assert dtype_ulp(288.0, "bfloat16") == 2.0
    assert dtype_ulp(0.0, "bfloat16") == 2.0**-133

    with pytest.raises(ValueError, match="non-finite"):
        dtype_ulp(math.inf, "float32")
    with pytest.raises(ValueError, match="unsupported dtype"):
        dtype_ulp(1.0, "float8")


def test_audit_lost_updates_detects_swamping_and_flux_loss() -> None:
    u = [288.0, 288.0, 288.0, 288.0]
    du = [1.0e-6, 1.0e-6, 1.0e-6, 1.0e-6]
    report = audit_lost_updates(u, du, dtype="float32")

    assert report.dtype == "float32"
    assert report.total_count == 4
    assert report.nonzero_update_count == 4
    assert report.lost_update_count == 4
    assert report.lost_update_fraction == 1.0
    assert math.isclose(report.net_flux_exact, 4.0e-6, rel_tol=1e-12)
    assert report.net_flux_rounded == 0.0
    assert report.relative_flux_loss == 1.0
    assert report.min_abs_update_to_ulp_ratio is not None
    assert math.isclose(report.min_abs_update_to_ulp_ratio, 1.0e-6 / 2.0**-15, rel_tol=1e-12)


def test_audit_lost_updates_passes_perturbation_storage_and_handles_edge_cases() -> None:
    # Perturbation storage near 0 K preserves small updates cleanly.
    report = audit_lost_updates([0.001, -0.002, 0.003, 0.0], [1.0e-5, -1.5e-5, 2.0e-5, 0.0], dtype="float32")
    assert report.total_count == 4
    assert report.nonzero_update_count == 3
    assert report.lost_update_count == 0
    assert report.lost_update_fraction == 0.0
    assert report.relative_flux_loss < 1.0e-4

    # All-zero updates and empty inputs.
    zero_report = audit_lost_updates([288.0, 288.0], [0.0, 0.0], dtype="bfloat16")
    assert zero_report.nonzero_update_count == 0
    assert zero_report.lost_update_fraction == 0.0
    assert zero_report.relative_flux_loss == 0.0
    assert zero_report.min_abs_update_to_ulp_ratio is None

    empty_report = audit_lost_updates([], [], dtype="float16")
    assert empty_report.total_count == 0
    assert empty_report.lost_update_fraction == 0.0
    assert empty_report.min_abs_update_to_ulp_ratio is None

    # Exact zero net flux with zero rounded drift avoids division by zero.
    balanced = audit_lost_updates([288.0, 288.0], [1.0e-6, -1.0e-6], dtype="float32")
    assert balanced.lost_update_fraction == 1.0
    assert balanced.net_flux_exact == 0.0
    assert balanced.net_flux_rounded == 0.0
    assert balanced.relative_flux_loss == 0.0

    # Zero exact net flux with nonzero rounded drift reports infinite relative flux loss.
    asymmetric = audit_lost_updates([16777216.0, 0.0], [1.0, -1.0], dtype="float32")
    assert asymmetric.net_flux_exact == 0.0
    assert asymmetric.net_flux_rounded == -1.0
    assert math.isinf(asymmetric.relative_flux_loss)
    gate = evaluate_gate(asymmetric, max_lost_fraction=1.0, max_flux_loss=0.01)
    assert not gate.passed
    assert any("relative_flux_loss" in item for item in gate.violations)


def test_audit_lost_updates_accepts_multidimensional_numpy_arrays() -> None:
    u_arr = np.full((4, 4), 300.0, dtype=np.float64)
    du_arr = np.full((4, 4), 0.05, dtype=np.float64)
    bf16_report = audit_lost_updates(u_arr, du_arr, dtype="bfloat16")
    assert bf16_report.total_count == 16
    assert bf16_report.lost_update_count == 16
    assert bf16_report.lost_update_fraction == 1.0

    f16_report = audit_lost_updates(u_arr, np.full((4, 4), 0.25, dtype=np.float64), dtype="float16")
    assert f16_report.lost_update_count == 0
    assert f16_report.relative_flux_loss == 0.0


@pytest.mark.parametrize(
    ("u", "du", "dtype", "match"),
    [
        ([1.0, 2.0], [1.0], "float32", "lengths"),
        (np.zeros((2, 3)), np.zeros((3, 2)), "float32", "shapes"),
        ([True, False], [1.0, 1.0], "float32", "boolean"),
        ([1.0], [False], "float32", "boolean"),
        (np.array([True]), np.array([1.0]), "float32", "boolean"),
        ([math.nan], [1.0], "float32", "finite"),
        ([1.0], [math.inf], "float32", "finite"),
        ([1.0], [-math.inf], "float32", "finite"),
        (["1.0"], [1.0], "float32", "real number"),
        ("123", "456", "float32", "sequence"),
        ({"a": 1.0}, [1.0], "float32", "sequence"),
        ([70000.0], [1.0], "float16", "overflows float16"),
        ([1.0], [1.0], "float64", "unsupported dtype"),
    ],
)
def test_audit_lost_updates_rejects_invalid_inputs(u: Any, du: Any, dtype: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        audit_lost_updates(u, du, dtype=dtype)


def test_evaluate_gate_thresholds_and_validation() -> None:
    u, du = demo_stencil_step()
    report = audit_lost_updates(u, du, dtype="float32")
    assert report.lost_update_fraction > 0.5

    strict = evaluate_gate(report, max_lost_fraction=0.05, max_flux_loss=0.01)
    assert not strict.passed
    assert strict.status == "fail"
    assert len(strict.violations) == 2

    relaxed = evaluate_gate(report, max_lost_fraction=1.0, max_flux_loss=None)
    assert relaxed.passed
    assert relaxed.status == "pass"

    with pytest.raises(ValueError, match="max_lost_fraction"):
        evaluate_gate(report, max_lost_fraction=1.5)
    with pytest.raises(ValueError, match="max_flux_loss"):
        evaluate_gate(report, max_lost_fraction=0.05, max_flux_loss=-0.1)


def test_cli_demo_exit_codes_and_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    # --demo exits 0 by default even though it exhibits lost updates.
    rc = main(["--demo", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "fail"
    assert payload["passed"] is False
    assert payload["dtype"] == "float32"
    assert payload["lost_update_fraction"] > 0.5

    # --demo with --fail-on-violation exits 1.
    rc_fail = main(["--demo", "--dtype", "bfloat16", "--fail-on-violation"])
    assert rc_fail == 1
    out = capsys.readouterr().out
    assert "bfloat16" in out
    assert "FAIL" in out


def test_cli_audit_json_github_outputs_and_step_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    passing_file = tmp_path / "pass.json"
    passing_file.write_text(
        json.dumps({"u": [0.01, -0.02, 0.03], "du": [1.0e-4, -1.0e-4, 2.0e-4]}),
        encoding="utf-8",
    )
    gh_out = tmp_path / "github_output.txt"
    gh_sum = tmp_path / "github_summary.md"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(gh_sum))

    rc = main(["--audit-json", str(passing_file), "--github-output", "--github-step-summary"])
    assert rc == 0
    assert "PASS" in capsys.readouterr().out

    out_map = dict(line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines())
    assert out_map["status"] == "pass"
    assert out_map["passed"] == "true"
    assert out_map["dtype"] == "float32"
    assert out_map["lost_update_count"] == "0"
    assert out_map["nonzero_update_count"] == "3"
    assert out_map["lost_update_fraction"] == "0.000000"
    assert "relative_flux_loss" in out_map
    assert out_map["summary"].startswith("pass: dtype=float32")
    assert "| Status | `pass` |" in gh_sum.read_text(encoding="utf-8")

    # Failing JSON exits 1 by default and 0 with --warn-only; --dtype overrides JSON dtype.
    failing_file = tmp_path / "fail.json"
    failing_file.write_text(
        json.dumps({"dtype": "float16", "u": [300.0, 300.0], "du": [1.0e-5, 1.0e-5]}),
        encoding="utf-8",
    )
    assert main(["--audit-json", str(failing_file), "--max-flux-loss", "0.01"]) == 1
    assert "float16" in capsys.readouterr().out

    gh_sum_fail = tmp_path / "github_summary_fail.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(gh_sum_fail))
    assert (
        main(
            [
                "--audit-json",
                str(failing_file),
                "--dtype",
                "bfloat16",
                "--warn-only",
                "--github-step-summary",
            ]
        )
        == 0
    )
    assert "bfloat16" in capsys.readouterr().out
    assert "Violations:" in gh_sum_fail.read_text(encoding="utf-8")


def test_cli_rejects_bad_files_and_payloads(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "missing.json"
    assert main(["--audit-json", str(missing)]) == 1
    assert "Error:" in capsys.readouterr().err

    bad_root = tmp_path / "bad_root.json"
    bad_root.write_text("[1, 2, 3]", encoding="utf-8")
    assert main(["--audit-json", str(bad_root)]) == 1
    assert "object" in capsys.readouterr().err

    missing_keys = tmp_path / "missing_keys.json"
    missing_keys.write_text('{"u": [1.0]}', encoding="utf-8")
    assert main(["--audit-json", str(missing_keys)]) == 1
    assert "'du'" in capsys.readouterr().err

    bool_payload = tmp_path / "bool.json"
    bool_payload.write_text('{"u": [true], "du": [1.0]}', encoding="utf-8")
    assert main(["--audit-json", str(bool_payload)]) == 1
    assert "boolean" in capsys.readouterr().err


def test_cli_runs_pure_stdlib_without_numpy_or_scipy() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import runpy, sys\n"
        "class _BlockScientific:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in {'numpy', 'scipy', 'torch'}:\n"
        "            raise ModuleNotFoundError(f'blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockScientific())\n"
        "sys.argv = ['mpstencils.underflow_gate', '--demo', '--json']\n"
        "runpy.run_module('mpstencils.underflow_gate', run_name='__main__')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["dtype"] in SUPPORTED_DTYPES
    assert data["lost_update_count"] > 0


def test_cli_serializes_infinite_relative_flux_loss_in_json_and_warn_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    drift_file = tmp_path / "drift.json"
    drift_file.write_text(
        json.dumps({"dtype": "float32", "u": [16777216.0, 0.0, 0.0], "du": [1.0, -1.0, 5.0e-324]}),
        encoding="utf-8",
    )
    gh_out = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))

    rc = main(
        [
            "--audit-json",
            str(drift_file),
            "--max-lost-fraction",
            "1.0",
            "--max-flux-loss",
            "0.01",
            "--warn-only",
            "--json",
            "--github-output",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["relative_flux_loss"] == "inf"
    out_map = dict(line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines())
    assert out_map["relative_flux_loss"] == "inf"


def test_isolated_script_execution_ignores_caller_cwd_shadowing(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "mpstencils" / "underflow_gate.py"
    decoy_pkg = tmp_path / "mpstencils"
    decoy_pkg.mkdir()
    (decoy_pkg / "__init__.py").write_text("raise RuntimeError('shadowed')\n", encoding="utf-8")
    (decoy_pkg / "underflow_gate.py").write_text("raise RuntimeError('shadowed')\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-I", str(script_path), "--demo", "--json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["dtype"] == "float32"
    assert data["lost_update_count"] > 0
