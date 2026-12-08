# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Pure-stdlib detector for silent floating-point underflow and lost updates.

Simulates IEEE-754 round-to-nearest-ties-to-even arithmetic for ``float32``,
``float16``, and ``bfloat16`` using only the Python standard library so it can
run as a fast CLI check or GitHub Action without installing NumPy or PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
import numbers
import os
import struct
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SUPPORTED_DTYPES: tuple[str, ...] = ("float32", "float16", "bfloat16")

_DTYPE_PARAMS: dict[str, tuple[int, int]] = {
    "float32": (23, -126),
    "float16": (10, -14),
    "bfloat16": (7, -126),
}


@dataclass(frozen=True)
class UnderflowAuditReport:
    """Summary of lost updates and net flux distortion for one update step."""

    dtype: str
    total_count: int
    nonzero_update_count: int
    lost_update_count: int
    lost_update_fraction: float
    net_flux_exact: float
    net_flux_rounded: float
    relative_flux_loss: float
    min_abs_update_to_ulp_ratio: float | None


@dataclass(frozen=True)
class GateResult:
    """Pass/fail verdict for an underflow audit against configured thresholds."""

    report: UnderflowAuditReport
    passed: bool
    max_lost_fraction: float
    max_flux_loss: float | None
    violations: tuple[str, ...]

    @property
    def status(self) -> str:
        return "pass" if self.passed else "fail"

    def summary_line(self) -> str:
        r = self.report
        flux_text = _format_percent(r.relative_flux_loss)
        base = (
            f"{self.status}: dtype={r.dtype} "
            f"lost={r.lost_update_count}/{r.nonzero_update_count} "
            f"({r.lost_update_fraction:.4%}) "
            f"rel_flux_loss={flux_text}"
        )
        if self.violations:
            return f"{base} [{'; '.join(self.violations)}]"
        return base


def _format_percent(value: float) -> str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.4%}"


def _format_fixed(value: float) -> str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.6f}"


def _json_safe_float(value: float | None) -> float | str | None:
    if value is None or math.isfinite(value):
        return value
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return "nan"


def _validate_dtype(dtype: str) -> str:
    if dtype not in _DTYPE_PARAMS:
        supported = ", ".join(SUPPORTED_DTYPES)
        raise ValueError(f"unsupported dtype {dtype!r}; choose one of: {supported}")
    return dtype


def _round_binary32(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    try:
        packed = struct.pack("<f", x)
    except OverflowError:
        return math.copysign(math.inf, x)
    return float(struct.unpack("<f", packed)[0])


def _round_binary16(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    try:
        packed = struct.pack("<e", x)
    except OverflowError:
        return math.copysign(math.inf, x)
    return float(struct.unpack("<e", packed)[0])


def _round_bfloat16(x: float) -> float:
    """Round float64 directly to IEEE-754 bfloat16 (ties to even)."""
    if math.isnan(x):
        return math.nan
    if math.isinf(x):
        return x
    try:
        packed = struct.pack("<f", x)
    except OverflowError:
        return math.copysign(math.inf, x)
    u32: int = struct.unpack("<I", packed)[0]
    if (u32 & 0x7FFFFFFF) == 0x7F800000:
        return math.copysign(math.inf, x)
    # Every bfloat16 midpoint (normal or subnormal) is exact in binary32.
    # Avoid double rounding when x fell strictly above or below that midpoint.
    if (u32 & 0xFFFF) == 0x8000:
        f32_val = float(struct.unpack("<f", packed)[0])
        if abs(x) > abs(f32_val):
            u32 += 1
        elif abs(x) < abs(f32_val):
            u32 -= 1
    lsb = (u32 >> 16) & 1
    rounded = (u32 + 0x7FFF + lsb) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", rounded))[0])


def round_to_dtype(x: float, dtype: str = "float32") -> float:
    """Round a Python float to the target format with ties-to-even rounding."""
    _validate_dtype(dtype)
    if dtype == "float32":
        return _round_binary32(x)
    if dtype == "float16":
        return _round_binary16(x)
    return _round_bfloat16(x)


def dtype_ulp(x: float, dtype: str = "float32") -> float:
    """Return the spacing between adjacent representable numbers at ``|x|``."""
    _validate_dtype(dtype)
    if not math.isfinite(x):
        raise ValueError("cannot compute ULP for a non-finite value")
    mbits, min_exp = _DTYPE_PARAMS[dtype]
    av = abs(x)
    if av == 0.0 or av < math.ldexp(1.0, min_exp):
        return math.ldexp(1.0, min_exp - mbits)
    _, exp = math.frexp(av)
    return math.ldexp(1.0, (exp - 1) - mbits)


def _is_bool_like(value: Any) -> bool:
    return isinstance(value, bool) or type(value).__name__ in ("bool", "bool_")


def _extract_finite_floats(values: Any, label: str) -> tuple[list[float], tuple[int, ...] | None]:
    if isinstance(values, (str, bytes, bytearray, dict)):
        raise ValueError(f"{label} must be a sequence of real numbers, got {type(values).__name__}")
    shape: tuple[int, ...] | None = None
    if hasattr(values, "shape") and hasattr(values, "flat"):
        shape = tuple(int(dim) for dim in values.shape)
        raw: Iterable[Any] = values.flat
    elif isinstance(values, Iterable):
        raw = values
    else:
        raise ValueError(f"{label} must be an iterable of real numbers, got {type(values).__name__}")

    out: list[float] = []
    for idx, item in enumerate(raw):
        if _is_bool_like(item):
            raise ValueError(f"{label}[{idx}] must be a real number, not a boolean")
        if not isinstance(item, numbers.Real):
            raise ValueError(f"{label}[{idx}] must be a real number, got {type(item).__name__}")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"{label}[{idx}] must be finite, got {val!r}")
        out.append(val)
    return out, shape


def audit_lost_updates(
    u: Iterable[Any],
    du: Iterable[Any],
    dtype: str = "float32",
) -> UnderflowAuditReport:
    """Measure silent lost updates and net flux loss for ``u + du`` in ``dtype``.

    Compares the exact float64 update ``u + du`` against the rounded update
    ``fl(fl(u) + fl(du))`` for every element.
    """
    _validate_dtype(dtype)
    u_vals, u_shape = _extract_finite_floats(u, "u")
    du_vals, du_shape = _extract_finite_floats(du, "du")

    if u_shape is not None and du_shape is not None and u_shape != du_shape:
        raise ValueError(f"u and du shapes do not match: {u_shape} vs {du_shape}")
    if len(u_vals) != len(du_vals):
        raise ValueError(f"u and du lengths do not match: {len(u_vals)} vs {len(du_vals)}")

    nonzero_count = 0
    lost_count = 0
    rounded_deltas: list[float] = []
    min_ratio: float | None = None

    for idx, (u_i, du_i) in enumerate(zip(u_vals, du_vals, strict=True)):
        u_q = round_to_dtype(u_i, dtype)
        du_q = round_to_dtype(du_i, dtype)
        updated_q = round_to_dtype(u_q + du_q, dtype)
        if not (math.isfinite(u_q) and math.isfinite(du_q) and math.isfinite(updated_q)):
            raise ValueError(f"element {idx} overflows {dtype}: u={u_i!r}, du={du_i!r}")

        rounded_deltas.append(updated_q - u_q)
        if du_i != 0.0:
            nonzero_count += 1
            if updated_q == u_q:
                lost_count += 1
            ratio = abs(du_i) / dtype_ulp(u_q, dtype)
            if min_ratio is None or ratio < min_ratio:
                min_ratio = ratio

    lost_fraction = (lost_count / nonzero_count) if nonzero_count > 0 else 0.0
    net_flux_exact = math.fsum(du_vals)
    net_flux_rounded = math.fsum(rounded_deltas)
    if abs(net_flux_exact) > 0.0:
        relative_flux_loss = abs(net_flux_rounded - net_flux_exact) / abs(net_flux_exact)
    elif abs(net_flux_rounded) > 0.0:
        relative_flux_loss = math.inf
    else:
        relative_flux_loss = 0.0

    return UnderflowAuditReport(
        dtype=dtype,
        total_count=len(u_vals),
        nonzero_update_count=nonzero_count,
        lost_update_count=lost_count,
        lost_update_fraction=lost_fraction,
        net_flux_exact=net_flux_exact,
        net_flux_rounded=net_flux_rounded,
        relative_flux_loss=relative_flux_loss,
        min_abs_update_to_ulp_ratio=min_ratio,
    )


def evaluate_gate(
    report: UnderflowAuditReport,
    max_lost_fraction: float = 0.05,
    max_flux_loss: float | None = None,
) -> GateResult:
    """Compare an audit report against threshold limits."""
    if (
        _is_bool_like(max_lost_fraction)
        or not math.isfinite(max_lost_fraction)
        or not (0.0 <= max_lost_fraction <= 1.0)
    ):
        raise ValueError(f"max_lost_fraction must be between 0.0 and 1.0, got {max_lost_fraction!r}")
    if max_flux_loss is not None and (
        _is_bool_like(max_flux_loss) or not math.isfinite(max_flux_loss) or max_flux_loss < 0.0
    ):
        raise ValueError(f"max_flux_loss must be finite and non-negative, got {max_flux_loss!r}")

    violations: list[str] = []
    if report.lost_update_fraction > max_lost_fraction:
        violations.append(f"lost_update_fraction {report.lost_update_fraction:.6f} > {max_lost_fraction:.6f}")
    if max_flux_loss is not None and report.relative_flux_loss > max_flux_loss:
        violations.append(f"relative_flux_loss {_format_fixed(report.relative_flux_loss)} > {max_flux_loss:.6f}")

    return GateResult(
        report=report,
        passed=not violations,
        max_lost_fraction=max_lost_fraction,
        max_flux_loss=max_flux_loss,
        violations=tuple(violations),
    )


def demo_stencil_step() -> tuple[list[float], list[float]]:
    """Return a 32-cell periodic diffusion and heating step near 300 K."""
    n = 32
    background_k = 300.0
    amplitude_k = 0.0042
    diffusion_number = 0.1
    radiative_forcing_k = 2.0e-6

    u = [background_k + amplitude_k * math.sin(2.0 * math.pi * i / n) for i in range(n)]
    du = [diffusion_number * (u[(i + 1) % n] - 2.0 * u[i] + u[(i - 1) % n]) + radiative_forcing_k for i in range(n)]
    return u, du


def _load_audit_json(path: Path, dtype_override: str | None) -> tuple[list[Any], list[Any], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("audit JSON root must be an object with keys 'u' and 'du'")
    if "u" not in payload or "du" not in payload:
        raise ValueError("audit JSON must contain both 'u' and 'du' arrays")
    json_dtype = payload.get("dtype", "float32")
    if not isinstance(json_dtype, str):
        raise ValueError(f"audit JSON 'dtype' must be a string, got {type(json_dtype).__name__}")
    dtype = dtype_override if dtype_override is not None else json_dtype
    return payload["u"], payload["du"], dtype


def _sanitize_github_value(value: str) -> str:
    return value.replace("\r", " ").replace("\n", " ")


def _write_github_output(result: GateResult) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not output_path:
        return
    r = result.report
    pairs = [
        ("status", result.status),
        ("passed", "true" if result.passed else "false"),
        ("dtype", r.dtype),
        ("lost_update_count", str(r.lost_update_count)),
        ("nonzero_update_count", str(r.nonzero_update_count)),
        ("lost_update_fraction", f"{r.lost_update_fraction:.6f}"),
        ("relative_flux_loss", _format_fixed(r.relative_flux_loss)),
        ("summary", _sanitize_github_value(result.summary_line())),
    ]
    with Path(output_path).open("a", encoding="utf-8", newline="\n") as fh:
        for key, value in pairs:
            fh.write(f"{key}={value}\n")


def _write_github_step_summary(result: GateResult) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_path:
        return
    r = result.report
    min_ratio = "n/a" if r.min_abs_update_to_ulp_ratio is None else f"{r.min_abs_update_to_ulp_ratio:.4g}"
    lines = [
        "### Float Underflow Audit Gate",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Status | `{result.status}` |",
        f"| Dtype | `{r.dtype}` |",
        f"| Lost updates | `{r.lost_update_count} / {r.nonzero_update_count}` (`{r.lost_update_fraction:.4%}`) |",
        f"| Max lost fraction | `{result.max_lost_fraction:.4%}` |",
        f"| Relative flux loss | `{_format_percent(r.relative_flux_loss)}` |",
        f"| Min `|du| / ulp(u)` | `{min_ratio}` |",
        "",
    ]
    if result.violations:
        lines.append("Violations:")
        lines.extend(f"- `{item}`" for item in result.violations)
        lines.append("")
    with Path(summary_path).open("a", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))


def _format_human_report(result: GateResult) -> str:
    r = result.report
    min_ratio = "n/a" if r.min_abs_update_to_ulp_ratio is None else f"{r.min_abs_update_to_ulp_ratio:.6g}"
    lines = [
        f"Float Underflow Audit Gate ({r.dtype}): {result.status.upper()}",
        f"  total elements:        {r.total_count}",
        f"  nonzero updates:       {r.nonzero_update_count}",
        f"  lost updates:          {r.lost_update_count} ({r.lost_update_fraction:.4%})",
        f"  net flux (exact):      {r.net_flux_exact:.6e}",
        f"  net flux (rounded):    {r.net_flux_rounded:.6e}",
        f"  relative flux loss:    {_format_percent(r.relative_flux_loss)}",
        f"  min |du| / ulp(u):     {min_ratio}",
        f"  max lost fraction:     {result.max_lost_fraction:.4%}",
    ]
    if result.max_flux_loss is not None:
        lines.append(f"  max flux loss:         {result.max_flux_loss:.4%}")
    if result.violations:
        lines.append("  violations:            " + "; ".join(result.violations))
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stencil-underflow-audit",
        description="Detect silent float32, float16, and bfloat16 lost updates in stencil or ODE steps.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in 300 K diffusion and heating stencil update step.",
    )
    mode.add_argument(
        "--audit-json",
        type=Path,
        metavar="PATH",
        help="Path to a JSON file containing 'u', 'du', and optional 'dtype'.",
    )
    parser.add_argument(
        "--dtype",
        choices=SUPPORTED_DTYPES,
        default=None,
        help="Target floating-point format (overrides 'dtype' in --audit-json; defaults to float32).",
    )
    parser.add_argument(
        "--max-lost-fraction",
        type=float,
        default=0.05,
        help="Maximum allowed fraction of nonzero updates that round away (default: 0.05).",
    )
    parser.add_argument(
        "--max-flux-loss",
        type=float,
        default=None,
        help="Optional maximum allowed relative net flux loss.",
    )
    enforcement = parser.add_mutually_exclusive_group()
    enforcement.add_argument(
        "--fail-on-violation",
        action="store_true",
        help="Exit with code 1 when a threshold is violated (default for --audit-json).",
    )
    enforcement.add_argument(
        "--warn-only",
        action="store_true",
        help="Always exit with code 0 on threshold violations (default for --demo).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the audit report and verdict as JSON.",
    )
    parser.add_argument(
        "--github-output",
        action="store_true",
        help="Append structured outputs to the file named by GITHUB_OUTPUT.",
    )
    parser.add_argument(
        "--github-step-summary",
        action="store_true",
        help="Append a Markdown summary table to the file named by GITHUB_STEP_SUMMARY.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m mpstencils.underflow_gate``."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.demo:
            u, du = demo_stencil_step()
            dtype = args.dtype if args.dtype is not None else "float32"
        else:
            u, du, dtype = _load_audit_json(args.audit_json, args.dtype)

        report = audit_lost_updates(u, du, dtype=dtype)
        result = evaluate_gate(
            report,
            max_lost_fraction=args.max_lost_fraction,
            max_flux_loss=args.max_flux_loss,
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.github_output:
        _write_github_output(result)
    if args.github_step_summary:
        _write_github_step_summary(result)

    if args.json:
        report_dict = asdict(result.report)
        report_dict["relative_flux_loss"] = _json_safe_float(result.report.relative_flux_loss)
        report_dict["min_abs_update_to_ulp_ratio"] = _json_safe_float(result.report.min_abs_update_to_ulp_ratio)
        payload: dict[str, Any] = {
            "status": result.status,
            "passed": result.passed,
            "max_lost_fraction": result.max_lost_fraction,
            "max_flux_loss": result.max_flux_loss,
            "violations": list(result.violations),
            "summary": result.summary_line(),
            **report_dict,
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(_format_human_report(result))

    if args.fail_on_violation:
        should_fail = True
    elif args.warn_only:
        should_fail = False
    else:
        should_fail = not args.demo

    return 0 if (result.passed or not should_fail) else 1


if __name__ == "__main__":
    raise SystemExit(main())
