# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The exact solution of the discrete scheme, computed per Fourier mode.

All three cases are linear with constant coefficients on a doubly periodic grid, so the spatial operator
is a circular convolution: its response to a unit impulse is its kernel, and the discrete Fourier
transform of the kernel is its symbol L(k), a fields x fields matrix per wavenumber. One step of a
Runge-Kutta method multiplies each mode by the matrix polynomial P(dt L(k)), and n steps by its n-th power.
This gives the answer the scheme would give in exact arithmetic, so every variant's rounding error,
float64 included, can be measured against something that is not itself a run.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .engine import POLYNOMIAL, Operator


def symbol(op: Operator, shape: tuple[int, ...]) -> np.ndarray:
    """Return L(k) with shape (cases, ny, nx, fields, fields) for a float64 operator on states of this shape."""
    fields = shape[0]
    kernels = np.empty((fields, fields, *shape[1:]))
    for j in range(fields):
        impulse = np.zeros(shape)
        impulse[j, :, 0, 0] = 1.0
        kernels[:, j] = op(impulse)
    return np.moveaxis(np.fft.fft2(kernels), (0, 1), (-2, -1))


def amplification(op: Operator, method: str, dt: float, shape: tuple[int, ...]) -> np.ndarray:
    """P(dt L(k)) for one step of `method`, shape (cases, ny, nx, fields, fields)."""
    z = dt * symbol(op, shape)
    eye = np.broadcast_to(np.eye(shape[0]), z.shape)
    out: np.ndarray = np.zeros_like(z)
    term = np.array(eye, dtype=complex)
    for m, c in enumerate(POLYNOMIAL[method]):
        if m:
            term = term @ z
        out += c * term
    return out


def discrete_exact(
    op: Operator, method: str, dt: float, perturbation: np.ndarray, steps: Iterable[int]
) -> dict[int, np.ndarray]:
    """The scheme's exact answer for the perturbation after each number of steps in `steps` (float64).

    The background is not passed: the operator maps a constant state to zero, so it does not change.
    """
    p = amplification(op, method, dt, perturbation.shape)
    qhat = np.moveaxis(np.fft.fft2(perturbation), 0, -1)[..., None]  # (cases, ny, nx, fields, 1)
    out: dict[int, np.ndarray] = {}
    done, power = 0, np.broadcast_to(np.eye(perturbation.shape[0]), p.shape).astype(complex)
    for n in sorted(set(steps)):
        power = power @ np.linalg.matrix_power(p, n - done)
        done = n
        field = (power @ qhat)[..., 0]
        out[n] = np.fft.ifft2(np.moveaxis(field, -1, 0)).real
    return out
