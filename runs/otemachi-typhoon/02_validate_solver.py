"""Check the flow solver against known answers before using it on the city.

    uv run --project . python 02_validate_solver.py

1. Decay of a shear wave between two free-slip planes: exact solution of the Navier-Stokes
   equations, amplitude ~ exp(-nu (pi/H)^2 t). Tests streaming, collision, viscosity, free slip.
2. Flow past a square cylinder at Re = 22,000 at city-like resolution (10 cells per side):
   drag coefficient and shedding frequency against wind-tunnel values
   (Lyn et al. 1995: Cd ~ 2.1, St ~ 0.13). Tests walls, the turbulence model, inlet and outlet.
Writes out/validation.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import taichi as ti

HERE = Path(__file__).resolve().parent
ti.init(arch=ti.gpu, default_fp=ti.f32, log_level=ti.WARN)
from lbm import LBM  # noqa: E402


def shear_wave():
    nx, ny, nz, nu, amp, steps = 4, 4, 64, 0.02, 0.01, 20000
    s = LBM((nx, ny, nz), nu=nu, cs_smag=0.0, periodic_x=True, free_bottom=True)
    s.set_solid(np.zeros((nx, ny, nz), np.uint8))
    shape = np.cos(np.pi * (np.arange(nz) + 0.5) / nz)
    s.set_inlet(amp * shape)
    s.initialise()

    def amplitude():
        s.update_velocity()
        ux = s.vel.to_numpy()[..., 0].mean(axis=(0, 1))
        return float(ux @ shape / (shape @ shape))

    # skip the first 2000 steps: the start from pure equilibrium has a short transient
    for _ in range(2000):
        s.step()
    a0 = amplitude()
    for _ in range(steps):
        s.step()
    a1 = amplitude()
    rate = -np.log(a1 / a0) / steps
    exact = nu * (np.pi / nz) ** 2
    return {"name": "せん断波の減衰(厳密解)", "quantity": "減衰率 [1/step]", "simulated": rate,
            "reference": exact, "rel_error": abs(rate - exact) / exact, "tol": 0.01}


def square_cylinder():
    D, u0, re = 10, 0.05, 22000.0  # lattice speed as in the city run (compressibility error grows with it)
    nx, ny, nz = 24 * D, 3 * D, 14 * D
    s = LBM((nx, ny, nz), nu=u0 * D / re, cs_smag=0.1, free_bottom=True, sponge_cells=20)
    mask = np.zeros((nx, ny, nz), np.uint8)
    x0, z0 = 7 * D, nz // 2 - D // 2
    mask[x0:x0 + D, :, z0:z0 + D] = 2
    s.set_solid(mask)
    s.set_inlet(np.full(nz, u0))
    s.initialise()
    period = D / (0.13 * u0)
    n_spin, n_meas = int(12 * period), int(24 * period)
    t0 = time.time()
    for _ in range(n_spin):
        s.step()
    F = np.zeros((n_meas, 3))
    for n in range(n_meas):
        s.step()
        F[n] = s.force()
    mlups = (n_spin + n_meas) * nx * ny * nz / (time.time() - t0) / 1e6
    q = 0.5 * u0 * u0 * D * ny
    cd = F[:, 0].mean() / q
    cl = F[:, 2] / q
    spec = np.abs(np.fft.rfft(cl - cl.mean()))
    freq = np.fft.rfftfreq(n_meas, d=1.0)
    st = float(freq[spec.argmax()] * D / u0)
    mass, umax = s.diagnostics()
    return [
        {"name": "角柱まわりの流れ Re=22,000(風洞実験)", "quantity": "抗力係数 Cd", "simulated": float(cd),
         "reference": 2.1, "rel_error": abs(cd - 2.1) / 2.1, "tol": 0.15,
         "note": f"閉塞率 {D / nz:.0%} の補正なし。Cl の実効値 {cl.std():.2f}"},
        {"name": "角柱まわりの流れ Re=22,000(風洞実験)", "quantity": "ストローハル数 St", "simulated": st,
         "reference": 0.13, "rel_error": abs(st - 0.13) / 0.13, "tol": 0.15,
         "note": f"周波数分解能 ±{D / u0 / n_meas / 2:.3f}"},
    ], {"mlups": mlups, "cells": nx * ny * nz, "mean_density": mass, "max_speed_lattice": umax}


def main():
    checks = [shear_wave()]
    c, perf = square_cylinder()
    checks += c
    for chk in checks:
        chk["pass"] = bool(chk["rel_error"] <= chk["tol"])
        print(f"{'PASS' if chk['pass'] else 'FAIL'}  {chk['name']}  {chk['quantity']}: "
              f"{chk['simulated']:.5g} (基準 {chk['reference']:.5g}, 差 {100 * chk['rel_error']:.2f} %, "
              f"許容 {100 * chk['tol']:.0f} %)")
    print(perf)
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / "validation.json").write_text(json.dumps({"checks": checks, "performance": perf},
                                                    ensure_ascii=False, indent=1))
    raise SystemExit(0 if all(c["pass"] for c in checks) else 1)


if __name__ == "__main__":
    main()
