"""Method 0: closed-form and lumped models. All arguments and results are SI.

Used two ways:
  * on its own, for a first estimate before any mesh exists:
        uv run python scripts/analytic.py cantilever_tip_load P=100 L=0.2 E=2.05e11 b=0.02 h=0.01
  * as the reference a simulation is checked against (spec['checks']).

Each formula returns a dict of named quantities, so a check names which one it compares.
"""
from __future__ import annotations

import json
import math
import sys

G0 = 9.80665


def _rect(b=None, h=None, I=None, A=None):
    """Second moment and area of a rectangle b (width) x h (depth in the bending direction)."""
    if I is None:
        if b is None or h is None:
            raise ValueError("give I, or the rectangle b and h")
        I = b * h**3 / 12
    if A is None and b is not None and h is not None:
        A = b * h
    return I, A


def cantilever_tip_load(P, L, E, b=None, h=None, I=None, nu=None):
    """End load P on a cantilever of length L. With nu and a rectangle, the
    Timoshenko shear term is added to the deflection (matters when L/h < 10)."""
    I, A = _rect(b, h, I)
    d_bend = P * L**3 / (3 * E * I)
    d_shear = 0.0
    if nu is not None and A:
        G = E / (2 * (1 + nu))
        d_shear = 6 * P * L / (5 * G * A)
    out = {"deflection": d_bend + d_shear, "deflection_bending": d_bend, "deflection_shear": d_shear}
    if h is not None:
        out["stress_max"] = P * L * (h / 2) / I
    return out


def cantilever_uniform_load(w, L, E, b=None, h=None, I=None):
    """Uniform line load w [N/m], e.g. self weight w = rho*g*A."""
    I, _ = _rect(b, h, I)
    out = {"deflection": w * L**4 / (8 * E * I)}
    if h is not None:
        out["stress_max"] = (w * L**2 / 2) * (h / 2) / I
    return out


def simply_supported_center_load(P, L, E, b=None, h=None, I=None):
    I, _ = _rect(b, h, I)
    out = {"deflection": P * L**3 / (48 * E * I)}
    if h is not None:
        out["stress_max"] = (P * L / 4) * (h / 2) / I
    return out


def fixed_fixed_center_load(P, L, E, b=None, h=None, I=None):
    I, _ = _rect(b, h, I)
    out = {"deflection": P * L**3 / (192 * E * I)}
    if h is not None:
        out["stress_max"] = (P * L / 8) * (h / 2) / I
    return out


def axial_bar(F, L, E, A):
    return {"elongation": F * L / (E * A), "stress": F / A}


def plate_hole_tension(F, W, t, d):
    """Flat bar of width W and thickness t with a central through hole of diameter d, pulled by F.
    Peak stress at the hole edge from the net-section stress and the Heywood stress
    concentration factor Kt = 2 + (1 - d/W)^3 (within a few percent for d/W < 0.6)."""
    nominal = F / ((W - d) * t)
    Kt = 2 + (1 - d / W) ** 3
    return {"stress_max": Kt * nominal, "stress_nominal": nominal, "Kt": Kt, "stress_gross": F / (W * t)}


def fillet_or_notch(stress_nominal, Kt):
    """Peak stress at a fillet, groove or notch from a handbook stress concentration factor."""
    return {"stress_max": Kt * stress_nominal}


def thermal_expansion(alpha, L, dT):
    return {"elongation": alpha * L * dT}


_BETA = {  # (beta*L) of Euler-Bernoulli beam modes
    "cantilever": [1.875104, 4.694091, 7.854757],
    "fixed_fixed": [4.730041, 7.853205, 10.995608],
    "simply_supported": [math.pi, 2 * math.pi, 3 * math.pi],
}


def beam_frequency(E, rho, L, b=None, h=None, I=None, A=None, support="cantilever", mode=1):
    """Natural frequency [Hz] of bending mode `mode` (1..3)."""
    I, A = _rect(b, h, I, A)
    if A is None:
        raise ValueError("give the rectangle b and h, or both I and A")
    if support not in _BETA or mode not in (1, 2, 3):
        raise ValueError(f"support must be one of {sorted(_BETA)} and mode 1, 2 or 3")
    bl = _BETA[support][mode - 1]
    f = bl**2 / (2 * math.pi) * math.sqrt(E * I / (rho * A * L**4))
    return {"frequency": f}


def spring_mass(k, m, c=0.0):
    wn = math.sqrt(k / m)
    zeta = c / (2 * math.sqrt(k * m))
    return {"frequency": wn / (2 * math.pi), "period": 2 * math.pi / wn, "damping_ratio": zeta}


def slab_conduction(k, L, A, T_hot, T_cold):
    """Steady 1D conduction through a wall of thickness L and area A."""
    q = k * A * (T_hot - T_cold) / L
    return {"heat_rate": q, "heat_flux": q / A}


def slab_conduction_convection(k, L, A, T_hot, T_inf, h_conv):
    """Wall held at T_hot on one face, cooled by convection on the other."""
    R = L / (k * A) + 1 / (h_conv * A)
    q = (T_hot - T_inf) / R
    return {"heat_rate": q, "surface_temperature": T_inf + q / (h_conv * A)}


def lumped_cooling(rho, cp, V, h_conv, A, T0, T_inf, t):
    """Lumped-capacitance cooling; valid when Biot = h*(V/A)/k < 0.1."""
    tau = rho * cp * V / (h_conv * A)
    return {"time_constant": tau, "temperature": T_inf + (T0 - T_inf) * math.exp(-t / tau)}


def free_fall(h, g=G0, v0=0.0):
    """Drop through a clear height h starting at downward speed v0."""
    v = math.sqrt(v0**2 + 2 * g * h)
    return {"time": (v - v0) / g, "impact_speed": v}


def pendulum(L, g=G0):
    """Point-mass pendulum, small angles."""
    T = 2 * math.pi * math.sqrt(L / g)
    return {"period": T, "frequency": 1 / T}


def physical_pendulum(I_pivot, m, d, g=G0):
    """Rigid body swinging about a pivot: I_pivot about the pivot axis, d = pivot to centre of mass."""
    T = 2 * math.pi * math.sqrt(I_pivot / (m * g * d))
    return {"period": T, "frequency": 1 / T}


def harmonic_time_to(period, start, target):
    """Released at rest from displacement `start` (angle or length, any unit), an oscillator of
    the given period first reaches `target` (same unit, |target| <= |start|) after this time."""
    if start == 0 or abs(target) > abs(start):
        raise ValueError("need start != 0 and |target| <= |start|")
    return {"time": period / (2 * math.pi) * math.acos(target / start)}


def incline(theta_deg, mu=0.0, g=G0):
    """Block on a slope: acceleration down the slope (0 when friction holds it)."""
    th = math.radians(theta_deg)
    a = g * (math.sin(th) - mu * math.cos(th))
    return {"acceleration": max(a, 0.0), "slides": a > 0}


FORMULAS = {
    f.__name__: f
    for f in (
        cantilever_tip_load, cantilever_uniform_load, simply_supported_center_load,
        fixed_fixed_center_load, axial_bar, plate_hole_tension, fillet_or_notch, thermal_expansion, beam_frequency, spring_mass,
        slab_conduction, slab_conduction_convection, lumped_cooling, free_fall, pendulum,
        physical_pendulum, harmonic_time_to, incline,
    )
}


def main(argv):
    if len(argv) < 2 or argv[1] in ("-h", "--help", "list"):
        for name, f in FORMULAS.items():
            import inspect

            print(f"{name}{inspect.signature(f)}\n    {(f.__doc__ or '').strip()}")
        return 0
    name, kwargs = argv[1], {}
    if name not in FORMULAS:
        print(f"unknown formula '{name}'; run with 'list'", file=sys.stderr)
        return 2
    for item in argv[2:]:
        k, v = item.split("=", 1)
        try:
            kwargs[k] = float(v) if k != "mode" else int(v)
        except ValueError:
            kwargs[k] = v
    try:
        print(json.dumps(FORMULAS[name](**kwargs), indent=2))
    except (TypeError, ValueError, ZeroDivisionError) as e:
        import inspect

        print(f"ERROR: {e}\n{name}{inspect.signature(FORMULAS[name])}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
