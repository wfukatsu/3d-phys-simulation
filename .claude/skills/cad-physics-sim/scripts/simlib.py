"""Shared helpers: spec loading, materials, unit conventions, check evaluation.

Unit convention (the one place it is defined):
  * Geometry files and every coordinate written in a spec (face picks, boxes)
    are in millimetres, exactly as SolidCraft shows them.
  * Every physical quantity in a spec and in results is SI: m, kg, s, N, Pa, W, K.
  * Meshes are converted mm -> m once, in `load_mesh_si`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SKILL_DIR = Path(__file__).resolve().parent.parent
MM = 1.0e-3


class SpecError(ValueError):
    """The spec is wrong or incomplete; the message says what to change."""


def fail(msg: str) -> "NoReturn":  # noqa: F821
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(2)


def load_spec(path: str | Path) -> tuple[dict, Path]:
    path = Path(path).resolve()
    if not path.exists():
        raise SpecError(f"spec not found: {path}")
    spec = json.loads(path.read_text())
    for key in ("name", "backend"):
        if key not in spec:
            raise SpecError(f"spec is missing '{key}'")
    return spec, path.parent


def out_dir(spec_dir: Path, sub: str | None = None) -> Path:
    d = spec_dir / "out"
    if sub:
        d = d / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_file(spec_dir: Path, name: str) -> Path:
    p = Path(name)
    p = p if p.is_absolute() else spec_dir / p
    if not p.exists():
        raise SpecError(f"file not found: {p}")
    return p


def load_materials() -> dict:
    return json.loads((SKILL_DIR / "materials.json").read_text())["materials"]


def resolve_material(mat) -> dict:
    """A material is a library name, or a dict; a dict may name a library
    entry as 'base' and override some of its values."""
    lib = load_materials()
    if isinstance(mat, str):
        if mat not in lib:
            raise SpecError(
                f"unknown material '{mat}'. Library has: {', '.join(sorted(lib))}. "
                "Or give the values directly: {\"E\":..., \"nu\":..., \"rho\":...}"
            )
        return {"name": mat, **lib[mat]}
    if isinstance(mat, dict):
        base = {}
        if "base" in mat:
            base = resolve_material(mat["base"])
        merged = {**base, **{k: v for k, v in mat.items() if k != "base"}}
        merged.setdefault("name", mat.get("name", base.get("name", "custom")))
        return merged
    raise SpecError("'material' must be a library name or an object")


def need(mat: dict, *keys: str) -> list[float]:
    missing = [k for k in keys if mat.get(k) is None]
    if missing:
        raise SpecError(
            f"material '{mat.get('name')}' lacks {missing}, which this analysis needs"
        )
    return [float(mat[k]) for k in keys]


def write_json(path: Path, data) -> None:
    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=default))


def run_checks(spec: dict, results: dict) -> list[dict]:
    """Compare results with closed-form values named in spec['checks'].

    A check: {"formula": name, "params": {...},
              "compare": {result_key: formula_key}, "tol": 0.05}
    """
    import analytic

    out = []
    for chk in spec.get("checks", []):
        name = chk["formula"]
        if name not in analytic.FORMULAS:
            raise SpecError(
                f"unknown formula '{name}'. Available: {', '.join(sorted(analytic.FORMULAS))}"
            )
        try:
            ref = analytic.FORMULAS[name](**chk.get("params", {}))
        except (TypeError, ValueError, ZeroDivisionError) as e:
            import inspect

            raise SpecError(
                f"checks: formula '{name}' rejected its params ({e}). "
                f"It takes {inspect.signature(analytic.FORMULAS[name])}, all in SI units"
            ) from e
        tol = float(chk.get("tol", 0.05))
        for res_key, ref_key in chk.get("compare", {}).items():
            if ref_key not in ref:
                raise SpecError(f"formula '{name}' has no '{ref_key}'; it gives {list(ref)}")
            if res_key not in results:
                raise SpecError(
                    f"results have no '{res_key}'; available: "
                    f"{[k for k, v in results.items() if isinstance(v, (int, float))]}"
                )
            exact = float(ref[ref_key])
            if results[res_key] is None:
                # The simulation never produced this quantity (for example no contact
                # happened): that is a failed comparison, not a crash.
                out.append({"formula": name, "quantity": res_key, "simulated": None, "analytic": exact,
                            "rel_error": None, "tol": tol, "pass": False,
                            "note": f"'{res_key}' did not occur in the simulation"})
                continue
            num = float(results[res_key])
            err = abs(num - exact) / abs(exact) if exact else abs(num)
            out.append(
                {
                    "formula": name,
                    "quantity": res_key,
                    "simulated": num,
                    "analytic": exact,
                    "rel_error": err,
                    "tol": tol,
                    "pass": bool(err <= tol),
                }
            )
    return out


def fmt(x, unit: str = "") -> str:
    if x is None:
        return "—"
    if x == 0:
        s = "0"
    elif 1e-3 <= abs(x) < 1e5:
        s = f"{x:.4g}"
    else:
        s = f"{x:.4e}"
    return f"{s} {unit}".strip()
