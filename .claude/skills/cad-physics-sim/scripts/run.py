"""Run one simulation spec end to end: mesh/solve or simulate, verify, render, report.

    uv run --project <skill dir> python <skill dir>/scripts/run.py runs/<name>/sim_spec.json [--convergence] [--no-render]

Everything is written to <spec folder>/out/. Prints a short JSON summary.
Exit code:
    0  every verification passed
    1  the run finished but a verification or an analytic check failed
    2  the spec is wrong (the message says what to change); nothing was produced
    3  unexpected internal error (a bug or an environment problem); nothing was produced
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from simlib import SpecError, load_spec, out_dir, resolve_material, run_checks, write_json  # noqa: E402


def _verify(name, value, criterion, ok):
    return {"name": name, "value": value, "criterion": criterion, "pass": bool(ok)}


def _convergence(res: dict, fine: dict) -> dict:
    """Largest relative change between the two meshes, over quantities that can change.

    Temperatures are compared against the temperature span of the part, not their
    absolute value: that is independent of the unit (deg C or K), and a face held at a
    fixed temperature (which cannot change) does not hide the rest.
    """
    a = res["analysis"]
    if a == "static":
        items = [("max_displacement", abs(fine["max_displacement"]))]
    elif a == "modal":
        items = [("first_frequency", abs(fine["first_frequency"]))]
    else:
        span = fine["temperature_span"]
        items = [("heat_through", abs(fine["heat_through"])), ("max_temperature", span), ("min_temperature", span)]
    worst = ("", 0.0)
    for key, scale in items:
        if scale > 0:
            ch = abs(fine[key] - res[key]) / scale
            if ch >= worst[1]:
                worst = (key, ch)
    key = worst[0] or items[0][0]
    return {"quantity": key, "base": res[key], "refined": fine[key], "rel_change": worst[1],
            "compared": [k for k, _ in items]}


def run_fem(spec, spec_dir, args) -> dict:
    from mesh_step import build_mesh
    from solve_fem import solve_fem

    out = out_dir(spec_dir)
    if "material" not in spec:
        raise SpecError(
            "spec.material is required for the fem backend: a library name such as \"Aluminum\" "
            "or the values {\"E\":..., \"nu\":..., \"rho\":...}"
        )
    mat = resolve_material(spec["material"])
    mesh = build_mesh(spec, spec_dir, out)
    res = solve_fem(spec, out, mat)
    vol_err = abs(mesh["mesh_volume_mm3"] - mesh["cad_volume_mm3"]) / mesh["cad_volume_mm3"]
    ver = [
        _verify("メッシュ体積と CAD 体積の差", f"{100 * vol_err:.3f} %", "< 2 %", vol_err < 0.02),
        _verify("メッシュ最低品質 (SICN)", f"{mesh['quality_min']:.2f}", "> 0.05", mesh["quality_min"] > 0.05),
    ]
    if res["analysis"] == "static":
        ver.append(_verify("連立方程式の残差(荷重と反力の釣り合い)", f"{res['equilibrium_error']:.1e}", "< 1e-6",
                           res["equilibrium_error"] < 1e-6))
    if res["analysis"] == "thermal":
        ver.append(_verify("連立方程式の残差(熱収支)", f"{res['heat_balance_error']:.1e}", "< 1e-3",
                           res["heat_balance_error"] < 1e-3))
    summary = {"mesh": mesh, "material": mat, "results": res, "verification": ver,
               "warnings": list(mesh["warnings"]), "notes": []}
    if res.get("under_restrained"):
        summary["warnings"].append(
            f"拘束が部品を全方向には止めていません。剛体モード {res['rigid_body_modes_dropped']} 個を除外し、"
            "弾性モードだけを報告しています。意図した支持条件か確認してください"
        )
    concentrated = (res["analysis"] == "static" and res["p99_von_mises"] > 0
                    and res["max_von_mises"] / res["p99_von_mises"] > 1.5)
    if concentrated and not args.convergence:
        summary["warnings"].append(
            "ピーク応力が 99 パーセンタイルの 1.5 倍を超えています。穴・切欠きなど実在の応力集中か、"
            "固定面の縁・鋭い入隅の特異点かのどちらかです。--convergence を付けて解き直すと、"
            "ピークがメッシュで変わるかどうかで区別できます"
        )
    if args.convergence:
        fine_out = out_dir(spec_dir, "refined")
        fine_mesh = build_mesh(spec, spec_dir, fine_out, size_scale=1 / 1.5)
        fine = solve_fem(spec, fine_out, mat)
        cv = _convergence(res, fine)
        cv.update(refined_size_mm=fine_mesh["size_mm"], refined_tets=fine_mesh["tets"],
                  refined_elements_per_circle=fine_mesh["elements_per_circle"])
        summary["convergence"] = cv
        label = "・".join(cv["compared"])
        ver.append(_verify(f"メッシュ収束({label}、寸法 1/1.5 での最大変化)", f"{100 * cv['rel_change']:.2f} %",
                           "< 2 %", cv["rel_change"] < 0.02))
        if res["analysis"] == "static":
            pk = (fine["max_von_mises"] - res["max_von_mises"]) / fine["max_von_mises"]
            cv.update(peak_stress_base=res["max_von_mises"], peak_stress_refined=fine["max_von_mises"],
                      peak_stress_rel_change=pk)
            where = [round(v, 1) for v in fine["max_von_mises_at_mm"]]
            if abs(pk) < 0.03:
                summary["notes"].append(
                    f"ピーク応力は細かいメッシュでも {100 * pk:+.1f} % しか変わりません(位置 {where} mm)。"
                    f"実在の応力集中とみなせます。評価には細かいメッシュの値 {fine['max_von_mises'] / 1e6:.4g} MPa を使い、"
                    "数値誤差として数 % を見込んでください"
                )
            else:
                summary["warnings"].append(
                    f"ピーク応力が細かいメッシュで {100 * pk:+.1f} % 変わりました(位置 {where} mm、"
                    f"{res['max_von_mises'] / 1e6:.4g} → {fine['max_von_mises'] / 1e6:.4g} MPa)。"
                    "固定面の縁や鋭い入隅なら特異点で、細かくするほど上がり続けます(99 パーセンタイルで判断するか、"
                    "フィレットを付ける)。穴や R の縁なら解像不足なので mesh.size_mm を下げるか "
                    "mesh.elements_per_circle を上げて再実行してください"
                )
    if not args.no_render:
        from render_fem import render

        summary["figures"] = render(out, res)
    return summary


def run_rigid(spec, spec_dir, args) -> dict:
    from sim_rigid import simulate

    if args.no_render:
        spec = {**spec, "record": {**(spec.get("record") or {}), "video": False}}
    out = out_dir(spec_dir)
    res, figs = simulate(spec, spec_dir, out)
    ver = []
    if res["energy_drift_before_contact"] is not None:
        ver.append(_verify("接触・ストッパー前のエネルギー保存(数値積分の誤差)", f"{res['energy_drift_before_contact']:.1e}",
                           "< 1e-2", res["energy_drift_before_contact"] < 1e-2))
    ver.append(_verify("終了時のめり込み", f"{res['rest_penetration'] * 1e3:.3f} mm", "< 0.1 mm",
                       res["rest_penetration"] < 1e-4))
    if res["smallest_part_size"]:
        ratio = res["max_penetration"] / res["smallest_part_size"]
        ver.append(_verify("衝突時の最大めり込み(最小部品寸法比)",
                           f"{res['max_penetration'] * 1e3:.2f} mm = {100 * ratio:.1f} %", "< 10 %", ratio < 0.10))
    for name, j in res["joints"].items():
        if "overshoot" in j:
            # As with contacts: a stop gives a little at the moment of impact, and must hold
            # at the end. The impact allowance scales with the travel of the joint.
            hinge = j["unit"] == "rad"
            f, u, small = (57.29578, "°", 0.0087267) if hinge else (1e3, " mm", 5e-4)
            peak_tol = max(small, 0.02 * (j["range"][1] - j["range"][0]))
            ver.append(_verify(f"ジョイント '{name}' の可動範囲の超過(終了時)", f"{j['overshoot_end'] * f:.3f}{u}",
                               f"< {small * f:.1f}{u}", j["overshoot_end"] < small))
            ver.append(_verify(f"ジョイント '{name}' の可動範囲の超過(衝突時の最大)", f"{j['overshoot'] * f:.3f}{u}",
                               f"< {peak_tol * f:.2g}{u}(可動幅の 2 %)", j["overshoot"] < peak_tol))
    return {"results": res, "verification": ver, "figures": figs, "warnings": list(res["warnings"]), "notes": []}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--convergence", action="store_true", help="fem: solve again on a finer mesh and compare")
    ap.add_argument("--no-render", action="store_true", help="skip pictures and video")
    args = ap.parse_args()
    t0 = time.time()
    try:
        spec, spec_dir = load_spec(args.spec)
        out = out_dir(spec_dir)
        # A failed run must not leave an earlier run's report looking current.
        for stale in ("report.md", "results.json"):
            (out / stale).unlink(missing_ok=True)
        backend = spec["backend"]
        if backend == "fem":
            summary = run_fem(spec, spec_dir, args)
        elif backend == "rigid":
            summary = run_rigid(spec, spec_dir, args)
        else:
            raise SpecError("spec.backend must be 'fem' or 'rigid'")
        summary["checks"] = run_checks(spec, summary["results"])
    except SpecError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as e:
        print(f"ERROR: the spec is not valid JSON: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("INTERNAL ERROR: this is a bug or an environment problem, not a failed verification. "
              "Run scripts/selftest.py to see whether the installation is sound.", file=sys.stderr)
        return 3
    summary["ok"] = all(v["pass"] for v in summary["verification"]) and all(c["pass"] for c in summary["checks"])
    summary["seconds"] = round(time.time() - t0, 1)
    write_json(out / "results.json", summary)

    from report import write_report

    report = write_report(spec, summary, out)
    res = summary["results"]
    brief = {
        "ok": summary["ok"],
        "report": str(report),
        "results": {k: v for k, v in res.items() if isinstance(v, (int, float, bool)) or v is None},
        "failed": [v for v in summary["verification"] if not v["pass"]] + [c for c in summary["checks"] if not c["pass"]],
        "checks": [{k: c.get(k) for k in ("quantity", "simulated", "analytic", "rel_error", "pass")}
                   for c in summary["checks"]],
        "convergence": summary.get("convergence"),
        "warnings": summary["warnings"],
        "notes": summary["notes"],
        "seconds": summary["seconds"],
    }
    if "frequencies_hz" in res:
        brief["results"]["frequencies_hz"] = res["frequencies_hz"]
    print(json.dumps(brief, indent=2, ensure_ascii=False, default=float))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
