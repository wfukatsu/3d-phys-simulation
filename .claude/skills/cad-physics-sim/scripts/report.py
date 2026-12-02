"""Markdown report from a finished run: inputs, results, verification, figures.

The numbers come from the run; the discussion section is left for the author
(spec['discussion'] if present, else a marked placeholder) because conclusions
depend on what the question was.
"""
from __future__ import annotations

from pathlib import Path

from simlib import fmt

BC_UNITS = {"force": "N(合計)", "pressure": "Pa", "displacement": "m", "temperature": "",
            "heat_flux": "W/m²", "heat_power": "W"}


def _table(rows, head):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _results_rows(res: dict) -> list:
    a = res["analysis"]
    if a == "static":
        rows = [
            ("最大変位", fmt(res["max_displacement"] * 1e3, "mm")),
            ("最大変位の位置", f"{[round(v, 2) for v in res['max_displacement_at_mm']]} mm"),
            ("ミーゼス応力(99 パーセンタイル)", fmt(res["p99_von_mises"] / 1e6, "MPa")),
            ("ミーゼス応力(ピーク)", f"{fmt(res['max_von_mises'] / 1e6, 'MPa')}(位置 {[round(v, 1) for v in res['max_von_mises_at_mm']]} mm)"),
            ("ひずみエネルギー", fmt(res["strain_energy"], "J")),
            ("荷重の合計", f"{[round(v, 4) for v in res['applied_force']]} N"),
            ("反力の合計", f"{[round(v, 4) for v in res['reaction_force']]} N"),
        ]
        if "safety_factor_p99" in res:
            rows.append(("降伏に対する安全率(99 パーセンタイル / ピーク)",
                         f"{res['safety_factor_p99']:.2f} / {res['safety_factor_peak']:.2f}"))
        return rows
    if a == "modal":
        rows = [(f"モード {i + 1}", fmt(f, "Hz")) for i, f in enumerate(res["frequencies_hz"])]
        rows.append(("質量", fmt(res["mass"], "kg")))
        if res["unrestrained"]:
            rows.append(("拘束", f"なし(剛体モード {res['rigid_body_modes_dropped']} 個を除外)"))
        return rows
    if a == "thermal":
        rows = [
            ("最高温度", fmt(res["max_temperature"])),
            ("最高温度の位置", f"{[round(v, 2) for v in res['max_temperature_at_mm']]} mm"),
            ("最低温度", fmt(res["min_temperature"])),
            ("通過熱量", fmt(res["heat_through"], "W")),
        ]
        for fl in res["heat_flows"]:
            where = f"bcs[{fl['bc']}]" if "bc" in fl else "体積"
            rows.append((f"熱の出入り: {fl['type']} ({where})", fmt(fl["heat_in_W"], "W(流入を正)")))
        return rows
    if a == "rigid":
        rows = [
            ("シミュレーション時間 / 刻み", f"{res['duration']} s / {res['dt']} s"),
            ("最初の接触時刻", fmt(res["first_contact_time"], "s") if res["first_contact_time"] is not None else "接触なし"),
            ("重心の最大速度", fmt(res["max_speed"], "m/s")),
            ("めり込み(衝突時の最大 / 終了時)", f"{fmt(res['max_penetration'] * 1e3, 'mm')} / {fmt(res['rest_penetration'] * 1e3, 'mm')}"),
            ("終了時に静止", "はい" if res["at_rest"] else f"いいえ(重心速度 {fmt(res['final_speed'], 'm/s')}、角速度 {fmt(res['final_angular_speed'], 'rad/s')})"),
        ]
        for b, p in res["final_com"].items():
            rows.append((f"最終重心位置: {b}", f"{[round(v, 4) for v in p]} m(質量 {fmt(res['mass'][b], 'kg')})"))
        for j, v in res.get("joints", {}).items():
            limit = ""
            if "range" in v:
                limit = (f"(可動範囲 {fmt(v['range'][0])} 〜 {fmt(v['range'][1])}、"
                         f"{'端に当たった' if v['hit_limit'] else '端には当たらず'})")
            rows.append((f"ジョイント {j}", f"最終 {fmt(v['final'], v['unit'])}、動いた範囲 {fmt(v['min'])} 〜 {fmt(v['max'])}{limit}"))
        return rows
    return []


def write_report(spec: dict, summary: dict, out: Path) -> Path:
    res = summary["results"]
    L = [f"# {spec.get('title', spec['name'])}", ""]
    if spec.get("question"):
        L += ["## 問い", "", spec["question"], ""]

    verdict = "すべて合格" if summary["ok"] else "**不合格の項目あり(下の「検証」を参照)**"
    L += ["## 結論の要約", "", f"- 検証: {verdict}"]
    for label, value in _results_rows(res)[:4]:
        L.append(f"- {label}: {value}")
    L.append("")

    L += ["## 条件", ""]
    rows = [("バックエンド", f"{spec['backend']} / {res['analysis']}")]
    if "material" in summary:
        m = summary["material"]
        props = ", ".join(f"{k}={fmt(m[k])}" for k in ("E", "nu", "rho", "k", "yield") if m.get(k) is not None)
        rows.append(("材料", f"{m.get('name')}({props})"))
    if "mesh" in summary:
        ms = summary["mesh"]
        rows += [
            ("形状", f"{ms['step']}、体積 {fmt(ms['cad_volume_mm3'], 'mm³')}"),
            ("メッシュ", f"四面体 2 次要素、要素寸法 {fmt(ms['size_mm'], 'mm')}(曲面は円周 {ms['elements_per_circle']} 分割)、節点 {ms['nodes']}、"
                         f"要素 {ms['tets']}、最低品質 {ms['quality_min']:.2f}"),
        ]
    if spec.get("gravity") is not None:
        rows.append(("重力", f"{spec['gravity']} m/s²"))
    if spec.get("free_bodies"):
        rows.append(("自由に動く部品", ", ".join(spec["free_bodies"])))
    L += [_table(rows, ["項目", "内容"]), ""]

    if spec.get("bcs"):
        faces = {f["bc"]: f for f in summary.get("mesh", {}).get("faces", [])}
        rows = []
        for i, bc in enumerate(spec["bcs"]):
            f = faces.get(i, {})
            if bc["type"] == "convection":
                val = f"h={bc['h']} W/m²K, T∞={bc['T_inf']}"
            elif bc["type"] == "fixed":
                val = "全方向固定"
            else:
                val = f"{bc.get('value')} {BC_UNITS.get(bc['type'], '')}".strip()
            rows.append((i, bc.get("label", ""), bc["type"], val,
                         f"{len(f.get('faces', []))} 面 / {fmt(f.get('area_mm2', 0), 'mm²')}"))
        L += ["### 境界条件", "", _table(rows, ["#", "名前", "種類", "値", "対象面"]), ""]

    if spec.get("assumptions"):
        L += ["### 前提と仮説", ""] + [f"- {a}" for a in spec["assumptions"]] + [""]

    L += ["## 結果", "", _table(_results_rows(res), ["量", "値"]), ""]
    for fig in summary.get("figures", []):
        L += [f"![{fig['caption']}]({fig['file']})", "", f"*{fig['caption']}*", ""]
    if res.get("video"):
        L += [f"動画: [{res['video']}]({res['video']})", ""]

    L += ["## 検証", ""]
    rows = [(v["name"], v["value"], v["criterion"], "合格" if v["pass"] else "**不合格**")
            for v in summary["verification"]]
    L += [_table(rows, ["確認項目", "値", "基準", "判定"]), ""]
    if summary.get("checks"):
        rows = [(c["formula"], c["quantity"], fmt(c["simulated"]), fmt(c["analytic"]),
                 f"{100 * c['rel_error']:.2f} %" if c["rel_error"] is not None else "発生せず",
                 f"{100 * c['tol']:.0f} %", "合格" if c["pass"] else "**不合格**")
                for c in summary["checks"]]
        L += ["### 解析解との比較", "",
              _table(rows, ["式", "量", "シミュレーション", "解析解", "差", "許容", "判定"]), ""]
    else:
        L += ["解析解との比較は設定されていません。数値の妥当性は上の表の項目だけで確認しています。", ""]
    cv = summary.get("convergence")
    if cv and "peak_stress_refined" in cv:
        L += [f"細かいメッシュ(要素寸法 {fmt(cv['refined_size_mm'], 'mm')}、要素 {cv['refined_tets']})でのピーク応力: "
              f"{fmt(cv['peak_stress_refined'] / 1e6, 'MPa')}(変化 {100 * cv['peak_stress_rel_change']:+.1f} %)", ""]
    for n in summary.get("notes", []):
        L += [f"- {n}", ""]
    warns = list(summary.get("warnings", []))
    if warns:
        L += ["### 注意", ""] + [f"- {w}" for w in warns] + [""]

    L += ["## 考察", ""]
    L += [spec["discussion"] if spec.get("discussion") else "<!-- DISCUSSION: 問いへの答え、結果の読み方、限界、次に確かめることを書く -->", ""]
    path = out / "report.md"
    path.write_text("\n".join(L))
    return path
