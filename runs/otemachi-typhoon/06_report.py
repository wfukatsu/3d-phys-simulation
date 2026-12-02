"""Numbers, checks, figures and the report from the wind simulation.

    uv run --project . python 06_report.py

Reads out/wind_main/ (and out/wind_dx8/ when present, for the resolution check).
Writes out/results.json, out/report.md and out/fig_*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from scipy.ndimage import maximum_filter, uniform_filter  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
font_manager.fontManager.addfont("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
plt.rcParams["font.family"] = font_manager.FontProperties(fname="/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc").get_name()

# Otemachi itself, in east/north metres from the model origin: the area the numbers refer to
ROI = {"east": (-330.0, 560.0), "north": (-330.0, 380.0)}
# low flight for the video: start and end of the camera [east, north, height]
STREET_SHOT = {"start": [-25.0, -500.0, 42.0], "end": [42.0, -200.0, 30.0]}


def load(tag):
    d = OUT / f"wind_{tag}"
    meta = json.loads((d / "meta.json").read_text())
    st = np.load(d / "stats.npz")
    return meta, {k: st[k].astype(np.float32) if st[k].dtype == np.float16 else st[k] for k in st.files}


def world_xy(meta, shape):
    dx = meta["dx"]
    xs = meta["domain"]["x"][0] + (np.arange(shape[0]) + 0.5) * dx
    ys = meta["domain"]["y"][0] + (np.arange(shape[1]) + 0.5) * dx
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    ax, ay = meta["axis_x_east_north"], meta["axis_y_east_north"]
    return X * ax[0] + Y * ay[0], X * ax[1] + Y * ay[1], X, Y


def profile(sc, z):
    return sc["V0"] * 1.7 * (np.clip(z, sc["Zb"], sc["ZG"]) / sc["ZG"]) ** sc["alpha"]


def write_report(r):
    p, sc, run = r["pedestrian"], r["scenario"], r["run"]
    mark = lambda ok: "合格" if ok else "**不合格**"  # noqa: E731
    L = ["# 大手町を吹き抜ける台風の風: 計算結果", "",
         "## 結論", ""]
    L += [f"- {s}" for s in r["summary_lines"]]
    L += ["", "動画: https://youtu.be/-r75kP89ql4"]
    L += ["", "## 想定", "",
          f"- 風: {sc['label']}。基準風速 V0 = {sc['V0']:.0f} m/s、地表面粗度区分 {sc['terrain']}"
          f"(べき指数 {sc['alpha']}、上空風高度 {sc['ZG']:.0f} m)。風向は南で一定。",
          f"- 流入風の平均風速: 地上 10 m で {r['inflow']['u10']:.1f} m/s、100 m で {r['inflow']['u100']:.1f} m/s、"
          f"{sc['ZG']:.0f} m 以上で {r['inflow']['u_top']:.1f} m/s。流入風に乱れは与えていない(上流の建物が乱れを作る)。",
          f"- 建物: PLATEAU(千代田区 2025 年度、LOD2)の {r['model']['buildings']:,} 棟。最高 {r['model']['tallest_m']:.0f} m。"
          "地面は平坦とし、建物は真上から見た高さで立体化した(ピロティや張り出しの下は埋まる)。高架は桁下を空けてある。",
          f"- 計算: 格子ボルツマン法(D3Q19、正則化衝突、スマゴリンスキー LES)。格子 {run['dx']:g} m、"
          f"{run['cells_million']:.0f} 百万セル、時間刻み {run['dt'] * 1e3:.2f} ms。助走 {run['spinup_s']:.0f} 秒の後、"
          f"{run['record_s']:.0f} 秒を記録。計算時間 {run['wall_time_min']:.0f} 分。",
          "", "## 歩行者の高さ(地上 2 m)", "",
          f"対象は大手町(原点から東 {r['roi']['east'][0]:.0f}〜{r['roi']['east'][1]:.0f} m、北 {r['roi']['north'][0]:.0f}〜{r['roi']['north'][1]:.0f} m)。"
          f"同じ高さの流入風は {p['inflow_speed_same_height']:.1f} m/s(与えた値)。計算の中では、市街地の手前の開けた地面で "
          f"{p['approach_speed_simulated']:.1f} m/s まで下がっている(地面の粗さのモデルによる)。風速比は与えた値で割っている。", "",
          "| 項目 | 値 |", "|---|---|",
          f"| 平均風速の中央値 | {p['median_mean_speed']:.1f} m/s |",
          f"| 平均風速の 95 パーセンタイル | {p['p95_mean_speed']:.1f} m/s |",
          f"| 平均風速の最大 | {p['max_mean_speed']:.1f} m/s |",
          f"| 瞬間最大風速(面積の上位 0.1 %) | {p['max_peak_speed']:.1f} m/s |",
          f"| 流入風より強い面積 | {100 * p['area_fraction_faster_than_inflow']:.0f} % |",
          f"| 流入風の半分以下の面積 | {100 * p['area_fraction_below_half_inflow']:.0f} % |",
          "", "風の強い場所(図の番号に対応):", "",
          "| # | 東 [m] | 北 [m] | 平均 [m/s] | 瞬間最大 [m/s] | 流入風との比 | 近くの建物 |", "|---|---|---|---|---|---|---|"]
    for n, s in enumerate(p["hot_spots"], 1):
        L.append(f"| {n} | {s['east']:.0f} | {s['north']:.0f} | {s['mean_speed']:.1f} | {s['peak_speed']:.1f} | "
                 f"{s['ratio_to_inflow']:.2f} | {s['near'] or '—'} |")
    L += ["", "![平均風速](fig_pedestrian_mean.png)", "", "![風速比](fig_pedestrian_ratio.png)", "",
          "![瞬間最大](fig_pedestrian_peak.png)", "", "![鉛直断面](fig_section.png)", "",
          "## 検証", "", "ソルバー単体(`02_validate_solver.py`):", "",
          "| 問題 | 量 | 計算 | 基準 | 差 | 判定 |", "|---|---|---|---|---|---|"]
    for c in r["solver_validation"]:
        L.append(f"| {c['name']} | {c['quantity']} | {c['simulated']:.4g} | {c['reference']:.4g} | "
                 f"{100 * c['rel_error']:.1f} % | {mark(c['pass'])}(許容 {100 * c['tol']:.0f} %) |")
    L += ["", "この計算:", "", "| 項目 | 値 | 基準 | 判定 |", "|---|---|---|---|"]
    for c in r["checks"]:
        L.append(f"| {c['name']} | {c['value']:.3g} | < {c['limit']} | {mark(c['pass'])} |")
    L += ["", "![流入風の分布](fig_inflow_profile.png)", "",
          "## 結果の確度と限界", "",
          "- 厳密解(せん断波)とは一致し、角柱の抗力係数も風洞実験と合う。一方、角柱の渦放出の周波数は実験より高い。"
          "ビル背後の渦の周期は実際より短めに出ている可能性がある。",
          "- 風速の絶対値は流入風の想定に比例する。場所ごとの強弱(風速比)のほうが想定に左右されにくい。",
          "- 格子 4 m では、幅 10 m 未満の路地、樹木、庇、ビル表面の凹凸は表現できない。建物の壁面には壁モデルを入れていない。",
          "- 実測や風洞実験との照合はしていない。防災・設計の判断に使う精度ではなく、風の通り道の傾向を見るための計算である。",
          ""]
    (OUT / "report.md").write_text("\n".join(L))


def main():
    meta, st = load("main")
    sc, dx = meta["scenario"], meta["dx"]
    solid = st["solid"] > 0
    ms, mx, mv = st["mean_speed"], st["max_speed"], st["mean_velocity"]
    E, N, X, Y = world_xy(meta, ms.shape)
    z = (np.arange(ms.shape[2]) + 0.5) * dx
    buildings = json.loads((HERE / "data" / "buildings.json").read_text())
    named = [b for b in buildings if b["name"] and b["height"] > 60]
    checks = []

    # ---- inflow profile kept over the open ground upstream of the city?
    up = (X > meta["domain"]["x"][0] + 40) & (X < meta["city"]["x"][0] - 60)
    prof = np.array([mv[..., k, 0][up].mean() for k in range(len(z))])
    target = profile(sc, z)
    sel = z < 200
    # Compared from 10 m up. Below 5 m the notice's profile is held constant by convention,
    # while the rough-ground model follows the log law, so the lowest cells are reported apart.
    cmp_ = (z >= 10) & sel
    err = float(np.max(np.abs(prof[cmp_] - target[cmp_]) / target[cmp_]))
    checks.append({"name": "流入風の分布が市街地の手前まで保たれている(高さ 10〜200 m の最大の相対差)", "value": err,
                   "limit": 0.10, "unit": "", "pass": err < 0.10})
    approach_2m = float(prof[0])

    # ---- conservation and Mach number during the recording
    rec = [r for r in meta["log"] if r["time_s"] >= meta["spinup_s"]]
    drift = max(abs(r["mean_density"] - 1.0) for r in rec)
    checks.append({"name": "質量保存(平均密度のずれ)", "value": drift, "limit": 0.005, "unit": "", "pass": drift < 0.005})
    mach = max(r["max_speed_ms"] for r in rec) / (dx / meta["dt"]) * 3 ** 0.5
    checks.append({"name": "最大マッハ数(非圧縮近似の範囲)", "value": mach, "limit": 0.3, "unit": "", "pass": mach < 0.3})

    # ---- walking height
    roi = (E >= ROI["east"][0]) & (E <= ROI["east"][1]) & (N >= ROI["north"][0]) & (N <= ROI["north"][1])
    k0 = 0
    open_ = roi & ~solid[:, :, k0]
    u_ref = float(profile(sc, z[k0]))
    ped, ped_peak = ms[:, :, k0], mx[:, :, k0]
    smooth = uniform_filter(np.where(solid[:, :, k0], 0, ped), 3) / np.maximum(uniform_filter((~solid[:, :, k0]).astype(float), 3), 1e-6)
    peak3 = maximum_filter(np.where(solid[:, :, k0], 0, ped_peak), 3)
    cand = (smooth == maximum_filter(smooth, size=int(120 / dx))) & open_
    order = np.argsort(-smooth[cand])
    ii, jj = np.nonzero(cand)
    spots = []
    for n in order[:6]:
        i, j = ii[n], jj[n]
        near = min(named, key=lambda b: (b["centre"][0] - E[i, j]) ** 2 + (b["centre"][1] - N[i, j]) ** 2)
        dist = float(np.hypot(near["centre"][0] - E[i, j], near["centre"][1] - N[i, j]))
        spots.append({"east": float(E[i, j]), "north": float(N[i, j]), "mean_speed": float(smooth[i, j]),
                      "peak_speed": float(peak3[i, j]), "ratio_to_inflow": float(smooth[i, j] / u_ref),
                      "near": near["name"].replace("　", " ").strip() if dist < 200 else None, "near_distance": dist})
    pedestrian = {
        "height_m": float(z[k0]), "inflow_speed_same_height": u_ref, "approach_speed_simulated": approach_2m,
        "median_mean_speed": float(np.median(ped[open_])), "p95_mean_speed": float(np.percentile(ped[open_], 95)),
        "max_mean_speed": float(smooth[open_].max()),
        "max_peak_speed": float(np.percentile(ped_peak[open_], 99.9)),
        "area_fraction_faster_than_inflow": float(np.mean(ped[open_] > u_ref)),
        "area_fraction_below_half_inflow": float(np.mean(ped[open_] < 0.5 * u_ref)),
        "hot_spots": spots,
    }

    # ---- aloft
    k100 = int(np.argmin(np.abs(z - 100)))
    o100 = roi & ~solid[:, :, k100]
    aloft = {"height_m": float(z[k100]), "inflow_speed_same_height": float(profile(sc, z[k100])),
             "max_mean_speed": float(np.percentile(ms[:, :, k100][o100], 99.9)),
             "median_mean_speed": float(np.median(ms[:, :, k100][o100]))}

    # ---- resolution check against the 8 m run
    resolution = None
    if (OUT / "wind_dx8" / "stats.npz").exists():
        m8, s8 = load("dx8")
        a = 0.5 * (ms[:, :, 0] + ms[:, :, 1])                    # 0-8 m layer of the 4 m run
        fluid = ~(solid[:, :, 0] | solid[:, :, 1])
        ni, nj = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
        blk = lambda q: q[:ni, :nj].reshape(ni // 2, 2, nj // 2, 2)  # noqa: E731
        a4 = (blk(a * fluid).sum((1, 3)) / np.maximum(blk(fluid.astype(float)).sum((1, 3)), 1))
        all_fluid = blk(fluid.astype(float)).sum((1, 3)) == 4
        b8 = s8["mean_speed"][:, :, 0]
        ok = all_fluid & ~(s8["solid"][:, :, 0] > 0) & blk(roi.astype(float)).min((1, 3)).astype(bool)
        diff = np.abs(a4[ok] - b8[ok]) / u_ref
        resolution = {"cells_compared": int(ok.sum()), "median_abs_diff_over_inflow": float(np.median(diff)),
                      "p90_abs_diff_over_inflow": float(np.percentile(diff, 90)),
                      "correlation": float(np.corrcoef(a4[ok], b8[ok])[0, 1]),
                      "mean_4m": float(a4[ok].mean()), "mean_8m": float(b8[ok].mean())}
        checks.append({"name": "格子 8 m と 4 m の比較(地上 0-8 m の平均風速、中央値の差 ÷ 流入風速)",
                       "value": resolution["median_abs_diff_over_inflow"], "limit": 0.15, "unit": "",
                       "pass": resolution["median_abs_diff_over_inflow"] < 0.15})

    val = json.loads((OUT / "validation.json").read_text())
    hs = np.array([b["height"] for b in buildings])
    s0 = spots[0]
    res = {
        "scenario": sc,
        "inflow": {"u10": float(profile(sc, 10)), "u100": float(profile(sc, 100)), "u_top": float(profile(sc, 1e9))},
        "model": {"buildings": len(buildings), "over_100m": int((hs > 100).sum()), "tallest_m": float(hs.max())},
        "run": {"cells_million": float(np.prod(meta["shape"]) / 1e6), "dx": dx, "dt": meta["dt"],
                "spinup_s": meta["spinup_s"], "record_s": meta["record_s"], "wall_time_min": meta["wall_time_s"] / 60},
        "pedestrian": pedestrian, "aloft": aloft, "resolution": resolution,
        "checks": checks, "solver_validation": val["checks"], "roi": ROI,
        "street_shot": {**STREET_SHOT, "title": "最も風の強い通りを低く飛ぶ(丸の内から大手町へ)",
                        "sub": "視点は高さ 30〜42 m。風は画面の手前から奥へ、南から北へ流れる"},
    }
    res["summary_lines"] = [
        f"流入風(南風): 地上 10 m で {res['inflow']['u10']:.0f} m/s、100 m で {res['inflow']['u100']:.0f} m/s",
        f"大手町の地上 2 m: 平均風速の中央値 {pedestrian['median_mean_speed']:.0f} m/s、"
        f"最大 {pedestrian['max_mean_speed']:.0f} m/s(同じ高さの流入風 {u_ref:.0f} m/s の "
        f"{pedestrian['max_mean_speed'] / u_ref:.1f} 倍)",
        f"最も強い場所: {s0['near'] or '—'} 付近。60 秒間の瞬間最大は {s0['peak_speed']:.0f} m/s",
        f"流入風より強い場所は歩行面の {100 * pedestrian['area_fraction_faster_than_inflow']:.0f} %、"
        f"半分以下に弱まる場所は {100 * pedestrian['area_fraction_below_half_inflow']:.0f} %",
    ]
    res["summary_footer"] = ("格子 4 m の LES による計算。ビルの形と配置による風の強弱を表す。"
                             "樹木・看板・ビルの細部と、台風の風向・風速の時間変化は含まない。")
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

    # ---- figures
    def city_map(field, title, fname, vmax, label, mark=True):
        fig, ax = plt.subplots(figsize=(11, 9))
        f = np.where(solid[:, :, k0], np.nan, field)
        im = ax.pcolormesh(E, N, f, cmap="turbo", vmin=0, vmax=vmax, shading="nearest", rasterized=True)
        ax.contourf(E, N, solid[:, :, k0].astype(float), levels=[0.5, 1.5], colors=["#d9d9d9"])
        ax.set_xlim(ROI["east"][0] - 150, ROI["east"][1] + 120)
        ax.set_ylim(ROI["north"][0] - 200, ROI["north"][1] + 150)
        ax.set_aspect("equal")
        ax.set_xlabel("東 [m]")
        ax.set_ylabel("北 [m]")
        ax.set_title(title)
        if mark:
            for n, s in enumerate(spots, 1):
                ax.plot(s["east"], s["north"], "o", mfc="none", mec="white", ms=16, mew=2)
                ax.text(s["east"] + 14, s["north"] + 14, str(n), color="white", fontsize=14, weight="bold")
        ax.annotate("", xy=(ROI["east"][0] - 90, ROI["north"][0] - 60), xytext=(ROI["east"][0] - 90, ROI["north"][0] - 170),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=2.5))
        ax.text(ROI["east"][0] - 75, ROI["north"][0] - 130, "風", fontsize=14)
        fig.colorbar(im, ax=ax, shrink=0.8, label=label)
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=120)
        plt.close(fig)

    city_map(ped, f"地上 {z[k0]:.0f} m の平均風速(60 秒平均)。灰色は建物、丸は風の強い場所", "fig_pedestrian_mean.png", 45, "平均風速 [m/s]")
    city_map(ped_peak, f"地上 {z[k0]:.0f} m の瞬間最大風速(60 秒間)", "fig_pedestrian_peak.png", 70, "最大風速 [m/s]")
    city_map(ped / u_ref, f"地上 {z[k0]:.0f} m の風速比(平均風速 ÷ 同じ高さの流入風速 {u_ref:.1f} m/s)", "fig_pedestrian_ratio.png", 2.0, "風速比")

    fig, ax = plt.subplots(figsize=(5.5, 6))
    ax.plot(target[sel], z[sel], "k-", label="与えた分布(告示の地表面粗度区分 III)")
    ax.plot(prof[sel], z[sel], "o", ms=4, label="計算(市街地の手前の平均)")
    ax.set_xlabel("平均風速 [m/s]")
    ax.set_ylabel("高さ [m]")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_inflow_profile.png", dpi=120)
    plt.close(fig)

    # vertical section along the wind through the strongest spot
    j = int(np.argmin(np.abs(Y[0] - (s0["east"] * meta["axis_y_east_north"][0] + s0["north"] * meta["axis_y_east_north"][1]))))
    fig, ax = plt.subplots(figsize=(14, 4.2))
    f = np.where(solid[:, j, :], np.nan, ms[:, j, :])
    im = ax.pcolormesh(X[:, j], z, f.T, cmap="turbo", vmin=0, vmax=65, shading="nearest", rasterized=True)
    ax.set_xlim(meta["city"]["x"][0] - 100, meta["city"]["x"][1] + 150)
    ax.set_xlabel("風下方向の距離 [m](右が風下)")
    ax.set_ylabel("高さ [m]")
    ax.set_title("風に沿った鉛直断面の平均風速(最も風の強い場所を通る断面)。白は建物")
    fig.colorbar(im, ax=ax, label="平均風速 [m/s]")
    fig.tight_layout()
    fig.savefig(OUT / "fig_section.png", dpi=120)
    plt.close(fig)

    write_report(res)
    for c in checks:
        print(("PASS" if c["pass"] else "FAIL"), c["name"], f"{c['value']:.4g}", "(基準", c["limit"], ")")
    print(json.dumps({k: v for k, v in pedestrian.items() if k != "hot_spots"}, ensure_ascii=False, indent=1))
    for n, s in enumerate(spots, 1):
        print(n, s)
    print(aloft, resolution)


if __name__ == "__main__":
    main()
