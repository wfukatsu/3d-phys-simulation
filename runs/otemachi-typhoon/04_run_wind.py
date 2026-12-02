"""Typhoon wind through Otemachi: large-eddy simulation on the voxelised city.

    uv run --project . python 04_run_wind.py                 # 4 m cells, the main run
    uv run --project . python 04_run_wind.py --dx 8 --tag dx8 --no-snapshots   # coarser check

Scenario (see SCENARIO): mean wind profile of the Japanese building code for Tokyo,
50-year return period, blowing from WIND_FROM_DEG. The grid is turned so that the
wind blows along +x of the grid.

Writes out/wind_<tag>/
  meta.json            grid, units, scenario, run diagnostics
  solid.npy            voxel mask of the recorded region (uint8)
  snap_XXXX.npy        velocity [m/s] of the recorded region, float16, grid axes (x downwind)
  stats.npz            time-mean velocity, mean speed and peak speed over the recording
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import taichi as ti

HERE = Path(__file__).resolve().parent
SCENARIO = {
    "label": "東京 23 区の設計用の風(再現期間 50 年の台風相当)",
    "V0": 34.0,          # basic wind speed, Building Standard Law notice 1454: 10-min mean at 10 m, open terrain
    "terrain": "III",    # terrain category of the notice: Zb = 5 m, ZG = 450 m, alpha = 0.20
    "Zb": 5.0, "ZG": 450.0, "alpha": 0.20,
    "wind_from_deg": 180.0,  # blowing from the south
}
# Region in wind-aligned coordinates [m] (x downwind, y to the left, origin = model origin)
# Top at 800 m and 250 m of open strip on each side: the trial with a 520 m lid and narrow sides
# squeezed the flow over the towers (blockage) and sped it up by 20-30 % aloft.
DOMAIN = {"x": (-900.0, 1100.0), "y": (-900.0, 900.0), "z_top": 800.0}
CITY = {"x": (-750.0, 800.0), "y_half": 650.0}       # buildings kept inside this box
RECORD = {"x": (-500.0, 560.0), "y": (-660.0, 460.0), "z_top": 200.0}  # saved every snapshot
U_TOP_LATTICE = 0.06   # lattice speed at the top of the profile (Mach 0.10)
Z0_GROUND = 0.2        # roughness length of the ground for the wall model [m]


def profile(z):
    s = SCENARIO
    return s["V0"] * 1.7 * (np.clip(z, s["Zb"], s["ZG"]) / s["ZG"]) ** s["alpha"]


def wind_axes():
    th = np.deg2rad(SCENARIO["wind_from_deg"])
    d = np.array([-np.sin(th), -np.cos(th)])      # blowing direction in (east, north)
    return d, np.array([-d[1], d[0]])


def voxelise(dx, nx, ny, nz):
    hm = np.load(HERE / "data" / "heightmaps.npz")
    ext, res = hm["extent"], float(hm["res"])
    d, dp = wind_axes()
    sub = (np.arange(4) + 0.5) / 4 - 0.5
    xs = DOMAIN["x"][0] + (np.arange(nx) + 0.5) * dx
    ys = DOMAIN["y"][0] + (np.arange(ny) + 0.5) * dx
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    in_city = (X >= CITY["x"][0]) & (X <= CITY["x"][1]) & (np.abs(Y) <= CITY["y_half"])

    def sample(name):
        out = np.zeros((16, nx, ny), np.float32)
        a = hm[name]
        n = 0
        for sx in sub:
            for sy in sub:
                xx, yy = X + sx * dx, Y + sy * dx
                e, nn = xx * d[0] + yy * dp[0], xx * d[1] + yy * dp[1]
                ie = np.floor((e - ext[0]) / res).astype(int)
                jn = np.floor((nn - ext[2]) / res).astype(int)
                ok = (ie >= 0) & (ie < a.shape[0]) & (jn >= 0) & (jn < a.shape[1])
                out[n][ok] = a[ie[ok], jn[ok]]
                n += 1
        return out

    zc = (np.arange(nz) + 0.5) * dx                       # cell-centre heights
    bt = sample("building_top")
    built = bt > 2.0
    frac = built.mean(0)
    h = np.where(frac >= 0.5, (bt * built).sum(0) / np.maximum(built.sum(0), 1), 0.0) * in_city
    solid = zc[None, None, :] < h[:, :, None]
    tt, tb = sample("bridge_top"), sample("bridge_bottom")
    deck = tt > 1.0
    covered = (deck.mean(0) >= 0.5) & in_city
    top = (tt * deck).sum(0) / np.maximum(deck.sum(0), 1)
    bot = (tb * deck).sum(0) / np.maximum(deck.sum(0), 1)
    k_mid = np.clip(np.floor(0.5 * (top + bot) / dx).astype(int), 0, nz - 1)
    bridge = (zc[None, None, :] >= bot[:, :, None]) & (zc[None, None, :] < top[:, :, None])
    ii, jj = np.nonzero(covered)
    bridge[ii, jj, k_mid[ii, jj]] = True                  # a thin deck still blocks one layer
    solid |= bridge & covered[:, :, None]
    return solid.astype(np.uint8), h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=4.0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--spinup", type=float, default=80.0, help="seconds before recording")
    ap.add_argument("--record", type=float, default=60.0, help="seconds recorded")
    ap.add_argument("--interval", type=float, default=0.25, help="seconds between snapshots")
    ap.add_argument("--no-snapshots", action="store_true")
    ap.add_argument("--smagorinsky", type=float, default=0.1)
    args = ap.parse_args()

    dx = args.dx
    nx = int(round((DOMAIN["x"][1] - DOMAIN["x"][0]) / dx))
    ny = int(round((DOMAIN["y"][1] - DOMAIN["y"][0]) / dx))
    nz = int(round(DOMAIN["z_top"] / dx))
    u_top = float(profile(1e9))
    dt = U_TOP_LATTICE * dx / u_top
    scale = dx / dt                                     # lattice speed -> m/s
    nu_lattice = 1.5e-5 * dt / dx ** 2
    out = HERE / "out" / f"wind_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("snap_*.npy"):
        old.unlink()

    solid, height = voxelise(dx, nx, ny, nz)
    zc = (np.arange(nz) + 0.5) * dx
    print(f"grid {nx} x {ny} x {nz} = {nx * ny * nz / 1e6:.1f} M cells, dx {dx} m, dt {dt * 1e3:.2f} ms, "
          f"solid fraction {solid.mean():.3f}, tallest {height.max():.0f} m", flush=True)

    ti.init(arch=ti.gpu, default_fp=ti.f32, log_level=ti.WARN, device_memory_GB=12)
    from lbm import LBM
    s = LBM((nx, ny, nz), nu=nu_lattice, cs_smag=args.smagorinsky, sponge_cells=int(120 / dx),
            sponge_tau=0.5, stats=True, free_bottom=True,
            wall_cf=(0.4 / np.log(0.5 * dx / Z0_GROUND)) ** 2)
    s.set_solid(solid)
    s.set_inlet(profile(zc) / scale)
    s.initialise()

    ri = [int(round((RECORD["x"][i] - DOMAIN["x"][0]) / dx)) for i in (0, 1)]
    rj = [int(round((RECORD["y"][i] - DOMAIN["y"][0]) / dx)) for i in (0, 1)]
    rk = int(round(RECORD["z_top"] / dx))
    np.save(out / "solid.npy", solid[ri[0]:ri[1], rj[0]:rj[1], :rk])

    n_spin, n_rec = int(round(args.spinup / dt)), int(round(args.record / dt))
    every = max(1, int(round(args.interval / dt)))
    stat_every = max(1, int(round(0.05 / dt)))
    log = []
    t0 = time.time()
    n_snap = 0
    for n in range(n_spin + n_rec):
        s.step()
        if n % 1000 == 0 or n == n_spin + n_rec - 1:
            mass, umax = s.diagnostics()
            log.append({"step": n, "time_s": n * dt, "mean_density": mass, "max_speed_ms": umax * scale})
            print(f"step {n:6d}  t = {n * dt:6.1f} s  density {mass:.5f}  max speed {umax * scale:6.1f} m/s "
                  f"(Mach {umax * 3 ** 0.5:.2f})  {(n + 1) * nx * ny * nz / (time.time() - t0) / 1e6:.0f} MLUPS",
                  flush=True)
            if not np.isfinite(umax) or umax > 0.4:
                raise SystemExit("the simulation became unstable")
        m = n - n_spin
        if m >= 0:
            snap = (m % every == 0) and not args.no_snapshots
            if snap or m % stat_every == 0:
                s.update_velocity()
            if m % stat_every == 0:
                s.accumulate()
            if snap:
                v = s.vel.to_numpy()[ri[0]:ri[1], rj[0]:rj[1], :rk] * scale
                np.save(out / f"snap_{n_snap:04d}.npy", v.astype(np.float16))
                n_snap += 1
    wall = time.time() - t0

    k_stats = int(round(300.0 / dx))
    np.savez_compressed(
        out / "stats.npz",
        mean_velocity=(s.sum_vel.to_numpy()[:, :, :k_stats] / s.n_stats * scale).astype(np.float16),
        mean_speed=(s.sum_speed.to_numpy()[:, :, :k_stats] / s.n_stats * scale).astype(np.float16),
        max_speed=(s.max_speed.to_numpy()[:, :, :k_stats] * scale).astype(np.float16),
        solid=solid[:, :, :k_stats], building_height=height.astype(np.float32))
    d, dp = wind_axes()
    meta = {
        "scenario": SCENARIO, "dx": dx, "dt": dt, "shape": [nx, ny, nz],
        "domain": DOMAIN, "city": CITY, "record": RECORD,
        "record_index": {"i": ri, "j": rj, "k_top": rk}, "snapshots": n_snap,
        "snapshot_interval_s": every * dt, "spinup_s": n_spin * dt, "record_s": n_rec * dt,
        "axis_x_east_north": d.tolist(), "axis_y_east_north": dp.tolist(),
        "cell_centre": "x = domain.x[0] + (i + 0.5) dx, y = domain.y[0] + (j + 0.5) dx, z = (k + 0.5) dx",
        "inlet_profile_ms": {f"{z:g}": float(profile(z)) for z in (10, 50, 100, 200, 450)},
        "smagorinsky": args.smagorinsky, "ground_roughness_z0_m": Z0_GROUND, "lattice_speed_top": U_TOP_LATTICE,
        "stats_samples": s.n_stats, "wall_time_s": wall,
        "mlups": (n_spin + n_rec) * nx * ny * nz / wall / 1e6, "log": log,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"done in {wall / 60:.1f} min, {n_snap} snapshots -> {out}")


if __name__ == "__main__":
    main()
