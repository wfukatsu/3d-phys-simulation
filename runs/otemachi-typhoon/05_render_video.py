"""Video of the simulated typhoon wind flowing through the Otemachi city model.

    uv run --project . python 05_render_video.py            # out/otemachi_typhoon.mp4
    uv run --project . python 05_render_video.py --stills   # a few frames per shot, for checking

Everything drawn comes from the simulation output in out/wind_main/:
  * streaks: massless tracer particles carried by the recorded velocity field (0.25 s snapshots,
    linear interpolation in time and space), drawn with a short tail, coloured by their speed;
  * map: wind speed 2 m above the ground from the same snapshots.
The video runs at the speed of the simulation (1 s of video = 1 s of wind).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pyvista as pv
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

from citymesh import add_city, add_lights

HERE = Path(__file__).resolve().parent
RUN = HERE / "out" / "wind_main"
W, H, FPS = 1280, 720, 30
FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
FONT_BOLD = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
VMAX = 60.0                      # top of the colour scale [m/s]
N_PART, TRAIL = 36000, 20        # tracers and points per tail
SEED_Z = 140.0                   # tracers start below this height [m]
LUT = (colormaps["turbo"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


# ------------------------------------------------------------------ simulation data
class Wind:
    def __init__(self):
        self.meta = m = json.loads((RUN / "meta.json").read_text())
        self.dx = m["dx"]
        self.solid = np.load(RUN / "solid.npy") > 0
        self.shape = np.array(self.solid.shape)
        self.dt_snap = m["snapshot_interval_s"]
        self.n_snap = m["snapshots"]
        self.x0 = m["domain"]["x"][0] + m["record_index"]["i"][0] * self.dx
        self.y0 = m["domain"]["y"][0] + m["record_index"]["j"][0] * self.dx
        self.ax, self.ay = np.array(m["axis_x_east_north"]), np.array(m["axis_y_east_north"])
        self._cache = {}

    def snap(self, n):
        n = int(np.clip(n, 0, self.n_snap - 1))
        if n not in self._cache:
            for k in [k for k in self._cache if k < n - 1]:
                del self._cache[k]
            self._cache[n] = np.load(RUN / f"snap_{n:04d}.npy").astype(np.float32)
        return self._cache[n]

    def velocity(self, p, t):
        """Velocity [m/s, grid axes] at index positions p (N, 3) and time t [s]."""
        s = np.clip(t / self.dt_snap, 0, self.n_snap - 1)
        n = int(np.floor(s))
        a = float(s - n)
        v0, v1 = self.snap(n), self.snap(n + 1)
        out = np.empty((len(p), 3), np.float32)
        for c in range(3):
            out[:, c] = (1 - a) * map_coordinates(v0[..., c], p.T, order=1, mode="nearest") \
                + a * map_coordinates(v1[..., c], p.T, order=1, mode="nearest")
        return out

    def to_world(self, p):
        xs = self.x0 + (p[:, 0] + 0.5) * self.dx
        ys = self.y0 + (p[:, 1] + 0.5) * self.dx
        return np.column_stack([xs * self.ax[0] + ys * self.ay[0], xs * self.ax[1] + ys * self.ay[1],
                                (p[:, 2] + 0.5) * self.dx])

    def vec_to_world(self, v):
        return np.column_stack([v[:, 0] * self.ax[0] + v[:, 1] * self.ay[0],
                                v[:, 0] * self.ax[1] + v[:, 1] * self.ay[1], v[:, 2]])


class Tracers:
    def __init__(self, wind: Wind, rng):
        self.w, self.rng = wind, rng
        self.p = self._seed(N_PART)
        self.age = rng.uniform(0, 10, N_PART)
        self.life = rng.uniform(6, 16, N_PART)
        self.hist = np.repeat(wind.to_world(self.p)[:, None, :], TRAIL, axis=1)
        self.speed = np.zeros(N_PART, np.float32)

    def _seed(self, n):
        s = self.w.shape
        while True:
            p = np.column_stack([self.rng.uniform(0, s[0] - 1, n), self.rng.uniform(0, s[1] - 1, n),
                                 self.rng.uniform(0, min(SEED_Z / self.w.dx, s[2] - 1), n)])
            ok = ~self.w.solid[tuple(np.round(p).astype(int).T)]
            if ok.all():
                return p
            p2 = self._seed(int((~ok).sum()))
            p[~ok] = p2
            return p

    def advance(self, t, dt):
        w = self.w
        v1 = w.velocity(self.p, t)
        mid = self.p + 0.5 * dt * v1 / w.dx
        v = w.velocity(np.clip(mid, 0, w.shape - 1), t + 0.5 * dt)   # midpoint rule
        self.p = self.p + dt * v / w.dx
        self.speed = np.linalg.norm(v, axis=1)
        self.age += dt
        inside = np.all((self.p >= 0) & (self.p <= w.shape - 1), axis=1)
        dead = ~inside | (self.age > self.life)
        idx = np.round(np.clip(self.p, 0, w.shape - 1)).astype(int)
        dead |= w.solid[tuple(idx.T)]
        n = int(dead.sum())
        if n:
            self.p[dead] = self._seed(n)
            self.age[dead] = 0
            self.life[dead] = self.rng.uniform(6, 16, n)
            self.speed[dead] = 0
        pos = w.to_world(self.p)
        self.hist = np.roll(self.hist, 1, axis=1)
        self.hist[:, 0] = pos
        self.hist[dead] = pos[dead][:, None, :]


# ------------------------------------------------------------------ overlays
def colour_bar(d: ImageDraw.ImageDraw, x, y, w=220, h=12, label="風速 [m/s]"):
    for i in range(w):
        d.line([(x + i, y), (x + i, y + h)], fill=tuple(LUT[int(255 * i / (w - 1))]))
    d.rectangle([x, y, x + w, y + h], outline=(255, 255, 255))
    for v in (0, 20, 40, 60):
        px = x + w * v / VMAX
        d.text((px, y + h + 4), f"{v}", font=font(14), fill="white", anchor="ma")
    d.text((x, y - 6), label, font=font(15), fill="white", anchor="ls")


def overlay(frame, title, sub="", clock=None, bar=True, wind_arrow=None):
    img = Image.fromarray(frame).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, H - 64, W, H], fill=(12, 16, 22, 190))
    d.text((24, H - 54), title, font=font(21, True), fill="white")
    if sub:
        d.text((24, H - 25), sub, font=font(15), fill=(205, 212, 222))
    if bar:
        colour_bar(d, W - 262, H - 40)
    if clock is not None:
        d.text((W - 24, 22), f"t = {clock:5.1f} s", font=font(18), fill="white", anchor="ra",
               stroke_width=2, stroke_fill=(0, 0, 0))
    if wind_arrow is not None:
        cx, cy, (ux, uy) = 70, 70, wind_arrow       # direction on screen (unit vector, y down)
        d.ellipse([cx - 44, cy - 44, cx + 44, cy + 44], fill=(12, 16, 22, 150))
        a, b = (cx - 28 * ux, cy - 28 * uy), (cx + 28 * ux, cy + 28 * uy)
        d.line([a, b], fill="white", width=4)
        px, py = -uy, ux
        d.polygon([b, (b[0] - 14 * ux + 8 * px, b[1] - 14 * uy + 8 * py),
                   (b[0] - 14 * ux - 8 * px, b[1] - 14 * uy - 8 * py)], fill="white")
        d.text((cx, cy + 50), "風向", font=font(14), fill="white", anchor="ma", stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(img)


def wrap(d, text, fnt, width):
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
        elif d.textlength(cur + ch, font=fnt) > width and ch not in "、。)）」%":
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    return lines + [cur] if cur else lines


def card(title, lines, footer=""):
    img = Image.new("RGB", (W, H), (16, 20, 27))
    d = ImageDraw.Draw(img)
    d.text((70, 70), title, font=font(40, True), fill="white")
    y = 160
    for line in lines:
        for part in wrap(d, line, font(23), W - 140):
            d.text((70, y), part, font=font(23), fill=(222, 228, 236))
            y += 36
        y += 10
    if footer:
        for k, part in enumerate(wrap(d, footer, font(15), W - 140)):
            d.text((70, H - 78 + 22 * k), part, font=font(15), fill=(150, 160, 172))
    return np.asarray(img)


# ------------------------------------------------------------------ scene
def lerp(a, b, s):
    return tuple(np.asarray(a) * (1 - s) + np.asarray(b) * s)


def ease(s):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(s, 0, 1))


class Scene:
    def __init__(self, wind: Wind | None):
        self.pl = pl = pv.Plotter(off_screen=True, window_size=(W, H))
        pl.set_background("#9aa3ad", top="#3f4853")       # overcast sky
        add_city(pl)
        add_lights(pl)
        self.wind = wind
        self.lines = self.map = None
        if wind is not None:
            cells = np.column_stack([np.full(N_PART, TRAIL), np.arange(N_PART * TRAIL).reshape(N_PART, TRAIL)])
            self.lines = pv.PolyData(np.zeros((N_PART * TRAIL, 3), np.float32), lines=cells.ravel())
            self.rgba = np.zeros((N_PART * TRAIL, 4), np.uint8)
            self.rgba[:, 3] = np.tile(np.linspace(255, 0, TRAIL), N_PART).astype(np.uint8)
            self.lines.point_data["rgba"] = self.rgba
            self.line_actor = pl.add_mesh(self.lines, scalars="rgba", rgba=True, line_width=1.8, lighting=False)
            # horizontal map on cell corners of the recorded region
            ni, nj = wind.shape[:2]
            ci, cj = np.meshgrid(np.arange(ni + 1) - 0.5, np.arange(nj + 1) - 0.5, indexing="ij")
            xy = wind.to_world(np.column_stack([ci.ravel(), cj.ravel(), np.zeros(ci.size)]))
            grid = pv.StructuredGrid()
            pts = np.column_stack([xy[:, 0], xy[:, 1], np.full(len(xy), 1.0)])
            grid.points = pts.reshape(ni + 1, nj + 1, 3).transpose(1, 0, 2).reshape(-1, 3)
            grid.dimensions = (ni + 1, nj + 1, 1)
            grid.cell_data["speed"] = np.zeros(ni * nj, np.float32)
            self.map = grid
            self.map_actor = pl.add_mesh(grid, scalars="speed", cmap="turbo", clim=[0, VMAX], lighting=False,
                                         nan_opacity=0.0, show_scalar_bar=False, opacity=0.92)
            self.map_actor.SetVisibility(False)

    def set_tracers(self, tr: Tracers | None):
        if tr is None:
            self.line_actor.SetVisibility(False)
            return
        self.line_actor.SetVisibility(True)
        self.lines.points = tr.hist.reshape(-1, 3).astype(np.float32)
        c = LUT[np.clip(tr.speed / VMAX * 255, 0, 255).astype(int)]
        self.rgba[:, :3] = np.repeat(c, TRAIL, axis=0)
        self.lines.point_data["rgba"] = self.rgba

    def set_map(self, t):
        if t is None:
            self.map_actor.SetVisibility(False)
            return
        w = self.wind
        s = np.clip(t / w.dt_snap, 0, w.n_snap - 1)
        n = int(np.floor(s))
        a = float(s - n)
        sp = (1 - a) * np.linalg.norm(w.snap(n)[:, :, 0], axis=-1) + a * np.linalg.norm(w.snap(n + 1)[:, :, 0], axis=-1)
        sp = np.where(w.solid[:, :, 0], np.nan, sp)
        self.map.cell_data["speed"] = sp.T.ravel().astype(np.float32)   # x fastest
        self.map_actor.SetVisibility(True)

    def shot(self, pos, focal, up=(0, 0, 1), angle=38.0, parallel_scale=None):
        cam = self.pl.camera
        cam.position, cam.focal_point, cam.up = pos, focal, up
        if parallel_scale:
            cam.parallel_projection = True
            cam.parallel_scale = parallel_scale
        else:
            cam.parallel_projection = False
            cam.view_angle = angle
        dist = np.linalg.norm(np.asarray(pos) - np.asarray(focal))
        cam.clipping_range = (max(2.0, dist * 0.01), dist * 8 + 4000)
        self.pl.render()
        return self.pl.screenshot(return_img=True)[:, :, :3]


def orbit(centre, radius, height, deg):
    a = np.deg2rad(deg)
    return (centre[0] + radius * np.sin(a), centre[1] - radius * np.cos(a), height)


# camera paths; angles are compass-like: 0 = camera south of the centre, 90 = east of it
SHOTS = {
    "model": dict(seconds=8, centre=(60, -80, 50)),
    "overview": dict(seconds=18, centre=(80, -20, 40)),
    "map": dict(seconds=12, centre=(100, 30, 0)),
    "street": dict(seconds=14),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--out", default=str(HERE / "out" / "otemachi_typhoon.mp4"))
    args = ap.parse_args()

    wind = Wind()
    rng = np.random.default_rng(1)
    scene = Scene(wind)
    tr = Tracers(wind, rng)
    res = json.loads((HERE / "out" / "results.json").read_text())
    sc = wind.meta["scenario"]
    dt = 1.0 / FPS
    frames_dir = HERE / "out" / "stills"
    frames_dir.mkdir(parents=True, exist_ok=True)
    writer = None if args.stills else imageio.get_writer(args.out, fps=FPS, quality=8, macro_block_size=None)

    def emit(frame, name, i, n):
        if args.stills:
            if i in (0, n // 2, n - 1):
                Image.fromarray(frame).save(frames_dir / f"{name}_{i:04d}.png")
        else:
            writer.append_data(frame)

    def hold(frame, name, seconds):
        n = int(seconds * FPS)
        for i in range(n):
            emit(frame, name, i, n)

    # wind direction on screen for a north-up map: the wind blows along axis_x
    blow = np.array(wind.meta["axis_x_east_north"])

    # 1. title
    hold(card("大手町を吹き抜ける台風の風",
              [f"想定: {sc['label']}", f"風向 南、地上 10 m の平均風速 {res['inflow']['u10']:.0f} m/s、"
               f"上空 100 m で {res['inflow']['u100']:.0f} m/s",
               f"建物: 国土交通省 PLATEAU の実データ {res['model']['buildings']:,} 棟(うち高さ 100 m 以上 "
               f"{res['model']['over_100m']} 棟)",
               f"計算: 格子ボルツマン法の LES、格子 {wind.dx:g} m、{res['run']['cells_million']:.0f} 百万セル"],
              "色は風速。筋は計算した流れに乗せた粒子の軌跡。映像の速さは実時間。"), "title", 5)

    # 2. the model alone
    scene.set_tracers(None)
    n = int(SHOTS["model"]["seconds"] * FPS)
    for i in range(n):
        s = i / (n - 1)
        c = SHOTS["model"]["centre"]
        f = scene.shot(orbit(c, 1500 - 350 * ease(s), 620 - 170 * ease(s), 20 + 50 * s), c)
        emit(overlay(f, "大手町・丸の内の 3D モデル", "PLATEAU LOD2(屋根形状つき、航空写真テクスチャ)。"
                     "手前が東京駅、奥が神田方面", bar=False), "model", i, n)
        if args.stills and i not in (0, n // 2, n - 1):
            continue

    # warm up the tracers so that tails exist at the first wind frame
    t = 0.0
    for _ in range(int(3 * FPS)):
        tr.advance(0.0, dt)

    # 3. overview with tracers
    n = int(SHOTS["overview"]["seconds"] * FPS)
    for i in range(n):
        tr.advance(t, dt)
        t += dt
        if args.stills and i not in (0, n // 2, n - 1):
            continue
        s = i / (n - 1)
        c = SHOTS["overview"]["centre"]
        scene.set_tracers(tr)
        f = scene.shot(orbit(c, 1250 - 250 * ease(s), 520 - 200 * ease(s), 115 - 75 * s), c)
        emit(overlay(f, "ビル群を抜ける風", "南からの風が高層ビルに当たり、側面と上を回り込む。ビルの背後は弱風域",
                     clock=t), "overview", i, n)

    # 4. map of the wind at walking height
    n = int(SHOTS["map"]["seconds"] * FPS)
    for i in range(n):
        tr.advance(t, dt)
        t += dt
        if args.stills and i not in (0, n // 2, n - 1):
            continue
        s = i / (n - 1)
        c = SHOTS["map"]["centre"]
        scene.set_tracers(None)
        scene.set_map(t)
        f = scene.shot((c[0], c[1], 3000), c, up=(0, 1, 0), parallel_scale=520 - 120 * ease(s))
        emit(overlay(f, "歩行者の高さ(地上 2 m)の風速", "ビルの角とビルの谷間で風が強まる。上が北",
                     clock=t, wind_arrow=(blow[0], -blow[1])), "map", i, n)
    scene.set_map(None)

    # 5. low flight along the strongest street
    n = int(SHOTS["street"]["seconds"] * FPS)
    a, b = np.array(res["street_shot"]["start"]), np.array(res["street_shot"]["end"])
    for i in range(n):
        tr.advance(t, dt)
        t += dt
        if args.stills and i not in (0, n // 2, n - 1):
            continue
        s = ease(i / (n - 1))
        pos = a + (b - a) * s
        look = pos + (b - a) / np.linalg.norm(b - a) * 200 + np.array([0, 0, -18.0])
        scene.set_tracers(tr)
        f = scene.shot(tuple(pos), tuple(look), angle=62)
        emit(overlay(f, res["street_shot"]["title"], res["street_shot"]["sub"], clock=t), "street", i, n)

    # 6. summary
    hold(card("計算結果", res["summary_lines"], res["summary_footer"]), "summary", 9)
    if writer:
        writer.close()
        print(f"{args.out}  {Path(args.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
