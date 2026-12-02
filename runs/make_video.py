"""Build one summary video from the simulation results in runs/*/out/.

    cd <リポジトリのルート>
    uv run --project .claude/skills/cad-physics-sim python runs/make_video.py

Writes runs/summary.mp4 (720x480, 30 fps). Each case gets a title card and a clip:
  * FEM cases: the load is ramped from zero to full, showing the deformation
    (magnified) coloured by von Mises stress, read from out/fields.npz.
  * rigid-body cases: out/motion.mp4, played at half speed.
Every number shown is read from out/results.json; nothing is typed in by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RUNS = Path(__file__).resolve().parent
ORDER = ["cantilever", "plate-hole", "box-drop", "pendulum", "slider-stop"]
W, H, FPS = 720, 480, 30
FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
FONT_BOLD = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
INK, MUTED, ACCENT = (25, 30, 40), (95, 105, 120), (20, 90, 170)

# result key -> (label, factor, unit)
QUANTITY = {
    "max_displacement": ("最大たわみ", 1e3, "mm"),
    "max_von_mises": ("ピーク応力", 1e-6, "MPa"),
    "p99_von_mises": ("応力(99 パーセンタイル)", 1e-6, "MPa"),
    "first_contact_time": ("着地の時刻", 1, "s"),
    "first_joint_limit_time": ("ストッパーに当たる時刻", 1, "s"),
    "joint_period_hinge": ("周期", 1, "s"),
}


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def wrap(draw, text, fnt, width):
    lines, cur = [], ""
    for ch in text:
        # Never start a line with closing punctuation.
        if draw.textlength(cur + ch, font=fnt) > width and ch not in "、。)）」%":
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    return lines + [cur] if cur else lines


def check_lines(summary):
    out = []
    for c in summary["checks"]:
        label, k, unit = QUANTITY.get(c["quantity"], (c["quantity"], 1, ""))
        out.append(f"{label}  {c['simulated'] * k:#.3g} {unit}(理論値 {c['analytic'] * k:#.3g} {unit}、差 {100 * c['rel_error']:.2f} %)")
    return out


def title_card(index, total, spec, summary):
    img = Image.new("RGB", (W, H), (248, 249, 251))
    d = ImageDraw.Draw(img)
    kind = "構造解析(FEM)" if spec["backend"] == "fem" else "剛体シミュレーション"
    d.text((48, 44), f"{index} / {total}   {kind}", font=font(17), fill=ACCENT)
    y = 80
    for line in wrap(d, spec["title"], font(30, True), W - 96):
        d.text((48, y), line, font=font(30, True), fill=INK)
        y += 42
    y += 10
    for line in wrap(d, spec.get("question", ""), font(17), W - 96):
        d.text((48, y), line, font=font(17), fill=MUTED)
        y += 27
    y = max(y + 24, 270)
    d.line([(48, y - 14), (W - 48, y - 14)], fill=(210, 215, 222), width=1)
    for line in check_lines(summary):
        for part in wrap(d, line, font(19), W - 96):
            d.text((48, y), part, font=font(19), fill=INK)
            y += 30
    verdict = "検証すべて合格" if summary["ok"] else "検証に不合格あり"
    d.text((48, H - 52), verdict, font=font(17, True), fill=(20, 130, 80) if summary["ok"] else (190, 40, 40))
    return np.asarray(img)


def caption(frame, title, right=""):
    """Bottom strip with the case title and a short status on the right."""
    img = Image.fromarray(frame).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, H - 38, W, H], fill=(255, 255, 255, 225))
    d.text((16, H - 30), title, font=font(17, True), fill=INK)
    if right:
        d.text((W - 16 - d.textlength(right, font=font(15)), H - 28), right, font=font(15), fill=MUTED)
    return np.asarray(img)


def fem_clip(run: Path, spec, summary, seconds=3.0, hold=1.2):
    """Ramp the load 0 -> 100 %: a linear result scales with the load, so each frame is exact."""
    import pyvista as pv

    data = np.load(run / "out" / "fields.npz")
    pts, tets = data["points"] * 1e3, data["tets"]
    disp, vm = data["displacement"] * 1e3, data["von_mises"] / 1e6
    size = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    scale = 0.08 * size / float(np.linalg.norm(disp, axis=1).max())
    mag = f"{scale:,.0f}" if scale >= 100 else f"{scale:.3g}"
    cells = np.hstack([np.full((len(tets), 1), 4), tets]).ravel()
    types = np.full(len(tets), pv.CellType.TETRA)
    base = pv.UnstructuredGrid(cells, types, pts).extract_surface(algorithm="dataset_surface")
    grid = pv.UnstructuredGrid(cells, types, pts.copy())
    grid.cell_data["s"] = np.zeros(len(tets))

    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    pl.set_background("white")
    pl.add_mesh(base.extract_feature_edges(feature_angle=30), color="#999999", line_width=1)
    pl.add_mesh(grid, scalars="s", cmap="turbo", clim=[0, float(vm.max())], show_edges=False,
                scalar_bar_args={"title": "von Mises [MPa]\n", "color": "black", "fmt": "%.3g", "vertical": True,
                                 "position_x": 0.87, "position_y": 0.25, "height": 0.55, "width": 0.06,
                                 "title_font_size": 14, "label_font_size": 13})
    # Frame the camera on the fully deformed shape so nothing leaves the picture.
    grid.points = pts + disp * scale
    pl.view_isometric()
    pl.camera.zoom(1.05)
    n = int(seconds * FPS)
    frames = []
    for i in range(n + int(hold * FPS)):
        f = min(1.0, i / (n - 1))
        f = 0.5 - 0.5 * np.cos(np.pi * f)  # ease in and out
        grid.points = pts + disp * scale * f
        grid.cell_data["s"] = vm * f
        pl.render()
        frames.append(caption(pl.screenshot(return_img=True)[:, :, :3], spec["title"],
                              f"荷重 {100 * f:3.0f} %   変形を {mag} 倍に拡大"))
    pl.close()
    return frames


def rigid_clip(run: Path, spec, summary):
    """The recorded 60 fps video shown at 30 fps: half speed, every frame kept."""
    reader = imageio.get_reader(run / "out" / "motion.mp4")
    src_fps = reader.get_meta_data()["fps"]
    frames = []
    for i, fr in enumerate(reader):
        img = np.asarray(Image.fromarray(fr).resize((W, H))) if fr.shape[:2] != (H, W) else fr
        frames.append(caption(img, spec["title"], f"t = {i / src_fps:.2f} s   {FPS / src_fps:.2g} 倍速"))
    reader.close()
    return frames + [frames[-1]] * int(0.8 * FPS)


def main():
    runs = [r for r in (RUNS / n for n in ORDER) if (r / "out" / "results.json").exists()]
    out = RUNS / "summary.mp4"
    writer = imageio.get_writer(out, fps=FPS, quality=8, macro_block_size=None)
    total = 0
    for k, run in enumerate(runs, start=1):
        spec = json.loads((run / "sim_spec.json").read_text())
        summary = json.loads((run / "out" / "results.json").read_text())
        card = title_card(k, len(runs), spec, summary)
        clip = fem_clip(run, spec, summary) if spec["backend"] == "fem" else rigid_clip(run, spec, summary)
        for fr in [card] * int(3.0 * FPS) + clip:
            writer.append_data(fr)
            total += 1
        print(f"{run.name}: card 3.0 s + clip {len(clip) / FPS:.1f} s")
    writer.close()
    print(f"{out}  {total / FPS:.1f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
