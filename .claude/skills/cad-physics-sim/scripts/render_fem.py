"""Pictures of FEM results (off-screen): deformed shape with stress, mode shapes, temperature."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _grid(points, tets):
    import pyvista as pv

    cells = np.hstack([np.full((len(tets), 1), 4), tets]).ravel()
    return pv.UnstructuredGrid(cells, np.full(len(tets), pv.CellType.TETRA), points)


def _shot(grid, scalars, title, path, cmap, outline=None, clim=None, fmt="%.3g"):
    import pyvista as pv

    pl = pv.Plotter(off_screen=True, window_size=(1280, 800))
    pl.set_background("white")
    if outline is not None:
        pl.add_mesh(outline.extract_feature_edges(feature_angle=30), color="#888888", line_width=1)
    pl.add_mesh(
        grid, scalars=scalars, cmap=cmap, clim=clim, show_edges=False,
        scalar_bar_args={"title": title, "color": "black", "fmt": fmt, "vertical": True,
                         "position_x": 0.88, "position_y": 0.2, "height": 0.6, "width": 0.06},
    )
    pl.add_axes(color="black")
    pl.view_isometric()
    pl.camera.zoom(1.1)
    pl.screenshot(str(path))
    pl.close()


def render(out: Path, results: dict) -> list[dict]:
    """Write PNGs into `out`; returns [{file, caption}]."""
    data = np.load(out / "fields.npz")
    pts, tets = data["points"] * 1e3, data["tets"]  # show in mm, as the CAD does
    size = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    figs = []
    analysis = results["analysis"]
    if analysis == "static":
        disp = data["displacement"] * 1e3
        peak = float(np.linalg.norm(disp, axis=1).max())
        scale = 0.08 * size / peak if peak > 0 else 1.0
        base = _grid(pts, tets)
        g = _grid(pts + disp * scale, tets)
        g.cell_data["von Mises [MPa]"] = data["von_mises"] / 1e6
        _shot(g, "von Mises [MPa]", "von Mises [MPa]", out / "stress.png", "turbo", outline=base.extract_surface(algorithm='dataset_surface'))
        figs.append({"file": "stress.png",
                     "caption": f"ミーゼス応力(変形を {scale:.3g} 倍に拡大、灰色線は変形前)"})
        g2 = _grid(pts + disp * scale, tets)
        g2.point_data["変位 [mm]"] = np.linalg.norm(disp, axis=1)
        _shot(g2, "変位 [mm]", "displacement [mm]", out / "displacement.png", "viridis", outline=base.extract_surface(algorithm='dataset_surface'))
        figs.append({"file": "displacement.png", "caption": f"変位の大きさ(変形を {scale:.3g} 倍に拡大)"})
    elif analysis == "modal":
        base = _grid(pts, tets).extract_surface(algorithm='dataset_surface')
        for m, fq in enumerate(results["frequencies_hz"][:4], start=1):
            shape = data[f"mode{m}"]
            g = _grid(pts + shape * 0.08 * size, tets)
            g.point_data["相対振幅"] = np.linalg.norm(shape, axis=1)
            _shot(g, "相対振幅", "relative amplitude", out / f"mode{m}.png", "plasma", outline=base)
            figs.append({"file": f"mode{m}.png", "caption": f"モード {m}: {fq:.4g} Hz(振幅は任意倍率)"})
    elif analysis == "thermal":
        g = _grid(pts, tets)
        g.point_data["温度"] = data["temperature"]
        _shot(g, "温度", "temperature", out / "temperature.png", "inferno")
        figs.append({"file": "temperature.png", "caption": "温度分布"})
    return figs
