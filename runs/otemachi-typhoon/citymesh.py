"""Put the city model (data/render_mesh.npz + out/model/atlas_*.jpg) into a pyvista plotter."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image

HERE = Path(__file__).resolve().parent
Image.MAX_IMAGE_PIXELS = None


def _poly(P):
    n = len(P)
    faces = np.column_stack([np.full(n, 3), np.arange(3 * n).reshape(-1, 3)]).ravel()
    return pv.PolyData(P.reshape(-1, 3).astype(np.float32), faces)


def add_city(pl: pv.Plotter, textured=True, ambient=0.45, diffuse=0.7, flat_colour=None):
    """Adds the buildings, roads, water and ground. Returns the actors."""
    m = np.load(HERE / "data" / "render_mesh.npz")
    actors = []
    kw = dict(ambient=ambient, diffuse=diffuse, specular=0.0, smooth_shading=False, show_scalar_bar=False)
    for pg in range(int(m["n_pages"])):
        if f"tex{pg}_P" not in m:
            continue
        mesh = _poly(m[f"tex{pg}_P"])
        if textured and flat_colour is None:
            mesh.active_texture_coordinates = m[f"tex{pg}_UV"].reshape(-1, 2)
            tex = pv.Texture(np.asarray(Image.open(HERE / "out" / "model" / f"atlas_{pg:02d}.jpg")))
            actors.append(pl.add_mesh(mesh, texture=tex, **kw))
        else:
            actors.append(pl.add_mesh(mesh, color=flat_colour or "#cfcdc6", **kw))
    plain = _poly(m["plain_P"])
    plain.cell_data["c"] = m["plain_C"]
    actors.append(pl.add_mesh(plain, scalars="c", rgb=True, **kw))
    return actors


def add_lights(pl: pv.Plotter, sun=(0.5, -0.6, 0.65), intensity=0.9):
    pl.remove_all_lights()
    d = np.array(sun) / np.linalg.norm(sun)
    light = pv.Light(position=tuple(d * 5000), focal_point=(0, 0, 0), intensity=intensity, light_type="scene light")
    light.positional = False
    pl.add_light(light)
    fill = pv.Light(position=(-3000, 3000, 2500), focal_point=(0, 0, 0), intensity=0.35, light_type="scene light")
    fill.positional = False
    pl.add_light(fill)
