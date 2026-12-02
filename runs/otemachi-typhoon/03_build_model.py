"""Triangles + textures -> the 3D city model, and height maps for the wind simulation.

    uv run --project . python 03_build_model.py

Reads data/city_raw.npz and data/textures/. Writes
  out/model/otemachi.glb        textured model (glTF binary, Y up, metres) for animation tools
  out/model/atlas_XX.jpg        texture atlases used by the model
  data/render_mesh.npz          the same model as plain arrays (Z up) for the video renderer
  data/heightmaps.npz           1 m rasters: building top, bridge top, bridge underside
  out/model/preview_*.png       pictures to check the model
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "out" / "model"
ROOF, WALL, GROUND, OTHER = 0, 1, 2, 3
KIND_BLDG, KIND_BRID, KIND_ROAD, KIND_WATER = 0, 1, 2, 3
PAGE, PAD, MAX_PAGES = 8192, 2, 6

COL_WALL, COL_ROOF, COL_OTHER, COL_BRIDGE = (205, 203, 196), (128, 130, 133), (170, 170, 170), (150, 150, 152)
COL_GROUND, COL_WATER = (168, 165, 156), (62, 98, 118)
ROAD_COLOURS = {1000: (62, 64, 68), 1020: (66, 68, 72), 2000: (150, 148, 142), 3000: (122, 126, 116)}
COL_ROAD_AUX, COL_ROAD_OTHER = (96, 124, 82), (92, 94, 97)


def build_atlases(images: list[str], used: np.ndarray):
    """Shelf-pack the used textures into pages. Returns pages and, per image, (page, u0, v0, du, dv)."""
    loaded = {}
    for i in used:
        p = DATA / "textures" / images[i]
        if p.exists():
            try:
                loaded[int(i)] = Image.open(p).convert("RGB")
            except OSError:
                pass
    area = sum((im.width + 2 * PAD) * (im.height + 2 * PAD) for im in loaded.values())
    scale = min(1.0, (MAX_PAGES * PAGE * PAGE * 0.85 / max(area, 1)) ** 0.5)
    sizes = {i: (max(2, round(im.width * scale)), max(2, round(im.height * scale))) for i, im in loaded.items()}
    order = sorted(loaded, key=lambda i: -sizes[i][1])
    pages, place = [np.zeros((PAGE, PAGE, 3), np.uint8)], {}
    x = y = shelf = 0
    for i in order:
        w, h = sizes[i]
        w, h = min(w, PAGE - 2 * PAD), min(h, PAGE - 2 * PAD)
        if x + w + 2 * PAD > PAGE:
            x, y, shelf = 0, y + shelf, 0
        if y + h + 2 * PAD > PAGE:
            pages.append(np.zeros((PAGE, PAGE, 3), np.uint8))
            x = y = shelf = 0
        px = np.asarray(loaded[i].resize((w, h), Image.LANCZOS) if (w, h) != loaded[i].size else loaded[i])
        pages[-1][y:y + h + 2 * PAD, x:x + w + 2 * PAD] = np.pad(px, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="edge")
        # uv origin is bottom-left; image rows run top to bottom
        place[i] = (len(pages) - 1, (x + PAD) / PAGE, 1.0 - (y + PAD + h) / PAGE, w / PAGE, h / PAGE)
        x += w + 2 * PAD
        shelf = max(shelf, h + 2 * PAD)
    print(f"textures: {len(loaded)} of {len(used)} found, scale {scale:.2f}, {len(pages)} atlas pages")
    return pages, place


def raster(tris, value, extent, res, order_desc=False, init=0.0):
    """Paint triangles (x, y in metres) with a value each; later ones overwrite earlier ones."""
    w, h = int((extent[1] - extent[0]) / res), int((extent[3] - extent[2]) / res)
    img = Image.new("F", (w, h), init)
    d = ImageDraw.Draw(img)
    for t in np.argsort(-value if order_desc else value):
        p = tris[t]
        d.polygon([((p[0, 0] - extent[0]) / res, (p[0, 1] - extent[2]) / res),
                   ((p[1, 0] - extent[0]) / res, (p[1, 1] - extent[2]) / res),
                   ((p[2, 0] - extent[0]) / res, (p[2, 1] - extent[2]) / res)], fill=float(value[t]))
    return np.asarray(img).T.copy()  # [ix, iy]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("atlas_*.jpg"):
        old.unlink()
    raw = np.load(DATA / "city_raw.npz")
    P, UV, tex, cls, kind, code = (raw[k] for k in ("P", "UV", "tex", "cls", "kind", "code"))
    extent = raw["extent"]
    images = [str(s) for s in raw["images"]]
    normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area2 = np.linalg.norm(normal, axis=1)
    nz = normal[:, 2] / np.maximum(area2, 1e-12)

    # ---- height maps for the simulation (flat ground at z = 0)
    up = (area2 > 1e-6) & (nz > 0.2) & (cls != GROUND)
    b = up & (kind == KIND_BLDG)
    bld_top = raster(P[b], P[b][:, :, 2].mean(1), extent, 1.0)
    b = up & (kind == KIND_BRID)
    brid_top = raster(P[b], P[b][:, :, 2].mean(1), extent, 1.0)
    b = (area2 > 1e-6) & (nz < -0.2) & (kind == KIND_BRID)
    brid_bot = raster(P[b], P[b][:, :, 2].mean(1), extent, 1.0, order_desc=True, init=1e9)
    brid_bot = np.where(brid_bot > 1e8, 0.0, np.maximum(brid_bot, 0.0))
    np.savez_compressed(DATA / "heightmaps.npz", building_top=bld_top, bridge_top=brid_top,
                        bridge_bottom=brid_bot, extent=extent, res=1.0)
    print(f"height maps {bld_top.shape}: built-up fraction {np.mean(bld_top > 2):.2f}, max {bld_top.max():.1f} m, "
          f"bridge cells {np.sum(brid_top > 1)}")

    # ---- visual model
    keep = (area2 > 1e-8) & ~((cls == GROUND) & (kind <= KIND_BRID))
    P, UV, tex, cls, kind, code = P[keep].copy(), UV[keep], tex[keep].copy(), cls[keep], kind[keep], code[keep]
    P[kind == KIND_WATER, :, 2] = 0.02
    P[kind == KIND_ROAD, :, 2] = np.where(code[kind == KIND_ROAD] == 2000, 0.10, 0.06)[:, None]
    pages, place = build_atlases(images, np.unique(tex[tex >= 0]))
    has = np.array([t in place for t in tex])
    tex[~has] = -1

    colour = np.zeros((len(P), 3), np.uint8)
    colour[(kind == KIND_BLDG) & (cls == WALL)] = COL_WALL
    colour[(kind == KIND_BLDG) & (cls == ROOF)] = COL_ROOF
    colour[(kind == KIND_BLDG) & (cls == OTHER)] = COL_OTHER
    colour[kind == KIND_BRID] = COL_BRIDGE
    colour[kind == KIND_WATER] = COL_WATER
    road = kind == KIND_ROAD
    colour[road] = COL_ROAD_OTHER
    for c, rgb in ROAD_COLOURS.items():
        colour[road & (code == c)] = rgb
    colour[road & (code >= 10000)] = COL_ROAD_AUX

    mesh = {"n_pages": len(pages)}
    for pg in range(len(pages)):
        sel = np.array([t >= 0 and place[t][0] == pg for t in tex])
        if not sel.any():
            continue
        pl = np.array([place[t][1:] for t in tex[sel]], np.float32)  # u0, v0, du, dv
        uv = np.clip(UV[sel], 0, 1) * pl[:, None, 2:4] + pl[:, None, 0:2]
        mesh[f"tex{pg}_P"], mesh[f"tex{pg}_UV"] = P[sel], uv.astype(np.float32)
        Image.fromarray(pages[pg]).save(OUT / f"atlas_{pg:02d}.jpg", quality=92)
    plain = tex < 0
    e = extent
    ground = np.array([[[e[0] - 400, e[2] - 400, -0.05], [e[1] + 400, e[2] - 400, -0.05], [e[1] + 400, e[3] + 400, -0.05]],
                       [[e[0] - 400, e[2] - 400, -0.05], [e[1] + 400, e[3] + 400, -0.05], [e[0] - 400, e[3] + 400, -0.05]]],
                      np.float32)
    mesh["plain_P"] = np.concatenate([P[plain], ground])
    mesh["plain_C"] = np.concatenate([colour[plain], np.tile(np.array(COL_GROUND, np.uint8), (2, 1))])
    np.savez_compressed(DATA / "render_mesh.npz", **mesh)
    print(f"model triangles: textured {int((~plain).sum())}, plain {int(plain.sum())}")

    # ---- glTF (Y up)
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    def yup(p):
        return np.column_stack([p[:, 0], p[:, 2], -p[:, 1]])

    scene = trimesh.Scene()
    for pg in range(len(pages)):
        if f"tex{pg}_P" not in mesh:
            continue
        v = yup(mesh[f"tex{pg}_P"].reshape(-1, 3))
        # reopen the saved JPEG so that the glb embeds JPEG instead of a much larger PNG
        mat = PBRMaterial(baseColorTexture=Image.open(OUT / f"atlas_{pg:02d}.jpg"), metallicFactor=0.0,
                          roughnessFactor=0.85)
        scene.add_geometry(trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=False,
                                           visual=TextureVisuals(uv=mesh[f"tex{pg}_UV"].reshape(-1, 2), material=mat)),
                           geom_name=f"buildings_textured_{pg:02d}")
    v = yup(mesh["plain_P"].reshape(-1, 3))
    rgba = np.column_stack([np.repeat(mesh["plain_C"], 3, axis=0), np.full(len(v), 255, np.uint8)])
    scene.add_geometry(trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), vertex_colors=rgba, process=False),
                       geom_name="roads_water_ground_untextured")
    scene.export(OUT / "otemachi.glb")
    info = {"file": "otemachi.glb", "units": "m", "up": "Y", "x": "east", "-z": "north",
            "origin_latlon": raw["origin_latlon"].tolist(), "extent_east_north_m": extent.tolist(),
            "buildings": len(json.loads((DATA / "buildings.json").read_text())),
            "triangles": int(len(P) + 2), "source": "国土交通省 Project PLATEAU 千代田区 2025 年度 CityGML (LOD2)",
            "ground": "flat at y = 0; each building lowered so its base sits on it"}
    (OUT / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(f"wrote {OUT / 'otemachi.glb'} ({(OUT / 'otemachi.glb').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
