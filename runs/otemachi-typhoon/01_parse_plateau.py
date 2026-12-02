"""PLATEAU CityGML (buildings, bridges, roads, water) -> triangles in local metres.

    uv run --project . python 01_parse_plateau.py

Reads data/plateau/*.gml, keeps what lies inside the model extent, and writes
  data/city_raw.npz     triangles, texture coordinates, classes, per-building ids
  data/buildings.json   one row per building (id, height, footprint centre)
  data/texture_urls.txt textures that the kept surfaces use (downloaded by the next step)

Coordinates: x = east, y = north, z = up, metres, origin at ORIGIN (Otemachi).
Horizontal positions come from the Japan plane rectangular system IX (EPSG:6677).
The terrain is taken as flat: every building is moved vertically so that its lowest
point sits at z = 0. Otemachi's real ground varies by about 2 m over the model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
from lxml import etree
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "plateau"
ORIGIN_LATLON = (35.6862, 139.7650)
EXTENT = (-750.0, 750.0, -900.0, 900.0)  # east min/max, north min/max [m]
ASSET_BASE = ("https://assets.cms.plateau.reearth.io/assets/5d/dc07c5-ace7-465a-9c99-53f6d78f6164/"
              "13101_chiyoda-ku_pref_2025_citygml_1_op/udx")

NS = {
    "core": "http://www.opengis.net/citygml/2.0",
    "gml": "http://www.opengis.net/gml",
    "bldg": "http://www.opengis.net/citygml/building/2.0",
    "brid": "http://www.opengis.net/citygml/bridge/2.0",
    "tran": "http://www.opengis.net/citygml/transportation/2.0",
    "wtr": "http://www.opengis.net/citygml/waterbody/2.0",
    "app": "http://www.opengis.net/citygml/appearance/2.0",
    "xlink": "http://www.w3.org/1999/xlink",
}
Q = lambda p, n: f"{{{NS[p]}}}{n}"  # noqa: E731
GML_ID = Q("gml", "id")

# surface classes
ROOF, WALL, GROUND, OTHER, AUTO = 0, 1, 2, 3, 4
KIND_BLDG, KIND_BRID, KIND_ROAD, KIND_WATER = 0, 1, 2, 3
SURFACE_CLASS = {"RoofSurface": ROOF, "WallSurface": WALL, "GroundSurface": GROUND}

_tf = Transformer.from_crs(6668, 6677, always_xy=True)
_E0, _N0 = _tf.transform(ORIGIN_LATLON[1], ORIGIN_LATLON[0])


def to_local(latlonh: np.ndarray) -> np.ndarray:
    e, n = _tf.transform(latlonh[:, 1], latlonh[:, 0])
    return np.column_stack([np.asarray(e) - _E0, np.asarray(n) - _N0, latlonh[:, 2]])


def read_ring(ring) -> tuple[str | None, np.ndarray]:
    pos = ring.find(Q("gml", "posList"))
    xyz = np.array(pos.text.split(), dtype=np.float64).reshape(-1, 3)
    if len(xyz) > 1 and np.allclose(xyz[0], xyz[-1]):
        xyz = xyz[:-1]
    return ring.get(GML_ID), xyz


def read_polygon(poly):
    rings = []
    ext = poly.find(f"{Q('gml', 'exterior')}/{Q('gml', 'LinearRing')}")
    if ext is None:
        return None
    rings.append(read_ring(ext))
    for r in poly.findall(f"{Q('gml', 'interior')}/{Q('gml', 'LinearRing')}"):
        rings.append(read_ring(r))
    if len(rings[0][1]) < 3:
        return None
    return poly.get(GML_ID), rings


def surface_class(poly, prefix: str) -> int:
    for anc in poly.iterancestors():
        tag = etree.QName(anc).localname
        if tag in SURFACE_CLASS:
            return SURFACE_CLASS[tag]
        if tag.endswith("Surface") and etree.QName(anc).namespace == NS[prefix]:
            return OTHER
        if tag in ("BuildingInstallation", "BridgeConstructionElement", "BridgeInstallation"):
            return OTHER
        if tag in ("Building", "Bridge"):
            break
    return OTHER


def solid_polygons(obj, prefix: str):
    """LOD2 surfaces of a building or bridge; LOD1 block when there is no LOD2."""
    out = []
    for tag in ("lod2MultiSurface", "lod2Geometry"):
        for holder in obj.iter(Q(prefix, tag)):
            for poly in holder.iter(Q("gml", "Polygon")):
                p = read_polygon(poly)
                if p:
                    out.append((surface_class(poly, prefix), *p))
    lod = 2
    if not out:
        lod = 1
        for holder in obj.iter(Q(prefix, "lod1Solid")):
            for poly in holder.iter(Q("gml", "Polygon")):
                p = read_polygon(poly)
                if p:
                    out.append((AUTO, *p))
    return out, lod


def road_polygons(road):
    """Highest LOD present in this road, with the traffic-area function code."""
    for lod in ("lod3MultiSurface", "lod2MultiSurface", "lod1MultiSurface"):
        out = []
        for holder in road.iter(Q("tran", lod)):
            parent = holder.getparent()
            fn = parent.find(Q("tran", "function"))
            code = int(fn.text) if fn is not None and fn.text and fn.text.strip().isdigit() else 0
            if etree.QName(parent).localname == "Road":
                code = 1000
            elif etree.QName(parent).localname == "AuxiliaryTrafficArea":
                code = 10000 + code
            for poly in holder.iter(Q("gml", "Polygon")):
                p = read_polygon(poly)
                if p:
                    out.append((code, *p))
        if out:
            return out
    return []


def triangulate(rings_xyz: list[np.ndarray]):
    """Ear-clip a planar polygon with holes. Returns the vertex array and triangle indices."""
    pts = np.vstack(rings_xyz)
    ext = rings_xyz[0]
    nxt = np.roll(ext, -1, axis=0)
    n = np.array([np.sum((ext[:, 1] - nxt[:, 1]) * (ext[:, 2] + nxt[:, 2])),
                  np.sum((ext[:, 2] - nxt[:, 2]) * (ext[:, 0] + nxt[:, 0])),
                  np.sum((ext[:, 0] - nxt[:, 0]) * (ext[:, 1] + nxt[:, 1]))])  # Newell normal
    ln = np.linalg.norm(n)
    if ln < 1e-9:
        return pts, np.zeros((0, 3), dtype=np.int64), n
    n /= ln
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    p2 = np.column_stack([(pts - pts[0]) @ u, (pts - pts[0]) @ v])
    ends = np.cumsum([len(r) for r in rings_xyz]).astype(np.uint32)
    idx = earcut.triangulate_float64(p2, ends).reshape(-1, 3)
    return pts, idx, n


class Collector:
    def __init__(self):
        self.P, self.UVkey, self.cls, self.kind, self.owner, self.code = [], [], [], [], [], []
        self.poly_ring_ids = []  # per polygon: (first triangle, n triangles, ring ids, ring sizes, poly id)
        self.ntri = 0

    def add(self, pts, idx, n, cls, kind, owner, code, poly_id, ring_ids, ring_sizes):
        if len(idx) == 0:
            return
        if cls == AUTO:
            cls = ROOF if n[2] > 0.5 else GROUND if n[2] < -0.5 else WALL
        self.P.append(pts[idx].astype(np.float32))
        k = len(idx)
        self.cls.append(np.full(k, cls, np.uint8))
        self.kind.append(np.full(k, kind, np.uint8))
        self.owner.append(np.full(k, owner, np.int32))
        self.code.append(np.full(k, code, np.int32))
        self.UVkey.append(idx.astype(np.int32))  # indices into the polygon's concatenated rings
        self.poly_ring_ids.append((self.ntri, k, ring_ids, ring_sizes, poly_id))
        self.ntri += k


def inside(xy_mean) -> bool:
    return EXTENT[0] <= xy_mean[0] <= EXTENT[1] and EXTENT[2] <= xy_mean[1] <= EXTENT[3]


def main():
    col = Collector()
    buildings = []
    ring_tex: dict[str, tuple[str, np.ndarray]] = {}  # ring id -> (image path, uv)
    images: list[str] = []
    image_index: dict[str, int] = {}
    files = sorted(SRC.glob("*_bldg_*.gml")) + sorted(SRC.glob("*_brid_*.gml")) + \
        sorted(SRC.glob("*_tran_*.gml")) + sorted(SRC.glob("*_wtr_*.gml"))
    ground_levels = []
    for path in files:
        ftype = path.name.split("_")[1]
        n_obj = 0
        for _, el in etree.iterparse(str(path), events=("end",),
                                     tag=(Q("core", "cityObjectMember"), Q("app", "appearanceMember"))):
            if el.tag == Q("app", "appearanceMember"):
                for tex in el.iter(Q("app", "ParameterizedTexture")):
                    uri = tex.findtext(Q("app", "imageURI"))
                    full = f"{ftype}/{uri}"
                    for tc in tex.iter(Q("app", "textureCoordinates")):
                        # The appearance block can come before the geometry in the file, so keep
                        # every ring here and pick the ones in use at the end.
                        ring_tex[tc.get("ring", "").lstrip("#")] = (
                            full, np.array(tc.text.split(), dtype=np.float32).reshape(-1, 2))
            else:
                obj = el[0] if len(el) else None
                if obj is not None:
                    name = etree.QName(obj).localname
                    if name in ("Building", "Bridge"):
                        prefix = "bldg" if name == "Building" else "brid"
                        polys, lod = solid_polygons(obj, prefix)
                        if polys:
                            local = [[to_local(r[1]) for r in rings] for _, _, rings in polys]
                            allpts = np.vstack([r for rr in local for r in rr])
                            if inside(allpts[:, :2].mean(0)):
                                base = float(allpts[:, 2].min())
                                if name == "Building":
                                    ground_levels.append(base)
                                    owner = len(buildings)
                                    h = obj.findtext(Q("bldg", "measuredHeight"))
                                    buildings.append({
                                        "id": obj.get(GML_ID), "lod": lod,
                                        "name": obj.findtext(Q("gml", "name")),
                                        "measured_height": float(h) if h else None,
                                        "height": float(allpts[:, 2].max() - base),
                                        "base_elevation": base,
                                        "centre": [float(v) for v in allpts[:, :2].mean(0)],
                                        "storeys": obj.findtext(Q("bldg", "storeysAboveGround")),
                                    })
                                    shift = base
                                    kind = KIND_BLDG
                                else:
                                    owner, shift, kind = -1, None, KIND_BRID  # shifted later by the ground level
                                for (cls, pid, rings), rl in zip(polys, local):
                                    pts, idx, n = triangulate(rl)
                                    if shift is not None:
                                        pts = pts - [0, 0, shift]
                                    rids = [r[0] for r in rings]
                                    col.add(pts, idx, n, cls, kind, owner, 0, pid, rids, [len(r) for r in rl])
                                n_obj += 1
                    elif name == "Road":
                        for code, pid, rings in road_polygons(obj):
                            rl = [to_local(r[1]) for r in rings]
                            if inside(rl[0][:, :2].mean(0)):
                                pts, idx, n = triangulate(rl)
                                if n[2] < 0:
                                    idx = idx[:, ::-1]
                                col.add(pts * [1, 1, 0], idx, n, ROOF, KIND_ROAD, -1, code, pid, [], [])
                                n_obj += 1
                    elif name == "WaterBody":
                        for poly in obj.iter(Q("gml", "Polygon")):
                            p = read_polygon(poly)
                            if p:
                                rl = [to_local(r[1]) for r in p[1]]
                                c = rl[0][:, :2]
                                if c[:, 0].max() > EXTENT[0] and c[:, 0].min() < EXTENT[1] and \
                                        c[:, 1].max() > EXTENT[2] and c[:, 1].min() < EXTENT[3]:
                                    pts, idx, n = triangulate(rl)
                                    if n[2] < 0:
                                        idx = idx[:, ::-1]
                                    col.add(pts * [1, 1, 0], idx, n, ROOF, KIND_WATER, -1, 0, p[0], [], [])
                                    n_obj += 1
            el.clear()
            while el.getprevious() is not None:
                del el.getparent()[0]
        print(f"{path.name}: kept {n_obj} objects, {col.ntri} triangles so far", flush=True)

    P = np.concatenate(col.P)
    cls, kind = np.concatenate(col.cls), np.concatenate(col.kind)
    owner, code = np.concatenate(col.owner), np.concatenate(col.code)
    ground = float(np.median(ground_levels))
    P[kind == KIND_BRID, :, 2] -= ground  # bridges: one common ground level

    # texture coordinates per triangle corner
    UV = np.zeros((len(P), 3, 2), np.float32)
    tex = np.full(len(P), -1, np.int32)
    n_textured = 0
    for (first, k, rids, sizes, _pid), idx in zip(col.poly_ring_ids, col.UVkey):
        if not rids or any(r not in ring_tex for r in rids):
            continue
        full = ring_tex[rids[0]][0]
        if full not in image_index:
            image_index[full] = len(images)
            images.append(full)
        img = image_index[full]
        parts = []
        ok = True
        for r, size in zip(rids, sizes):
            uv = ring_tex[r][1]
            if len(uv) == size + 1:
                uv = uv[:-1]
            if len(uv) != size:
                ok = False
                break
            parts.append(uv)
        if not ok:
            continue
        uv_all = np.vstack(parts)
        UV[first:first + k] = uv_all[idx]
        tex[first:first + k] = img
        n_textured += k

    used = sorted(set(tex[tex >= 0].tolist()))
    np.savez_compressed(HERE / "data" / "city_raw.npz", P=P, UV=UV, tex=tex, cls=cls, kind=kind,
                        owner=owner, code=code, images=np.array(images), ground_elevation=ground,
                        extent=np.array(EXTENT), origin_latlon=np.array(ORIGIN_LATLON))
    (HERE / "data" / "buildings.json").write_text(json.dumps(buildings, ensure_ascii=False, indent=1))
    (HERE / "data" / "texture_urls.txt").write_text(
        "".join(f"{ASSET_BASE}/{images[i]}\n" for i in used))
    hs = np.array([b["height"] for b in buildings])
    print(f"buildings {len(buildings)} (LOD2 {sum(b['lod'] == 2 for b in buildings)}), "
          f"tallest {hs.max():.1f} m, over 100 m: {(hs > 100).sum()}")
    print(f"triangles {len(P)}: building {np.sum(kind == KIND_BLDG)}, bridge {np.sum(kind == KIND_BRID)}, "
          f"road {np.sum(kind == KIND_ROAD)}, water {np.sum(kind == KIND_WATER)}; textured {n_textured}")
    print(f"textures used {len(used)}; median ground elevation {ground:.2f} m, "
          f"spread p5-p95 {np.percentile(ground_levels, 5):.2f}..{np.percentile(ground_levels, 95):.2f} m")
    uvt = UV[tex >= 0]
    print(f"uv range {uvt.min():.3f}..{uvt.max():.3f}, outside [0,1]: {np.mean((uvt < -1e-3) | (uvt > 1 + 1e-3)):.4f}")


if __name__ == "__main__":
    sys.exit(main())
