"""STEP -> tetrahedral mesh, with each boundary condition's faces found by coordinates.

A face is chosen the way SolidCraft picks one: by a world point (mm) that lies on it.
The point is matched against the *meshed* faces (triangles), so trimmed faces and
holes are respected; a point that is not on a face, or sits on an edge between two
faces, is refused with the candidates listed.

Selectors (the 'faces' value of a boundary condition):
    {"point": [x, y, z]}                 the face under this point
    {"points": [[x, y, z], ...]}         several faces
    {"box": [[x0, y0, z0], [x1, y1, z1]]} every face lying wholly inside the box
    {"rest": true}                       every face no other condition uses
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from simlib import SpecError, resolve_file


def _closest_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance from point p to each triangle (a[i], b[i], c[i]). Ericson, vectorised."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v, w = vb / denom, vc / denom
        q = a + ab * v[:, None] + ac * w[:, None]  # interior
        m = (d1 <= 0) & (d2 <= 0)
        q[m] = a[m]
        m = (d3 >= 0) & (d4 <= d3)
        q[m] = b[m]
        m = (d6 >= 0) & (d5 <= d6)
        q[m] = c[m]
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        q[m] = a[m] + ab[m] * (d1[m] / (d1[m] - d3[m]))[:, None]
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        q[m] = a[m] + ac[m] * (d2[m] / (d2[m] - d6[m]))[:, None]
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t = (d4[m] - d3[m]) / ((d4[m] - d3[m]) + (d5[m] - d6[m]))
        q[m] = b[m] + (c[m] - b[m]) * t[:, None]
    return np.linalg.norm(q - p, axis=1)


def build_mesh(spec: dict, spec_dir: Path, out: Path, size_scale: float = 1.0) -> dict:
    """Mesh spec['geometry']['file'] and resolve the faces of spec['bcs'].

    Writes mesh.msh (for viewing) and mesh.npz (what the solver reads), returns a summary.
    """
    import gmsh

    geo = spec.get("geometry") or {}
    if "file" not in geo:
        raise SpecError("spec.geometry.file (a .step file) is required for the fem backend")
    step = resolve_file(spec_dir, geo["file"])
    mesh_opt = spec.get("mesh") or {}
    bcs = spec.get("bcs") or []

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(spec["name"])
        gmsh.model.occ.importShapes(str(step))
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        if not vols:
            raise SpecError(f"{step.name} holds no solid body (surfaces only?)")
        warnings = []
        if len(vols) > 1:
            # Make touching bodies share nodes: they act as one bonded part.
            gmsh.model.occ.fragment(vols, [])
            gmsh.model.occ.synchronize()
            vols = gmsh.model.getEntities(3)
            warnings.append(
                f"{len(vols)} bodies meshed as one bonded part with a single material"
            )
        cad_volume = sum(gmsh.model.occ.getMass(3, t) for _, t in vols)
        expected = geo.get("expected_volume_mm3")
        if expected and abs(cad_volume - expected) / expected > 5e-3:
            raise SpecError(
                f"STEP volume {cad_volume:.6g} mm3 differs from expected_volume_mm3 {expected:.6g}: "
                "the export is stale or the wrong bodies were exported"
            )
        x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(-1, -1)
        dims = np.array([x1 - x0, y1 - y0, z1 - z0])
        diag = float(np.linalg.norm(dims))

        size = mesh_opt.get("size_mm")
        if size is None:
            # A default that gives a few elements through the thinnest direction
            # without exploding on long thin parts.
            # Quadratic elements need only about two through a wall; curved faces are
            # refined separately by elements_per_circle.
            size = float(np.clip(dims.min() / 2.0, diag / 100.0, diag / 15.0))
        size = float(size) * size_scale
        if size > 3.0 * dims.min():
            warnings.append(
                f"要素寸法 {size:.3g} mm が最も薄い方向の寸法 {dims.min():.3g} mm の 3 倍を超えています。"
                "薄板や細い線材はソリッド要素に向かず、つぶれた要素で精度が落ちます。mesh.size_mm を"
                "厚さ程度まで下げるか(要素数は急増します)、梁・板の公式で評価してください"
            )
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_opt.get("min_size_mm", size / 20)))
        # size_scale < 1 is the convergence pass: refine curved faces by the same factor,
        # otherwise the error at a hole edge would not change and would look converged.
        per_circle = int(round(float(mesh_opt.get("elements_per_circle", 32)) / size_scale))
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", per_circle)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        # The Delaunay mesher now and then leaves a flat (zero-quality) element where a
        # fine curved face meets coarse elements; the Netgen pass removes them.
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
        gmsh.model.mesh.generate(3)

        tags, coords, _ = gmsh.model.mesh.getNodes()
        pts = coords.reshape(-1, 3)
        index = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
        index[tags.astype(np.int64)] = np.arange(len(tags))

        _, tet_nodes = gmsh.model.mesh.getElementsByType(4)
        tets = index[tet_nodes.astype(np.int64)].reshape(-1, 4)
        if len(tets) == 0:
            raise SpecError("meshing produced no tetrahedra; try a smaller mesh.size_mm")

        if len(vols) > 1:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components

            i = np.repeat(tets[:, 0], 3)
            j = tets[:, 1:].ravel()
            n_parts, _ = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(len(pts), len(pts))), directed=False)
            if n_parts > 1:
                raise SpecError(
                    f"the STEP holds {len(vols)} bodies that form {n_parts} separate pieces: bodies that do not "
                    "touch cannot carry load to each other. Export only the bodies to analyse "
                    "(export {bodies: [...]}) or model the part that connects them"
                )

        # Outer faces only: a face shared by two bodies lies inside the part, where a
        # load or a cooling condition has no meaning.
        surf_tris: dict[int, np.ndarray] = {}
        for _, s in gmsh.model.getEntities(2):
            if len(gmsh.model.getAdjacencies(2, s)[0]) != 1:
                continue
            _, n = gmsh.model.mesh.getElementsByType(2, s)
            if len(n):
                surf_tris[s] = index[n.astype(np.int64)].reshape(-1, 3)

        tol = max(0.15 * size, 1e-6 * diag)

        def describe(s):
            c = gmsh.model.occ.getCenterOfMass(2, s)
            return f"face {s} (centre [{c[0]:.3g}, {c[1]:.3g}, {c[2]:.3g}] mm, area {gmsh.model.occ.getMass(2, s):.4g} mm2)"

        def face_at(point) -> int:
            p = np.asarray(point, dtype=float)
            if p.shape != (3,):
                raise SpecError(f"a face point must be [x, y, z] in mm, got {point}")
            dist = {
                s: float(_closest_dist(p, pts[t[:, 0]], pts[t[:, 1]], pts[t[:, 2]]).min())
                for s, t in surf_tris.items()
            }
            ranked = sorted(dist.items(), key=lambda kv: kv[1])
            # On a face the distance is ~0 (a little more on a curved face, from faceting).
            # A second face counts as a rival only if it is about as close: that is a point
            # on a shared edge. A parallel face a wall thickness away is not a rival, even
            # when the wall is thinner than the mesh size.
            d0 = ranked[0][1]
            rival = max(3.0 * d0, 1e-6 * diag)
            near = [(s, d) for s, d in ranked if d <= tol and (d <= rival or s == ranked[0][0])]

            if not near:
                s, d = ranked[0]
                raise SpecError(
                    f"point {p.tolist()} mm is not on any face; nearest is {describe(s)} at {d:.3g} mm. "
                    "Take a face 'point' from SolidCraft body_topology."
                )
            if len(near) > 1:
                raise SpecError(
                    f"point {p.tolist()} mm lies on the edge between "
                    + " and ".join(describe(s) for s, _ in near[:3])
                    + "; move it into the middle of the face you mean"
                )
            return near[0][0]

        resolved: list[list[int]] = [[] for _ in bcs]
        used: set[int] = set()
        rest_idx = []
        for i, bc in enumerate(bcs):
            sel = bc.get("faces")
            if sel is None:
                raise SpecError(f"bcs[{i}] ({bc.get('type')}) has no 'faces' selector")
            if sel.get("rest"):
                rest_idx.append(i)
                continue
            if "point" in sel:
                found = [face_at(sel["point"])]
            elif "points" in sel:
                found = sorted({face_at(p) for p in sel["points"]})
            elif "box" in sel:
                (a, b) = sel["box"]
                # Decide by the mesh nodes of each face. The CAD kernel's own bounding box
                # of a curved face (a tilted hole, say) is larger than the face, so a box
                # drawn exactly round it would find nothing.
                e = 1e-6 * diag
                lo, hi = np.minimum(a, b) - e, np.maximum(a, b) + e
                found, partly = [], []
                for s_, tri in surf_tris.items():
                    inside = ((pts[tri] >= lo) & (pts[tri] <= hi)).all(axis=2)
                    if inside.all():
                        found.append(s_)
                    elif inside.any():
                        partly.append(s_)
                if not found:
                    hint = ""
                    if partly:
                        hint = "; faces partly inside it: " + ", ".join(describe(s_) for s_ in partly[:4])
                    raise SpecError(f"bcs[{i}]: no face lies wholly inside box {sel['box']}{hint}")
            else:
                raise SpecError(f"bcs[{i}]: faces must have point, points, box or rest")
            resolved[i] = found
            used.update(found)
        for i in rest_idx:
            resolved[i] = sorted(set(surf_tris) - used)
            if not resolved[i]:
                raise SpecError(f"bcs[{i}]: 'rest' is empty, every face is already used")

        # The solid's outer surface only: after a fragment, internal faces are shared.
        qual = gmsh.model.mesh.getElementQualities(
            gmsh.model.mesh.getElementsByType(4)[0].tolist(), "minSICN"
        )

        gmsh.model.addPhysicalGroup(3, [t for _, t in vols], name="body")
        face_report = []
        npz = {"points_mm": pts, "tets": tets}
        for i, faces in enumerate(resolved):
            gmsh.model.addPhysicalGroup(2, faces, name=f"bc{i}")
            tris = np.vstack([surf_tris[s] for s in faces])
            npz[f"bc{i}"] = tris
            face_report.append(
                {
                    "bc": i,
                    "type": bcs[i].get("type"),
                    "faces": faces,
                    "area_mm2": float(sum(gmsh.model.occ.getMass(2, s) for s in faces)),
                    "centres_mm": [list(map(float, gmsh.model.occ.getCenterOfMass(2, s))) for s in faces],
                }
            )
        gmsh.write(str(out / "mesh.msh"))
        np.savez_compressed(out / "mesh.npz", **npz)

        # Volume of the mesh, to catch a mesh that lost part of the body.
        p = pts
        v = np.abs(
            np.einsum(
                "ij,ij->i",
                p[tets[:, 1]] - p[tets[:, 0]],
                np.cross(p[tets[:, 2]] - p[tets[:, 0]], p[tets[:, 3]] - p[tets[:, 0]]),
            )
        ).sum() / 6.0
        if abs(v - cad_volume) / cad_volume > 0.02:
            warnings.append(
                f"mesh volume {v:.6g} mm3 is {100 * (v - cad_volume) / cad_volume:+.2f} % off the CAD "
                "volume; curved faces need a smaller mesh.size_mm"
            )
        return {
            "step": step.name,
            "size_mm": size,
            "elements_per_circle": per_circle,
            "nodes": int(len(pts)),
            "tets": int(len(tets)),
            "bodies": len(vols),
            "cad_volume_mm3": float(cad_volume),
            "mesh_volume_mm3": float(v),
            "bbox_mm": [[x0, y0, z0], [x1, y1, z1]],
            "quality_min": float(np.min(qual)),
            "quality_mean": float(np.mean(qual)),
            "faces": face_report,
            "warnings": warnings,
        }
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    import json
    import sys

    from simlib import load_spec, out_dir

    spec, d = load_spec(sys.argv[1])
    try:
        print(json.dumps(build_mesh(spec, d, out_dir(d)), indent=2))
    except SpecError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(2)
