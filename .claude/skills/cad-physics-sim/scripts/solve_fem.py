"""Fixed, tested finite-element solvers driven by the spec (no generated solver code).

Analyses (spec['analysis']):
    static   linear elasticity, small strain. BCs: fixed, displacement, force, pressure; gravity.
    modal    natural frequencies and mode shapes. BCs: fixed, displacement (as zero).
    thermal  steady heat conduction. BCs: temperature, heat_flux, heat_power, convection; heat_source.

Quadratic tetrahedra (P2) throughout: linear tets are far too stiff in bending.
Everything here is SI; the mesh arrives in mm and is converted once on load.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh, spsolve

from simlib import MM, SpecError, need

STATIC_BCS = {"fixed", "displacement", "force", "pressure"}
MODAL_BCS = {"fixed", "displacement"}
THERMAL_BCS = {"temperature", "heat_flux", "heat_power", "convection"}


def load_mesh_si(out: Path, n_bcs: int):
    from skfem import MeshTet

    data = np.load(out / "mesh.npz")
    pts = data["points_mm"] * MM
    mesh = MeshTet(np.ascontiguousarray(pts.T), np.ascontiguousarray(data["tets"].T))
    n = mesh.p.shape[1]
    if n > 2_000_000:
        raise SpecError("mesh too large for this solver; raise mesh.size_mm")
    f = np.sort(mesh.facets, axis=0).astype(np.int64)
    keys = (f[0] * n + f[1]) * n + f[2]
    order = np.argsort(keys)
    facets = []
    for i in range(n_bcs):
        t = np.sort(data[f"bc{i}"], axis=1).astype(np.int64)
        k = (t[:, 0] * n + t[:, 1]) * n + t[:, 2]
        pos = np.searchsorted(keys[order], k)
        if (pos >= len(keys)).any() or (keys[order][pos] != k).any():
            raise SpecError(f"internal: faces of bcs[{i}] do not match the mesh")
        facets.append(order[pos])
    return mesh, facets


def _solve_spd(K, f, x, D, near_nullspace=None):
    """Solve the constrained symmetric positive-definite system.

    Small systems go to the direct solver. Large ones use conjugate gradients with an
    algebraic-multigrid preconditioner, which is several times faster and needs far
    less memory; the answer is checked by its residual and falls back to direct.
    """
    from skfem import condense

    Kc, fc, xfull, I = condense(K, f, x=x, D=D)
    Kc = Kc.tocsr()
    if Kc.shape[0] < 40_000:
        u = spsolve(Kc.tocsc(), fc)
    else:
        import pyamg
        from scipy.sparse.linalg import cg

        B = None if near_nullspace is None else near_nullspace[I]
        ml = pyamg.smoothed_aggregation_solver(Kc, B=B, max_coarse=500)
        u, info = cg(Kc, fc, rtol=1e-10, M=ml.aspreconditioner(), maxiter=1000)
        res = np.linalg.norm(Kc @ u - fc) / max(np.linalg.norm(fc), 1e-300)
        if info != 0 or res > 1e-8:
            u = spsolve(Kc.tocsc(), fc)
    out = xfull.copy()
    out[I] = u
    return out


def _rigid_modes(basis):
    """The six rigid-body motions at every dof: what multigrid needs to know for elasticity."""
    comp = np.zeros(basis.N, dtype=int)
    for c in range(3):
        comp[np.concatenate([basis.nodal_dofs[c], basis.edge_dofs[c]])] = c
    X, Y, Z = basis.doflocs
    B = np.zeros((basis.N, 6))
    for c in range(3):
        B[comp == c, c] = 1.0
    m0, m1, m2 = comp == 0, comp == 1, comp == 2
    B[m1, 3], B[m2, 3] = -Z[m1], Y[m2]
    B[m0, 4], B[m2, 4] = Z[m0], -X[m2]
    B[m0, 5], B[m1, 5] = -Y[m0], X[m1]
    return B


def _area(mesh, elem, facets):
    from skfem import FacetBasis, Functional

    fb = FacetBasis(mesh, elem, facets=facets)
    return fb, float(Functional(lambda w: 1.0 + 0.0 * w.x[0]).assemble(fb))


def _check_types(bcs, allowed, analysis):
    for i, bc in enumerate(bcs):
        if bc.get("type") not in allowed:
            raise SpecError(
                f"bcs[{i}].type '{bc.get('type')}' is not valid for analysis '{analysis}'; "
                f"use one of {sorted(allowed)}"
            )


def _vec3(v, what):
    a = np.array(v, dtype=float)
    if a.shape != (3,):
        raise SpecError(f"{what} must be [x, y, z]")
    return a


def _elastic_setup(spec, mesh, facets, mat):
    """Stiffness, basis and the constrained dofs with their prescribed values."""
    from skfem import Basis, ElementTetP2, ElementVector
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    E, nu = need(mat, "E", "nu")
    elem = ElementVector(ElementTetP2())
    basis = Basis(mesh, elem, intorder=4)
    lam, mu = lame_parameters(E, nu)
    K = linear_elasticity(lam, mu).assemble(basis)
    x = np.zeros(basis.N)
    D = []
    for bc, fac in zip(spec.get("bcs", []), facets):
        if bc["type"] == "fixed":
            value = [0.0, 0.0, 0.0]
        elif bc["type"] == "displacement":
            value = bc.get("value", [0.0, 0.0, 0.0])
            if len(value) != 3:
                raise SpecError("displacement value must be [ux, uy, uz]; null leaves a direction free")
        else:
            continue
        dofs = basis.get_dofs(fac)
        for c, val in enumerate(value):
            if val is None:
                continue
            idx = np.concatenate([dofs.nodal[f"u^{c + 1}"], dofs.edge[f"u^{c + 1}"]])
            x[idx] = float(val)
            D.append(idx)
    D = np.unique(np.concatenate(D)) if D else np.array([], dtype=np.int64)
    return elem, basis, K, x, D, (lam, mu)


def _component_dofs(basis):
    return [np.concatenate([basis.nodal_dofs[c], basis.edge_dofs[c]]) for c in range(3)]


def solve_static(spec, mesh, facets, mat) -> tuple[dict, dict]:
    from skfem import FacetBasis, LinearForm
    from skfem.helpers import dot

    _check_types(spec.get("bcs", []), STATIC_BCS, "static")
    elem, basis, K, x, D, (lam, mu) = _elastic_setup(spec, mesh, facets, mat)
    if len(D) == 0:
        raise SpecError("static analysis needs at least one 'fixed' or 'displacement' condition")
    comp = _component_dofs(basis)
    for c, name in enumerate("xyz"):
        if len(np.intersect1d(D, comp[c])) == 0:
            raise SpecError(
                f"nothing restrains the part in {name}: it would slide freely. "
                "Add a displacement condition with that component set to 0"
            )

    f = np.zeros(basis.N)
    loads = []
    g = spec.get("gravity")
    if g is not None:
        (rho,) = need(mat, "rho")
        gv = _vec3(g, "gravity")
        f += LinearForm(lambda v, w: rho * (gv[0] * v[0] + gv[1] * v[1] + gv[2] * v[2])).assemble(basis)
        loads.append({"type": "gravity", "value": gv.tolist()})
    for i, (bc, fac) in enumerate(zip(spec.get("bcs", []), facets)):
        if bc["type"] == "force":
            F = _vec3(bc["value"], f"bcs[{i}].value (total force, N)")
            fb, area = _area(mesh, elem, fac)
            t = F / area
            f += LinearForm(lambda v, w: t[0] * v[0] + t[1] * v[1] + t[2] * v[2]).assemble(fb)
            loads.append({"bc": i, "type": "force", "total_N": F.tolist(), "area_m2": area})
        elif bc["type"] == "pressure":
            p = float(bc["value"])
            fb = FacetBasis(mesh, elem, facets=fac)
            f += LinearForm(lambda v, w: -p * dot(w.n, v)).assemble(fb)
            loads.append({"bc": i, "type": "pressure", "Pa": p})
    if not loads and not np.any(x[D]):
        raise SpecError("no load: add a force, a pressure, gravity or a non-zero displacement")

    u = _solve_spd(K, f, x, D, _rigid_modes(basis))

    r = K @ u - f
    reaction = np.array([r[np.intersect1d(D, comp[c])].sum() for c in range(3)])
    applied = np.array([f[comp[c]].sum() for c in range(3)])
    # Reactions must cancel the applied load. With displacement loading only there is
    # no applied load and the reactions cancel each other, so measure against their size.
    react_size = float(np.abs(r[D]).sum())
    scale = np.linalg.norm(applied)
    if scale <= 1e-9 * react_size:
        scale = react_size
    equilibrium = float(np.linalg.norm(reaction + applied) / max(scale, 1e-300))

    disp = u[basis.nodal_dofs]  # (3, nverts)
    mag = np.linalg.norm(disp, axis=0)
    imax = int(mag.argmax())

    gu = basis.interpolate(u).grad  # (3, 3, nel, nqp)
    eps = 0.5 * (gu + gu.transpose(1, 0, 2, 3))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    sig = 2 * mu * eps
    for c in range(3):
        sig[c, c] += lam * tr
    vm_q = np.sqrt(
        0.5 * ((sig[0, 0] - sig[1, 1]) ** 2 + (sig[1, 1] - sig[2, 2]) ** 2 + (sig[2, 2] - sig[0, 0]) ** 2)
        + 3 * (sig[0, 1] ** 2 + sig[1, 2] ** 2 + sig[0, 2] ** 2)
    )
    # Stress varies linearly inside a quadratic element. The element mean hides the
    # surface peak (bending, hole edges), so judge by the highest sampled point of each
    # element and keep the mean only for the picture.
    vm_mean = vm_q.mean(axis=1)
    vm = vm_q.max(axis=1)
    ipk = int(vm.argmax())
    # "99 % of the material is below this": weight by element volume, otherwise the
    # small elements crowded around a hole dominate the percentile.
    order = np.argsort(vm)
    cum = np.cumsum(_element_volumes(mesh)[order])
    p99 = float(vm[order][np.searchsorted(cum, 0.99 * cum[-1])])

    res = {
        "analysis": "static",
        "dofs": int(basis.N),
        "max_displacement": float(mag.max()),
        "max_displacement_at_mm": (mesh.p[:, imax] / MM).tolist(),
        "max_displacement_vector": disp[:, imax].tolist(),
        "max_von_mises": float(vm.max()),
        "max_von_mises_at_mm": (basis.global_coordinates().value[:, ipk, int(vm_q[ipk].argmax())] / MM).tolist(),
        "p99_von_mises": p99,
        "strain_energy": float(0.5 * u @ (K @ u)),
        "applied_force": applied.tolist(),
        "reaction_force": reaction.tolist(),
        "equilibrium_error": equilibrium,
        "loads": loads,
    }
    if mat.get("yield"):
        res["yield_strength"] = float(mat["yield"])
        res["safety_factor_p99"] = float(mat["yield"] / res["p99_von_mises"])
        res["safety_factor_peak"] = float(mat["yield"] / res["max_von_mises"])
    fields = {"displacement": disp.T.copy(), "von_mises": vm, "von_mises_mean": vm_mean}
    return res, fields


def solve_modal(spec, mesh, facets, mat) -> tuple[dict, dict]:
    from skfem import BilinearForm
    from skfem.helpers import dot

    _check_types(spec.get("bcs", []), MODAL_BCS, "modal")
    (rho,) = need(mat, "rho")
    elem, basis, K, x, D, _ = _elastic_setup(spec, mesh, facets, mat)
    M = BilinearForm(lambda u, v, w: rho * dot(u, v)).assemble(basis)
    n_modes = int((spec.get("modal") or {}).get("modes", 6))
    free = len(D) == 0
    I = basis.complement_dofs(D) if not free else np.arange(basis.N)
    Kf, Mf = K[I][:, I].tocsc(), M[I][:, I].tocsc()
    # Up to six rigid-body modes can remain whenever the supports do not hold the part
    # in every direction (none at all, or a roller), so always ask for six extra.
    k = min(n_modes + 6, Kf.shape[0] - 2)
    # Shift just below zero so an unrestrained part (singular K) still factorises.
    sigma = -1e-6 * Kf.diagonal().mean() / Mf.diagonal().mean()
    vals, vecs = eigsh(Kf, k=k, M=Mf, sigma=sigma, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    freqs = np.sqrt(np.clip(vals, 0, None)) / (2 * np.pi)
    # Rigid-body modes come out near zero; drop them by the gap to the elastic modes.
    rigid = int((freqs < 1e-3 * freqs[-1]).sum())
    if rigid > 6:
        raise SpecError(
            f"{rigid} near-zero modes: the mesh is in pieces or the model is a mechanism, "
            "not one elastic part"
        )
    freqs, vecs = freqs[rigid:], vecs[:, rigid:]
    freqs, vecs = freqs[:n_modes], vecs[:, :n_modes]
    fields = {}
    for m in range(len(freqs)):
        full = np.zeros(basis.N)
        full[I] = vecs[:, m]
        shape = full[basis.nodal_dofs].T
        fields[f"mode{m + 1}"] = shape / np.abs(shape).max()
    res = {
        "analysis": "modal",
        "dofs": int(basis.N),
        "frequencies_hz": freqs.tolist(),
        "first_frequency": float(freqs[0]),
        "unrestrained": free,
        "rigid_body_modes_dropped": rigid,
        "under_restrained": bool(rigid and not free),
        "mass": float(rho * _volume(mesh)),
    }
    for m, fq in enumerate(freqs[:6]):
        res[f"frequency_{m + 1}"] = float(fq)
    return res, fields


def _element_volumes(mesh) -> np.ndarray:
    p, t = mesh.p, mesh.t
    a, b, c, d = p[:, t[0]], p[:, t[1]], p[:, t[2]], p[:, t[3]]
    return np.abs(np.einsum("ij,ij->j", b - a, np.cross(c - a, d - a, axis=0))) / 6.0


def _volume(mesh) -> float:
    return float(_element_volumes(mesh).sum())


def solve_thermal(spec, mesh, facets, mat) -> tuple[dict, dict]:
    from skfem import Basis, BilinearForm, ElementTetP2, FacetBasis, Functional, LinearForm
    from skfem.helpers import dot, grad

    _check_types(spec.get("bcs", []), THERMAL_BCS, "thermal")
    (k,) = need(mat, "k")
    elem = ElementTetP2()
    basis = Basis(mesh, elem, intorder=4)
    K = BilinearForm(lambda u, v, w: k * dot(grad(u), grad(v))).assemble(basis)
    f = np.zeros(basis.N)
    x = np.zeros(basis.N)
    D = []
    anchors = 0
    flows = []
    Q = spec.get("heat_source")
    if Q is not None:
        Q = float(Q)
        f += LinearForm(lambda v, w: Q * v).assemble(basis)
        flows.append({"type": "heat_source", "W_per_m3": Q, "heat_in_W": Q * _volume(mesh)})
    conv = []
    for i, (bc, fac) in enumerate(zip(spec.get("bcs", []), facets)):
        t = bc["type"]
        if t == "temperature":
            idx = basis.get_dofs(fac).all()
            x[idx] = float(bc["value"])
            D.append(idx)
            anchors += 1
        elif t in ("heat_flux", "heat_power"):
            fb, area = _area(mesh, elem, fac)
            q = float(bc["value"]) if t == "heat_flux" else float(bc["value"]) / area
            f += LinearForm(lambda v, w: q * v).assemble(fb)
            flows.append({"bc": i, "type": t, "heat_in_W": q * area, "area_m2": area})
        elif t == "convection":
            h, Tinf = float(bc["h"]), float(bc["T_inf"])
            fb = FacetBasis(mesh, elem, facets=fac)
            K = K + BilinearForm(lambda u, v, w: h * u * v).assemble(fb)
            f += LinearForm(lambda v, w: h * Tinf * v).assemble(fb)
            conv.append((i, fb, h, Tinf))
            anchors += 1
    if anchors == 0:
        raise SpecError(
            "steady thermal analysis needs a 'temperature' or 'convection' condition; "
            "with heat input only, the temperature rises without limit"
        )
    D = np.unique(np.concatenate(D)) if D else np.array([], dtype=np.int64)
    T = _solve_spd(K, f, x, D)

    # Heat entering through each kind of boundary; they must sum to zero at steady state.
    r = K @ T - f
    for i, (bc, fac) in enumerate(zip(spec.get("bcs", []), facets)):
        if bc["type"] == "temperature":
            idx = basis.get_dofs(fac).all()
            flows.append({"bc": i, "type": "temperature", "heat_in_W": float(r[idx].sum())})
    for i, fb, h, Tinf in conv:
        Tq = fb.interpolate(T)
        out_w = float(Functional(lambda w: h * (w["T"] - Tinf)).assemble(fb, T=Tq))
        flows.append({"bc": i, "type": "convection", "heat_in_W": -out_w})
    total_in = sum(max(fl["heat_in_W"], 0) for fl in flows)
    net = sum(fl["heat_in_W"] for fl in flows)
    Tn = T[basis.nodal_dofs[0]]
    res = {
        "analysis": "thermal",
        "dofs": int(basis.N),
        "max_temperature": float(Tn.max()),
        "min_temperature": float(Tn.min()),
        "max_temperature_at_mm": (mesh.p[:, int(Tn.argmax())] / MM).tolist(),
        "heat_through": float(total_in),
        "temperature_span": float(Tn.max() - Tn.min()),
        "heat_balance_error": float(abs(net) / total_in) if total_in > 0 else 0.0,
        "heat_flows": flows,
    }
    return res, {"temperature": Tn}


SOLVERS = {"static": solve_static, "modal": solve_modal, "thermal": solve_thermal}


def solve_fem(spec: dict, out: Path, mat: dict) -> dict:
    analysis = spec.get("analysis")
    if analysis not in SOLVERS:
        raise SpecError(f"spec.analysis must be one of {sorted(SOLVERS)}")
    mesh, facets = load_mesh_si(out, len(spec.get("bcs", [])))
    res, fields = SOLVERS[analysis](spec, mesh, facets, mat)
    np.savez_compressed(out / "fields.npz", points=mesh.p.T, tets=mesh.t.T, **fields)

    import meshio

    point_data = {k: v for k, v in fields.items() if len(v) == mesh.p.shape[1]}
    cell_data = {k: [v] for k, v in fields.items() if len(v) == mesh.t.shape[1] and k not in point_data}
    meshio.write(
        out / "fields.vtu",
        meshio.Mesh(mesh.p.T, [("tetra", mesh.t.T)], point_data=point_data, cell_data=cell_data),
    )
    return res
