"""Rigid-body dynamics of a SolidCraft assembly (URDF export) in MuJoCo.

The assembly keeps the pose it has in CAD: what you model at z = 500 mm starts 0.5 m
above the ground plane. SolidCraft's URDF welds every part that has no joint to the
base, so the parts that should fall or fly are named in spec['free_bodies'] and get a
free joint here. Jointed parts (hinges, sliders) keep their URDF joints.

Units: SI throughout (URDF is already metres/kilograms/radians). Angles may also be
given in degrees with the *_deg keys, because SolidCraft shows degrees.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from simlib import SpecError, resolve_file

HINGE, SLIDE = 3, 2  # mjtJoint values, as plain ints for comparing with model arrays

PALETTE = [
    [0.27, 0.51, 0.71, 1], [0.90, 0.49, 0.13, 1], [0.35, 0.65, 0.35, 1],
    [0.75, 0.30, 0.30, 1], [0.55, 0.45, 0.70, 1], [0.60, 0.60, 0.60, 1],
]


def _load_model(spec: dict, spec_dir: Path):
    import mujoco

    model_opt = spec.get("model") or {}
    if "file" not in model_opt:
        raise SpecError("spec.model.file (a .urdf exported by SolidCraft) is required for the rigid backend")
    urdf = resolve_file(spec_dir, model_opt["file"])
    root = ET.parse(urdf).getroot()
    links = {l.get("name") for l in root.findall("link")}
    children = {j.find("child").get("link") for j in root.findall("joint")}
    base = next((l.get("name") for l in root.findall("link") if l.get("name") not in children), None)
    free = list(spec.get("free_bodies") or [])
    for name in free:
        if name not in links:
            raise SpecError(f"free_bodies: no link '{name}' in {urdf.name}; links are {sorted(links)}")
        joints = [j for j in root.findall("joint") if j.find("child").get("link") == name]
        if not joints:
            raise SpecError(f"free_bodies: link '{name}' is the root link and cannot be freed")
        j = joints[0]
        if j.get("type") != "fixed":
            raise SpecError(
                f"free_bodies: '{name}' is held by the {j.get('type')} joint '{j.get('name')}'; "
                "a jointed part moves on its joint, do not list it here"
            )
        if j.find("parent").get("link") != base:
            raise SpecError(f"free_bodies: '{name}' is nested inside another part; only top-level parts can be freed")
        j.set("type", "floating")
    mj = ET.SubElement(root, "mujoco")
    ET.SubElement(mj, "compiler", meshdir=str(urdf.parent), fusestatic="true", discardvisual="true",
                  balanceinertia="true")
    try:
        ms = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    except Exception as e:  # noqa: BLE001
        raise SpecError(f"MuJoCo could not read {urdf.name}: {e}") from e

    # The URDF's visual geoms are already dropped at parse time; turn the flag off so
    # the compiler keeps the floor and sky textures added below.
    ms.compiler.discardvisual = False

    contact = spec.get("contact") or {}
    friction = float(contact.get("friction", 0.6))
    dt = float((spec.get("time") or {}).get("dt", 0.001))
    # MuJoCo's default contact (time constant 20 ms) lets a hand-sized part sink
    # centimetres on impact. Use the stiffest setting the time step allows.
    solref = contact.get("solref", [max(2 * dt, 0.002), 1.0])
    colour = 0
    for body in ms.bodies:
        if not body.geoms:
            continue
        for g in body.geoms:
            g.rgba = PALETTE[colour % len(PALETTE)]
            g.friction = [friction, 0.005, 0.0001]
            g.solref = solref
        colour += 1

    ground = spec.get("ground", {})
    if ground is True:
        ground = {}
    if ground is not False and ground is not None:
        if not isinstance(ground, dict):
            raise SpecError("spec.ground must be an object such as {\"z_mm\": 0, \"friction\": 0.6}, true or false")
        z = float((ground or {}).get("z_mm", 0.0)) * 1e-3
        ms.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                       rgb1=[0.86, 0.87, 0.88], rgb2=[0.78, 0.79, 0.80], width=256, height=256)
        mat = ms.add_material(name="grid", texrepeat=[10, 10], texuniform=True, reflectance=0.0)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        ms.worldbody.add_geom(
            name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, z],
            material="grid", friction=[float((ground or {}).get("friction", friction)), 0.005, 0.0001],
            solref=solref,
        )

    damping = spec.get("joint_damping")
    joint_names = set()
    for body in ms.bodies:
        for j in body.joints:
            joint_names.add(j.name)
            # Joint stops get the same stiffness as contacts. MuJoCo's default stop is soft
            # enough for an actuator to push a light link ten degrees past its range.
            j.solref_limit = solref
            if damping is not None and j.type != mujoco.mjtJoint.mjJNT_FREE:
                j.damping = [float(damping), 0.0, 0.0]  # linear term; MuJoCo 4 takes polynomial coefficients

    drives = []
    for i, act in enumerate(spec.get("actuators") or []):
        jn = act.get("joint")
        if jn not in joint_names:
            raise SpecError(f"actuators[{i}]: no joint '{jn}'; joints are {sorted(joint_names)}")
        a = ms.add_actuator(name=f"act_{jn}", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        kind = act.get("type", "position")
        if kind == "position":
            a.set_to_position(kp=float(act.get("kp", 50.0)), kv=float(act.get("kv", 5.0)))
        elif kind == "velocity":
            a.set_to_velocity(kv=float(act.get("kv", 5.0)))
        elif kind == "motor":
            a.set_to_motor()
        else:
            raise SpecError(f"actuators[{i}].type must be position, velocity or motor")
        if "target_deg" in act:
            tgt, k = act["target_deg"], math.pi / 180
        elif "target" in act:
            tgt, k = act["target"], 1.0
        else:
            raise SpecError(f"actuators[{i}] needs 'target' (rad, m, rad/s or N·m) or 'target_deg'")
        if isinstance(tgt, (int, float)):
            pts = np.array([[0.0, tgt * k]])
        else:
            pts = np.array(tgt, dtype=float)
            pts[:, 1] *= k
        drives.append(pts)

    tm = spec.get("time") or {}
    ms.option.timestep = dt
    ms.option.gravity = spec.get("gravity", [0, 0, -9.80665])
    ms.visual.global_.offwidth, ms.visual.global_.offheight = 720, 480
    ms.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                   rgb1=[1, 1, 1], rgb2=[0.86, 0.90, 0.95], width=64, height=64)
    ms.visual.headlight.ambient = [0.45, 0.45, 0.45]
    ms.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    ms.worldbody.add_light(pos=[0, 0, 5], dir=[0.3, 0.2, -1], diffuse=[0.5, 0.5, 0.5],
                           type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    try:
        model = ms.compile()
    except Exception as e:  # noqa: BLE001
        raise SpecError(f"MuJoCo could not build the model: {e}") from e
    return model, drives, urdf


def _convexity_warnings(model) -> list[str]:
    """MuJoCo collides the convex hull of a mesh: say so when that changes the shape."""
    from scipy.spatial import ConvexHull

    import mujoco

    out = []
    for i in range(model.nmesh):
        v0, nv = model.mesh_vertadr[i], model.mesh_vertnum[i]
        f0, nf = model.mesh_faceadr[i], model.mesh_facenum[i]
        v = model.mesh_vert[v0:v0 + nv]
        f = model.mesh_face[f0:f0 + nf]
        vol = abs(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()) / 6
        hull = ConvexHull(v).volume
        if hull > 0 and vol / hull < 0.97:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i)
            out.append(
                f"mesh '{name}' fills only {100 * vol / hull:.0f} % of its convex hull: contact treats "
                "holes, pockets and concave corners as filled. Split the part into convex components "
                "in CAD if contact inside those features matters"
            )
    return out


def simulate(spec: dict, spec_dir: Path, out: Path) -> tuple[dict, list[dict]]:
    import mujoco

    model, drives, urdf = _load_model(spec, spec_dir)
    data = mujoco.MjData(model)
    model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY

    init = spec.get("initial") or {}
    for key, k in (("joints", 1.0), ("joints_deg", math.pi / 180)):
        for jn, val in (init.get(key) or {}).items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid < 0:
                raise SpecError(f"initial.{key}: no joint '{jn}'")
            q0 = float(val) * k
            lo, hi = model.jnt_range[jid]
            if model.jnt_limited[jid] and not lo - 1e-9 <= q0 <= hi + 1e-9:
                deg = int(model.jnt_type[jid]) == HINGE
                f = 180 / math.pi if deg else 1e3
                raise SpecError(
                    f"initial.{key}: joint '{jn}' starts at {q0 * f:.4g} {'deg' if deg else 'mm'}, outside its "
                    f"range [{lo * f:.4g}, {hi * f:.4g}] in the model; start inside the range or widen the "
                    "joint limits in CAD"
                )
            data.qpos[model.jnt_qposadr[jid]] = q0
    for bn, vel in (init.get("velocity") or {}).items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bn)
        if bid < 0 or model.body_dofnum[bid] != 6:
            raise SpecError(f"initial.velocity: '{bn}' is not a free body")
        a = model.body_dofadr[bid]
        data.qvel[a:a + 6] = vel
    mujoco.mj_forward(model, data)

    bodies = [model.body(i).name for i in range(1, model.nbody)]
    tm = spec.get("time") or {}
    duration = float(tm.get("duration", 2.0))
    rec = spec.get("record") or {}
    fps = int(rec.get("fps", 60))
    want_video = rec.get("video", True)
    n_steps = int(round(duration / model.opt.timestep))
    sample_every = max(1, int(round(1.0 / (fps * model.opt.timestep))))

    frames = []

    vel6 = np.zeros(6)

    def com_speeds():
        """Linear speed of each body's centre of mass and its angular speed, world frame."""
        lin = ang = 0.0
        for b in range(1, model.nbody):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, vel6, 0)
            ang = max(ang, float(np.linalg.norm(vel6[:3])))
            lin = max(lin, float(np.linalg.norm(vel6[3:])))
        return lin, ang

    t_log, pos_log, e_log, q_log = [], [], [], []
    first_contact = None
    first_limit = None
    limit_hit: set[int] = set()
    LIMIT = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    max_pen = 0.0
    max_speed = 0.0
    for step in range(n_steps + 1):
        if step % sample_every == 0:
            t_log.append(data.time)
            pos_log.append(data.xipos[1:].copy())
            e_log.append(data.energy.copy())
            q_log.append(data.qpos.copy())
        if step == n_steps:
            break
        for a, pts in enumerate(drives):
            data.ctrl[a] = np.interp(data.time, pts[:, 0], pts[:, 1])
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            raise SpecError(
                f"the simulation blew up at t = {data.time:.4f} s; lower time.dt, "
                "or check for parts that start overlapping"
            )
        if data.ncon:
            if first_contact is None:
                first_contact = data.time
            max_pen = max(max_pen, float(-data.contact.dist[: data.ncon].min()))
        if data.nefc:
            at_stop = data.efc_type[: data.nefc] == LIMIT
            if at_stop.any():
                if first_limit is None:
                    first_limit = data.time
                limit_hit.update(int(j) for j in data.efc_id[: data.nefc][at_stop])
        if model.nv:
            max_speed = max(max_speed, com_speeds()[0])

    t = np.array(t_log)
    pos = np.array(pos_log)  # (nt, nbody, 3)
    energy = np.array(e_log)
    total = energy.sum(axis=1)
    # Energy is conserved only until something hits: a contact or a joint stop.
    first_hit = min((x for x in (first_contact, first_limit) if x is not None), default=np.inf)
    pre = t < first_hit - 1e-12
    drift = None
    if not drives and not spec.get("joint_damping") and pre.sum() > 2:
        scale = max(np.abs(energy[pre]).max(), 1e-12)
        drift = float(np.abs(total[pre] - total[0]).max() / scale)

    np.savez_compressed(out / "trajectory.npz", time=t, com=pos, energy=energy, qpos=np.array(q_log),
                        bodies=np.array(bodies))
    with open(out / "trajectory.csv", "w") as fcsv:
        fcsv.write("time," + ",".join(f"{b}_{c}" for b in bodies for c in "xyz") + ",potential,kinetic\n")
        for i in range(len(t)):
            row = [t[i], *pos[i].ravel(), *energy[i]]
            fcsv.write(",".join(f"{v:.9g}" for v in row) + "\n")

    speed_end, spin_end = com_speeds() if model.nv else (0.0, 0.0)
    if want_video and len(bodies):
        # Frame the camera on the space the parts actually moved through.
        reach = float(max((model.geom_rbound[g] for g in range(model.ngeom) if model.geom_bodyid[g] > 0), default=0.05))
        allp = np.array(pos_log).reshape(-1, 3)
        lo, hi = allp.min(0) - reach, allp.max(0) + reach
        cam = mujoco.MjvCamera()
        cam.lookat[:] = (lo + hi) / 2
        cam.distance = float(rec.get("distance", 1.5 * np.linalg.norm(hi - lo)))
        cam.azimuth, cam.elevation = float(rec.get("azimuth", 135)), float(rec.get("elevation", -15))
        renderer = mujoco.Renderer(model, 480, 720)
        replay = mujoco.MjData(model)
        for q in q_log:
            replay.qpos[:] = q
            mujoco.mj_forward(model, replay)
            renderer.update_scene(replay, cam)
            frames.append(renderer.render().copy())
        renderer.close()
    rest_pen = float(max(0.0, -data.contact.dist[: data.ncon].min())) if data.ncon else 0.0
    moving = [g for g in range(model.ngeom) if model.geom_bodyid[g] > 0]
    sizes = [2 * float(model.geom_aabb[g, 3:].min()) for g in moving if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)]
    smallest = min(sizes) if sizes else None
    res = {
        "analysis": "rigid",
        "bodies": bodies,
        "mass": {b: float(model.body_mass[i + 1]) for i, b in enumerate(bodies)},
        "duration": duration,
        "dt": float(model.opt.timestep),
        "first_contact_time": first_contact,
        "first_joint_limit_time": first_limit,
        "max_penetration": max_pen,
        "rest_penetration": rest_pen,
        "smallest_part_size": smallest,
        "contact_solref": model.geom_solref[0].tolist(),
        "max_speed": max_speed,
        "at_rest": bool(speed_end < 1e-3 and spin_end < 1e-2),
        "final_speed": speed_end,
        "final_angular_speed": spin_end,
        "final_com": {b: pos[-1, i].tolist() for i, b in enumerate(bodies)},
        "energy_drift_before_contact": drift,
        "warnings": _convexity_warnings(model),
    }
    for i, b in enumerate(bodies):
        res[f"final_z_{b}"] = float(pos[-1, i, 2])
    joints = {}
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in (HINGE, SLIDE):
            name = model.joint(j).name
            q = np.array(q_log)[:, model.jnt_qposadr[j]]
            hinge = int(model.jnt_type[j]) == HINGE
            joints[name] = {"final": float(q[-1]), "min": float(q.min()), "max": float(q.max()),
                            "unit": "rad" if hinge else "m"}
            hit = j in limit_hit
            if model.jnt_limited[j]:
                lo, hi = (float(v) for v in model.jnt_range[j])
                over = max(0.0, lo - float(q.min()), float(q.max()) - hi)
                over_end = max(0.0, lo - float(q[-1]), float(q[-1]) - hi)
                joints[name].update(range=[lo, hi], hit_limit=hit, overshoot=over, overshoot_end=over_end)
                res[f"joint_overshoot_{name}"] = over
                if hit:
                    f, u = (180 / math.pi, "°") if hinge else (1e3, " mm")
                    res["warnings"].append(
                        f"ジョイント '{name}' が可動範囲 [{lo * f:.4g}, {hi * f:.4g}]{u} の端に当たりました"
                        f"(最初は t = {first_limit:.4g} s)。それ以降の動きはストッパーでの跳ね返りを含むので、"
                        "自由振動の周期は報告していません。ストッパーの跳ね返り方は現実の部品とは一致しません"
                    )
            res[f"joint_final_{name}"] = float(q[-1])
            # Period from upward zero crossings about the mean: pendulums, oscillating links.
            c = q - q.mean()
            up = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
            if hit and not drives:
                res[f"joint_period_{name}"] = None  # bouncing off a stop is not a free oscillation
            elif len(up) >= 3 and not drives and np.ptp(q) > 1e-4:
                tc = t[up] - c[up] * (t[up + 1] - t[up]) / (c[up + 1] - c[up])
                res[f"joint_period_{name}"] = float(np.diff(tc).mean())
    res["joints"] = joints
    for a, (act, pts) in enumerate(zip(spec.get("actuators") or [], drives)):
        j = int(model.actuator_trnid[a, 0])
        if act.get("type", "position") == "position" and model.jnt_limited[j]:
            lo, hi = model.jnt_range[j]
            if pts[:, 1].min() < lo - 1e-9 or pts[:, 1].max() > hi + 1e-9:
                res["warnings"].append(
                    f"アクチュエータの目標がジョイント '{act['joint']}' の可動範囲の外です。"
                    "ジョイントは範囲の端で止まり、目標には届きません"
                )

    figs = _plots(out, t, pos, energy, bodies, first_contact, joints, np.array(q_log), model)
    if frames:
        import imageio.v2 as imageio

        imageio.mimsave(out / "motion.mp4", frames, fps=fps, macro_block_size=None)
        res["video"] = "motion.mp4"
        pick = np.linspace(0, len(frames) - 1, 6).astype(int)
        strip = np.vstack([np.hstack([frames[i] for i in pick[:3]]), np.hstack([frames[i] for i in pick[3:]])])
        imageio.imwrite(out / "frames.png", strip)
        figs.insert(0, {"file": "frames.png",
                        "caption": "コマ送り(左上から右へ t = " + ", ".join(f"{t[i]:.2f}" for i in pick) + " s)"})
    return res, figs


def _plots(out, t, pos, energy, bodies, first_contact, joints, q, model):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco

    figs = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, b in enumerate(bodies):
        ax[0].plot(t, pos[:, i, 2], label=b)
    if first_contact is not None:
        ax[0].axvline(first_contact, color="gray", ls="--", lw=0.8)
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("centre of mass z [m]"); ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(t, energy[:, 0], label="potential")
    ax[1].plot(t, energy[:, 1], label="kinetic")
    ax[1].plot(t, energy.sum(axis=1), "k--", label="total")
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("energy [J]"); ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "motion.png", dpi=130); plt.close(fig)
    figs.append({"file": "motion.png", "caption": "重心高さとエネルギーの時間変化(破線は最初の接触)"})
    if joints:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for j in range(model.njnt):
            if int(model.jnt_type[j]) == HINGE:
                ax.plot(t, np.degrees(q[:, model.jnt_qposadr[j]]), label=f"{model.joint(j).name} [deg]")
            elif int(model.jnt_type[j]) == SLIDE:
                ax.plot(t, q[:, model.jnt_qposadr[j]] * 1e3, label=f"{model.joint(j).name} [mm]")
        ax.set_xlabel("time [s]"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out / "joints.png", dpi=130); plt.close(fig)
        figs.append({"file": "joints.png", "caption": "ジョイント値の時間変化"})
    return figs
