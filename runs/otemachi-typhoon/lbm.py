"""Lattice Boltzmann flow solver (D3Q19) on the GPU, for wind around buildings.

Method
  * Regularised collision (Latt & Chopard 2006): the non-equilibrium part is rebuilt from
    its second moment before relaxing, which keeps the scheme stable at very low viscosity.
  * Smagorinsky sub-grid model: the eddy viscosity comes from the local non-equilibrium
    stress, so no neighbour data is needed (large-eddy simulation).
  * Solid cells: half-way bounce-back (no-slip wall half a cell outside the fluid cell).
  * x: velocity inlet at i = 0 (equilibrium), pressure outlet at i = nx-1, or periodic.
  * y: periodic.  z: free slip at the top; ground is a solid layer, or free slip.
  * Optional rough-wall model on a free-slip ground: the first layer of cells is slowed by
    the wall shear stress of the logarithmic law, tau_w = rho (kappa |u| / ln(z1 / z0))^2.
    A no-slip ground on cells of several metres cannot represent that stress.

Everything inside is in lattice units (cell = 1, step = 1); callers convert.
"""
import numpy as np
import taichi as ti

C = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
     (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1),
     (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1)]
W = [1 / 3] + [1 / 18] * 6 + [1 / 36] * 12
OPP = [C.index((-a, -b, -c)) for a, b, c in C]
MIRZ = [C.index((a, b, -c)) for a, b, c in C]
vec3 = ti.types.vector(3, ti.f32)


@ti.data_oriented
class LBM:
    def __init__(self, shape, nu, cs_smag=0.1, periodic_x=False, free_bottom=False,
                 sponge_cells=0, sponge_tau=0.5, stats=False, wall_cf=0.0):
        self.nx, self.ny, self.nz = shape
        self.tau0 = float(0.5 + 3.0 * nu)
        self.cs2 = float(cs_smag) ** 2
        self.periodic_x = periodic_x
        self.free_bottom = free_bottom
        self.sponge_cells = int(sponge_cells)
        self.sponge_tau = float(sponge_tau)
        self.wall_cf = float(wall_cf)  # (kappa / ln(z1 / z0))^2 for the ground layer, 0 = off
        # Fields are spread over several SNode trees of at most ~1.2 GB each. Taichi puts all
        # fields declared the usual way into one buffer, and the Metal backend silently
        # corrupts data once that buffer passes a few GB (seen at 45 M cells).
        self._tree, self._tree_bytes = None, 0
        self.f = [[self._field(ti.f32, 4) for _ in range(19)] for _ in range(2)]
        self.cur = 0
        self.solid = self._field(ti.u8, 1)  # 0 fluid, 1 wall, 2 body whose force is measured
        self.vel = self._field(vec3, 12)
        self.has_stats = stats
        if stats:
            self.sum_vel = self._field(vec3, 12)
            self.sum_speed = self._field(ti.f32, 4)
            self.max_speed = self._field(ti.f32, 4)
            self.n_stats = 0
        self._tree.finalize()
        self.uin = ti.field(ti.f32, shape=self.nz)

    def _field(self, dtype, bytes_per_cell):
        size = bytes_per_cell * self.nx * self.ny * self.nz
        if self._tree is None or self._tree_bytes + size > 1.2e9:
            if self._tree is not None:
                self._tree.finalize()
            self._tree, self._tree_bytes = ti.FieldsBuilder(), 0
        x = dtype.field() if hasattr(dtype, "field") else ti.field(dtype)
        self._tree.dense(ti.ijk, (self.nx, self.ny, self.nz)).place(x)
        self._tree_bytes += size
        return x

    # ---------------------------------------------------------------- helpers
    @ti.func
    def feq(self, rho, u):
        out = ti.Vector.zero(ti.f32, 19)
        usq = u.dot(u)
        for q in ti.static(range(19)):
            cu = C[q][0] * u[0] + C[q][1] * u[1] + C[q][2] * u[2]
            out[q] = W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
        return out

    @ti.func
    def moments(self, b: ti.template(), i, j, k):  # b: which of the two buffers
        rho = 0.0
        m = vec3(0.0)
        for q in ti.static(range(19)):
            v = self.f[b][q][i, j, k]
            rho += v
            m += vec3(C[q][0], C[q][1], C[q][2]) * v
        return rho, m / rho

    # ---------------------------------------------------------------- kernels
    @ti.kernel
    def init(self, factor: ti.f32):
        for i, j, k in self.solid:
            fe = self.feq(1.0, vec3(self.uin[k] * factor, 0.0, 0.0))
            for q in ti.static(range(19)):
                self.f[0][q][i, j, k] = fe[q]
                self.f[1][q][i, j, k] = fe[q]

    @ti.kernel
    def _step(self, cur: ti.template()):
        nx, ny, nz = self.nx, self.ny, self.nz
        for i, j, k in self.solid:
            if self.solid[i, j, k] == 0:
                fl = ti.Vector.zero(ti.f32, 19)
                for q in ti.static(range(19)):
                    ip = i - C[q][0]
                    jp = (j - C[q][1] + ny) % ny
                    kp = k - C[q][2]
                    if ti.static(self.periodic_x):
                        ip = (ip + nx) % nx
                    else:
                        ip = ti.max(0, ti.min(nx - 1, ip))
                    mirror = kp >= nz
                    if ti.static(self.free_bottom):
                        mirror = mirror or kp < 0
                    val = 0.0
                    if mirror:  # free slip: specular reflection at the plane
                        val = self.f[cur][MIRZ[q]][ip, jp, k]
                    elif kp < 0:
                        val = self.f[cur][OPP[q]][i, j, k]
                    elif self.solid[ip, jp, kp] != 0:  # half-way bounce-back
                        val = self.f[cur][OPP[q]][i, j, k]
                    else:
                        val = self.f[cur][q][ip, jp, kp]
                    fl[q] = val
                rho = fl.sum()
                u = vec3(0.0)
                for q in ti.static(range(19)):
                    u += vec3(C[q][0], C[q][1], C[q][2]) * fl[q]
                u /= rho
                fe = self.feq(rho, u)
                pxx, pyy, pzz, pxy, pxz, pyz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                for q in ti.static(range(19)):
                    d = fl[q] - fe[q]
                    pxx += C[q][0] * C[q][0] * d
                    pyy += C[q][1] * C[q][1] * d
                    pzz += C[q][2] * C[q][2] * d
                    pxy += C[q][0] * C[q][1] * d
                    pxz += C[q][0] * C[q][2] * d
                    pyz += C[q][1] * C[q][2] * d
                qq = pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz)
                tau = 0.5 * (self.tau0 + ti.sqrt(self.tau0 * self.tau0
                                                 + 25.455844 * self.cs2 * ti.sqrt(qq) / rho))
                if ti.static(self.sponge_cells > 0):
                    s = ti.max(0.0, (i - (nx - 1 - self.sponge_cells)) / self.sponge_cells)
                    tau += self.sponge_tau * s * s
                keep = 1.0 - 1.0 / tau
                for q in ti.static(range(19)):
                    cx, cy, cz = C[q]
                    fneq = W[q] * 4.5 * ((cx * cx - 1 / 3) * pxx + (cy * cy - 1 / 3) * pyy
                                         + (cz * cz - 1 / 3) * pzz
                                         + 2.0 * (cx * cy * pxy + cx * cz * pxz + cy * cz * pyz))
                    self.f[1 - cur][q][i, j, k] = fe[q] + keep * fneq
                if ti.static(self.wall_cf > 0.0):
                    if k == 0:
                        # wall shear of the log law as a momentum sink (exact-difference forcing)
                        uh = vec3(u[0], u[1], 0.0)
                        du = -ti.min(self.wall_cf * uh.norm(), 0.5) * uh
                        fe2 = self.feq(rho, u + du)
                        for q in ti.static(range(19)):
                            self.f[1 - cur][q][i, j, k] += fe2[q] - fe[q]

    @ti.kernel
    def _inlet_outlet(self, new: ti.template(), factor: ti.f32):
        nx = self.nx
        for j, k in ti.ndrange(self.ny, self.nz):
            if self.solid[0, j, k] == 0:
                fe = self.feq(1.0, vec3(self.uin[k] * factor, 0.0, 0.0))
                for q in ti.static(range(19)):
                    self.f[new][q][0, j, k] = fe[q]
            if self.solid[nx - 1, j, k] == 0 and self.solid[nx - 2, j, k] == 0:
                # outlet: velocity and non-equilibrium from the neighbour, density fixed at 1
                rho, u = self.moments(new, nx - 2, j, k)
                fe_n = self.feq(rho, u)
                fe_o = self.feq(1.0, u)
                for q in ti.static(range(19)):
                    self.f[new][q][nx - 1, j, k] = fe_o[q] + self.f[new][q][nx - 2, j, k] - fe_n[q]

    @ti.kernel
    def _macro(self, cur: ti.template()):
        for i, j, k in self.solid:
            if self.solid[i, j, k] == 0:
                rho, u = self.moments(cur, i, j, k)
                self.vel[i, j, k] = u
            else:
                self.vel[i, j, k] = vec3(0.0)

    @ti.kernel
    def _accumulate(self):
        for I in ti.grouped(self.vel):
            u = self.vel[I]
            s = u.norm()
            self.sum_vel[I] += u
            self.sum_speed[I] += s
            self.max_speed[I] = ti.max(self.max_speed[I], s)

    @ti.kernel
    def _diag(self, cur: ti.template()) -> vec3:
        mass = 0.0
        umax = 0.0
        n = 0.0
        for i, j, k in self.solid:
            if self.solid[i, j, k] == 0:
                rho, u = self.moments(cur, i, j, k)
                mass += rho - 1.0  # deviation from 1: keeps single precision meaningful
                n += 1.0
                ti.atomic_max(umax, u.norm())
        return vec3(1.0 + mass / n, umax, n)

    @ti.kernel
    def _force(self, cur: ti.template()) -> vec3:
        """Momentum exchange on cells marked 2, from post-collision populations `fo`."""
        F = vec3(0.0)
        nx, ny, nz = self.nx, self.ny, self.nz
        for i, j, k in self.solid:
            if self.solid[i, j, k] == 0:
                for q in ti.static(range(1, 19)):
                    ip = (i + C[q][0] + nx) % nx
                    jp = (j + C[q][1] + ny) % ny
                    kp = k + C[q][2]
                    if kp >= 0 and kp < nz:
                        if self.solid[ip, jp, kp] == 2:
                            F += 2.0 * self.f[cur][q][i, j, k] * vec3(C[q][0], C[q][1], C[q][2])
        return F

    # ---------------------------------------------------------------- python API
    def set_solid(self, mask: np.ndarray):
        self.solid.from_numpy(np.ascontiguousarray(mask, dtype=np.uint8))

    def set_inlet(self, u_of_k: np.ndarray):
        self.uin.from_numpy(np.asarray(u_of_k, dtype=np.float32))

    def initialise(self, factor=1.0):
        self.init(factor)
        self.cur = 0

    def step(self, factor=1.0):
        self._step(self.cur)
        if not self.periodic_x:
            self._inlet_outlet(1 - self.cur, factor)
        self.cur = 1 - self.cur

    def force(self):
        """Force on the marked body over the step that `step()` just made."""
        return np.array(self._force(self.cur))

    def update_velocity(self):
        self._macro(self.cur)

    def accumulate(self):
        self._accumulate()
        self.n_stats += 1

    def diagnostics(self):
        mass, umax, n = self._diag(self.cur)
        return float(mass), float(umax)
