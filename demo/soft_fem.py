"""Real-time GPU tetrahedral FEM for one soft object of the viewer (NVIDIA Warp), an explicit solver:
  stable Neo-Hookean (Smith et al. 2018) with Lame parameters from the map's E and nu, mass from the map density, strain-rate damping,
  symplectic Euler with substeps below the CFL limit,
  penalty contacts with a support box, the floor plane, and a force-limited sphere (the press of the mouse),
  a spring pull on picked nodes (mouse grab).
No coupling with the rigid PyBullet bodies."""
import numpy as np
import warp as wp

wp.config.quiet = True


@wp.func
def _ccol(F: wp.mat33, i: int):
    return wp.vec3(F[0, i], F[1, i], F[2, i])


@wp.kernel
def _tet_forces(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), tets: wp.array(dtype=wp.vec4i), Dm_inv: wp.array(dtype=wp.mat33),
                vol: wp.array(dtype=float), mu: float, lam: float, kd: float, f: wp.array(dtype=wp.vec3)):
    t = wp.tid(); i0 = tets[t][0]; i1 = tets[t][1]; i2 = tets[t][2]; i3 = tets[t][3]
    x0 = x[i0]; Ds = wp.mat33(x[i1][0] - x0[0], x[i2][0] - x0[0], x[i3][0] - x0[0],
                              x[i1][1] - x0[1], x[i2][1] - x0[1], x[i3][1] - x0[1],
                              x[i1][2] - x0[2], x[i2][2] - x0[2], x[i3][2] - x0[2])
    v0 = v[i0]; Vs = wp.mat33(v[i1][0] - v0[0], v[i2][0] - v0[0], v[i3][0] - v0[0],
                              v[i1][1] - v0[1], v[i2][1] - v0[1], v[i3][1] - v0[1],
                              v[i1][2] - v0[2], v[i2][2] - v0[2], v[i3][2] - v0[2])
    Dinv = Dm_inv[t]; F = Ds * Dinv; Fd = Vs * Dinv
    f0 = _ccol(F, 0); f1 = _ccol(F, 1); f2 = _ccol(F, 2)
    J = wp.dot(f0, wp.cross(f1, f2))
    dJ = wp.mat33(wp.cross(f1, f2)[0], wp.cross(f2, f0)[0], wp.cross(f0, f1)[0],      # columns: dJ/dF = cofactor matrix
                  wp.cross(f1, f2)[1], wp.cross(f2, f0)[1], wp.cross(f0, f1)[1],
                  wp.cross(f1, f2)[2], wp.cross(f2, f0)[2], wp.cross(f0, f1)[2])
    lam_s = lam + mu; alpha = 1.0 + mu / lam_s                                         # stable Neo-Hookean: no singularity at J <= 0
    P = mu * F + lam_s * (J - alpha) * dJ + kd * Fd
    H = -vol[t] * (P * wp.transpose(Dinv))
    h1 = _ccol(H, 0); h2 = _ccol(H, 1); h3 = _ccol(H, 2)
    wp.atomic_add(f, i1, h1); wp.atomic_add(f, i2, h2); wp.atomic_add(f, i3, h3); wp.atomic_add(f, i0, -(h1 + h2 + h3))


@wp.kernel
def _integrate(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), f: wp.array(dtype=wp.vec3), inv_m: wp.array(dtype=float), m: wp.array(dtype=float),
               dt: float, g: float, box_lo: wp.vec3, box_hi: wp.vec3, floor_z: float, ke0: float, kdc0: float, mbar: float, mu_f: float,
               finger: wp.array(dtype=wp.vec4), finger_f: wp.array(dtype=wp.vec3),
               grab: wp.array(dtype=int), gtgt: wp.array(dtype=wp.vec3), gk_a: wp.array(dtype=float), damp: float):
    i = wp.tid(); xi = x[i]; vi = v[i]; F = f[i] + wp.vec3(0.0, 0.0, -g * m[i])
    ke = ke0 * m[i] / mbar; kdc = kdc0 * m[i] / mbar                                     # same contact frequency and damping ratio for every node
    fc = wp.vec3(finger[0][0], finger[0][1], finger[0][2]); fr = finger[0][3]; gk = gk_a[0]
    pen = float(0.0)
    if xi[0] > box_lo[0] and xi[0] < box_hi[0] and xi[1] > box_lo[1] and xi[1] < box_hi[1] and xi[2] < box_hi[2] and xi[2] > box_lo[2]:
        pen = box_hi[2] - xi[2]
    if xi[2] < floor_z:
        pen = wp.max(pen, floor_z - xi[2])
    if pen > 0.0:
        fn = ke * pen - kdc * wp.min(vi[2], 0.0)
        vt = wp.vec3(vi[0], vi[1], 0.0); s = wp.length(vt)
        F = F + wp.vec3(0.0, 0.0, fn)
        if s > 1.0e-6:
            F = F - vt * (wp.min(mu_f * fn, kdc * s) / s)
    # finger sphere
    if fr > 0.0:
        d = xi - fc; r = wp.length(d)
        if r < fr and r > 1.0e-6:
            n = d / r; fp = ke * (fr - r) * n
            F = F + fp; wp.atomic_add(finger_f, 0, -fp)
    # mouse pull on picked nodes
    if grab[i] == 1:
        F = F + gk * (gtgt[0] - xi) - 0.05 * gk * vi
    vi = (vi + dt * F * inv_m[i]) * damp
    x[i] = xi + dt * vi; v[i] = vi; f[i] = wp.vec3(0.0, 0.0, 0.0)


class SoftBody:
    def __init__(self, verts, tets, E, nu, rho, box_lo, box_hi, floor_z, device="cuda:0", cfl=0.3, kd_ratio=0.002, ke=None):
        wp.init(); self.dev = device
        V = np.asarray(verts, np.float64); T = np.asarray(tets, np.int32)
        X = V[T]; Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], 2)
        vol = np.linalg.det(Dm) / 6.0
        if (vol < 0).any(): T[vol < 0] = T[vol < 0][:, [0, 2, 1, 3]]; X = V[T]; Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], 2); vol = np.linalg.det(Dm) / 6.0
        self.mass = float(rho * vol.sum()); nm = np.zeros(len(V))
        np.add.at(nm, T.reshape(-1), np.repeat(rho * vol / 4.0, 4))
        self.mu = E / (2 * (1 + nu)); self.lam = E * nu / ((1 + nu) * (1 - 2 * nu)); self.kd = kd_ratio * self.mu
        fa = lambda a, b, c_: 0.5 * np.linalg.norm(np.cross(X[:, b] - X[:, a], X[:, c_] - X[:, a]), axis=1)
        amax = np.max(np.stack([fa(1, 2, 3), fa(0, 2, 3), fa(0, 1, 3), fa(0, 1, 2)], 1), 1); hmin = float(np.min(3 * vol / amax))   # smallest tet altitude
        c = np.sqrt((self.lam + 3 * self.mu) / rho); self.dt = cfl * hmin / c                # stable NH stiffness ~ lam + mu (+ 2 mu)
        self.kd = min(self.kd, 0.2 * rho * hmin ** 2 / self.dt)                              # strain-rate damping inside its explicit limit
        self.mbar = float(nm.mean()); self.ke = ke if ke is not None else 0.16 * self.mbar / self.dt ** 2   # contact frequency 0.4 / dt (stable below 2)
        self.kdc = 2.0 * 0.7 * np.sqrt(self.ke * self.mbar)
        f32 = lambda a: wp.array(np.asarray(a, np.float32), dtype=float, device=device)
        self.x = wp.array(V.astype(np.float32), dtype=wp.vec3, device=device); self.v = wp.zeros(len(V), dtype=wp.vec3, device=device)
        self.f = wp.zeros(len(V), dtype=wp.vec3, device=device); self.tets = wp.array(T, dtype=wp.vec4i, device=device)
        self.Dm_inv = wp.array(np.linalg.inv(Dm).astype(np.float32), dtype=wp.mat33, device=device); self.vol = f32(vol)
        self.m = f32(nm); self.inv_m = f32(1.0 / nm); self.finger_f = wp.zeros(1, dtype=wp.vec3, device=device)
        self.grab = wp.zeros(len(V), dtype=int, device=device); self.gtgt = wp.zeros(1, dtype=wp.vec3, device=device); self.gk = wp.zeros(1, dtype=float, device=device)
        self.fparam = wp.array(np.array([[0, 0, -100, 0]], np.float32), dtype=wp.vec4, device=device); self.graph = None; self.K = 16
        self.box_lo, self.box_hi, self.floor_z = wp.vec3(*box_lo), wp.vec3(*box_hi), float(floor_z)
        self.finger = None; self.V0 = V.astype(np.float32); self.T = T; self.n = len(V)
        self.damp = 1.0
        print(f"[soft_fem] min tet altitude {100 * hmin:.2f} cm, kd {self.kd:.3g}", flush=True)
        print(f"[soft_fem] {len(V)} nodes {len(T)} tets, mass {self.mass:.2f} kg, mu {self.mu:.3g} lam {self.lam:.3g}, dt {self.dt * 1e6:.0f} us "
              f"({1 / self.dt:.0f} substeps/s), contact ke {self.ke:.3g}", flush=True)

    def reset(self):
        self.x.assign(self.V0); self.v.zero_(); self.f.zero_(); self.set_grab(None); self.finger = None

    def set_finger(self, center=None, radius=0.035):
        self.finger = None if center is None else (center, radius)
        self.fparam.assign(np.array([[0, 0, -100, 0]] if center is None else [[*center, radius]], np.float32))

    def set_grab(self, nodes=None, target=None, k=0.0):
        g = np.zeros(self.n, np.int32)
        if nodes is not None and len(nodes): g[np.asarray(nodes)] = 1; self.gtgt.assign(np.asarray([target], np.float32)); self.gk.assign(np.array([k], np.float32))
        else: self.gk.zero_()
        self.grab.assign(g)

    def set_grab_target(self, target): self.gtgt.assign(np.asarray([target], np.float32))

    def _substeps(self, k):
        for _ in range(k):
            wp.launch(_tet_forces, dim=len(self.T), inputs=[self.x, self.v, self.tets, self.Dm_inv, self.vol, self.mu, self.lam, self.kd, self.f], device=self.dev)
            wp.launch(_integrate, dim=self.n, inputs=[self.x, self.v, self.f, self.inv_m, self.m, self.dt, 9.81, self.box_lo, self.box_hi, self.floor_z,
                                                      self.ke, self.kdc, self.mbar, 0.6, self.fparam, self.finger_f, self.grab, self.gtgt, self.gk, self.damp], device=self.dev)

    def step(self, t_frame, max_sub=800):
        """advance by t_frame (s) in blocks of K substeps, replayed as one CUDA graph; returns the number of substeps"""
        n = int(np.clip(np.ceil(t_frame / self.dt / self.K), 1, max_sub // self.K)); self.finger_f.zero_()
        if self.graph is None:
            with wp.ScopedCapture(device=self.dev) as cap: self._substeps(self.K)
            self.graph = cap.graph
        for _ in range(n): wp.capture_launch(self.graph)
        return n * self.K

    def finger_force(self, n_sub):                                                         # mean contact force on the finger over the last frame (N)
        return self.finger_f.numpy()[0] / max(n_sub, 1)

    def positions(self): return wp.to_torch(self.x)
