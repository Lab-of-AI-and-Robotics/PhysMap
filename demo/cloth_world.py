"""Real-time GPU cloth for the thin objects of the viewer, all cloths of a scene in one solver (NVIDIA Warp).
Shell of springs and hinges, explicit (symplectic Euler) like soft_fem.py:
  stretch   a spring on every edge (stiffness from E t), damped along the spring
  bending   the dihedral force of warp.sim's eval_bending on every inner edge, rest angle of the scan (stiffness from D)
  support   penalty contact with Coulomb-limited tangential damping against the floor plane and against the signed distance grid of
            what the cloth lies on (per cloth; the grid follows the pose of that object)
  cloth     contact between nodes of different cloths: node i has a radius r_i (at most R0, at most 0.45 x its distance to the nearest
            node of another cloth in the scan, so nothing overlaps at the start), two nodes repel below r_i + r_j, with friction.
            Neighbours are searched every NB_EVERY blocks of substeps (all pairs on the GPU, up to NB nodes within NB_R).
  anchors   static friction where a cloth lies: a spring from a node to the spot it was taken up at, either in the frame of its
            support or relative to a node of the cloth under it (it then rides along when that cloth is pulled). An anchor breaks for
            good when its force passes ANCH_G x the node's weight, so a pull peels the cloth off and an untouched cloth stays.
  load      a downward force per node: the weight of an object resting on the cloth
  grab      a spring from the picked nodes to the mouse target
A cloth that is not simulated (asleep, or still carried by its rigid body) keeps its nodes in place and is an obstacle for the others.
No self-collision and no contact with objects other than the support."""
import numpy as np
import warp as wp

wp.config.quiet = True
NB = 10; NB_R = 0.05; NB_EVERY = 8; R0 = 0.015; ANCH_G = 40.0; ANCH_W = 300.0; DT_MIN = 60e-6; HINGE_CAP = 0.1


@wp.kernel
def _springs(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), edges: wp.array(dtype=wp.vec2i), L0: wp.array(dtype=float), ks: wp.array(dtype=float),
             kd: wp.array(dtype=float), f: wp.array(dtype=wp.vec3)):
    e = wp.tid(); i = edges[e][0]; j = edges[e][1]; d = x[j] - x[i]; l = wp.length(d)
    if l < 1.0e-9:
        return
    n = d / l; fs = (ks[e] * (l - L0[e]) + kd[e] * wp.dot(v[j] - v[i], n)) * n
    wp.atomic_add(f, i, fs); wp.atomic_add(f, j, -fs)


@wp.kernel
def _hinges(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), idx: wp.array(dtype=wp.vec4i), rest: wp.array(dtype=float), kb: wp.array(dtype=float),
            kbd: wp.array(dtype=float), hmin: float, f: wp.array(dtype=wp.vec3)):
    t = wp.tid(); i = idx[t][0]; j = idx[t][1]; k = idx[t][2]; l = idx[t][3]
    x1 = x[i]; x2 = x[j]; x3 = x[k]; x4 = x[l]
    n1 = wp.cross(x3 - x1, x4 - x1); n2 = wp.cross(x4 - x2, x3 - x2); l1 = wp.length(n1); l2 = wp.length(n2)
    if l1 < 1.0e-9 or l2 < 1.0e-9:
        return
    e = x4 - x3; el = wp.length(e); eh = e / el; amin = el * hmin
    c = wp.clamp(wp.dot(n1, n2) / (l1 * l2), -1.0, 1.0); n1 = n1 / wp.max(l1 * l1, amin * amin); n2 = n2 / wp.max(l2 * l2, amin * amin)
    ang = wp.acos(c) * wp.sign(wp.dot(wp.cross(n2, n1), eh))
    d1 = n1 * el; d2 = n2 * el; d3 = n1 * wp.dot(x1 - x4, eh) + n2 * wp.dot(x2 - x4, eh); d4 = n1 * wp.dot(x3 - x1, eh) + n2 * wp.dot(x3 - x2, eh)
    da = ang - rest[t]
    if da > 3.14159265:                                                                  # the angle wraps at a fold through 180 deg
        da = da - 6.2831853
    if da < -3.14159265:
        da = da + 6.2831853
    ft = -el * (kb[t] * da + kbd[t] * (wp.dot(d1, v[i]) + wp.dot(d2, v[j]) + wp.dot(d3, v[k]) + wp.dot(d4, v[l])))
    wp.atomic_add(f, i, d1 * ft); wp.atomic_add(f, j, d2 * ft); wp.atomic_add(f, k, d3 * ft); wp.atomic_add(f, l, d4 * ft)


@wp.func
def _sd(sdf: wp.array4d(dtype=float), c: int, dim: wp.vec3, q: wp.vec3):
    """trilinear value of grid c at grid coordinates q, outside the grid = far"""
    if q[0] < 0.0 or q[1] < 0.0 or q[2] < 0.0 or q[0] > dim[0] - 1.0 or q[1] > dim[1] - 1.0 or q[2] > dim[2] - 1.0:
        return 1.0
    i = wp.min(int(q[0]), int(dim[0]) - 2); j = wp.min(int(q[1]), int(dim[1]) - 2); k = wp.min(int(q[2]), int(dim[2]) - 2)
    a = q[0] - float(i); b = q[1] - float(j); g = q[2] - float(k)
    c00 = sdf[c, i, j, k] * (1.0 - a) + sdf[c, i + 1, j, k] * a; c10 = sdf[c, i, j + 1, k] * (1.0 - a) + sdf[c, i + 1, j + 1, k] * a
    c01 = sdf[c, i, j, k + 1] * (1.0 - a) + sdf[c, i + 1, j, k + 1] * a; c11 = sdf[c, i, j + 1, k + 1] * (1.0 - a) + sdf[c, i + 1, j + 1, k + 1] * a
    return (c00 * (1.0 - b) + c10 * b) * (1.0 - g) + (c01 * (1.0 - b) + c11 * b) * g


@wp.func
def _sdn(sdf: wp.array4d(dtype=float), c: int, dim: wp.vec3, q: wp.vec3):
    return wp.vec3(_sd(sdf, c, dim, q + wp.vec3(0.5, 0.0, 0.0)) - _sd(sdf, c, dim, q - wp.vec3(0.5, 0.0, 0.0)), _sd(sdf, c, dim, q + wp.vec3(0.0, 0.5, 0.0)) - _sd(sdf, c, dim, q - wp.vec3(0.0, 0.5, 0.0)),
                   _sd(sdf, c, dim, q + wp.vec3(0.0, 0.0, 0.5)) - _sd(sdf, c, dim, q - wp.vec3(0.0, 0.0, 0.5)))


@wp.kernel
def _neighbours(x: wp.array(dtype=wp.vec3), cid: wp.array(dtype=int), active: wp.array(dtype=float), radius: float, nb: wp.array2d(dtype=int)):
    i = wp.tid(); ci = cid[i]; cnt = int(0)
    if active[ci] > 0.0:
        xi = x[i]
        for j in range(x.shape[0]):
            if cid[j] != ci and cnt < nb.shape[1]:
                if wp.length(x[j] - xi) < radius:
                    nb[i, cnt] = j; cnt = cnt + 1
    for k in range(cnt, nb.shape[1]):
        nb[i, k] = -1


@wp.kernel
def _integrate(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), f: wp.array(dtype=wp.vec3), m: wp.array(dtype=float), cid: wp.array(dtype=int), dt: float, g: float, floor_z: float,
               sdf: wp.array4d(dtype=float), sdf_lo: wp.array(dtype=wp.vec3), sdf_dim: wp.array(dtype=wp.vec3), cell: float,
               pose_R: wp.array(dtype=wp.mat33), pose_p: wp.array(dtype=wp.vec3), pose_p0: wp.array(dtype=wp.vec3), pose_v: wp.array(dtype=wp.vec3), active: wp.array(dtype=float),
               margin: float, kc: float, mu_f: float, load: wp.array(dtype=float), rad: wp.array(dtype=float), nb: wp.array2d(dtype=int),
               anchor: wp.array(dtype=wp.vec3), aref: wp.array(dtype=int), aon: wp.array(dtype=float),
               grab: wp.array(dtype=float), gtgt: wp.array(dtype=wp.vec3), gk: wp.array(dtype=float), drag: float):
    i = wp.tid(); c = cid[i]
    if active[c] <= 0.0:                                                                 # not simulated: stays where it is
        v[i] = wp.vec3(0.0, 0.0, 0.0); f[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    xi = x[i]; vi = v[i]; mi = m[i]; F = f[i] + wp.vec3(0.0, 0.0, -g * mi - load[i]); ke = kc * mi / (dt * dt); kdc = 1.4 * wp.sqrt(ke * mi)
    kt = 0.9 * mi / dt                                                                   # friction: stops the sliding velocity within a step while inside the cone
    fsum = float(0.0); nsum = wp.vec3(0.0, 0.0, 0.0); vsum = wp.vec3(0.0, 0.0, 0.0)
    # floor
    if xi[2] < floor_z + margin:
        fn = wp.max(ke * (floor_z + margin - xi[2]) - kdc * vi[2], 0.0); F = F + wp.vec3(0.0, 0.0, fn); fsum = fsum + fn; nsum = nsum + wp.vec3(0.0, 0.0, fn)
    # what it lies on: x_s = R (x - p) + p0
    R = pose_R[c]; xs = R * (xi - pose_p[c]) + pose_p0[c]; q = (xs - sdf_lo[c]) / cell; d = _sd(sdf, c, sdf_dim[c], q)
    if d < margin:
        gr = _sdn(sdf, c, sdf_dim[c], q); gl = wp.length(gr)
        if gl > 1.0e-6:
            n = wp.transpose(R) * (gr / gl); vr = vi - pose_v[c]; vn = wp.dot(vr, n); fn = wp.max(ke * (margin - d) - kdc * vn, 0.0)
            F = F + n * fn; fsum = fsum + fn; nsum = nsum + n * fn; vsum = vsum + pose_v[c] * fn
    # nodes of other cloths
    for k in range(nb.shape[1]):
        j = nb[i, k]
        if j >= 0:
            dv = xi - x[j]; dist = wp.length(dv); d0 = rad[i] + rad[j]
            if dist < d0 and dist > 1.0e-6:
                n = dv / dist; vr = vi - v[j]; vn = wp.dot(vr, n); fn = wp.max(ke * (d0 - dist) - kdc * vn, 0.0)
                F = F + n * fn; fsum = fsum + fn; nsum = nsum + n * fn; vsum = vsum + v[j] * fn
    if fsum > 1.0e-9:
        nl = wp.length(nsum); vr = vi - vsum / fsum
        if nl > 1.0e-9:
            nn = nsum / nl; vr = vr - wp.dot(vr, nn) * nn
        s = wp.length(vr)
        if s > 1.0e-6:
            F = F - vr * (wp.min(mu_f * fsum, kt * s) / s)
    # anchor (static friction of the resting cloth)
    if aon[i] > 0.0:
        ka = mi * ANCH_W * ANCH_W; fa = wp.vec3(0.0, 0.0, 0.0); vb = pose_v[c]
        if aref[i] >= 0:
            fa = ka * (x[aref[i]] + anchor[i] - xi); vb = v[aref[i]]
        else:
            fa = wp.transpose(R) * (ka * (anchor[i] - xs))
        if wp.length(fa) > ANCH_G * mi * g:
            aon[i] = 0.0
        else:
            F = F + fa - 2.0 * mi * ANCH_W * (vi - vb)
    if grab[i] > 0.0:
        F = F + grab[i] * (gk[c] * (gtgt[c] - xi) - 2.0 * wp.sqrt(gk[c] * mi) * vi)
    vi = (vi + dt * F / mi) * (1.0 - drag * dt)
    sp = wp.length(vi)
    if sp > 15.0:                                                                        # a yank cannot throw nodes across the room
        vi = vi * (15.0 / sp)
    x[i] = xi + dt * vi; v[i] = vi; f[i] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def _project(x: wp.array(dtype=wp.vec3), cid: wp.array(dtype=int), which: int, floor_z: float, sdf: wp.array4d(dtype=float), sdf_lo: wp.array(dtype=wp.vec3), sdf_dim: wp.array(dtype=wp.vec3), cell: float,
             pose_R: wp.array(dtype=wp.mat33), pose_p: wp.array(dtype=wp.vec3), pose_p0: wp.array(dtype=wp.vec3), margin: float, dist: wp.array(dtype=float)):
    i = wp.tid(); c = cid[i]
    if c != which:
        return
    xi = x[i]; R = pose_R[c]; q = (R * (xi - pose_p[c]) + pose_p0[c] - sdf_lo[c]) / cell; d = _sd(sdf, c, sdf_dim[c], q); dist[i] = d
    if d < margin:
        gr = _sdn(sdf, c, sdf_dim[c], q); gl = wp.length(gr)
        if gl > 1.0e-6:
            xi = xi + wp.transpose(R) * (gr / gl) * (margin - d)
    if xi[2] < floor_z + margin:
        xi = wp.vec3(xi[0], xi[1], floor_z + margin)
    x[i] = xi


class ClothWorld:
    def __init__(self, cloths, floor_z, device="cuda:0", safety=0.6, zeta=0.1, kbd=0.004, margin=0.006, mu=1.0, drag=3.0, kc=0.003):
        """cloths: list of the npz dicts of data/<scene>/physics/cloth"""
        wp.init(); self.dev = device; self.C = len(cloths); n = [len(z["verts"]) for z in cloths]; self.off = np.concatenate([[0], np.cumsum(n)]).astype(int); self.n = int(self.off[-1])
        V = np.concatenate([z["verts"] for z in cloths]).astype(np.float32); m = np.concatenate([z["mass"] for z in cloths]).astype(np.float64); self.V0 = V
        cid = np.concatenate([np.full(k, c) for c, k in enumerate(n)]).astype(np.int32); self.cid_np = cid
        E = np.concatenate([z["edges"] + self.off[c] for c, z in enumerate(cloths)]); ks = np.concatenate([z["ks"] for z in cloths]).astype(np.float64); L0 = np.concatenate([z["L0"] for z in cloths])
        H = np.concatenate([z["hinge"].astype(np.int64) + self.off[c] for c, z in enumerate(cloths)]); kb0 = np.concatenate([z["kb"] for z in cloths]).astype(np.float64); rest = np.concatenate([z["rest"] for z in cloths])
        ksum = np.zeros(self.n); np.add.at(ksum, E.reshape(-1), np.repeat(ks, 2)); ecid = cid[E[:, 0]]; self.ks_scale = []
        for c in range(self.C):
            dt_c = safety * 2.0 / np.sqrt(2.0 * (ksum / m)[cid == c].max()); sc_ = min(1.0, (dt_c / DT_MIN) ** 2); ks[ecid == c] *= sc_; self.ks_scale.append(float(sc_))
        ksum = np.zeros(self.n); np.add.at(ksum, E.reshape(-1), np.repeat(ks, 2)); wmax2 = 2.0 * (ksum / m).max(); self.dt = float(safety * 2.0 / np.sqrt(wmax2))
        mred = 1.0 / (1.0 / m[E[:, 0]] + 1.0 / m[E[:, 1]]); kd = 2.0 * zeta * np.sqrt(ks * mred)
        # hinges of sliver triangles: stiffness and damping cut so that no hinge is stiffer on a node than a tenth of the spring bound
        X = V.astype(np.float64); x1, x2, x3, x4 = (X[H[:, a]] for a in range(4)); n1 = np.cross(x3 - x1, x4 - x1); n2 = np.cross(x4 - x2, x3 - x2)
        n1 /= np.maximum((n1 ** 2).sum(1, keepdims=True), 1e-18); n2 /= np.maximum((n2 ** 2).sum(1, keepdims=True), 1e-18); e = x4 - x3; el = np.linalg.norm(e, axis=1); eh = e / el[:, None]
        dd = [n1 * el[:, None], n2 * el[:, None], n1 * ((x1 - x4) * eh).sum(1, keepdims=True) + n2 * ((x2 - x4) * eh).sum(1, keepdims=True), n1 * ((x3 - x1) * eh).sum(1, keepdims=True) + n2 * ((x3 - x2) * eh).sum(1, keepdims=True)]
        stiff = np.max(np.stack([el * (d_ ** 2).sum(1) / m[H[:, a]] for a, d_ in enumerate(dd)], 1), 1); kb = np.minimum(kb0, HINGE_CAP * wmax2 / np.maximum(stiff, 1e-12))
        kbd_a = np.minimum(kbd * kb, 0.02 / (self.dt * np.maximum(stiff, 1e-12)))
        # contact radius: no overlap with another cloth in the scan
        from scipy.spatial import cKDTree
        rad = np.full(self.n, R0)
        for c in range(self.C):
            oth = cid != c
            if oth.any(): rad[~oth] = np.minimum(R0, 0.45 * cKDTree(V[oth]).query(V[~oth])[0])
        dims = np.array([z["sdf"].shape for z in cloths]); mx = dims.max(0); sdf = np.ones((self.C, *mx), np.float32)
        for c, z in enumerate(cloths): sdf[c, :dims[c][0], :dims[c][1], :dims[c][2]] = z["sdf"]
        A = lambda a, t: wp.array(np.ascontiguousarray(a), dtype=t, device=device); Z = lambda k, t: wp.zeros(k, dtype=t, device=device)
        self.x = A(V, wp.vec3); self.v = Z(self.n, wp.vec3); self.f = Z(self.n, wp.vec3); self.m = A(m.astype(np.float32), float); self.cid = A(cid, int)
        self.edges = A(E.astype(np.int32), wp.vec2i); self.L0 = A(L0.astype(np.float32), float); self.ks = A(ks.astype(np.float32), float); self.kd = A(kd.astype(np.float32), float)
        self.hinge = A(H.astype(np.int32), wp.vec4i); self.rest = A(rest.astype(np.float32), float); self.kb = A(kb.astype(np.float32), float); self.kbd = A(kbd_a.astype(np.float32), float)
        self.hmin = float(0.4 * np.median(L0)); self.sdf = wp.array(sdf, dtype=float, device=device); self.sdf_lo = A(np.array([z["sdf_lo"] for z in cloths], np.float32), wp.vec3)
        self.sdf_dim = A(dims.astype(np.float32), wp.vec3); self.cell = float(cloths[0]["cell"])
        self.pose_R = A(np.repeat(np.eye(3, dtype=np.float32)[None], self.C, 0), wp.mat33); self.pose_p = Z(self.C, wp.vec3); self.pose_p0 = Z(self.C, wp.vec3); self.pose_v = Z(self.C, wp.vec3)
        self.active = Z(self.C, float); self.load = Z(self.n, float); self.rad = A(rad.astype(np.float32), float); self.nb = wp.full((self.n, NB), -1, dtype=int, device=device)
        self.anchor = Z(self.n, wp.vec3); self.aref = wp.full(self.n, -1, dtype=int, device=device); self.aon = Z(self.n, float); self.dist = Z(self.n, float)
        self.grab = Z(self.n, float); self.gtgt = Z(self.C, wp.vec3); self.gk = Z(self.C, float)
        self.floor_z, self.margin, self.mu, self.drag, self.kc = float(floor_z), float(margin), float(mu), float(drag), float(kc); self.graph = None; self.K = 16; self.m_np = m; self.blocks = 0
        print(f"[cloth_world] {self.C} cloths, {self.n} nodes, {len(E)} springs, {len(H)} hinges ({int((kb < kb0 * 0.999).sum())} sliver hinges cut), dt {self.dt * 1e6:.1f} us ({1 / self.dt:.0f} substeps/s), "
              f"contact radius median {100 * np.median(rad):.2f} cm, nodes under 5 mm {int((rad < 0.005).sum())}, stretch stiffness kept {[round(v, 2) for v in self.ks_scale]}", flush=True)

    # ---- per cloth
    def sl(self, c): return slice(int(self.off[c]), int(self.off[c + 1]))

    def _put(self, arr, c, val, dtype):
        a = arr.numpy(); a[self.sl(c)] = val; arr.assign(a.astype(dtype))

    def set_state(self, c, X): self._put(self.x, c, np.asarray(X, np.float32), np.float32); self._put(self.v, c, 0.0, np.float32)

    def set_support(self, c, A, p, p0, vel=(0, 0, 0)):
        """support pose: world = A (x_scan - p0) + p. Mirrors on the CPU: an array is sent to the GPU only when its value changed (reading
        the arrays back every frame for every cloth cost more than the substeps)."""
        if not hasattr(self, "_pose"): self._pose = [np.repeat(np.eye(3, dtype=np.float32)[None], self.C, 0), np.zeros((self.C, 3), np.float32), np.zeros((self.C, 3), np.float32), np.zeros((self.C, 3), np.float32)]
        for k, (arr, val) in enumerate(((self.pose_R, np.asarray(A, np.float32).T), (self.pose_p, p), (self.pose_p0, p0), (self.pose_v, vel))):
            val = np.asarray(val, np.float32)
            if not np.array_equal(self._pose[k][c], val): self._pose[k][c] = val; arr.assign(self._pose[k])

    def set_active(self, c, on):
        if not hasattr(self, "_act"): self._act = np.zeros(self.C, np.float32)
        if bool(self._act[c] > 0) != bool(on): self._act[c] = 1.0 if on else 0.0; self.active.assign(self._act)

    def project(self, c, n=4):
        """nodes that start inside the support or the floor are moved onto the contact distance; returns the distance to the support before"""
        for _ in range(n):
            wp.launch(_project, dim=self.n, inputs=[self.x, self.cid, c, self.floor_z, self.sdf, self.sdf_lo, self.sdf_dim, self.cell, self.pose_R, self.pose_p, self.pose_p0, self.margin, self.dist], device=self.dev)
        return self.dist.numpy()[self.sl(c)]

    def set_anchors(self, c, on, ref=None):
        """anchor the nodes on[k] of cloth c where they are: in the frame of the support, or (ref[k] >= 0) relative to node ref[k] of another cloth"""
        X = self.x.numpy(); s = self.sl(c); R = self.pose_R.numpy()[c]; p, p0 = self.pose_p.numpy()[c], self.pose_p0.numpy()[c]; ref = np.full(s.stop - s.start, -1) if ref is None else np.asarray(ref)
        an = (X[s] - p) @ R.T + p0; rel = ref >= 0; an[rel] = X[s][rel] - X[ref[rel]]
        self._put(self.anchor, c, an, np.float32); self._put(self.aref, c, ref, np.int32); self._put(self.aon, c, np.asarray(on, np.float32), np.float32)

    def set_load(self, c, newtons): self._put(self.load, c, 0.0 if newtons is None else np.asarray(newtons, np.float32), np.float32)

    def set_grab(self, c, weights=None, target=None, k=0.0):
        self._put(self.grab, c, 0.0 if weights is None else np.asarray(weights, np.float32), np.float32)
        g = self.gk.numpy(); g[c] = 0.0 if weights is None else k; self.gk.assign(g)
        if weights is not None:
            self.set_grab_target(c, target); a = self.aon.numpy(); a[self.sl(c)][np.asarray(weights) > 0] = 0.0; self.aon.assign(a)   # the grabbed nodes come off their anchors

    def set_grab_target(self, c, target):
        if not hasattr(self, "_gt"): self._gt = np.zeros((self.C, 3), np.float32)
        self._gt[c] = target; self.gtgt.assign(self._gt)                                  # CPU mirror: no read-back at every mouse move

    def positions(self, c): return wp.to_torch(self.x)[self.sl(c)]

    def speeds(self, c): return wp.to_torch(self.v)[self.sl(c)].norm(dim=1)

    def anchored(self, c): return int((self.aon.numpy()[self.sl(c)] > 0).sum())

    # ---- all
    def _substeps(self, k):
        for _ in range(k):
            wp.launch(_springs, dim=len(self.L0), inputs=[self.x, self.v, self.edges, self.L0, self.ks, self.kd, self.f], device=self.dev)
            wp.launch(_hinges, dim=len(self.rest), inputs=[self.x, self.v, self.hinge, self.rest, self.kb, self.kbd, self.hmin, self.f], device=self.dev)
            wp.launch(_integrate, dim=self.n, inputs=[self.x, self.v, self.f, self.m, self.cid, self.dt, 9.81, self.floor_z, self.sdf, self.sdf_lo, self.sdf_dim, self.cell,
                                                      self.pose_R, self.pose_p, self.pose_p0, self.pose_v, self.active, self.margin, self.kc, self.mu, self.load, self.rad, self.nb,
                                                      self.anchor, self.aref, self.aon, self.grab, self.gtgt, self.gk, self.drag], device=self.dev)

    def step(self, t_frame, max_sub=3200):
        n = int(np.clip(np.ceil(t_frame / self.dt / self.K), 1, max_sub // self.K))
        if self.graph is None:
            with wp.ScopedCapture(device=self.dev) as cap: self._substeps(self.K)
            self.graph = cap.graph
        for _ in range(n):
            if self.C > 1 and self.blocks % NB_EVERY == 0:
                wp.launch(_neighbours, dim=self.n, inputs=[self.x, self.cid, self.active, NB_R, self.nb], device=self.dev)
            wp.capture_launch(self.graph); self.blocks += 1
        return n * self.K


class ClothView:
    """one cloth of a ClothWorld with the interface the viewer uses"""
    def __init__(self, world, c): self.w, self.c = world, c; self.mass = float(world.m_np[world.sl(c)].sum())
    def set_state(self, X): self.w.set_state(self.c, X)
    def set_support(self, A, p, p0, vel=(0, 0, 0)): self.w.set_support(self.c, A, p, p0, vel)
    def set_active(self, on): self.w.set_active(self.c, on)
    def project(self): return self.w.project(self.c)
    def set_anchors(self, on, ref=None): self.w.set_anchors(self.c, on, ref)
    def set_load(self, newtons=None): self.w.set_load(self.c, newtons)
    def set_grab(self, weights=None, target=None, k=0.0): self.w.set_grab(self.c, weights, target, k)
    def set_grab_target(self, target): self.w.set_grab_target(self.c, target)
    def positions(self): return self.w.positions(self.c)
    def speeds(self): return self.w.speeds(self.c)
    def anchored(self): return self.w.anchored(self.c)
