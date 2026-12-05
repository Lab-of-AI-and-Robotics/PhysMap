"""PhysMap demo viewer: drag, press and pull the objects of a mapped room in a Gaussian-splat map with the physical parameters
PhysMap estimated (density, Young's modulus, Poisson's ratio).

Rendering: gsplat. Rigid bodies: PyBullet at 240 Hz. Deformable objects and cloth: explicit solvers in NVIDIA Warp (soft_fem.py,
cloth_world.py).

Rigid bodies. Every movable object is a rigid body: the convex parts (VHACD) of its scan mesh, mass = estimated density x a 5 mm
shell, friction 0.5. The floor is a plane, the rest of the room is static (boxes in room_0, a triangle mesh in office_1; in the
real capture the scanned floor is part of the triangle mesh). The
colliders settle once at the start and each object's Gaussians are attached to its body in the settled pose, so the scene shows
exactly as mapped. An object that rests on another one rides on it until it is grabbed.

Deformable objects. The rule of the paper: an object with an estimated modulus above 90 MPa is a rigid body, below it is
deformable. The foam cushions (E about 0.1 MPa) get a tetrahedral FEM (stable Neo-Hookean with the estimated E, nu and density)
that runs in the frame of their rigid body. A left-drag presses a sphere of FINGER_R into the cushion at up to PRESS_V, limited to
PRESS_N newtons. The nodes within PIN_D of the support are held. SOFT=0 turns this off.

Cloth. A blanket is fabric of 15 MPa and limp only because it is thin: a shell of springs and hinges with the estimated E, nu and
density and a thickness set by hand (2 mm). Until it is grabbed it rides on its support as a rigid body. A left-drag pulls the
nodes near the grab point. CLOTH=0 turns this off.

Controls
  left-drag on an object     slide it along the floor (with Shift: lift it)
  left-drag on a cushion     press it (with Shift: move it)          [ and ]   press force
  left-drag on a blanket     pull it (with Shift: lift it)
  left-drag elsewhere        orbit        right- or middle-drag: pan        wheel or w / x: zoom        1-4: views
  space: pause / run     r: reset     t: stage times     v: record an mp4     s: screenshot     h: help     q or Esc: quit
Hovering shows the estimates of the object under the mouse.

Usage
  python viewer.py                       room_0
  SCENE=office_1 python viewer.py        office_1
  SCENE=real python viewer.py            our own capture of a lab room
  RES=1600x900 python viewer.py          window size
  FREE_CAM=1 SCENE=real python viewer.py no limit of the camera to the capture path
  CHECK=1 python viewer.py               headless test: drift at rest, every object pushed, every cushion pressed, every cloth pulled
                                         (images and a video in out/<scene>/)"""
import json, os, time
import numpy as np, torch, cv2, trimesh, pybullet as pb
from gsplat import rasterization

import scene                                                                         # SCENE selects the scene (scene.py)
SC = scene.C; D = scene.OUT; P = f"{D}/physics"; GSP = os.environ.get("GSP", scene.MAP_FINAL if os.path.exists(scene.MAP_FINAL) else scene.MAP); OUT = os.environ.get("OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", scene.SCENE)); os.makedirs(OUT, exist_ok=True)
CHECK = os.environ.get("CHECK") == "1"; W, H = [int(v) for v in os.environ.get("RES", "1280x720").split("x")]
GRAB = float(os.environ.get("GRAB", 8.0)); FOV = float(os.environ.get("FOV", 70.0)); BGC = (0.16, 0.16, 0.18); dev = "cuda"; HZ = 240
EYE_POLY = np.array(SC["eye_poly"]) if SC.get("eye_poly") else None; EYE_EDGES = []
if EYE_POLY is not None:
    for _i in range(len(EYE_POLY)):                                                      # outward normal of every edge of the convex polygon
        _a, _b = EYE_POLY[_i], EYE_POLY[(_i + 1) % len(EYE_POLY)]; _n = np.array([(_b - _a)[1], -(_b - _a)[0]]); _n /= np.linalg.norm(_n)
        EYE_EDGES.append((_a, _n if _n @ (EYE_POLY.mean(0) - _a) < 0 else -_n))
CAP = json.load(open(f"{D}/capture_path.json")) if os.path.exists(f"{D}/capture_path.json") and os.environ.get("FREE_CAM") != "1" else None
CAP_P, CAP_R = (np.array(CAP["points"]), CAP["radius"]) if CAP else (None, 0.0)
GAIN, GAMMA = [float(v) for v in os.environ.get("GRADE", SC["grade"]).split(",")]
FLOOR_Z = SC["floor_plane"]; ROOM_C = np.array(SC["room_c"]); _x0, _x1, _y0, _y1 = SC["room"] or (SC["mesh_box"][0][0], SC["mesh_box"][1][0], SC["mesh_box"][0][1], SC["mesh_box"][1][1])
EYE_LO, EYE_HI = np.array([_x0 + 0.3, _y0 + 0.3, SC["eye_z"][0]]), np.array([_x1 - 0.3, _y1 - 0.3, SC["eye_z"][1]])

objs = json.load(open(f"{P}/objects.json")); g = torch.load(GSP, map_location="cpu", weights_only=False)
assert g["group_names"][1:] == [o["group"] for o in objs], (g["group_names"], [o["group"] for o in objs])
L = g["labels"].numpy().astype(np.int64)

# ---------------------------------------------------------------- physics
pb.connect(pb.DIRECT); pb.setGravity(0, 0, -9.81); pb.setPhysicsEngineParameter(fixedTimeStep=1.0 / HZ, numSolverIterations=50)
plane = pb.createMultiBody(0, pb.createCollisionShape(pb.GEOM_PLANE), basePosition=[0, 0, FLOOR_Z]); pb.changeDynamics(plane, -1, lateralFriction=0.6, restitution=0.05)
BG = None                                                                            # static colliders: a triangle mesh, boxes, or both
if os.path.exists(f"{P}/bg_collider_cut.obj"):
    BG = pb.createMultiBody(0, pb.createCollisionShape(pb.GEOM_MESH, fileName=f"{P}/bg_collider_cut.obj", flags=pb.GEOM_FORCE_CONCAVE_TRIMESH)); pb.changeDynamics(BG, -1, lateralFriction=0.6, restitution=0.05)
if os.path.exists(f"{P}/static_boxes.json"):
    SB = json.load(open(f"{P}/static_boxes.json")); he = [((np.array(o_["hi"]) - o_["lo"]) / 2).tolist() for o_ in SB]; ce = [((np.array(o_["hi"]) + o_["lo"]) / 2).tolist() for o_ in SB]
    for i in range(0, len(SB), 16):                                                  # PyBullet takes at most 16 shapes per body
        BOXES = pb.createMultiBody(0, pb.createCollisionShapeArray([pb.GEOM_BOX] * len(SB[i:i + 16]), halfExtents=he[i:i + 16], collisionFramePositions=ce[i:i + 16]))
        pb.changeDynamics(BOXES, -1, lateralFriction=0.6, restitution=0.05); BG = BOXES if BG is None else BG
bodies, com0, info = [], [], {}
for o in objs:
    c = np.array(o["com"], np.float64); dz = FLOOR_Z - o["bottom"] if o["bottom"] < FLOOR_Z + 0.05 else 0.0   # only floor-standing objects are put on the plane
    sc_ = SC.get("collider_scale", {}).get(o["group"], 1.0)
    cs = pb.createCollisionShape(pb.GEOM_MESH, fileName=f"{P}/{o['group']}_vhacd.obj", meshScale=[sc_] * 3, collisionFramePosition=(-sc_ * c + [0, 0, dz + (1 - sc_) * (o["bottom"] - c[2])]).tolist())
    b = pb.createMultiBody(baseMass=float(o["mass_shell"]), baseCollisionShapeIndex=cs, basePosition=c.tolist())
    pb.changeDynamics(b, -1, lateralFriction=o["friction"], restitution=0.05, rollingFriction=0.0005, spinningFriction=0.002, linearDamping=0.04, angularDamping=0.04,
                      activationState=pb.ACTIVATION_STATE_ENABLE_SLEEPING)
    bodies.append(b); com0.append(c); info[b] = o
com0 = np.array(com0)
PAIRS, FIX, PARENT0 = set(), {}, {}
WORLD = -1; REST_ON = {k: (WORLD if v == "world" else v) for k, v in SC["rest_on"].items()}; by_name = {info[b]["group"]: b for b in bodies}; by_name[WORLD] = WORLD
depth = lambda a, b: min((c[8] for c in pb.getClosestPoints(a, b, 0.02)), default=1.0)


def fix_to(child, parent):
    cp_, cq = pb.getBasePositionAndOrientation(child)
    if parent == WORLD: FIX[child] = (pb.createConstraint(child, -1, -1, -1, pb.JOINT_FIXED, [0, 0, 0], [0, 0, 0], cp_, [0, 0, 0, 1], cq), parent)
    else:
        pp, pq = pb.getBasePositionAndOrientation(parent); ip, iq = pb.invertTransform(pp, pq); rp, rq = pb.multiplyTransforms(ip, iq, cp_, cq)
        FIX[child] = (pb.createConstraint(parent, -1, child, -1, pb.JOINT_FIXED, [0, 0, 0], rp, [0, 0, 0], rq, [0, 0, 0, 1]), parent)
    pb.setCollisionFilterPair(child, BG, -1, -1, 0)


def free(child):
    if child in FIX: pb.removeConstraint(FIX.pop(child)[0]); pb.setCollisionFilterPair(child, BG, -1, -1, 1); pb.changeDynamics(child, -1, activationState=pb.ACTIVATION_STATE_WAKE_UP)


def descends(b, anc):
    while b in FIX:
        b = FIX[b][1]
        if b == anc: return True
    return False


for i, a in enumerate(bodies):
    for b in bodies[i + 1:]:
        if depth(a, b) < -0.005: PAIRS.add((a, b)); pb.setCollisionFilterPair(a, b, -1, -1, 0)
PAIRS0 = set(PAIRS)
SUPPORTS = SC.get("supports", True)                                                     # False: every object rests on the static collider
for b in bodies:
    if not SUPPORTS: break
    o = info[b]; part = [x for pr in PAIRS0 if b in pr for x in pr if x != b and info[x]["bottom"] < o["bottom"] - 0.01]
    if o["group"] in REST_ON: PARENT0[b] = by_name[REST_ON[o["group"]]]
    elif o["bottom"] > FLOOR_Z + 0.05 and part: PARENT0[b] = min(part, key=lambda x: np.linalg.norm(np.array(info[x]["com"])[:2] - np.array(o["com"])[:2]))
GB = json.load(open(f"{D}/groups.json"))
for b in bodies:
    o = info[b]
    if not SUPPORTS or b in PARENT0 or o["bottom"] <= FLOOR_Z + 0.05: continue
    c = np.array(o["com"]); cand = [x for x in bodies if x != b and info[x]["bottom"] < o["bottom"] - 0.01 and PARENT0.get(x) != b
                                    and np.all(np.array(GB[info[x]["group"]]["bbox_min"])[:2] <= c[:2]) and np.all(np.array(GB[info[x]["group"]]["bbox_max"])[:2] >= c[:2])]
    if cand:
        par = min(cand, key=lambda x: np.prod(np.array(GB[info[x]["group"]]["bbox_max"]) - np.array(GB[info[x]["group"]]["bbox_min"])))
        PARENT0[b] = par; pr = (min(b, par), max(b, par)) if bodies.index(min(b, par, key=bodies.index)) == bodies.index(b) else (par, b)
        pr = (b, par) if bodies.index(b) < bodies.index(par) else (par, b); PAIRS.add(pr); PAIRS0.add(pr); pb.setCollisionFilterPair(pr[0], pr[1], -1, -1, 0)
for c_, p_ in PARENT0.items(): fix_to(c_, p_)
print("[viewer] resting on: " + ", ".join(f"{info[c_]['group']} -> {info[p_]['group'] if p_ != WORLD else 'held in place'}" for c_, p_ in PARENT0.items()), flush=True)
loose = [info[b]["group"] for b in bodies if SUPPORTS and info[b]["bottom"] > FLOOR_Z + 0.05 and b not in PARENT0]
if loose: print("[viewer] above the floor without a support (will drop):", loose, flush=True)


SLEEP_T, SLEEP_V, SLEEP_W = 1.0, 0.01, 0.05; CALM = {}                                   # a body slower than 1 cm/s and 0.05 rad/s (2.9 deg/s) for 1 s is put to sleep


def sleep_tick(dt, held=None):
    """called every frame. Bullet lets a body sleep only when its whole island is slow, which bodies that overlap or lean on each
    other never reach. Here every body sleeps on its own. It wakes when something moving touches it or when it is grabbed."""
    n = 0
    for b in bodies:
        v, w = pb.getBaseVelocity(b); slow = b != held and np.linalg.norm(v) < SLEEP_V and np.linalg.norm(w) < SLEEP_W; t = CALM.get(b, 0.0)
        if not slow: CALM[b] = 0.0; continue
        if t <= SLEEP_T and t + dt > SLEEP_T: pb.resetBaseVelocity(b, [0, 0, 0], [0, 0, 0]); pb.changeDynamics(b, -1, activationState=pb.ACTIVATION_STATE_SLEEP)
        CALM[b] = t + dt; n += t + dt > SLEEP_T
    return n


def update_pairs():
    """called every frame: separated pairs collide again"""
    for pr in list(PAIRS):
        a, b = pr
        if FIX.get(a, (0, None))[1] == b or FIX.get(b, (0, None))[1] == a: continue
        if depth(a, b) > 0.01: PAIRS.discard(pr); pb.setCollisionFilterPair(a, b, -1, -1, 1)


def released(b):
    """mouse let go of b: still inside a non-colliding partner -> it rests there"""
    cand = [(depth(*pr), x) for pr in PAIRS if b in pr for x in pr if x != b and not descends(x, b)]
    cand = [c for c in cand if c[0] < -0.002]
    if cand: pb.resetBaseVelocity(b, [0, 0, 0], [0, 0, 0]); fix_to(b, min(cand)[1])


SETTLE = 2.0
for _ in range(int(SETTLE * HZ)): pb.stepSimulation()
rest = [pb.getBasePositionAndOrientation(b) for b in bodies]                            # settled poses: the reference of the Gaussians and of reset


def reset():
    for c_ in list(FIX): pb.removeConstraint(FIX.pop(c_)[0]); pb.setCollisionFilterPair(c_, BG, -1, -1, 1)
    for b, (p, q) in zip(bodies, rest):
        pb.resetBasePositionAndOrientation(b, p, q); pb.resetBaseVelocity(b, [0, 0, 0], [0, 0, 0]); pb.changeDynamics(b, -1, activationState=pb.ACTIVATION_STATE_WAKE_UP); CALM[b] = 0.0
    for pr in PAIRS0 - PAIRS: PAIRS.add(pr); pb.setCollisionFilterPair(pr[0], pr[1], -1, -1, 0)
    for c_, p_ in PARENT0.items(): fix_to(c_, p_)


# ---------------------------------------------------------------- Gaussians: static part first, the objects' slice rewritten every frame
st = np.where(L == 0)[0]; ob = np.where(L > 0)[0]; gid0 = L[ob] - 1; NS, NO = len(st), len(ob)
T = lambda k: torch.cat([g[k][torch.as_tensor(st)], g[k][torch.as_tensor(ob)]]).float().to(dev)
means, quats, scales, opac, cols = T("means"), torch.nn.functional.normalize(T("quats"), dim=1), T("scales"), T("opacities").reshape(-1), T("colors")
def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1); w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


R1 = slice(NS, NS + NO); gid = torch.as_tensor(gid0, device=dev)
P0 = torch.tensor([p for p, _ in rest], dtype=torch.float32, device=dev); Q0 = torch.tensor([(q[3], q[0], q[1], q[2]) for _, q in rest], dtype=torch.float32, device=dev)
R0 = torch.tensor(np.array([np.reshape(pb.getMatrixFromQuaternion(q), (3, 3)) for _, q in rest]), dtype=torch.float32, device=dev)
Mo = torch.einsum("nji,nj->ni", R0[gid], means[R1] - P0[gid])                           # offsets in the settled body frame
Qo = qmul(Q0[gid] * torch.tensor([1.0, -1, -1, -1], device=dev), quats[R1])
bgcol = torch.tensor(BGC, dtype=torch.float32, device=dev)[None]
print(f"[viewer] {NS} static + {NO} object Gaussians, {len(bodies)} bodies, masses " + ", ".join(f"{o['group']} {o['mass_shell']:.0f} kg" for o in objs), flush=True)


def pose_gaussians():
    P_ = np.zeros((len(bodies), 3), np.float32); R = np.zeros((len(bodies), 3, 3), np.float32); Qb = np.zeros((len(bodies), 4), np.float32)
    for k, b in enumerate(bodies):
        p, q = pb.getBasePositionAndOrientation(b); P_[k] = p; R[k] = np.reshape(pb.getMatrixFromQuaternion(q), (3, 3)); Qb[k] = (q[3], q[0], q[1], q[2])
    Rt, Pt, Qt = (torch.tensor(a, device=dev) for a in (R, P_, Qb))
    means[R1] = torch.einsum("nij,nj->ni", Rt[gid], Mo) + Pt[gid]; quats[R1] = qmul(Qt[gid], Qo)
    for cl in cloth.values():                                                           # a cloth that has been taken off its rigid body
        if cl["on"]: means[cl["a"]] = cl["m"]; quats[cl["a"]] = cl["q"]


# ---------------------------------------------------------------- deformable objects (FEM in the frame of the rigid body)
SOFTJ = json.load(open(f"{P}/soft.json"))["objects"] if os.path.exists(f"{P}/soft.json") and os.environ.get("SOFT", "1") == "1" else {}
FINGER_STEP = 0.008                                                                      # m the press ball moves per quarter frame at most
STIFF_SUB = 1000
PRESS_N = float(os.environ.get("PRESS_N", 80)); FINGER_R = float(os.environ.get("FINGER_R", 0.08)); PIN_D = 0.025; soft = {}
CLOTHJ = json.load(open(f"{P}/cloth.json")) if os.path.exists(f"{P}/cloth.json") and os.environ.get("CLOTH", "1") == "1" else {}
cloth = {}; GRAB_K = float(os.environ.get("GRAB_K", 120.0))
if SOFTJ or CLOTHJ:
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import warp as warp                                                                   # not wp: the window loop has a variable of that name
    from scipy.spatial import cKDTree
    from embed import TetGSDeformer, _R_to_quat
    from soft_fem import SoftBody, _tet_forces, _integrate
    from cloth_world import ClothWorld, ClothView
    Msc = means[R1].clone(); Qsc = quats[R1].clone()                                      # the object Gaussians as trained (scan frame)
    thin = lambda X, v: X[np.unique(np.floor(X / v).astype(np.int64), axis=0, return_index=True)[1]]
    TREE = {b: cKDTree(thin(Msc[gid == k].cpu().numpy(), 0.015)) for k, b in enumerate(bodies)}; TREE_BG = cKDTree(thin(means[:NS].cpu().numpy(), 0.02))
if any(v["fem"] for v in SOFTJ.values()):

    class RestFrameBody(SoftBody):                                                       # no gravity, no floor or box: held by its pinned nodes
        def _substeps(self, k):
            for _ in range(k):
                warp.launch(_tet_forces, dim=len(self.T), inputs=[self.x, self.v, self.tets, self.Dm_inv, self.vol, self.mu, self.lam, self.kd, self.f], device=self.dev)
                warp.launch(_integrate, dim=self.n, inputs=[self.x, self.v, self.f, self.inv_m, self.m, self.dt, 0.0, self.box_lo, self.box_hi, self.floor_z,
                                                          self.ke, self.kdc, self.mbar, 0.6, self.fparam, self.finger_f, self.grab, self.gtgt, self.gk, self.damp], device=self.dev)

    for k, b in enumerate(bodies):
        o = info[b]; sj = SOFTJ.get(o["group"])
        if not sj or not sj["fem"]: continue
        z = np.load(f"{P}/soft/{o['group']}.npz"); idx = torch.where(gid == k)[0]
        sb = RestFrameBody(z["verts"], z["tets"], o["young_modulus"], o["poisson_ratio"], o["density"], (0, 0, 0), (0, 0, 0), -1e9)
        de = TetGSDeformer({"means": Msc[idx].clone(), "quats": Qsc[idx].clone(), "scales": scales[R1][idx].clone(), "opacities": opac[R1][idx].clone(), "colors": cols[R1][idx].clone()},
                           torch.tensor(z["verts"], dtype=torch.float32), torch.tensor(z["tets"].astype(np.int64)), device=dev)
        soft[b] = dict(sb=sb, de=de, idx=idx, k=k, smax=1.3 * de.scales0.max(1, keepdim=True).values, awake=False, t=0.0, inv_m=1.0 / sb.m.numpy(), V0=z["verts"].astype(np.float64), stiff=bool(sj.get("stiff")))
    print(f"[viewer] deformable (FEM): {[info[b]['group'] for b in soft]}; deformable by the 90 MPa rule but kept rigid: {[g_ for g_, v in SOFTJ.items() if not v['fem']]}", flush=True)


def frame_of(b):
    """A, p, p0 with world = A (x_scan - p0) + p for the Gaussians and tetrahedra of body b (WORLD: the static scan)"""
    if b == WORLD: return np.eye(3), np.zeros(3), np.zeros(3)
    k = bodies.index(b); p, q = pb.getBasePositionAndOrientation(b); p0, q0 = rest[k]
    return np.reshape(pb.getMatrixFromQuaternion(q), (3, 3)) @ np.reshape(pb.getMatrixFromQuaternion(q0), (3, 3)).T, np.array(p), np.array(p0)


def soft_pin(b, d_press=None):
    """hold the nodes of b that lie within PIN_D of another object or of the background; returns how many"""
    so = soft[b]; A, p, p0 = frame_of(b); Xw = (so["V0"] - p0) @ A.T + p; pin = TREE_BG.query(Xw, distance_upper_bound=PIN_D)[0] < PIN_D
    lo, hi = Xw.min(0) - PIN_D, Xw.max(0) + PIN_D
    for x in bodies:
        if x == b or (x in cloth and cloth[x]["on"]): continue
        a0, a1 = pb.getAABB(x)
        if np.any(np.array(a0) > hi) or np.any(np.array(a1) < lo): continue
        Ax, px, p0x = frame_of(x); pin |= TREE[x].query((Xw - px) @ Ax + p0x, distance_upper_bound=PIN_D)[0] < PIN_D
    if pin.sum() < 10 and d_press is not None:                                           # held in the air: the quarter farthest along the press direction
        t = (Xw - Xw.mean(0)) @ d_press; pin = t > np.quantile(t, 0.75)
    so["sb"].inv_m.assign(np.where(pin, 0.0, so["inv_m"]).astype(np.float32)); so["pin"] = pin; return int(pin.sum())


TIMING = os.environ.get("TIMING", "1") == "1"; TM = dict(rigid=0.0, fem=0.0, gs=0.0, render=0.0, show=0.0); PRESS_V = 0.30
tick = lambda: (torch.cuda.synchronize(), time.perf_counter())[1] if TIMING else time.perf_counter()   # t toggles the stage times of the window


def soft_show(b):
    """Gaussians of b from its tetrahedra: centres by the barycentric weights, orientation by the rotation of the tetrahedron (polar
    part of its deformation gradient, one SVD per tetrahedron). The scales stay, which saves the SVD per Gaussian of
    TetGSDeformer.deform."""
    so = soft[b]; k = so["k"]; de = so["de"]; tv = so["sb"].positions()[de.tets]; m_ = (de.bary[:, :, None] * tv[de.tet_id]).sum(1)
    U, _, Vh = torch.linalg.svd(torch.bmm((tv[:, 1:] - tv[:, :1]).transpose(1, 2), de.Dm_inv)); U[:, :, 2] *= torch.where(torch.det(U @ Vh) < 0, -1.0, 1.0)[:, None]
    q_ = torch.where(de.inside[:, None], qmul(_R_to_quat(U @ Vh)[de.tet_id], de.quats0), de.quats0)
    Mo[so["idx"]] = (m_ - P0[k]) @ R0[k]; Qo[so["idx"]] = qmul((Q0[k] * torch.tensor([1.0, -1, -1, -1], device=dev)).expand(len(q_), 4), q_)


def soft_frame(dt, pr):
    """one frame of the deformable objects; pr = the running press (dict b, e, d, t, p, F) or None"""
    for b, so in soft.items():
        on = pr is not None and pr["b"] == b and not pr.get("dead"); sb = so["sb"]
        if not (on or so["awake"]): continue
        t0 = tick()
        if on:
            A, p, p0 = frame_of(b); so["awake"] = True; so["t"] = 0.0
            for _ in range(4):
                fc = pr["e"] + pr["d"] * (pr["t"] - FINGER_R - 0.003 + pr["p"]); st = fc - pr.get("c", fc); n_ = np.linalg.norm(st)
                fc = fc if n_ <= FINGER_STEP else pr["c"] + st * (FINGER_STEP / n_); pr["c"] = fc
                sb.set_finger(((fc - p) @ A + p0).tolist(), FINGER_R)
                ns = sb.step(dt / 4, (STIFF_SUB if so["stiff"] else 800) // 4); pr["F"] = float(-(sb.finger_force(ns) @ (pr["d"] @ A)))
                vf = 0.003 if so["stiff"] and pr["F"] > 0 else PRESS_V
                pr["p"] = float(np.clip(pr["p"] + vf * np.clip((PRESS_N - pr["F"]) / (0.3 * PRESS_N), -1, 1) * min(dt / 4, ns * sb.dt), 0.0, 0.20))
        elif not so["stiff"]: sb.step(dt)
        X = sb.positions(); bad = not bool(torch.isfinite(X).all()) or float((X - torch.tensor(so["V0"], dtype=torch.float32, device=dev)).norm(dim=1).max()) > 0.6
        if bad:
            sb.reset(); so["awake"] = False; print(f"[viewer] FEM of {info[b]['group']} diverged, reset", flush=True)
            if on: pr["dead"] = True; on = False
        t1 = tick()
        with torch.no_grad(): soft_show(b)
        if bad: continue
        if not on:
            so["t"] += dt; X = sb.positions(); disp = float((X - torch.tensor(so["V0"], dtype=torch.float32, device=dev)).norm(dim=1).max())
            if (so["t"] > 0.3 and disp < 5e-4) or so["t"] > 6.0 or so["stiff"]:
                sb.reset(); so["awake"] = False
                with torch.no_grad(): soft_show(b)
        TM["fem"] += t1 - t0; TM["gs"] += tick() - t1


def press_t(b, e, d, hp):
    """distance along the mouse ray at which the press ball first meets the cushion: the collider hit, or the first tetrahedron node within the
    ball's radius of the ray if that comes earlier (a collider can lie inside the cage)"""
    A, p, p0 = frame_of(b); w = (soft[b]["V0"] - p0) @ A.T + p - e; t = w @ d; near = (np.linalg.norm(w - t[:, None] * d, axis=1) < FINGER_R) & (t > 0)
    return float(min(np.linalg.norm(hp - e), t[near].min() if near.any() else 1e9))


def soft_reset():
    for b, so in soft.items():
        so["sb"].reset(); so["awake"] = False
        with torch.no_grad(): soft_show(b)


# ---------------------------------------------------------------- cloth (cloth_world.py)
def tri_frames(X, F):
    """(T,3,3) with columns: first edge, in-plane normal to it, face normal"""
    a = X[F[:, 0]]; t = torch.nn.functional.normalize(X[F[:, 1]] - a, dim=1); n = torch.nn.functional.normalize(torch.cross(X[F[:, 1]] - a, X[F[:, 2]] - a, dim=1), dim=1)
    return torch.stack([t, torch.cross(n, t, dim=1), n], 2)


CZ = []
for g_, cj in CLOTHJ.items():
    b = by_name[g_]; k = bodies.index(b); z = np.load(f"{P}/cloth/{g_}.npz"); CZ.append(z); idx = torch.where(gid == k)[0]; Fc = torch.tensor(z["faces"].astype(np.int64), device=dev)
    # each Gaussian of the map is bound to the triangle with the nearest centre: barycentric coordinates of its foot point and its height
    Vc = z["verts"].astype(np.float64); Fn = z["faces"].astype(np.int64); Xg = Msc[idx].cpu().numpy().astype(np.float64); a_, b_, c_ = (Vc[Fn[:, j]] for j in range(3))
    nrm = np.cross(b_ - a_, c_ - a_); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True); g_tri = cKDTree((a_ + b_ + c_) / 3).query(Xg)[1]; g_h = ((Xg - a_[g_tri]) * nrm[g_tri]).sum(1)
    uv = np.einsum("nij,nj->ni", np.linalg.pinv(np.stack([b_ - a_, c_ - a_], 2))[g_tri], Xg - g_h[:, None] * nrm[g_tri] - a_[g_tri]); g_bary = np.concatenate([1 - uv.sum(1, keepdims=True), uv], 1)
    cloth[b] = dict(c=len(CZ) - 1, mold=cj.get("mold", True), hide_fill=g_ in SC.get("cloth_hide_fill", ()), rig=None, idx=idx, a=idx + NS, k=k, sup=WORLD if cj["support"] == "static" else by_name[cj["support"]], on=False, awake=False, t=0.0, V0=z["verts"].astype(np.float64), F=Fc,
                    B0=tri_frames(torch.tensor(z["verts"], device=dev), Fc), tri=torch.tensor(g_tri, device=dev), bary=torch.tensor(g_bary, dtype=torch.float32, device=dev),
                    h=torch.tensor(g_h, dtype=torch.float32, device=dev), q0=Qsc[idx].clone(), thick=cj["thick"], kids=[], m=None, q=None, sp=None, moving=False, loads=None)
    fl = torch.where((scales[R1][idx].min(1).values == 0.001) & (opac[R1][idx] == 0.9))[0]
    if cloth[b]["sup"] == WORLD:                                                        # on the static scan: colour of the static Gaussians within 0.5 m
        lo_, hi_ = Msc[idx].min(0).values - 0.5, Msc[idx].max(0).values + 0.5; sup_i = torch.where(((means[:NS] >= lo_) & (means[:NS] <= hi_)).all(1))[0].cpu().numpy(); SM, SCc = means[:NS], cols[:NS]
    else: sup_i = torch.where(gid == bodies.index(cloth[b]["sup"]))[0].cpu().numpy(); SM, SCc = Msc, cols[R1]
    nn = cKDTree(SM[sup_i].cpu().numpy()).query(Msc[idx][fl].cpu().numpy(), k=8)[1]; cloth[b].update(fl=fl, fl_col=SCc[torch.as_tensor(sup_i[nn], device=dev)].mean(1), fl_col0=cols[R1][idx][fl].clone(),
                                                                                                          fl_m=Msc[idx][fl].clone(), fl_q=Qsc[idx][fl].clone())
if cloth:
    CW = ClothWorld(CZ, FLOOR_Z + 0.01, mu=1.0)
    for cl in cloth.values(): cl["cs"] = ClothView(CW, cl["c"])
    print(f"[viewer] cloth: {[info[b]['group'] for b in cloth]}", flush=True)


def cloth_show(b):
    cl = cloth[b]; X = cl["cs"].positions(); B = tri_frames(X, cl["F"]); tv = X[cl["F"]][cl["tri"]]
    cl["m"] = (cl["bary"][:, :, None] * tv).sum(1) + cl["h"][:, None] * B[cl["tri"], :, 2]; cl["q"] = qmul(_R_to_quat(B @ cl["B0"].transpose(1, 2))[cl["tri"]], cl["q0"])
    A, p, p0 = (torch.tensor(v_, dtype=torch.float32, device=dev) for v_ in frame_of(cl["sup"])); fl = cl["fl"]                    # the fill under it follows the support
    cl["m"][fl] = (cl["fl_m"] - p0) @ A.T + p; cl["q"][fl] = qmul(_R_to_quat(A[None]).expand(len(fl), 4), cl["fl_q"])


def cloth_loads(b):
    """weight of the objects still resting on the cloth (fixed to its support, not moved since the cloth was taken up), on the nodes under them"""
    cl = cloth[b]; W = np.zeros(len(cl["V0"]), np.float32); keep = []
    for c_, p_c, nodes in cl["kids"]:
        if FIX.get(c_, (0, None))[1] != cl["sup"]: continue
        keep.append((c_, p_c, nodes)); W[nodes] += 9.81 * (soft[c_]["sb"].mass if c_ in soft else info[c_]["mass_shell"]) / len(nodes)
    if len(keep) != len(cl["kids"]) or cl.get("loads") is None:
        cl["awake"] = cl["awake"] or len(keep) != len(cl["kids"]); cl["t"] = 0.0; cl["cs"].set_load(W); cl["loads"] = True
    cl["kids"] = keep


def cloth_rigid(b, force=False):
    """a cloth still carried by its rigid body: its nodes follow that body (they are obstacles for the other cloths)"""
    cl = cloth[b]; A, p, p0 = frame_of(b)
    if force or cl["rig"] is None or np.abs(p - cl["rig"][0]).max() > 1e-4 or np.abs(A - cl["rig"][1]).max() > 1e-4:
        cl["cs"].set_state((cl["V0"] - p0) @ A.T + p); cl["rig"] = (p.copy(), A.copy())


def cloth_take(b):
    """first grab: the cloth leaves its rigid body (which carried it on its support) and is simulated from where it is"""
    cl = cloth[b]; A, p, p0 = frame_of(b); Xw = (cl["V0"] - p0) @ A.T + p; cs = cl["cs"]; sup = cl["sup"]; cl["kids"] = []; cl["loads"] = None; later = []
    for c_ in [c_ for c_, (_, par) in list(FIX.items()) if par == b]:                    # what rested on it:
        if c_ in cloth: later.append(c_); continue                                      # another cloth becomes a simulated cloth too and lies on this one
        Ac, pc, p0c = frame_of(c_); nodes = np.where(TREE[c_].query((Xw - pc) @ Ac + p0c, distance_upper_bound=0.05)[0] < 0.05)[0]   # a cushion now rests on the support and weighs on the cloth
        free(c_); fix_to(c_, sup)
        if sup != WORLD:
            pr = (c_, sup) if bodies.index(c_) < bodies.index(sup) else (sup, c_)
            if pr not in PAIRS: PAIRS.add(pr); pb.setCollisionFilterPair(pr[0], pr[1], -1, -1, 0)
        if len(nodes): cl["kids"].append((c_, np.array(pb.getBasePositionAndOrientation(c_)[0]), nodes))
    free(b); pb.changeDynamics(b, -1, mass=0); pb.setCollisionFilterGroupMask(b, -1, 0, 0)
    pb.setCollisionFilterPair(b, BG, -1, -1, 0)
    As, ps, p0s = frame_of(sup); cs.set_state(Xw); cs.set_support(As, ps, p0s); dist = cs.project(); cloth_loads(b)
    # static friction: every node that lies on something is anchored there (cloth_world.py). On its support: in the support's frame.
    # A cloth without a mould of its own shape in its support (it lies on another cloth): relative to the nearest node of that cloth.
    Xn = cs.positions().cpu().numpy(); Xall = CW.x.numpy(); oth = CW.cid_np != cl["c"]; ref = np.full(len(Xn), -1); on = dist < 0.016
    if not cl["mold"] and oth.any():
        dj, j = cKDTree(Xall[oth]).query(Xn); near = dj < 0.05; ref[near] = np.where(oth)[0][j[near]]; on = on | near
    cs.set_anchors(on, ref); cs.set_active(True); cl.update(on=True, awake=True, t=0.0, sp=(ps.copy(), As.copy())); cols[cl["a"][cl["fl"]]] = cl["fl_col"]
    if cl["hide_fill"]: cl["fl_op"] = opac[cl["a"][cl["fl"]]].clone(); opac[cl["a"][cl["fl"]]] = 0.0
    with torch.no_grad(): cloth_show(b)
    for c_ in later: free(c_); cloth_take(c_)


def cloth_frame(dt):
    live = []
    for b, cl in cloth.items():
        cs = cl["cs"]
        if not cl["on"]: cloth_rigid(b); cs.set_active(False); continue
        As, ps, p0s = frame_of(cl["sup"]); grabbed = S_CG.get("b") == b
        if np.abs(ps - cl["sp"][0]).max() > 1e-3 or np.abs(As - cl["sp"][1]).max() > 2e-3: cl["awake"] = True; cl["t"] = 0.0; cl["sp"] = (ps.copy(), As.copy())   # its support moved
        cloth_loads(b); cs.set_support(As, ps, p0s, pb.getBaseVelocity(cl["sup"])[0] if cl["sup"] != WORLD else (0, 0, 0))
        if cl["awake"] or grabbed: live.append(b)
    if live and any(cl["on"] and b not in live for b, cl in cloth.items()):               # a sleeping cloth wakes when a moving one comes within 5 cm of its box
        Xall = CW.x.numpy(); box = {b: (Xall[CW.sl(cl["c"])].min(0) - 0.05, Xall[CW.sl(cl["c"])].max(0) + 0.05) for b, cl in cloth.items() if cl["on"]}
        for b, cl in cloth.items():
            if cl["on"] and b not in live and any(np.all(box[b][0] <= box[a][1]) and np.all(box[a][0] <= box[b][1]) and cloth[a]["moving"] for a in live):
                cl["awake"] = True; cl["t"] = 0.0; live.append(b)
    for b, cl in cloth.items():
        if cl["on"]: cl["cs"].set_active(b in live)
    if not live: return
    t0 = tick(); CW.step(dt); t1 = tick()
    for b in live:
        cl = cloth[b]; cs = cl["cs"]; grabbed = S_CG.get("b") == b
        with torch.no_grad(): cloth_show(b)
        sp = cs.speeds(); med = float(sp.median()); cl["moving"] = grabbed or med > 0.015 or float(sp.quantile(0.95)) > 0.08; cl["t"] = 0.0 if cl["moving"] else cl["t"] + dt
        cl["t2"] = 0.0 if grabbed or med > 0.01 else cl.get("t2", 0.0) + dt
        cl["t3"] = 0.0 if grabbed or med > 0.05 else cl.get("t3", 0.0) + dt
        if cl["t"] > 0.6 or cl["t2"] > 3.0 or cl["t3"] > 6.0: cl["awake"] = False; cl["moving"] = False; cl["t2"] = cl["t3"] = 0.0                                           # at rest: it stops being simulated until it is grabbed, its support moves or a moving cloth comes near
    TM["fem"] += t1 - t0; TM["gs"] += tick() - t1


def cloth_grab(b, hp):
    if not cloth[b]["on"]: cloth_take(b)
    cl = cloth[b]; X = cl["cs"].positions().cpu().numpy(); d = np.linalg.norm(X - hp, axis=1); w = (d < 0.06).astype(np.float32)
    if w.sum() < 3: w[np.argsort(d)[:5]] = 1.0
    cl["cs"].set_grab(w / w.sum(), hp, GRAB_K); cl["awake"] = True; cl["t"] = 0.0; S_CG.update(b=b)


def cloth_drop():
    if "b" in S_CG: cloth[S_CG.pop("b")]["cs"].set_grab(None)


def cloth_reset():
    cloth_drop()
    for b, cl in cloth.items():
        if cl["on"]: pb.changeDynamics(b, -1, mass=float(info[b]["mass_shell"])); pb.setCollisionFilterGroupMask(b, -1, 1, -1); cols[cl["a"][cl["fl"]]] = cl["fl_col0"]
        if cl["on"] and cl["hide_fill"]: opac[cl["a"][cl["fl"]]] = cl["fl_op"]
        if cl["on"] and b not in FIX: pb.setCollisionFilterPair(b, BG, -1, -1, 1)
        cl.update(on=False, awake=False, kids=[], moving=False, loads=None); cs = cl["cs"]; cs.set_active(False); cs.set_load(None); cs.set_anchors(np.zeros(len(cl["V0"]))); cloth_rigid(b, force=True)


S_CG = {}                                                                                # the cloth held by the mouse


# ---------------------------------------------------------------- camera (orbit around a target, z up, OpenCV camera axes)
class Cam:
    def __init__(s, eye, tgt): s.set(eye, tgt)

    def set(s, eye, tgt):
        s.t = np.array(tgt, float); d = np.array(eye, float) - s.t; s.dist = np.linalg.norm(d)
        s.yaw = np.arctan2(d[1], d[0]); s.pitch = np.arcsin(d[2] / s.dist)

    def eye(s):
        e = np.clip(s.t + s.dist * np.array([np.cos(s.pitch) * np.cos(s.yaw), np.cos(s.pitch) * np.sin(s.yaw), np.sin(s.pitch)]), EYE_LO, EYE_HI)
        for _ in range(3 if EYE_POLY is not None else 0):                                # a room that is not along the axes: back inside its polygon, edge by edge
            for a_, n_ in EYE_EDGES:
                d_ = (e[:2] - a_) @ n_
                if d_ > 0: e[:2] -= d_ * n_
        if CAP_P is not None:
            d_ = np.linalg.norm(CAP_P - e, axis=1); k_ = int(np.argmin(d_))
            if d_[k_] > CAP_R: e = CAP_P[k_] + (e - CAP_P[k_]) * (CAP_R / d_[k_])
        return e

    def axes(s):
        e = s.eye(); z = s.t - e; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(z, x); return e, np.stack([x, y, z], 1)

    def mats(s):
        e, Rw = s.axes(); vm = np.eye(4); vm[:3, :3] = Rw.T; vm[:3, 3] = -Rw.T @ e; f = 0.5 * W / np.tan(np.radians(FOV) / 2)
        return vm, np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])

    def ray(s, u, v):
        e, Rw = s.axes(); f = 0.5 * W / np.tan(np.radians(FOV) / 2); d = Rw @ np.array([(u - W / 2) / f, (v - H / 2) / f, 1.0]); return e, d / np.linalg.norm(d)

    def project(s, X):
        vm, K = s.mats(); q = vm[:3, :3] @ np.asarray(X, float) + vm[:3, 3]
        return None if q[2] < 0.05 else (int(K[0, 0] * q[0] / q[2] + K[0, 2]), int(K[1, 1] * q[1] / q[2] + K[1, 2]))


PRESETS = {ord(str(k + 1)): (e, t) for k, (e, t) in enumerate(SC["presets"])}
cam = Cam(*PRESETS[ord("1")])


def render():
    vm, K = cam.mats()
    with torch.no_grad():
        pose_gaussians()
        img, alpha, _ = rasterization(means, quats, scales, opac, cols, torch.tensor(vm, dtype=torch.float32, device=dev)[None],
                                      torch.tensor(K, dtype=torch.float32, device=dev)[None], W, H, near_plane=0.15)
        img = (img[0].clamp(0, 1) * GAIN).clamp(0, 1) ** GAMMA + (1 - alpha[0]) * bgcol
    return np.ascontiguousarray((img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[..., ::-1])


def label_of(b):
    o = info[b]
    kind = f"  |  cloth (shell, {1000 * cloth[b]['thick']:.0f} mm thick by hand)" if b in cloth else "  |  soft body (FEM)" + (", dents under 0.1 mm by hand" if soft[b]["stiff"] else "") if b in soft else "  |  rigid body" + ("" if not o["young_modulus"] < 9e7 else " (E below 90 MPa, too stiff to dent by hand)")
    return f"{o['name']}  |  {o['material']}{kind}  |  {o['mass_shell']:.1f} kg  |  density {o['density']:.0f} kg/m^3  |  E {o['young_modulus']:.1e} Pa  |  nu {o['poisson_ratio']:.2f}"


if CHECK:                                                                                # headless test
    from scipy.spatial.transform import Rotation as _R
    import imageio.v2 as iio
    t0 = time.time(); render(); torch.cuda.synchronize(); t0 = time.time()
    for _ in range(20): render()
    torch.cuda.synchronize(); print(f"[check] render {1000 * (time.time() - t0) / 20:.1f} ms/frame at {W}x{H}", flush=True)
    for b, (p0, q0) in zip(bodies, rest):
        print(f"[check] settling ({SETTLE} s): {info[b]['group']:12s} {100 * np.linalg.norm(np.array(p0) - com0[bodies.index(b)]):4.1f} cm, {np.degrees(_R.from_quat(q0).magnitude()):4.1f} deg (collider only)", flush=True)
    for _ in range(3 * HZ): pb.stepSimulation()
    for b, (p0, q0) in zip(bodies, rest):
        p, q = pb.getBasePositionAndOrientation(b); dq = (_R.from_quat(q) * _R.from_quat(q0).inv()).magnitude()
        print(f"[check] 3 s more at rest: {info[b]['group']:12s} moved {100 * np.linalg.norm(np.array(p) - np.array(p0)):4.2f} cm, turned {np.degrees(dq):4.2f} deg", flush=True)
    SPEED = float(os.environ.get("SPEED", 1.5)); vid = iio.get_writer(f"{OUT}/check_pushes.mp4", fps=30, codec="libx264", quality=8); grid = []
    for b, c in zip(bodies, com0):
        if b in PARENT0: continue                                                       # resting objects ride on their support
        reset(); pb.stepSimulation(); o = info[b]; d = ROOM_C - c[:2]; d = d / np.linalg.norm(d) if np.linalg.norm(d) > 0.5 else np.array([0, -1.0])
        eye = c + np.array([-d[1], d[0], 0]) * 2.6 + [0, 0, 1.0]; cam.set(eye, c + np.r_[d * 0.4, -0.25])   # side view of the push
        before = render(); pb.resetBaseVelocity(b, [*(SPEED * d), 0], [0, 0, 0])
        for k in range(3 * 30):
            for _ in range(HZ // 30): pb.stepSimulation()
            fr = render(); cv2.putText(fr, f"{o['name']}: pushed at {SPEED} m/s, {o['mass_shell']:.0f} kg", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA); vid.append_data(fr[..., ::-1])
        after = render(); p, q = pb.getBasePositionAndOrientation(b); p0, q0 = rest[bodies.index(b)]; mv = np.linalg.norm(np.array(p)[:2] - np.array(p0)[:2]); tilt = np.degrees((_R.from_quat(q) * _R.from_quat(q0).inv()).magnitude())
        others = [info[x]["group"] for x, (px, _) in zip(bodies, rest) if x != b and np.linalg.norm(np.array(pb.getBasePositionAndOrientation(x)[0]) - np.array(px)) > 0.01]
        print(f"[check] push {o['group']:12s} {o['mass_shell']:5.1f} kg: slid {100 * mv:5.1f} cm, tilt {tilt:5.1f} deg, others moved: {others or 'none'}", flush=True)
        grid.append(np.concatenate([cv2.resize(before, (480, 270)), cv2.resize(after, (480, 270))], 1))
    reset(); rows = []
    for b, so in soft.items():                                                           # press every cushion toward its support for 3 s, then let go for 2 s
        n_pin = soft_pin(b); V0 = so["V0"]; pin = so["pin"]; c = V0.mean(0); d = V0[pin].mean(0) - c if n_pin else np.array([0, 0, -1.0]); d /= np.linalg.norm(d)
        A, p, p0 = frame_of(b); cw = (c - p0) @ A.T + p; dw = A @ d; ext = float(-((V0 - c) @ d).min()); e = cw - dw * 1.3
        eye = cw - dw * 0.9 + np.array([-dw[1], dw[0], 0]) * 0.9 + [0, 0, 0.5]; cam.set(eye, cw); im0 = render()
        pr = dict(b=b, e=e, d=dw, t=1.3 - ext, p=0.0, F=0.0); torch.cuda.synchronize(); t0 = time.time(); Fs = []
        for k in range(90): soft_frame(1 / 30, pr); Fs.append(pr["F"])
        torch.cuda.synchronize(); ms = 1000 * (time.time() - t0) / 90; X = so["sb"].positions().cpu().numpy(); dent = np.linalg.norm(X - V0, axis=1).max(); im1 = render()
        so["sb"].set_finger(None); k = 0
        while so["awake"] and k < 240: soft_frame(1 / 30, None); k += 1
        im2 = render(); rows.append(np.concatenate([cv2.resize(i_, (427, 240)) for i_ in (im0, im1, im2)], 1))
        print(f"[check] press {info[b]['group']:10s} E {info[b]['young_modulus']:.2e}: {so['sb'].n} nodes, {n_pin} held, dt {so['sb'].dt * 1e6:.0f} us, {ms:5.1f} ms/frame (FEM + Gaussians), "
              f"force {np.mean(Fs[-15:]):5.1f} N, finger travel {100 * pr['p']:4.1f} cm, largest node shift {100 * dent:4.1f} cm, at rest again after {k / 30:.1f} s", flush=True)
    if rows: cv2.imwrite(f"{OUT}/check_soft.png", np.concatenate(rows, 0)); print(f"[check] rest / pressed / released -> {OUT}/check_soft.png", flush=True)
    reset(); soft_reset()
    for b, cl in cloth.items():                                                          # the cloth: taken up at its top, pulled 0.9 m toward the room centre, let go
        A, p, p0 = frame_of(b); Xw = (cl["V0"] - p0) @ A.T + p; cw = Xw.mean(0); d = ROOM_C - cw[:2]; d /= np.linalg.norm(d); top = Xw[np.argmax(Xw[:, 2])]
        cam.set(cw + np.r_[d * 1.9, 0.9] + np.r_[-d[1], d[0], 0] * 0.8, cw + np.r_[d * 0.4, -0.2]); ims = [render()]; stat = []
        def run(T, tgt=None):
            torch.cuda.synchronize(); t0 = time.time(); n = int(T * 30)
            for k in range(n):
                if tgt is not None: cl["cs"].set_grab_target(top + tgt * min(1.0, (k + 1) / (n * 0.7)))
                cloth_frame(1 / 30)
            torch.cuda.synchronize(); X = cl["cs"].positions().cpu().numpy(); sp = cl["cs"].speeds().cpu().numpy(); ims.append(render())
            return 1000 * (time.time() - t0) / n, 100 * np.median(np.linalg.norm(X - Xw, axis=1)), 100 * np.linalg.norm(X - Xw, axis=1).max(), 100 * np.median(sp), X
        cloth_take(b); ms, md, mx, sp, _ = run(3.0); print(f"[check] cloth {info[b]['group']}: taken off its rigid body, 3 s without touching it: moved median {md:.1f} cm, max {mx:.1f} cm, speed median {sp:.1f} cm/s, asleep {not cl['awake']}, {ms:.1f} ms/frame, loads from {[info[c_]['group'] for c_, _, _ in cl['kids']]}, anchored nodes {cl['cs'].anchored()} of {len(cl['V0'])}, cloths simulated {[info[x]['group'] for x in cloth if cloth[x]['on']]}", flush=True)
        cloth_grab(b, top); ms, md, mx, sp, X = run(2.0, np.r_[d * 0.9, 0.25]); L = np.linalg.norm(X[z_["edges"][:, 0]] - X[z_["edges"][:, 1]], axis=1) / z_["L0"] if (z_ := np.load(f"{P}/cloth/{info[b]['group']}.npz")) else None
        print(f"[check] cloth pulled 0.9 m in 1.4 s and held: moved median {md:.1f} cm, max {mx:.1f} cm, edge strain {100 * (L.min() - 1):.0f} to {100 * (L.max() - 1):.0f}%, {ms:.1f} ms/frame", flush=True)
        cloth_drop(); k = 0; ms, md, mx, sp, X = run(1.0)
        while cl["awake"] and k < 8: ms, md, mx, sp, X = run(1.0); k += 1
        print(f"[check] cloth let go: asleep after {k + 1} s: {not cl['awake']}, moved median {md:.1f} cm, lowest node {X[:, 2].min():.3f} (floor {FLOOR_Z}), highest {X[:, 2].max():.3f}, speed median {sp:.1f} cm/s", flush=True)
        ims.append(render()); cv2.imwrite(f"{OUT}/check_cloth_{info[b]['group']}.png", np.concatenate([np.concatenate([cv2.resize(i_, (640, 360)) for i_ in ims[j:j + 2]], 1) for j in (0, 2)], 0)); print(f"[check] before, 3 s free / pulled, let go -> {OUT}/check_cloth_{info[b]['group']}.png", flush=True)
        cloth_reset(); reset()
    vid.close(); cv2.imwrite(f"{OUT}/check_pushes.png", np.concatenate(grid, 0)); print(f"[check] -> {OUT}/check_pushes.png, {OUT}/check_pushes.mp4", flush=True)
    raise SystemExit

# ---------------------------------------------------------------- window
WIN = f"PhysMap demo: {scene.SCENE} (h = help)"
cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
S = dict(mode=None, last=(0, 0), grab=None, running=True, help=True, rec=None, mouse=(0, 0), press=None)
HELP = ["left-drag object: slide it (+Shift: lift)    left-drag cushion: press it (+Shift: move it)    left-drag blanket: pull it (+Shift: lift)    [ ]: press force    left-drag: orbit    right/middle-drag: pan    wheel or w/x: zoom",
        "space: pause/run    r: reset    1-4: views    t: stage times    v: record mp4    s: screenshot    q: quit"]


def pick(u, v):
    e, d = cam.ray(u, v); hit = pb.rayTest(e.tolist(), (e + 30 * d).tolist())[0]; th = float(np.linalg.norm(np.array(hit[3]) - e)) if hit[0] >= 0 else 1e9
    for b, cl in cloth.items():                                                          # a cloth off its rigid body: the nearest of its nodes close to the ray
        if not cl["on"]: continue
        X = cl["cs"].positions().cpu().numpy(); w = X - e; t = w @ d; ok = (np.linalg.norm(w - t[:, None] * d, axis=1) < 0.03) & (t > 0)
        if ok.any() and t[ok].min() < th + 0.02: return (b, X[np.where(ok)[0][np.argmin(t[ok])]].copy(), e, d)
    return (hit[0], np.array(hit[3]), e, d) if hit[0] in info else (None, None, e, d)


def drag_target(x, y, flags, hp, zf):
    e, d = cam.ray(x, y)
    if flags & cv2.EVENT_FLAG_SHIFTKEY: t = ((hp - e) @ zf) / max(d @ zf, 1e-3)
    elif d[2] < -0.02 if e[2] > hp[2] else d[2] > 0.02: t = (hp[2] - e[2]) / d[2]
    else: return None
    tg = e + t * d; off = tg - hp; n = np.linalg.norm(off[:2])
    if n > 3.0: tg[:2] = hp[:2] + off[:2] * 3.0 / n
    return tg


def on_mouse(ev, x, y, flags, _):
    S["mouse"] = (x, y)
    if ev == cv2.EVENT_LBUTTONDOWN:
        b, hp, e, d = pick(x, y)
        if b in cloth:
            cloth_grab(b, hp); S.update(mode="cgrab", cgrab=(b, cam.axes()[1][:, 2].copy(), hp.copy()), running=True)
        elif b in soft and not flags & cv2.EVENT_FLAG_SHIFTKEY:
            soft_pin(b, d); S.update(mode="press", press=dict(b=b, e=e, d=d, t=press_t(b, e, d, hp), p=0.0, F=0.0), running=True)
        elif b is not None:
            p, q = pb.getBasePositionAndOrientation(b); ip, iq = pb.invertTransform(p, q); local = pb.multiplyTransforms(ip, iq, hp.tolist(), [0, 0, 0, 1])[0]
            free(b); pb.changeDynamics(b, -1, activationState=pb.ACTIVATION_STATE_WAKE_UP)
            cid = pb.createConstraint(b, -1, -1, -1, pb.JOINT_POINT2POINT, [0, 0, 0], local, hp.tolist())
            pb.changeConstraint(cid, hp.tolist(), maxForce=GRAB * info[b]["mass_shell"] * 9.81)
            S.update(mode="grab", grab=(cid, b, local, cam.axes()[1][:, 2].copy(), hp.copy()), running=True)
        else: S["mode"] = "orbit"
    elif ev in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN): S["mode"] = "pan"
    elif ev in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
        if S["grab"]: pb.removeConstraint(S["grab"][0]); released(S["grab"][1]); S["grab"] = None
        if S["press"]: soft[S["press"]["b"]]["sb"].set_finger(None); S["press"] = None
        if S["mode"] == "cgrab": cloth_drop()
        S["mode"] = None
    elif ev == cv2.EVENT_MOUSEWHEEL:
        fl = flags - (1 << 32) if flags >= (1 << 31) else flags
        cam.dist = float(np.clip(cam.dist * (0.9 if (fl >> 16) > 0 else 1.1), 0.3, 15))
    elif ev == cv2.EVENT_MOUSEMOVE:
        dx, dy = x - S["last"][0], y - S["last"][1]
        if S["mode"] == "cgrab":
            b, zf, hp = S["cgrab"]; tg = drag_target(x, y, flags, hp, zf)
            if tg is not None: cloth[b]["cs"].set_grab_target(tg); S["ctgt"] = tg
        elif S["mode"] == "grab":
            cid, b, local, zf, hp = S["grab"]; tg = drag_target(x, y, flags, hp, zf)
            if tg is not None: pb.changeConstraint(cid, tg.tolist(), maxForce=GRAB * info[b]["mass_shell"] * 9.81)
        elif S["mode"] == "orbit":
            cam.yaw -= 0.006 * dx; cam.pitch = float(np.clip(cam.pitch + 0.006 * dy, -0.2, 1.5))
        elif S["mode"] == "pan":
            _, Rw = cam.axes(); cam.t -= 0.0015 * cam.dist * (dx * Rw[:, 0] + dy * Rw[:, 1])
    S["last"] = (x, y)


cv2.setMouseCallback(WIN, on_mouse)
print("[viewer] READY. Left-drag an object to pull it, h for help.", flush=True)
FPS_MIN = float(os.environ.get("FPS_MIN", 25)); GOV_MIN = 0.3; GOV = 1.0
acc, last, fps = 0.0, time.perf_counter(), 0.0
while True:
    now = time.perf_counter(); dt = min(now - last, 1 / 15); fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
    GOV = max(GOV_MIN, GOV * 0.9) if now - last > 1 / FPS_MIN else min(1.0, GOV * 1.03) if now - last < 1 / (FPS_MIN + 8) else GOV; last = now
    tm_prev = dict(TM); TM.update(rigid=0.0, fem=0.0, gs=0.0); t0 = tick()
    if S["running"]:
        acc += dt; n = int(acc * HZ); acc -= n / HZ
        for _ in range(min(n, 16)): pb.stepSimulation()
        update_pairs(); S["asleep"] = sleep_tick(dt, S["grab"][1] if S["grab"] else None); TM["rigid"] = tick() - t0
        if S["press"]: S["press"]["e"], S["press"]["d"] = cam.ray(*S["mouse"])
        soft_frame(dt * GOV, S["press"]); cloth_frame(dt * GOV)
        if S["press"] and S["press"].get("dead"): S["press"] = None; S["mode"] = None
    t1 = tick(); img = render(); TM["render"] = tick() - t1; t2 = time.perf_counter()
    if S["grab"]:
        cid, b, local, zf, hp = S["grab"]; p, q = pb.getBasePositionAndOrientation(b); wp = pb.multiplyTransforms(p, q, local, [0, 0, 0, 1])[0]
        a, c = cam.project(wp), cam.project(pb.getConstraintInfo(cid)[7])
        if a and c: cv2.line(img, a, c, (0, 212, 255), 2, cv2.LINE_AA); cv2.circle(img, a, 5, (0, 212, 255), -1, cv2.LINE_AA)
        txt = label_of(b)
    elif S["press"] and "c" in S["press"]:                                               # finger outline and press force
        pr = S["press"]; a = cam.project(pr["c"]); vm, K = cam.mats(); zc = (vm[:3, :3] @ pr["c"] + vm[:3, 3])[2]
        if a and zc > 0.05: cv2.circle(img, a, max(2, int(K[0, 0] * FINGER_R / zc)), (0, 212, 255), 2, cv2.LINE_AA)
        txt = f"pressing {info[pr['b']]['name']}: {pr['F']:.0f} N (limit {PRESS_N:.0f} N)   " + label_of(pr["b"])
    else:
        b = pick(*S["mouse"])[0] if S["mode"] is None else None; txt = label_of(b) if b is not None else ""
    lines = [f"{'running' if S['running'] else 'paused'}   {fps:4.1f} FPS{'   REC' if S['rec'] else ''}{f'   cushions and cloth at {GOV:.2f} x real time' if GOV < 0.99 else ''}"] + ([txt] if txt else []) + (HELP if S["help"] else [])
    if TIMING: lines.insert(1, f"ms per frame: rigid physics {1e3 * TM['rigid']:.1f} ({S.get('asleep', 0)} of {len(bodies)} asleep)   cushion and cloth {1e3 * TM['fem']:.1f}   their Gaussians {1e3 * TM['gs']:.1f}   render {1e3 * TM['render']:.1f}   text + window {1e3 * tm_prev['show']:.1f}")
    for k, s in enumerate(lines):
        cv2.putText(img, s, (12, 26 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, s, (12, 26 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if S["rec"] is not None: S["rec"].append_data(img[..., ::-1])
    if S.get("n", 0) and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1: break
    cv2.imshow(WIN, img); k = cv2.waitKey(1) & 0xFF; S["n"] = S.get("n", 0) + 1; TM["show"] = time.perf_counter() - t2
    if k in (ord("q"), 27): break
    if k == ord(" "): S["running"] = not S["running"]
    elif k == ord("r"): reset(); soft_reset(); cloth_reset()
    elif k in (ord("["), ord("]")): PRESS_N = float(np.clip(PRESS_N * (1.5 if k == ord("]") else 1 / 1.5), 5, 500)); print(f"[viewer] press limit {PRESS_N:.0f} N", flush=True)
    elif k in PRESETS: cam.set(*PRESETS[k])
    elif k == ord("h"): S["help"] = not S["help"]
    elif k == ord("t"): TIMING = not TIMING
    elif k == ord("w"): cam.dist = max(0.3, cam.dist * 0.9)
    elif k == ord("x"): cam.dist = min(15, cam.dist * 1.1)
    elif k == ord("s"): f = f"{OUT}/shot_{time.strftime('%H%M%S')}.png"; cv2.imwrite(f, img); print("[viewer] saved", f, flush=True)
    elif k == ord("v"):
        if S["rec"] is None:
            import imageio.v2 as iio; f = f"{OUT}/rec_{time.strftime('%H%M%S')}.mp4"; S["rec"] = iio.get_writer(f, fps=30, codec="libx264", quality=8); print("[viewer] recording", f, flush=True)
        else: S["rec"].close(); S["rec"] = None; print("[viewer] recording saved", flush=True)
if S["rec"] is not None: S["rec"].close()
cv2.destroyAllWindows(); pb.disconnect()
