// Interactive drag demo of the project page: a Gaussian-splat map (Replica room_0, or the real room of our capture) whose objects are
// rigid bodies with the parameters PhysMap estimated. Rendering: three.js + Spark. Physics: Rapier (WASM).
// The foam cushions also deform under a press of the mouse: a tetrahedral FEM on WebGPU (demo_soft.js) with their estimated modulus.
// The blankets are cloth (demo_cloth.js). Without WebGPU both stay rigid bodies.
// Data: static/demo/<scene>/ (scene.json, *.splat, soft.bin, cloth.bin, and for the real room the static triangle colliders *.bin).
// Loaded on demand by demo.js. The scene is z up.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh, SplatFileType, utils } from "@sparkjsdev/spark";
import { createSoftSim } from "./demo_soft.js";
import { addClothWorld } from "./demo_cloth.js";
import RAPIER from "https://cdn.jsdelivr.net/npm/@dimforge/rapier3d-compat@0.14.0/rapier.es.js";

const DT = 1 / 120, MAX_SUB = 4, GRAB = 8.0, GRAB_W = 25.0, FLOOR_MU = 0.6, SETTLE = 2.0;
const VER = "?v=20261205c", EYE_Z = -0.45;                // data version (cache); lowest camera height: above the sofas, so an orbit does not end inside one
const FPS_MIN = 25, GOV_MIN = 0.3;                       // below FPS_MIN the deformable objects get less simulated time per frame (down to GOV_MIN x real time)
const SOLID = 0xffffffff, GHOST = 0x00010000;            // collision groups: with everything / with nothing (still hit by the mouse ray)

export async function start(container, base, onProgress = () => {}) {
  const say = (t) => onProgress(t);
  say("Loading physics");
  await RAPIER.init();
  const S = await (await fetch(base + "scene.json" + VER)).json();

  // ------------------------------------------------------------ renderer
  const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setClearColor(0x29292e);
  container.appendChild(renderer.domElement);
  renderer.domElement.style.cssText = "width:100%;height:100%;display:block;touch-action:none;border-radius:10px;";
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(48, 16 / 9, 0.08, 60);
  camera.up.set(0, 0, 1);
  scene.add(camera);
  const spark = new SparkRenderer({ renderer });
  camera.add(spark);                                     // Spark keeps centres as float16 relative to this node: precise near the camera
  const V3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);
  const lo = V3(S.room.lo), hi = V3(S.room.hi); lo.z = Math.max(lo.z, S.eye_z !== undefined ? S.eye_z : EYE_Z);
  const eyeEdges = [];                                    // rooms that are not along the axes: the camera also stays inside a convex polygon (outward normal of every edge)
  if (S.eye_poly) {
    const P = S.eye_poly, cx = P.reduce((a, p) => a + p[0], 0) / P.length, cy = P.reduce((a, p) => a + p[1], 0) / P.length;
    P.forEach((a, k) => { const b = P[(k + 1) % P.length]; let nx = b[1] - a[1], ny = -(b[0] - a[0]); const l = Math.hypot(nx, ny); nx /= l; ny /= l; const s = nx * (cx - a[0]) + ny * (cy - a[1]) < 0 ? 1 : -1; eyeEdges.push([a[0], a[1], s * nx, s * ny]); });
  }
  // a real capture: the eye stays within capture_radius of the path the scanning camera took (a handheld scan looks right only near it)
  const CAPP = S.capture_path ? S.capture_path.map(V3) : null, CAPR = S.capture_radius || 0.6;
  const clampEye = (p) => {
    p.clamp(lo, hi); for (let it = 0; it < 2; it++) for (const [ax, ay, nx, ny] of eyeEdges) { const d = (p.x - ax) * nx + (p.y - ay) * ny; if (d > 0) { p.x -= d * nx; p.y -= d * ny; } }
    if (CAPP) { let q = CAPP[0], dq = Infinity; for (const c of CAPP) { const d = p.distanceTo(c); if (d < dq) { dq = d; q = c; } } if (dq > CAPR) p.lerp(q, 1 - CAPR / dq); }
  };
  const view0 = S.presets.length ? S.presets[0] : [[0.1, 1.1, -0.25], [3.6, 1.0, -1.15]];
  camera.position.copy(V3(view0[0]));
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(V3(view0[1]));
  controls.enableDamping = true; controls.dampingFactor = 0.12; controls.minDistance = 0.3; controls.maxDistance = 7.0;
  controls.zoomSpeed = 0.8; controls.rotateSpeed = 0.6; controls.maxPolarAngle = Math.PI * 0.56;
  const resize = () => {
    const w = container.clientWidth, h = container.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(container); resize();

  // ------------------------------------------------------------ splats
  say("Loading the scene (0%)");
  const meshes = [];
  for (const t of S.bg) {
    const m = new SplatMesh({ url: base + t.file + VER, fileType: SplatFileType.SPLAT });
    m.position.set(t.centre[0], t.centre[1], t.centre[2]); scene.add(m); meshes.push(m);
  }
  const resp = await fetch(base + "objects.splat" + VER);
  const total = +resp.headers.get("Content-Length") || 0, reader = resp.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    if (total) say(`Loading the scene (${Math.round((100 * got) / total)}%)`);
  }
  const buf = new Uint8Array(got); { let o = 0; for (const c of chunks) { buf.set(c, o); o += c.length; } }
  const O = S.objects, idx = {};
  O.forEach((o, i) => {
    idx[o.group] = i;
    o.mesh = new SplatMesh({ fileBytes: buf.slice(o.splat_start * 32, (o.splat_start + o.splat_count) * 32), fileType: SplatFileType.SPLAT, fileName: o.group + ".splat" });
    scene.add(o.mesh); meshes.push(o.mesh);
  });
  for (const fr of S.free || []) {                        // objects that are no rigid bodies (the plush of the real room: a soft body lying free), their splats relative to a centre
    fr.bytes = new Uint8Array(await (await fetch(base + fr.file + VER)).arrayBuffer());
    fr.mesh = new SplatMesh({ fileBytes: fr.bytes.slice(), fileType: SplatFileType.SPLAT, fileName: fr.file }); fr.mesh.position.set(fr.centre[0], fr.centre[1], fr.centre[2]); scene.add(fr.mesh); meshes.push(fr.mesh);
  }
  say("Preparing the scene");
  await Promise.all(meshes.map((m) => m.initialized));

  // ------------------------------------------------------------ physics
  const MULT = RAPIER.CoefficientCombineRule.Multiply;   // friction of a pair = product, as in the desktop viewers (PyBullet). Rapier's default, the mean,
  const world = new RAPIER.World({ x: 0, y: 0, z: -9.81 });   // turned the office chairs' 0.08 (casters) into 0.34 on the floor: they slid 1 to 11 cm instead of rolling away
  world.timestep = DT;
  const fixedBody = world.createRigidBody(RAPIER.RigidBodyDesc.fixed());
  if (S.floor_box !== false) world.createCollider(RAPIER.ColliderDesc.cuboid(30, 30, 0.5).setTranslation(0, 0, S.floor_z - 0.5).setFriction(FLOOR_MU).setRestitution(0.05).setFrictionCombineRule(MULT), fixedBody);
  for (const m of S.meshes || []) {                       // static triangle colliders (real room: smoothed floor field and background mesh): float32 vertices, uint32 indices
    const b = await (await fetch(base + m.file + VER)).arrayBuffer();
    world.createCollider(RAPIER.ColliderDesc.trimesh(new Float32Array(b, 0, m.nv * 3), new Uint32Array(b, m.nv * 12, m.nt * 3), RAPIER.TriMeshFlags ? RAPIER.TriMeshFlags.FIX_INTERNAL_EDGES : undefined).setFriction(FLOOR_MU).setRestitution(0.05).setFrictionCombineRule(MULT), fixedBody);
  }
  if (S.walls) {                                          // a real capture: walls along the edge of its scanned floor (30 cm out), so nothing leaves the scan and objects bounce back
    const Wp = S.walls, n = Wp.length, T = 0.15, Hh = 1.5;
    for (let k = 0; k < n; k++) {
      const a = Wp[k], b = Wp[(k + 1) % n], dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy); if (L < 1e-3) continue;
      const nx = dy / L, ny = -dx / L, th = Math.atan2(dy, dx);   // outward normal of the counter-clockwise outline
      world.createCollider(RAPIER.ColliderDesc.cuboid(L / 2 + T, T, Hh).setTranslation((a[0] + b[0]) / 2 + nx * T, (a[1] + b[1]) / 2 + ny * T, S.floor_z + Hh)
        .setRotation({ x: 0, y: 0, z: Math.sin(th / 2), w: Math.cos(th / 2) }).setFriction(0.3).setRestitution(0.5), fixedBody);
    }
  }
  for (const b of S.static_boxes) {
    const h = [0, 1, 2].map((k) => (b.hi[k] - b.lo[k]) / 2), c = [0, 1, 2].map((k) => (b.hi[k] + b.lo[k]) / 2);
    world.createCollider(RAPIER.ColliderDesc.cuboid(h[0], h[1], h[2]).setTranslation(c[0], c[1], c[2]).setFriction(FLOOR_MU).setRestitution(0.05).setFrictionCombineRule(MULT), fixedBody);
  }
  const byCollider = new Map();                           // collider handle -> object index
  const soft = []; let softSim = null, press = null;      // deformable objects (below), the running press
  O.forEach((o, i) => {
    const d = [0, 1, 2].map((k) => o.box[1][k] - o.box[0][k]), m = o.mass;
    const desc = (o.parent === "world" ? RAPIER.RigidBodyDesc.fixed() : RAPIER.RigidBodyDesc.dynamic())
      .setTranslation(o.pos[0], o.pos[1], o.pos[2]).setRotation({ x: o.quat[0], y: o.quat[1], z: o.quat[2], w: o.quat[3] })
      .setLinearDamping(0.04).setAngularDamping(0.04).setCanSleep(true)
      .setCcdEnabled(Boolean(S.walls))                      // a real capture: fast throws are tested against its walls continuously
      .setAdditionalMassProperties(m, { x: 0, y: 0, z: 0 },
        { x: (m / 12) * (d[1] * d[1] + d[2] * d[2]), y: (m / 12) * (d[0] * d[0] + d[2] * d[2]), z: (m / 12) * (d[0] * d[0] + d[1] * d[1]) }, { x: 0, y: 0, z: 0, w: 1 });
    o.body = world.createRigidBody(desc); o.colliders = []; o.held = o.parent === "world";
    for (const h of o.hulls) {
      const cd = RAPIER.ColliderDesc.convexHull(new Float32Array(h));
      if (!cd) continue;
      cd.setDensity(0).setFriction(o.friction).setRestitution(0.05).setFrictionCombineRule(MULT);
      const c = world.createCollider(cd, o.body); o.colliders.push(c); byCollider.set(c.handle, i);
    }
    o.corners = [];
    for (let k = 0; k < 8; k++) o.corners.push(new THREE.Vector3(o.box[k & 1][0], o.box[(k >> 1) & 1][1], o.box[(k >> 2) & 1][2]));
  });
  const key = (i, j) => (i < j ? i * 1000 + j : j * 1000 + i);
  // Pairs that do not collide. Rapier's contact filter hooks were never called here (0.14, hooks passed to step), so a pair is switched
  // off by a joint that locks nothing and has its contacts disabled, and on again by removing that joint.
  const off = new Map(), fix = new Map();                 // pair key -> its free joint; child index -> { joint, parent }
  function offAdd(i, j) {
    if (off.has(key(i, j))) return;
    const jt = world.createImpulseJoint(RAPIER.JointData.generic({ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0 }, { x: 1, y: 0, z: 0 }, 0), O[i].body, O[j].body, false);
    jt.setContactsEnabled(false); off.set(key(i, j), jt);
  }
  function offDel(k) { world.removeImpulseJoint(off.get(k), true); off.delete(k); }
  const tq = new THREE.Quaternion(), tq2 = new THREE.Quaternion(), tv = new THREE.Vector3(), tv2 = new THREE.Vector3();
  const pose = (b) => { const t = b.translation(), r = b.rotation(); return [new THREE.Vector3(t.x, t.y, t.z), new THREE.Quaternion(r.x, r.y, r.z, r.w)]; };
  function fixTo(c, p) {                                  // child rides rigidly on its parent, where it is now
    const [pp, pq] = pose(O[p].body), [cp, cq] = pose(O[c].body), inv = pq.clone().invert();
    const rp = cp.clone().sub(pp).applyQuaternion(inv), rq = inv.clone().multiply(cq);
    const jd = RAPIER.JointData.fixed({ x: rp.x, y: rp.y, z: rp.z }, { x: rq.x, y: rq.y, z: rq.z, w: rq.w }, { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0, w: 1 });
    const joint = world.createImpulseJoint(jd, O[p].body, O[c].body, true);
    joint.setContactsEnabled(false); fix.set(c, { joint, parent: p });
  }
  function free(c) {
    if (fix.has(c)) { world.removeImpulseJoint(fix.get(c).joint, true); fix.delete(c); }
    if (O[c].softI !== undefined) soft[O[c].softI].moved = true;
    if (O[c].held) { O[c].body.setBodyType(RAPIER.RigidBodyType.Dynamic, true); O[c].held = false; O[c].colliders.forEach((x) => x.setCollisionGroups(SOLID)); }
    O[c].body.wakeUp();
  }
  const descends = (b, anc) => { while (fix.has(b)) { b = fix.get(b).parent; if (b === anc) return true; } return false; };
  function gap(i, j, pred) {                              // smallest distance between the colliders of two objects (null: farther than pred)
    let d = null;
    for (const a of O[i].colliders) for (const b of O[j].colliders) {
      const c = a.contactCollider(b, pred);
      if (c) { d = d === null ? c.distance : Math.min(d, c.distance); c.free && c.free(); }
      else if (a.intersectsShape(b.shape, b.translation(), b.rotation())) d = d === null ? -1 : Math.min(d, -1);   // deep overlaps (two nested side tables) come back as no contact
    }
    return d;
  }
  function aabbApart(i, j, margin) {
    const box = (o) => {
      const [p, q] = pose(o.body), mn = new THREE.Vector3(1e9, 1e9, 1e9), mx = new THREE.Vector3(-1e9, -1e9, -1e9);
      for (const c of o.corners) { tv.copy(c).applyQuaternion(q).add(p); mn.min(tv); mx.max(tv); }
      return [mn, mx];
    };
    const [a0, a1] = box(O[i]), [b0, b1] = box(O[j]);
    return a0.x > b1.x + margin || b0.x > a1.x + margin || a0.y > b1.y + margin || b0.y > a1.y + margin || a0.z > b1.z + margin || b0.z > a1.z + margin;
  }
  function setup() {
    soft.forEach((so) => { so.moved = false; });
    for (const { joint } of fix.values()) world.removeImpulseJoint(joint, false);
    fix.clear(); for (const k of [...off.keys()]) offDel(k);
    O.forEach((o) => {
      if (o.parent === "world" && !o.held) { o.body.setBodyType(RAPIER.RigidBodyType.Fixed, false); o.held = true; }
      if (o.held) o.colliders.forEach((x) => x.setCollisionGroups(GHOST));   // held in place (the floor lamp): it pushes nothing until it is grabbed
      o.body.setTranslation({ x: o.pos[0], y: o.pos[1], z: o.pos[2] }, true);
      o.body.setRotation({ x: o.quat[0], y: o.quat[1], z: o.quat[2], w: o.quat[3] }, true);
      o.body.setLinvel({ x: 0, y: 0, z: 0 }, true); o.body.setAngvel({ x: 0, y: 0, z: 0 }, true); o.body.resetForces(true); o.body.resetTorques(true);
    });
    world.propagateModifiedBodyPositionsToColliders();   // the distance queries below read the colliders, which follow their bodies only at a step
    for (const [a, b] of S.pairs) offAdd(idx[a], idx[b]);
    for (let i = 0; i < O.length; i++) for (let j = i + 1; j < O.length; j++) {          // and every pair that touches here: Rapier's hulls have no margin, so a pair
      if (off.has(key(i, j)) || aabbApart(i, j, 0.01)) continue;                          // PyBullet saw as apart can overlap (a book on one nested side table against the other)
      if (O[i].colliders.length * O[j].colliders.length > 3000 || gap(i, j, 0.01) !== null) offAdd(i, j);
    }
    O.forEach((o, i) => { if (o.parent && o.parent !== "world") { offAdd(i, idx[o.parent]); fixTo(i, idx[o.parent]); } });
    // The poses of scene.json are where the desktop viewer's (PyBullet) bodies had settled. Rapier's contacts differ a little, so the
    // bodies settle once more here, unseen, and each object's splats are attached to its body in that settled pose (corr): the scene
    // shows exactly as exported and nothing moves when a body wakes up. Then everything sleeps.
    for (let k = 0; k < (S.settle !== undefined ? S.settle : SETTLE) / DT; k++) world.step();
    O.forEach((o) => {
      const [p, q] = pose(o.body);
      if (!o.rest) {
        o.rest = [p, q]; const inv = q.clone().invert();
        o.corr = [new THREE.Vector3(o.pos[0], o.pos[1], o.pos[2]).sub(p).applyQuaternion(inv), inv.clone().multiply(new THREE.Quaternion(o.quat[0], o.quat[1], o.quat[2], o.quat[3]))];
      }
      o.body.setLinvel({ x: 0, y: 0, z: 0 }, false); o.body.setAngvel({ x: 0, y: 0, z: 0 }, false); o.body.sleep();
    });
  }
  setup();
  function updatePairs() {                                // separated pairs collide again
    for (const k of [...off.keys()]) {
      const i = Math.floor(k / 1000), j = k % 1000;
      if ((fix.get(i) || {}).parent === j || (fix.get(j) || {}).parent === i) continue;
      if (O[i].body.isSleeping() && O[j].body.isSleeping()) continue;
      const big = O[i].colliders.length * O[j].colliders.length > 400;
      if (big ? aabbApart(i, j, 0.01) : gap(i, j, 0.01) === null) offDel(k);
    }
  }
  function released(b) {                                  // let go while still inside a non-colliding partner: it rests there
    let best = null;
    for (const k of off.keys()) {
      const i = Math.floor(k / 1000), j = k % 1000, x = i === b ? j : j === b ? i : -1;
      if (x < 0 || descends(x, b) || O[x].colliders.length * O[b].colliders.length > 400) continue;
      const d = gap(b, x, 0.0);
      if (d !== null && d < -0.002 && (best === null || d < best[0])) best = [d, x];
    }
    if (best) { offAdd(b, best[1]); O[b].body.setLinvel({ x: 0, y: 0, z: 0 }, true); O[b].body.setAngvel({ x: 0, y: 0, z: 0 }, true); fixTo(b, best[1]); }
  }

  // ------------------------------------------------------------ deformable objects (demo_soft.js)
  // A cushion keeps its rigid body (Shift + drag moves it like the other objects). A plain drag presses it: a sphere of S.soft.finger_r
  // on the mouse ray moves in at up to press_v and is held back around press_n newtons. The FEM runs in the frame of the object,
  // its nodes that touch the support are held. Each Gaussian follows its tetrahedron: centre by barycentric weights, orientation
  // by the rotation of the tetrahedron.
  const SP = S.soft || null, tm = new THREE.Matrix4(), ring = document.createElement("div"), note = document.createElement("div");
  ring.style.cssText = "position:absolute;border:2px solid #ffd400;border-radius:50%;pointer-events:none;display:none;box-sizing:border-box;";
  note.style.cssText = "position:absolute;left:12px;bottom:10px;right:12px;color:#fff;font-size:0.8rem;text-shadow:0 0 4px #000,0 0 2px #000;pointer-events:none;";
  container.appendChild(ring); container.appendChild(note);
  let gov = 1, fdt = 1 / 60, softAny = false;
  if (SP) {
    softSim = await createSoftSim(new URLSearchParams(location.search).get("soft") === "software");
    if (!softSim) note.textContent = "The soft objects do not deform here: that needs WebGPU (a recent Chrome or Edge on a computer with a GPU).";
    else {
      const sb = await (await fetch(base + SP.file + VER)).arrayBuffer(), dv = new DataView(buf.buffer);
      const addSoft = (o, i, dv, start) => {
        if (!o.soft || !o.mesh.packedSplats || !o.mesh.packedSplats.packedArray) return null;
        const f = o.soft, ns = o.splat_count; let off = f.offset;
        const take = (T, n) => { const a = new T(sb, off, n); off += a.byteLength; return a; };
        const verts = take(Float32Array, f.nv * 3), mass = take(Float32Array, f.nv), held0 = take(Uint32Array, f.nv), tets = take(Uint32Array, f.nt * 4), bt = take(Uint32Array, ns), bw = take(Float32Array, ns * 3);
        const q0 = new Float32Array(ns * 4);                // rest orientation of each Gaussian (xyzw) from the .splat bytes (wxyz)
        for (let s = 0; s < ns; s++) {
          const b = (start + s) * 32 + 28, w = (dv.getUint8(b) - 128) / 128, x = (dv.getUint8(b + 1) - 128) / 128, y = (dv.getUint8(b + 2) - 128) / 128, z = (dv.getUint8(b + 3) - 128) / 128, n = Math.hypot(w, x, y, z) || 1;
          q0[4 * s] = x / n; q0[4 * s + 1] = y / n; q0[4 * s + 2] = z / n; q0[4 * s + 3] = w / n;
        }
        const fw = i < 0 && S.walls && o.centre ? Object.assign({}, f, { walls: S.walls.map((p) => [p[0] - o.centre[0], p[1] - o.centre[1]]) }) : f;   // the walls in its frame
        const body = softSim.add(verts, mass, tets, fw);
        const so = { i, o, body, verts, tets, held0, bt, bw, q0, ns, awake: false, t: 0, disp: 0, stiff: f.stiff, moved: false, free: i < 0, xn: new Float32Array(verts), dmax: 1, pull: null };
        body.onResult = (x, tq, nsub, tag) => softResult(so, x, tq, nsub, tag);
        o.softI = soft.length; soft.push(so); return so;
      };
      O.forEach((o, i) => addSoft(o, i, dv, o.splat_start));
      for (const fr of S.free || []) addSoft(fr, -1, new DataView(fr.bytes.buffer), 0);   // lies free under gravity on its support, in the frame of its mesh (the world moved to its centre)
    }
  }
  function softShow(so, x, tq) {                           // x: node positions (stride 4), tq: tetrahedron rotations (xyzw) or null = rest
    const { tets, bt, bw, q0, ns } = so, arr = so.o.mesh.packedSplats.packedArray;
    for (let s = 0; s < ns; s++) {
      const t = bt[s] & 0x7fffffff, a = tets[4 * t] * 4, b = tets[4 * t + 1] * 4, c = tets[4 * t + 2] * 4, d = tets[4 * t + 3] * 4, w1 = bw[3 * s], w2 = bw[3 * s + 1], w3 = bw[3 * s + 2], w0 = 1 - w1 - w2 - w3;
      utils.setPackedSplatCenter(arr, s, w0 * x[a] + w1 * x[b] + w2 * x[c] + w3 * x[d], w0 * x[a + 1] + w1 * x[b + 1] + w2 * x[c + 1] + w3 * x[d + 1], w0 * x[a + 2] + w1 * x[b + 2] + w2 * x[c + 2] + w3 * x[d + 2]);
      const qx = q0[4 * s], qy = q0[4 * s + 1], qz = q0[4 * s + 2], qw = q0[4 * s + 3];
      if (!tq || bt[s] >>> 31) { if (!tq) utils.setPackedSplatQuat(arr, s, qx, qy, qz, qw); continue; }   // outside the cage: it keeps its orientation
      const rx = tq[4 * t], ry = tq[4 * t + 1], rz = tq[4 * t + 2], rw = tq[4 * t + 3];
      utils.setPackedSplatQuat(arr, s, rw * qx + rx * qw + ry * qz - rz * qy, rw * qy - rx * qz + ry * qw + rz * qx, rw * qz + rx * qy - ry * qx + rz * qw, rw * qw - rx * qx - ry * qy - rz * qz);
    }
    so.o.mesh.packedSplats.needsUpdate = true; so.o.mesh.updateVersion();
  }
  function pressEnd() { if (press) { press = null; ring.style.display = "none"; controls.enabled = true; info.textContent = ""; } }
  function softStop(so) {                                  // back to the scanned shape, asleep
    so.body.reset(); so.awake = false; so.disp = 0; so.xn.set(so.verts); if (so.pull) pullEnd(); softShow(so, so.body.x0, null);
    if (press && press.so === so) pressEnd();
  }
  function softResult(so, x, tq, nsub, tag) {
    const v = so.verts, nv = so.body.nv, xn = so.xn; let d2 = 0, F = 0, bad = false, dm = 0;
    for (let i = 0; i < nv; i++) {
      const dx = x[4 * i] - v[3 * i], dy = x[4 * i + 1] - v[3 * i + 1], dz = x[4 * i + 2] - v[3 * i + 2], r = dx * dx + dy * dy + dz * dz;
      if (!(r < (so.free ? 9 : 0.36))) bad = true;         // not finite, or 0.6 m from its place (3 m for a body that lies free): the solver blew up
      if (r > d2) d2 = r; F += x[4 * i + 3];
      dm = Math.max(dm, Math.abs(x[4 * i] - xn[3 * i]), Math.abs(x[4 * i + 1] - xn[3 * i + 1]), Math.abs(x[4 * i + 2] - xn[3 * i + 2])); xn[3 * i] = x[4 * i]; xn[3 * i + 1] = x[4 * i + 1]; xn[3 * i + 2] = x[4 * i + 2];
    }
    so.dmax = dm;
    if (bad) { console.warn("FEM of " + so.o.group + " diverged, reset"); softStop(so); return; }
    so.disp = Math.sqrt(d2); so.F = F / nsub; so.results = (so.results || 0) + 1;
    if (press && press.so === so && tag !== undefined) {   // the force comes back a few frames late: it is carried to the ball's depth of now with the
      if (so.F < 1) press.p0 = tag;                        // secant stiffness since the first contact, else the depth control overshoots and oscillates
      press.Fm = so.F; press.pm = tag; press.k = so.F / Math.max(tag - press.p0, 0.005);
    }
    softShow(so, x, tq);
  }
  function pressStart(so, hp) {
    const o = so.o, v = so.verts, nv = so.body.nv, held = new Uint8Array(nv), e = ray.ray.origin.clone(), d = ray.ray.direction.clone(), R = SP.finger_r;
    o.mesh.updateMatrixWorld(true); const M = o.mesh.matrixWorld, dl = d.clone().transformDirection(tm.copy(M).invert());
    let n = 0, t0 = hp.distanceTo(e);
    const P = []; for (let i = 0; i < nv; i++) P.push(new THREE.Vector3(v[3 * i], v[3 * i + 1], v[3 * i + 2]).applyMatrix4(M));
    if (so.free) n = 0;                                    // it lies free: nothing is held
    else if (!so.moved) for (let i = 0; i < nv; i++) { held[i] = so.held0[i]; n += held[i]; }            // where it was scanned: the nodes within pin_d of its support in the map
    else for (let i = 0; i < nv; i++) {                    // moved: the nodes within pin_d of another collider or of the floor
      const pr = world.projectPoint({ x: P[i].x, y: P[i].y, z: P[i].z }, true, undefined, undefined, undefined, o.body);
      held[i] = P[i].z < S.floor_z + SP.pin_d || (pr && Math.hypot(pr.point.x - P[i].x, pr.point.y - P[i].y, pr.point.z - P[i].z) < SP.pin_d) ? 1 : 0; n += held[i];
    }
    if (!so.free && (n < 10 || n > 0.6 * nv)) {                          // in the air, or inside a convex collider piece: the quarter farthest along the press direction
      const c = new THREE.Vector3(); P.forEach((p) => c.add(p)); c.divideScalar(nv);
      const ts = P.map((p) => p.clone().sub(c).dot(d)), q = [...ts].sort((a, b) => a - b)[Math.floor(0.75 * nv)];
      for (let i = 0; i < nv; i++) held[i] = ts[i] > q ? 1 : 0;
    }
    for (const p of P) {                                   // the ball starts where it first meets the cage, if that is before the collider hit
      const w = p.clone().sub(e), t = w.dot(d);
      if (t > 0 && t < t0 && w.addScaledVector(d, -t).length() < R) t0 = t;
    }
    so.body.setHeld(held); so.awake = true; so.t = 0; so.dmax = 1; so.nHeld = held.reduce((x, y) => x + y, 0);
    press = { so, e, d, t: t0, p: 0, F: 0, c: null, Fm: 0, pm: 0, p0: 0, k: 0 }; controls.enabled = false;
  }
  let sgrab = null;                                        // the pull on a body that lies free (Shift + drag): a spring from the nodes near the grab point to the mouse
  function pullStart(so, hp) {
    so.o.mesh.updateMatrixWorld(true); const hl = hp.clone().applyMatrix4(tm.copy(so.o.mesh.matrixWorld).invert()), nv = so.body.nv, fl = new Float32Array(nv), xn = so.xn; let n = 0;
    for (let i = 0; i < nv; i++) if (Math.hypot(xn[3 * i] - hl.x, xn[3 * i + 1] - hl.y, xn[3 * i + 2] - hl.z) < SP.grab_r) { fl[i] = 1; n++; }
    if (!n) return;
    so.body.setHeld(new Uint8Array(nv)); so.body.setGrab(fl); sgrab = { so, fl, n, hp: hp.clone(), tg: hp.clone(), zf: camera.getWorldDirection(new THREE.Vector3()), flat: true };
    so.pull = sgrab; so.awake = true; so.t = 0; so.dmax = 1; controls.enabled = false;
  }
  function pullEnd() { if (sgrab) { sgrab.so.body.setGrab(null); sgrab.so.pull = null; sgrab = null; controls.enabled = true; } }
  function pickFree(o, d, tmax) {                          // a body that lies free has no collider: the nearest of its nodes within 2 cm of the mouse ray
    let best = null;
    for (const so of soft) {
      if (!so.free) continue;
      const c = so.o.mesh.position, xn = so.xn;
      for (let i = 0; i < so.body.nv; i++) {
        const wx = xn[3 * i] + c.x - o.x, wy = xn[3 * i + 1] + c.y - o.y, wz = xn[3 * i + 2] + c.z - o.z, t = wx * d.x + wy * d.y + wz * d.z;
        if (t > 0 && t < tmax + 0.02 && (!best || t < best.t) && Math.hypot(wx - t * d.x, wy - t * d.y, wz - t * d.z) < 0.02) best = { t, soft: so, i: -1, p: new THREE.Vector3(xn[3 * i] + c.x, xn[3 * i + 1] + c.y, xn[3 * i + 2] + c.z) };
      }
    }
    return best;
  }
  function softFrame(dt) {
    let any = false;
    for (const so of soft) {
      const on = press && press.so === so;
      if (!on && !so.awake) continue;
      any = true;
      const tsim = Math.min(dt, 1 / 30) * gov, maxSub = so.stiff ? 1000 : 800, nsub = Math.max(1, Math.min(Math.ceil(tsim / so.body.dt / 4), Math.floor(maxSub / 4))) * 4, teff = Math.min(tsim, nsub * so.body.dt);
      if (on) {
        so.t = 0; so.o.mesh.updateMatrixWorld(true); tm.copy(so.o.mesh.matrixWorld).invert();
        const R = SP.finger_r, balls = [], dl = press.d.clone().transformDirection(tm); let p = press.p, c = press.c;
        for (let k = 0; k < 4; k++) {                      // the ball follows the mouse ray by at most finger_step per part of the frame: a jump would put it deep inside at once
          const fc = press.e.clone().addScaledVector(press.d, press.t - R - 0.003 + p);
          if (c) { const st = fc.clone().sub(c), l = st.length(); if (l > SP.finger_step) fc.copy(c).addScaledVector(st, SP.finger_step / l); }
          c = fc; const fl = fc.clone().applyMatrix4(tm); balls.push([fl.x, fl.y, fl.z]);
          press.F = Math.max(0, press.Fm + press.k * (p - press.pm));
          if (press.F > 0) press.hit = true;
          const vf = !so.stiff ? SP.press_v : !press.hit ? 0.05 : press.F < SP.press_n ? 0.003 : 0.03;   // on a stiff cushion the force rises by thousands of newtons per millimetre: the ball comes in slowly and creeps once it has touched
          p = Math.min(0.2, Math.max(0, p + vf * Math.min(1, Math.max(-1, (SP.press_n - press.F) / (0.3 * SP.press_n))) * (teff / 4)));
        }
        if (so.body.step(tsim, maxSub, balls, R, [dl.x, dl.y, dl.z], p, null)) { press.p = p; press.c = c; }
      } else {
        so.t += dt;
        if (so.free) {                                     // it keeps the shape it settled in and stops being simulated once nothing moves by 0.1 mm per frame
          if (so.pull) so.t = 0; else if ((so.t > 0.5 && so.dmax < 1e-4) || so.t > 8) { so.awake = false; continue; }
          let pl = null;
          if (so.pull) {                                   // the spring pulls toward a point at most 5 cm ahead of the grabbed nodes: with the mouse target itself a quick move put thousands of newtons on the plush
            so.o.mesh.updateMatrixWorld(true); const tl = so.pull.tg.clone().applyMatrix4(tm.copy(so.o.mesh.matrixWorld).invert()), c = tv.set(0, 0, 0), xn = so.xn, fl = so.pull.fl;
            for (let i = 0; i < fl.length; i++) if (fl[i]) { c.x += xn[3 * i]; c.y += xn[3 * i + 1]; c.z += xn[3 * i + 2]; }
            c.divideScalar(so.pull.n); const lead = tl.sub(c), l = lead.length(); if (l > 0.05) lead.multiplyScalar(0.05 / l);
            pl = { k: SP.grab_k, t: [c.x + lead.x, c.y + lead.y, c.z + lead.z] };
          }
          so.body.step(tsim, maxSub, null, 0, null, undefined, pl); continue;
        }
        if (so.stiff || (so.t > 0.3 && so.disp < 5e-4) || so.t > 6) { softStop(so); continue; }   // a stiff one is back in its shape within milliseconds
        so.body.step(tsim, maxSub, null, 0, null);
      }
    }
    softAny = any;
    if (press && press.c) {                                // outline of the press ball
      const c = press.c, v = c.clone().project(camera), w = container.clientWidth, h = container.clientHeight, z = c.clone().sub(camera.position).dot(camera.getWorldDirection(tv));
      const r = (SP.finger_r / Math.max(z, 0.05)) * (h / 2) / Math.tan((camera.fov * Math.PI) / 360);
      ring.style.display = ""; ring.style.width = ring.style.height = 2 * r + "px"; ring.style.left = (v.x * 0.5 + 0.5) * w - r + "px"; ring.style.top = (-v.y * 0.5 + 0.5) * h - r + "px";
      info.textContent = `pressing ${press.so.o.name}: ${Math.max(0, press.F).toFixed(0)} N (limit ${SP.press_n} N)  ·  ` + label(press.so.o);
    }
  }

  // ------------------------------------------------------------ cloth (demo_cloth.js)
  // Until it is grabbed a cloth rides on its support as a rigid body like the other resting objects. The first drag takes it off that
  // body: its nodes start where they lie (moved out of the support by the export), every node on the support is anchored there (a
  // cloth lying on another cloth: to that cloth's nodes), a cloth lying on it is taken up with it, and what else rested on it now
  // rests on the support and weighs on the nodes under it. The mouse pulls the nodes near the grab point. Each Gaussian follows its
  // triangle. The fill Gaussians (the surface the cloth hid) stay on the support, or vanish where the scene says so.
  const cloths = [], CP = S.cloth || null; let cgrab = null, CW = null, CD = null, Xc = null, Bt = null, B0 = null, tqs = null;
  const m2q = (m00, m01, m02, m10, m11, m12, m20, m21, m22, out, k) => {   // rotation matrix -> quaternion xyzw
    const tr = m00 + m11 + m22; let x, y, z, w;
    if (tr > 0) { const s = 0.5 / Math.sqrt(tr + 1); w = 0.25 / s; x = (m21 - m12) * s; y = (m02 - m20) * s; z = (m10 - m01) * s; }
    else if (m00 > m11 && m00 > m22) { const s = 2 * Math.sqrt(1 + m00 - m11 - m22); w = (m21 - m12) / s; x = 0.25 * s; y = (m01 + m10) / s; z = (m02 + m20) / s; }
    else if (m11 > m22) { const s = 2 * Math.sqrt(1 + m11 - m00 - m22); w = (m02 - m20) / s; x = (m01 + m10) / s; y = 0.25 * s; z = (m12 + m21) / s; }
    else { const s = 2 * Math.sqrt(1 + m22 - m00 - m11); w = (m10 - m01) / s; x = (m02 + m20) / s; y = (m12 + m21) / s; z = 0.25 * s; }
    out[k] = x; out[k + 1] = y; out[k + 2] = z; out[k + 3] = w;
  };
  function triFrame(X, faces, t, out) {                    // 9 numbers of triangle t: first edge, in-plane normal to it, face normal
    const a = faces[3 * t] * 3, b = faces[3 * t + 1] * 3, c = faces[3 * t + 2] * 3;
    let ex = X[b] - X[a], ey = X[b + 1] - X[a + 1], ez = X[b + 2] - X[a + 2]; const fx = X[c] - X[a], fy = X[c + 1] - X[a + 1], fz = X[c + 2] - X[a + 2];
    let nx = ey * fz - ez * fy, ny = ez * fx - ex * fz, nz = ex * fy - ey * fx; const nl = Math.hypot(nx, ny, nz) || 1, el = Math.hypot(ex, ey, ez) || 1, k = 9 * t;
    nx /= nl; ny /= nl; nz /= nl; ex /= el; ey /= el; ez /= el;
    out[k] = ex; out[k + 1] = ey; out[k + 2] = ez; out[k + 3] = ny * ez - nz * ey; out[k + 4] = nz * ex - nx * ez; out[k + 5] = nx * ey - ny * ex; out[k + 6] = nx; out[k + 7] = ny; out[k + 8] = nz;
  }
  if (CP && softSim) {
    const cb = await (await fetch(base + CP.file + VER)).arrayBuffer(), dv = new DataView(buf.buffer), n = CP.n; let at = 0;
    const take = (T, cnt) => { const a = new T(cb, at, cnt); at += Math.ceil(a.byteLength / 4) * 4; return a; };
    const D = { V0: take(Float32Array, n * 3), XP: take(Float32Array, n * 3), mass: take(Float32Array, n), rad: take(Float32Array, n), cid: take(Uint32Array, n), on0: take(Uint32Array, n), aref: take(Int32Array, n),
                anch: take(Float32Array, n * 3), edges: take(Uint32Array, CP.ne * 2), L0: take(Float32Array, CP.ne), ks: take(Float32Array, CP.ne), kd: take(Float32Array, CP.ne), hinge: take(Uint32Array, CP.nh * 4),
                rest: take(Float32Array, CP.nh), kb: take(Float32Array, CP.nh), kbd: take(Float32Array, CP.nh), faces: take(Uint32Array, CP.nt * 3), sdfi: take(Int16Array, CP.nsdf), gt: take(Uint32Array, CP.ng),
                gb: take(Float32Array, CP.ng * 2), gh: take(Float32Array, CP.ng), gc: take(Uint8Array, CP.ng * 4) };
    const sdf = new Float32Array(CP.nsdf); for (let k = 0; k < CP.nsdf; k++) sdf[k] = D.sdfi[k] * CP.sdf_scale;
    CD = D; CW = addClothWorld(softSim, { n, mass: D.mass, rad: D.rad, cid: D.cid, edges: D.edges, L0: D.L0, ks: D.ks, kd: D.kd, hinge: D.hinge, rest: D.rest, kb: D.kb, kbd: D.kbd, sdf }, { dt: CP.dt, nb_every: CP.nb_every });
    CW.setState(0, n, D.V0, null); for (let i = 0; i < n; i++) CW.setAnchor(i, D.anch[3 * i], D.anch[3 * i + 1], D.anch[3 * i + 2], D.aref[i]);
    CW.onResult = (a, seq) => clothResult(a, seq);
    Xc = new Float32Array(D.V0); B0 = new Float32Array(CP.nt * 9); Bt = new Float32Array(CP.nt * 9); tqs = new Float32Array(CP.nt * 4);
    for (let t = 0; t < CP.nt; t++) triFrame(D.V0, D.faces, t, B0);
    CP.cloths.forEach((f, c) => {
      const i = idx[f.group], o = O[i], ns = f.ns;
      // its Gaussians in the scan frame (the frame of the cloth data): centre and orientation from the .splat bytes, through the exported pose
      const gm = new Float32Array(ns * 3), gq = new Float32Array(ns * 4), qe = new THREE.Quaternion(o.quat[0], o.quat[1], o.quat[2], o.quat[3]), pe = V3(o.pos), ql = new THREE.Quaternion();
      for (let s = 0; s < ns; s++) {
        const b = (o.splat_start + s) * 32; tv.set(dv.getFloat32(b, true), dv.getFloat32(b + 4, true), dv.getFloat32(b + 8, true)).applyQuaternion(qe).add(pe); gm.set([tv.x, tv.y, tv.z], 3 * s);
        ql.set(dv.getUint8(b + 29) - 128, dv.getUint8(b + 30) - 128, dv.getUint8(b + 31) - 128, dv.getUint8(b + 28) - 128).normalize().premultiply(qe); gq.set([ql.x, ql.y, ql.z, ql.w], 4 * s);
      }
      cloths.push({ c, i, o, f, sup: f.support ? idx[f.support] : -1, gm, gq, on: false, awake: false, moving: false, t: 0, t2: 0, t3: 0, med: 1, q95: 1, W: new Float32Array(f.n), kidKey: "", since: 0,
                    T: new THREE.Matrix4(), Trig: new THREE.Matrix4(), c: new THREE.Vector3(), fillDirty: true, shown: new Float32Array(f.n * 3), nd: new Uint8Array(f.n), results: 0 });
      o.clothI = c;
    });
  }
  function supT(cl) {                                      // scan frame -> world, through the pose of the support (the static scan: identity)
    if (cl.sup < 0) return tm.identity();
    const os = O[cl.sup]; os.mesh.updateMatrixWorld(true);
    return tm.compose(V3(os.pos), tq2.set(os.quat[0], os.quat[1], os.quat[2], os.quat[3]), tv2.set(1, 1, 1)).invert().premultiply(os.mesh.matrixWorld);
  }
  function clothPlace(cl, src, T, anchored) {             // its nodes = T x src, at rest, on the GPU and in Xc
    const f = cl.f, e = T.elements, X = new Float32Array(3 * f.n);
    for (let k = 0; k < f.n; k++) {
      const j = 3 * (f.node0 + k), x = src[j], y = src[j + 1], z = src[j + 2];
      X[3 * k] = e[0] * x + e[4] * y + e[8] * z + e[12]; X[3 * k + 1] = e[1] * x + e[5] * y + e[9] * z + e[13]; X[3 * k + 2] = e[2] * x + e[6] * y + e[10] * z + e[14];
    }
    Xc.set(X, 3 * f.node0); CW.setState(f.node0, f.n, X, anchored ? CD.on0.subarray(f.node0, f.node0 + f.n) : null); cl.since = CW.seq();
  }
  function clothShow(cl, force) {
    const f = cl.f, o = cl.o, arr = o.mesh.packedSplats.packedArray, F = CD.faces, c = cl.c, X = Xc, sh = cl.shown, nd = cl.nd, n0 = f.node0;
    let cx = 0, cy = 0, cz = 0; for (let i = n0; i < n0 + f.n; i++) { cx += X[3 * i]; cy += X[3 * i + 1]; cz += X[3 * i + 2]; }
    cx /= f.n; cy /= f.n; cz /= f.n;
    if (force || Math.hypot(cx - c.x, cy - c.y, cz - c.z) > 0.5) { c.set(cx, cy, cz); cl.fillDirty = true; force = true; }   // the splats keep their centres relative to the mesh as float16: the mesh stays near the cloth
    o.mesh.position.copy(c); o.mesh.quaternion.identity();
    for (let k = 0; k < f.n; k++) {                        // only the Gaussians of triangles with a node that moved by 0.3 mm since it was last shown are written
      const j = 3 * (n0 + k), d = force || Math.abs(X[j] - sh[3 * k]) > 3e-4 || Math.abs(X[j + 1] - sh[3 * k + 1]) > 3e-4 || Math.abs(X[j + 2] - sh[3 * k + 2]) > 3e-4;
      nd[k] = d ? 1 : 0; if (d) { sh[3 * k] = X[j]; sh[3 * k + 1] = X[j + 1]; sh[3 * k + 2] = X[j + 2]; }
    }
    const td = cl.td || (cl.td = new Uint8Array(f.nt)); let any = false;
    for (let t = f.face0; t < f.face0 + f.nt; t++) {
      const d = nd[F[3 * t] - n0] | nd[F[3 * t + 1] - n0] | nd[F[3 * t + 2] - n0]; td[t - f.face0] = d; if (!d) continue;
      any = true; triFrame(X, F, t, Bt);
      const b = 9 * t;                                     // rotation of the triangle since the scan: B B0^T
      m2q(Bt[b] * B0[b] + Bt[b + 3] * B0[b + 3] + Bt[b + 6] * B0[b + 6], Bt[b] * B0[b + 1] + Bt[b + 3] * B0[b + 4] + Bt[b + 6] * B0[b + 7], Bt[b] * B0[b + 2] + Bt[b + 3] * B0[b + 5] + Bt[b + 6] * B0[b + 8],
          Bt[b + 1] * B0[b] + Bt[b + 4] * B0[b + 3] + Bt[b + 7] * B0[b + 6], Bt[b + 1] * B0[b + 1] + Bt[b + 4] * B0[b + 4] + Bt[b + 7] * B0[b + 7], Bt[b + 1] * B0[b + 2] + Bt[b + 4] * B0[b + 5] + Bt[b + 7] * B0[b + 8],
          Bt[b + 2] * B0[b] + Bt[b + 5] * B0[b + 3] + Bt[b + 8] * B0[b + 6], Bt[b + 2] * B0[b + 1] + Bt[b + 5] * B0[b + 4] + Bt[b + 8] * B0[b + 7], Bt[b + 2] * B0[b + 2] + Bt[b + 5] * B0[b + 5] + Bt[b + 8] * B0[b + 8], tqs, 4 * t);
    }
    const fill = cl.fillDirty && !f.hide_fill, e = cl.T.elements, gq = cl.gq, gm = cl.gm, g0 = f.gauss0; if (fill) tq2.setFromRotationMatrix(cl.T);
    if (!any && !fill) return;
    for (let s = 0; s < f.ns; s++) {
      const gt = CD.gt[g0 + s];
      if (gt >>> 31) {                                     // fill: on the support
        if (!fill) continue;
        const qx = gq[4 * s], qy = gq[4 * s + 1], qz = gq[4 * s + 2], qw = gq[4 * s + 3], x = gm[3 * s], y = gm[3 * s + 1], z = gm[3 * s + 2], rx = tq2.x, ry = tq2.y, rz = tq2.z, rw = tq2.w;
        utils.setPackedSplatCenter(arr, s, e[0] * x + e[4] * y + e[8] * z + e[12] - c.x, e[1] * x + e[5] * y + e[9] * z + e[13] - c.y, e[2] * x + e[6] * y + e[10] * z + e[14] - c.z);
        utils.setPackedSplatQuat(arr, s, rw * qx + rx * qw + ry * qz - rz * qy, rw * qy - rx * qz + ry * qw + rz * qx, rw * qz + rx * qy - ry * qx + rz * qw, rw * qw - rx * qx - ry * qy - rz * qz);
        continue;
      }
      if (!td[gt - f.face0]) continue;
      const t = gt, a = F[3 * t] * 3, b = F[3 * t + 1] * 3, d = F[3 * t + 2] * 3, w1 = CD.gb[2 * (g0 + s)], w2 = CD.gb[2 * (g0 + s) + 1], w0 = 1 - w1 - w2, h = CD.gh[g0 + s], k = 9 * t + 6;
      utils.setPackedSplatCenter(arr, s, w0 * X[a] + w1 * X[b] + w2 * X[d] + h * Bt[k] - c.x, w0 * X[a + 1] + w1 * X[b + 1] + w2 * X[d + 1] + h * Bt[k + 1] - c.y, w0 * X[a + 2] + w1 * X[b + 2] + w2 * X[d + 2] + h * Bt[k + 2] - c.z);
      const qx = gq[4 * s], qy = gq[4 * s + 1], qz = gq[4 * s + 2], qw = gq[4 * s + 3], rx = tqs[4 * t], ry = tqs[4 * t + 1], rz = tqs[4 * t + 2], rw = tqs[4 * t + 3];
      utils.setPackedSplatQuat(arr, s, rw * qx + rx * qw + ry * qz - rz * qy, rw * qy - rx * qz + ry * qw + rz * qx, rw * qz + rx * qy - ry * qx + rz * qw, rw * qw - rx * qx - ry * qy - rz * qz);
    }
    cl.fillDirty = false; o.mesh.packedSplats.needsUpdate = true; o.mesh.updateVersion();
  }
  function clothLoads(cl) {                                // weight of what still rests where the cloth lay, on the nodes under it
    const act = cl.f.kids.filter((k) => cl.sup >= 0 && (fix.get(idx[k.group]) || {}).parent === cl.sup), key_ = act.map((k) => k.group).join();
    if (key_ === cl.kidKey) return;
    cl.kidKey = key_; cl.W.fill(0); for (const k of act) for (const nd of k.nodes) cl.W[nd] += k.weight / k.nodes.length;
    for (let k = 0; k < cl.f.n; k++) CW.setLoad(cl.f.node0 + k, cl.W[k]);
    cl.awake = true; cl.t = 0;
  }
  function clothTake(cl) {
    const o = cl.o, i = cl.i, f = cl.f, arr = o.mesh.packedSplats.packedArray, enc = o.mesh.packedSplats.splatEncoding, later = [];
    for (const [c, fx] of [...fix.entries()]) if (fx.parent === i) {
      if (O[c].clothI !== undefined) { later.push(cloths[O[c].clothI]); continue; }   // a cloth lying on it becomes a simulated cloth too
      free(c); if (cl.sup >= 0) { offAdd(c, cl.sup); fixTo(c, cl.sup); }               // anything else now rests on the support
    }
    free(i); for (const k of [...off.keys()]) if (Math.floor(k / 1000) === i || k % 1000 === i) offDel(k);
    o.body.setEnabled(false); o.clothOn = true;            // its rigid body is out of the world until Reset
    cl.T.copy(supT(cl)); clothPlace(cl, CD.XP, cl.T, true); cl.kidKey = "?"; clothLoads(cl);
    Object.assign(cl, { on: true, awake: true, moving: true, t: 0, t2: 0, t3: 0, med: 1, q95: 1 });
    for (let s = 0; s < f.ns; s++) if (CD.gt[f.gauss0 + s] >>> 31) {
      if (f.hide_fill) utils.setPackedSplatOpacity(arr, s, 0, enc);                    // the fill closed the underside of a bundled blanket: left behind it would stand there as a shell
      else { const k = 4 * (f.gauss0 + s); utils.setPackedSplatRgb(arr, s, CD.gc[k] / 255, CD.gc[k + 1] / 255, CD.gc[k + 2] / 255, enc); }   // or it takes the colour of the support
    }
    clothShow(cl, true);
    for (const l of later) if (!l.on) clothTake(l);
  }
  function clothResult(a, seq) {
    for (const cl of cloths) {
      if (!cl.on || seq <= cl.since) continue;
      const f = cl.f, sp = new Float32Array(f.n); let bad = false;
      for (let k = 0; k < f.n; k++) {
        const j = 8 * (f.node0 + k); sp[k] = Math.hypot(a[j + 4], a[j + 5], a[j + 6]); if (!(Math.abs(a[j]) < 100 && Math.abs(a[j + 1]) < 100 && Math.abs(a[j + 2]) < 100)) bad = true;
      }
      if (bad) { console.warn("cloth " + f.group + " diverged: back on its support"); clothBack(cl); continue; }
      for (let k = 0; k < f.n; k++) { const j = 8 * (f.node0 + k), q = 3 * (f.node0 + k); Xc[q] = a[j]; Xc[q + 1] = a[j + 1]; Xc[q + 2] = a[j + 2]; }
      sp.sort(); cl.med = sp[f.n >> 1]; cl.q95 = sp[Math.floor(0.95 * f.n)]; cl.results++;
      clothShow(cl, false);
    }
  }
  function clothBack(cl) {                                 // laid on its support again as when it was taken up
    if (cgrab && cgrab.cl === cl) clothDrop();
    cl.T.copy(supT(cl)); clothPlace(cl, CD.XP, cl.T, true); Object.assign(cl, { awake: true, t: 0, t2: 0, t3: 0, med: 1, q95: 1 }); clothShow(cl, true);
  }
  function clothGrab(cl, hp) {
    if (!cl.on) clothTake(cl);
    const f = cl.f, n = f.n, d = new Float32Array(n), w = new Float32Array(n); let cnt = 0;
    for (let k = 0; k < n; k++) { const j = 3 * (f.node0 + k); d[k] = Math.hypot(Xc[j] - hp.x, Xc[j + 1] - hp.y, Xc[j + 2] - hp.z); if (d[k] < 0.06) { w[k] = 1; cnt++; } }
    if (cnt < 3) { w.fill(0); [...d.keys()].sort((a, b) => d[a] - d[b]).slice(0, 5).forEach((k) => { w[k] = 1; }); cnt = 5; }
    for (let k = 0; k < n; k++) CW.setGrab(f.node0 + k, w[k] / cnt);
    cl.awake = true; cl.t = 0;
    cgrab = { cl, hp: hp.clone(), tg: hp.clone(), zf: camera.getWorldDirection(new THREE.Vector3()) }; controls.enabled = false;
  }
  function clothDrop() { if (cgrab) { const f = cgrab.cl.f; for (let k = 0; k < f.n; k++) CW.setGrab(f.node0 + k, 0); cgrab = null; controls.enabled = true; } }
  function clothReset() {                                  // back to rigid bodies and the exported splats
    clothDrop(); const dv = new DataView(buf.buffer);
    for (const cl of cloths) {
      if (!cl.on) continue;
      const o = cl.o, f = cl.f, arr = o.mesh.packedSplats.packedArray, enc = o.mesh.packedSplats.splatEncoding;
      for (let s = 0; s < f.ns; s++) {
        const b = (o.splat_start + s) * 32;
        utils.setPackedSplatCenter(arr, s, dv.getFloat32(b, true), dv.getFloat32(b + 4, true), dv.getFloat32(b + 8, true));
        tq2.set(dv.getUint8(b + 29) - 128, dv.getUint8(b + 30) - 128, dv.getUint8(b + 31) - 128, dv.getUint8(b + 28) - 128).normalize(); utils.setPackedSplatQuat(arr, s, tq2.x, tq2.y, tq2.z, tq2.w);
        if (CD.gt[f.gauss0 + s] >>> 31) utils.setPackedSplatRgba(arr, s, dv.getUint8(b + 24) / 255, dv.getUint8(b + 25) / 255, dv.getUint8(b + 26) / 255, dv.getUint8(b + 27) / 255, enc);
      }
      o.mesh.packedSplats.needsUpdate = true; o.mesh.updateVersion(); o.body.setEnabled(true); o.clothOn = false;
      cl.W.fill(0); for (let k = 0; k < f.n; k++) CW.setLoad(f.node0 + k, 0);
      Object.assign(cl, { on: false, awake: false, moving: false, kidKey: "" }); cl.Trig.identity(); clothPlace(cl, CD.V0, cl.Trig, false);
    }
  }
  function clothFrame(dt) {
    if (!CW) return false;
    const live = [];
    for (const cl of cloths) {
      if (!cl.on) {                                        // still carried by its rigid body: its nodes follow that body (they are obstacles for the other cloths)
        const o = cl.o; o.mesh.updateMatrixWorld(true);
        const T = tm.compose(V3(o.pos), tq2.set(o.quat[0], o.quat[1], o.quat[2], o.quat[3]), tv2.set(1, 1, 1)).invert().premultiply(o.mesh.matrixWorld), e = T.elements, e0 = cl.Trig.elements; let dm = 0;
        for (let k = 0; k < 16; k++) dm = Math.max(dm, Math.abs(e[k] - e0[k]));
        if (dm > 1e-4) { cl.Trig.copy(T); clothPlace(cl, CD.V0, cl.Trig, false); }
        continue;
      }
      const T = supT(cl), e = T.elements, e0 = cl.T.elements; let dm = 0;
      for (let k = 0; k < 16; k++) dm = Math.max(dm, Math.abs(e[k] - e0[k]));
      if (dm > 1e-3) { cl.T.copy(T); cl.awake = true; cl.t = 0; cl.fillDirty = true; }   // its support moved
      clothLoads(cl);
      if (cl.awake || (cgrab && cgrab.cl === cl)) live.push(cl);
    }
    if (live.length && cloths.some((cl) => cl.on && !live.includes(cl))) {            // a sleeping cloth wakes when a moving one comes within 5 cm of its box
      const box = new Map();
      for (const cl of cloths) {
        if (!cl.on) continue;
        const b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9];
        for (let i = cl.f.node0; i < cl.f.node0 + cl.f.n; i++) for (let k = 0; k < 3; k++) { b[k] = Math.min(b[k], Xc[3 * i + k] - 0.05); b[k + 3] = Math.max(b[k + 3], Xc[3 * i + k] + 0.05); }
        box.set(cl, b);
      }
      const hit = (a, b) => a[0] <= b[3] && b[0] <= a[3] && a[1] <= b[4] && b[1] <= a[4] && a[2] <= b[5] && b[2] <= a[5];
      for (const cl of cloths) if (cl.on && !live.includes(cl) && live.some((a) => a.moving && hit(box.get(cl), box.get(a)))) { cl.awake = true; cl.t = 0; cl.med = cl.q95 = 1; live.push(cl); }
    }
    if (!live.length) return false;
    const un = { floor_z: CP.floor_z, margin: CP.margin, kc: CP.kc, mu: CP.mu, drag: CP.drag, hmin: CP.hmin, cell: CP.cell, anch_g: CP.anch_g, anch_w: CP.anch_w, nb_r: CP.nb_r, cloths: cloths.map((cl) => {
      const E = cl.T.elements, os = cl.sup >= 0 ? O[cl.sup] : null, v = os && !os.body.isSleeping() ? os.body.linvel() : { x: 0, y: 0, z: 0 }, grabbed = !!cgrab && cgrab.cl === cl, g = grabbed ? cgrab.tg : cl.c;
      return { dim: cl.f.sdf_dim, off: cl.f.sdf_off, lo: cl.f.sdf_lo, active: live.includes(cl), R: [E[0], E[4], E[8], E[1], E[5], E[9], E[2], E[6], E[10]], p: [E[12], E[13], E[14]], p0: [0, 0, 0], pv: [v.x, v.y, v.z],
               gt: [g.x, g.y, g.z], gk: grabbed ? CP.grab_k : 0 };
    }) };
    CW.step(Math.min(dt, 1 / 30) * gov, 3200, un);
    for (const cl of live) {
      // at rest it stops being simulated until it is grabbed, its support moves or a moving cloth comes near: 0.6 s still, or 3 s with the median speed under 1 cm/s, or 6 s under 5 cm/s
      const grabbed = !!cgrab && cgrab.cl === cl; cl.moving = grabbed || cl.med > 0.015 || cl.q95 > 0.08;
      cl.t = cl.moving ? 0 : cl.t + dt; cl.t2 = grabbed || cl.med > 0.01 ? 0 : cl.t2 + dt; cl.t3 = grabbed || cl.med > 0.05 ? 0 : cl.t3 + dt;
      if (cl.t > 0.6 || cl.t2 > 3 || cl.t3 > 6) { cl.awake = false; cl.moving = false; cl.t = cl.t2 = cl.t3 = 0; }
    }
    return true;
  }
  function pickCloth(o, d, tmax) {                         // nearest triangle of a simulated cloth on the mouse ray (its rigid body is gone)
    let best = null;
    for (const cl of cloths) {
      if (!cl.on) continue;
      const X = Xc, F = CD.faces;
      for (let t = cl.f.face0; t < cl.f.face0 + cl.f.nt; t++) {
        const a = F[3 * t] * 3, b = F[3 * t + 1] * 3, c = F[3 * t + 2] * 3, e1x = X[b] - X[a], e1y = X[b + 1] - X[a + 1], e1z = X[b + 2] - X[a + 2], e2x = X[c] - X[a], e2y = X[c + 1] - X[a + 1], e2z = X[c + 2] - X[a + 2];
        const px = d.y * e2z - d.z * e2y, py = d.z * e2x - d.x * e2z, pz = d.x * e2y - d.y * e2x, det = e1x * px + e1y * py + e1z * pz;
        if (Math.abs(det) < 1e-12) continue;
        const sx = o.x - X[a], sy = o.y - X[a + 1], sz = o.z - X[a + 2], u = (sx * px + sy * py + sz * pz) / det; if (u < 0 || u > 1) continue;
        const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x, v = (d.x * qx + d.y * qy + d.z * qz) / det; if (v < 0 || u + v > 1) continue;
        const tt = (e2x * qx + e2y * qy + e2z * qz) / det;
        if (tt > 0.01 && tt < tmax) { tmax = tt; best = { i: cl.i, p: o.clone().addScaledVector(d, tt) }; }
      }
    }
    return best;
  }

  // ------------------------------------------------------------ mouse
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), info = container.querySelector(".demo-info");
  let grab = null, lastHover = 0;
  const setRay = (ev) => {
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1); ray.setFromCamera(ndc, camera);
  };
  function pick() {
    const o = ray.ray.origin, d = ray.ray.direction;
    const hit = world.castRay(new RAPIER.Ray({ x: o.x, y: o.y, z: o.z }, { x: d.x, y: d.y, z: d.z }), 40, true);
    const i = hit ? byCollider.get(hit.collider.handle) : undefined, t = hit ? (hit.timeOfImpact !== undefined ? hit.timeOfImpact : hit.toi) : 40, pf = pickFree(o, d, t);
    if (pf) return pf;
    return pickCloth(o, d, t) || (i === undefined ? null : { i, p: o.clone().addScaledVector(d, t) });
  }
  const matName = (m) => m.replace("cardboard_paper", "cardboard and paper").replace(/_/g, " ");   // material keys of the estimator, as words
  const label = (o) => `${o.name}  ·  ${matName(o.material)}  ·  ${o.mass.toFixed(1)} kg  ·  ${Math.round(o.density)} kg/m³  ·  E ${o.E.toExponential(1)} Pa  ·  ν ${o.nu.toFixed(2)}`;
  function target(ev) {
    setRay(ev);
    const G = grab || cgrab || sgrab, o = ray.ray.origin, d = ray.ray.direction, n = ev.shiftKey && !G.flat ? G.zf : tv2.set(0, 0, 1), den = d.dot(n);
    if (Math.abs(den) < 0.02) return;
    const t = tv.copy(G.hp).sub(o).dot(n) / den;
    if (t <= 0) return;
    const tg = o.clone().addScaledVector(d, t), offv = tg.clone().sub(G.hp), l = Math.hypot(offv.x, offv.y);
    if (l > 3) { tg.x = G.hp.x + (offv.x * 3) / l; tg.y = G.hp.y + (offv.y * 3) / l; }
    tg.z = Math.max(tg.z, S.floor_z + 0.02); G.tg = tg;
  }
  renderer.domElement.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    setRay(ev);
    const h = pick();
    if (!h) return;
    if (h.soft) { if (ev.shiftKey) pullStart(h.soft, h.p); else pressStart(h.soft, h.p); renderer.domElement.setPointerCapture(ev.pointerId); info.textContent = label(h.soft.o); return; }   // the plush: press it (Shift: pull it)
    const so = softSim && O[h.i].softI !== undefined ? soft[O[h.i].softI] : null;
    if (so && !ev.shiftKey) { pressStart(so, h.p); renderer.domElement.setPointerCapture(ev.pointerId); return; }   // a cushion: press it (Shift: move it)
    if (O[h.i].clothI !== undefined) { clothGrab(cloths[O[h.i].clothI], h.p); renderer.domElement.setPointerCapture(ev.pointerId); info.textContent = label(O[h.i]); return; }   // the blanket: pull it
    free(h.i);
    const [p, q] = pose(O[h.i].body);
    grab = { i: h.i, local: h.p.clone().sub(p).applyQuaternion(q.clone().invert()), hp: h.p.clone(), tg: h.p.clone(), zf: camera.getWorldDirection(new THREE.Vector3()) };
    controls.enabled = false; renderer.domElement.setPointerCapture(ev.pointerId); info.textContent = label(O[h.i]);
  });
  renderer.domElement.addEventListener("pointermove", (ev) => {
    if (press) { setRay(ev); press.e.copy(ray.ray.origin); press.d.copy(ray.ray.direction); return; }
    if (grab || cgrab || sgrab) { target(ev); return; }
    const now = performance.now();
    if (now - lastHover < 60 || ev.buttons) return;
    lastHover = now; setRay(ev);
    const h = pick(); info.textContent = h ? label(h.soft ? h.soft.o : O[h.i]) : ""; renderer.domElement.style.cursor = h ? "grab" : "";
  });
  const drop = () => { pressEnd(); pullEnd(); clothDrop(); if (grab) { const b = grab.i; grab = null; released(b); controls.enabled = true; } };
  renderer.domElement.addEventListener("pointerup", drop); renderer.domElement.addEventListener("pointercancel", drop);

  // ------------------------------------------------------------ loop
  let last = performance.now(), acc = 0, frame = 0;
  function physics(dt) {
    acc = Math.min(acc + dt, MAX_SUB * DT);
    while (acc >= DT) {
      if (grab) {                                         // spring from the grabbed point to the mouse target, limited to GRAB x the weight
        const o = O[grab.i], b = o.body, [p, q] = pose(b), gp = grab.local.clone().applyQuaternion(q).add(p), v = b.linvel(), w = b.angvel();
        const r = gp.clone().sub(p), vp = new THREE.Vector3(v.x, v.y, v.z).add(new THREE.Vector3(w.x, w.y, w.z).cross(r));
        const f = grab.tg.clone().sub(gp).multiplyScalar(o.mass * GRAB_W * GRAB_W).addScaledVector(vp, -2 * o.mass * GRAB_W), fm = GRAB * o.mass * 9.81;
        if (f.length() > fm) f.setLength(fm);
        b.resetForces(true); b.resetTorques(true); b.addForceAtPoint({ x: f.x, y: f.y, z: f.z }, { x: gp.x, y: gp.y, z: gp.z }, true);
      }
      world.step(); acc -= DT;
    }
    if (!grab) O.forEach((o) => { o.body.resetForces(false); o.body.resetTorques(false); });
  }
  function sync() {
    for (const o of O) {
      if (o.clothOn) continue;                             // a simulated cloth: its splats are written in world coordinates (clothShow)
      const t = o.body.translation(), r = o.body.rotation(); tq.set(r.x, r.y, r.z, r.w);
      o.mesh.position.copy(o.corr[0]).applyQuaternion(tq).add(tv.set(t.x, t.y, t.z)); o.mesh.quaternion.copy(tq).multiply(o.corr[1]);
    }
  }
  sync();
  renderer.setAnimationLoop(() => {
    const now = performance.now(), dt = Math.min((now - last) / 1000, 0.1); last = now;
    physics(dt); softFrame(dt);
    const live = clothFrame(dt) || softAny; fdt += 0.1 * (dt - fdt);
    gov = live ? (fdt > 1 / FPS_MIN ? Math.max(GOV_MIN, gov * 0.95) : Math.min(1, gov * 1.02)) : 1;
    if (++frame % 12 === 0) updatePairs();
    sync(); controls.update(); clampEye(camera.position); camera.lookAt(controls.target);
    renderer.render(scene, camera);
  });
  say("");
  const api = {
    dispose: () => { renderer.setAnimationLoop(null); controls.dispose(); renderer.dispose(); renderer.domElement.remove(); ring.remove(); note.remove(); if (softSim) softSim.destroy(); world.free(); window.__demo = null; },
    S, O, world, camera, controls, off, fix, gap, idx, key, RAPIER, reset: () => { grab = null; pressEnd(); pullEnd(); clothReset(); controls.enabled = true; soft.forEach(softStop); setup(); sync(); },
    cloths, clothGrab, clothDrop, cgrab: () => cgrab, Xc: () => Xc, CD: () => CD,
    soft, softSim: () => softSim, press: () => press, gov: () => gov,
    pressCheck: (name) => {                                // the press of the desktop viewer's check: from the cushion's centre toward its held nodes
      const so = soft[O[idx[name]].softI], v = so.verts, nv = so.body.nv, c = new THREE.Vector3(), h = new THREE.Vector3(); let nh = 0;
      for (let i = 0; i < nv; i++) { tv.set(v[3 * i], v[3 * i + 1], v[3 * i + 2]); c.add(tv); if (so.held0[i]) { h.add(tv); nh++; } }
      c.divideScalar(nv); const d = h.divideScalar(nh).sub(c).normalize(); let ext = 0;
      for (let i = 0; i < nv; i++) ext = Math.max(ext, -(tv.set(v[3 * i], v[3 * i + 1], v[3 * i + 2]).sub(c).dot(d)));
      so.o.mesh.updateMatrixWorld(true); const cw = c.clone().applyMatrix4(so.o.mesh.matrixWorld), dw = d.clone().transformDirection(so.o.mesh.matrixWorld);
      so.body.setHeld(so.held0); so.awake = true; so.t = 0;
      press = { so, e: cw.clone().addScaledVector(dw, -1.3), d: dw, t: 1.3 - ext, p: 0, F: 0, c: null, Fm: 0, pm: 0, p0: 0, k: 0 };
    },
    pressEnd, pressStart, pullStart, pullEnd, sgrab: () => sgrab,
    view: (k) => { const v = S.presets[k]; if (v) { camera.position.copy(V3(v[0])); controls.target.copy(V3(v[1])); } },
    push: (name, vx, vy, vz) => { const o = O[idx[name]]; free(idx[name]); o.body.setLinvel({ x: vx, y: vy, z: vz }, true); },
    state: () => O.map((o) => { const t = o.body.translation(), r = o.rest[0]; return [o.group, +(Math.hypot(t.x - r.x, t.y - r.y, t.z - r.z) * 100).toFixed(1), o.body.isSleeping()]; }),
    settled: () => O.map((o) => [o.group, +(Math.hypot(o.rest[0].x - o.pos[0], o.rest[0].y - o.pos[1], o.rest[0].z - o.pos[2]) * 100).toFixed(1), +(2 * Math.acos(Math.min(1, Math.abs(o.corr[1].w))) * 57.3).toFixed(1)]),
  };
  window.__demo = api;
  return api;
}
