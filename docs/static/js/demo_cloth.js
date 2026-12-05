// Cloth of the interactive demo: all cloths of a scene in one solver on WebGPU compute shaders, the model of our desktop viewer.
// Shells of springs and hinges, explicit (symplectic Euler):
//   stretch   a spring on every edge (stiffness from E t), damped along the spring
//   bending   a dihedral force on every inner edge with the rest angle of the scan (stiffness from the bending rigidity)
//   support   penalty contact with Coulomb friction against the floor plane and against a signed distance grid of what the cloth
//             lies on (per cloth, the grid follows the pose of that object)
//   cloth     contact between nodes of different cloths: two nodes repel below the sum of their radii, with friction. Neighbours are
//             searched every nb_every substeps (all pairs on the GPU, up to NB nodes within nb_r).
//   anchors   static friction where a cloth lies: a spring from a node to the spot it was taken up at, in the frame of its support
//             or relative to a node of the cloth under it. An anchor breaks for good when its force passes anch_g x the node's
//             weight, so a pull peels the cloth off.
//   load      a downward force per node: the weight of an object resting on the cloth
//   grab      a spring from the picked nodes to the mouse target
// A cloth that is not simulated (asleep, or still carried by its rigid body) keeps its nodes in place and is an obstacle for the others.
// Per substep: one pass over the hinges, one over the nodes (springs, hinge forces, contacts, integration) from one state buffer into
// the other. No self-collision and no contact with objects other than the support.

const NB = 10, MAXC = 8;
const WGSL = /* wgsl */ `
struct CP { dim: vec4f, lo: vec4f, r0: vec4f, r1: vec4f, r2: vec4f, p: vec4f, p0: vec4f, pv: vec4f, gt: vec4f };   // dim.w: bits of the grid's offset, lo.w: simulated, gt.w: grab stiffness
struct U { dt: f32, g: f32, floor_z: f32, margin: f32, kc: f32, mu: f32, drag: f32, hmin: f32, cell: f32, anch_g: f32, anch_w: f32, nb_r: f32, c: array<CP, ${MAXC}> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> XA: array<vec4f>;          // 2 per node: position (w: anchored), velocity
@group(0) @binding(2) var<storage, read_write> XB: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> HF: array<vec4f>;    // 4 per hinge: force on each of its nodes
@group(0) @binding(4) var<storage, read> ND: array<vec4f>;          // 4 per node: (mass, load, grab weight, radius), bits (first spring, springs, first hinge entry, hinge entries), (anchor, bits of its reference node or -1), bits (cloth)
@group(0) @binding(5) var<storage, read> ADJ: array<vec4f>;         // per node and spring: bits of the other node, rest length, stiffness, damping. Per node and hinge: bits of hinge * 4 + corner
@group(0) @binding(6) var<storage, read> SDF: array<f32>;
@group(0) @binding(7) var<storage, read_write> NBR: array<i32>;     // NB neighbours per node, -1: none
@group(0) @binding(8) var<storage, read> HI: array<vec4u>;          // hinge nodes: the two tips, then the edge
@group(0) @binding(9) var<storage, read> HP: array<vec4f>;          // rest angle, stiffness, damping

@compute @workgroup_size(64) fn hinges(@builtin(global_invocation_id) id: vec3u) {
  let t = id.x; if (t >= arrayLength(&HI)) { return; }
  let n = HI[t]; let x1 = XA[2u * n.x].xyz; let x2 = XA[2u * n.y].xyz; let x3 = XA[2u * n.z].xyz; let x4 = XA[2u * n.w].xyz;
  var n1 = cross(x3 - x1, x4 - x1); var n2 = cross(x4 - x2, x3 - x2); let l1 = length(n1); let l2 = length(n2);
  var ft = 0.0; var d1 = vec3f(0.0); var d2 = vec3f(0.0); var d3 = vec3f(0.0); var d4 = vec3f(0.0);
  if (l1 >= 1.0e-9 && l2 >= 1.0e-9) {
    let e = x4 - x3; let el = length(e); let eh = e / el; let amin = el * u.hmin;      // a triangle lower than hmin over the edge counts as hmin high
    let c = clamp(dot(n1, n2) / (l1 * l2), -1.0, 1.0); n1 = n1 / max(l1 * l1, amin * amin); n2 = n2 / max(l2 * l2, amin * amin);
    let ang = acos(c) * sign(dot(cross(n2, n1), eh));
    d1 = n1 * el; d2 = n2 * el; d3 = n1 * dot(x1 - x4, eh) + n2 * dot(x2 - x4, eh); d4 = n1 * dot(x3 - x1, eh) + n2 * dot(x3 - x2, eh);
    var da = ang - HP[t].x;
    if (da > 3.14159265) { da -= 6.2831853; }                         // the angle wraps at a fold through 180 deg
    if (da < -3.14159265) { da += 6.2831853; }
    ft = -el * (HP[t].y * da + HP[t].z * (dot(d1, XA[2u * n.x + 1u].xyz) + dot(d2, XA[2u * n.y + 1u].xyz) + dot(d3, XA[2u * n.z + 1u].xyz) + dot(d4, XA[2u * n.w + 1u].xyz)));
  }
  HF[4u * t] = vec4f(d1 * ft, 0.0); HF[4u * t + 1u] = vec4f(d2 * ft, 0.0); HF[4u * t + 2u] = vec4f(d3 * ft, 0.0); HF[4u * t + 3u] = vec4f(d4 * ft, 0.0);
}

fn sdv(c: u32, i: vec3i) -> f32 { let d = vec3i(u.c[c].dim.xyz); return SDF[bitcast<u32>(u.c[c].dim.w) + u32((i.x * d.y + i.y) * d.z + i.z)]; }
fn sd(c: u32, q: vec3f) -> f32 {                                     // trilinear, outside the grid = far
  let dm = u.c[c].dim.xyz;
  if (q.x < 0.0 || q.y < 0.0 || q.z < 0.0 || q.x > dm.x - 1.0 || q.y > dm.y - 1.0 || q.z > dm.z - 1.0) { return 1.0; }
  let i = min(vec3i(q), vec3i(dm) - vec3i(2)); let f = q - vec3f(i);
  let c00 = mix(sdv(c, i), sdv(c, i + vec3i(1, 0, 0)), f.x); let c10 = mix(sdv(c, i + vec3i(0, 1, 0)), sdv(c, i + vec3i(1, 1, 0)), f.x);
  let c01 = mix(sdv(c, i + vec3i(0, 0, 1)), sdv(c, i + vec3i(1, 0, 1)), f.x); let c11 = mix(sdv(c, i + vec3i(0, 1, 1)), sdv(c, i + vec3i(1, 1, 1)), f.x);
  return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

@compute @workgroup_size(64) fn nodes(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= arrayLength(&XA) / 2u) { return; }
  let xa = XA[2u * i]; let xi = xa.xyz; var aon = xa.w; var vi = XA[2u * i + 1u].xyz;
  let nd = ND[4u * i]; let mi = nd.x; let ix = bitcast<vec4u>(ND[4u * i + 1u]); let an = ND[4u * i + 2u]; let aref = bitcast<i32>(an.w); let c = bitcast<u32>(ND[4u * i + 3u].x);
  if (u.c[c].lo.w <= 0.0) { XB[2u * i] = xa; XB[2u * i + 1u] = vec4f(0.0); return; }   // not simulated: it stays where it is
  let pv = u.c[c].pv.xyz;
  var F = vec3f(0.0, 0.0, -u.g * mi - nd.y);
  for (var k = ix.x; k < ix.x + ix.y; k++) {                          // springs
    let s = ADJ[k]; let j = bitcast<u32>(s.x); let d = XA[2u * j].xyz - xi; let l = length(d);
    if (l > 1.0e-9) { let n = d / l; F += (s.z * (l - s.y) + s.w * dot(XA[2u * j + 1u].xyz - vi, n)) * n; }
  }
  for (var k = ix.z; k < ix.z + ix.w; k++) { F += HF[bitcast<u32>(ADJ[k].x)].xyz; }   // hinges
  let ke = u.kc * mi / (u.dt * u.dt); let kdc = 1.4 * sqrt(ke * mi); let kt = 0.9 * mi / u.dt;
  // friction once for all contacts of the node: their normal forces summed, against the force-weighted velocity of what it touches
  var fsum = 0.0; var nsum = vec3f(0.0); var vsum = vec3f(0.0);
  if (xi.z < u.floor_z + u.margin) { let fn_ = max(ke * (u.floor_z + u.margin - xi.z) - kdc * vi.z, 0.0); F.z += fn_; fsum += fn_; nsum.z += fn_; }
  let R = mat3x3f(u.c[c].r0.xyz, u.c[c].r1.xyz, u.c[c].r2.xyz); let xs = R * (xi - u.c[c].p.xyz) + u.c[c].p0.xyz; let q = (xs - u.c[c].lo.xyz) / u.cell; let dist = sd(c, q);
  if (dist < u.margin) {
    let gr = vec3f(sd(c, q + vec3f(0.5, 0.0, 0.0)) - sd(c, q - vec3f(0.5, 0.0, 0.0)), sd(c, q + vec3f(0.0, 0.5, 0.0)) - sd(c, q - vec3f(0.0, 0.5, 0.0)), sd(c, q + vec3f(0.0, 0.0, 0.5)) - sd(c, q - vec3f(0.0, 0.0, 0.5)));
    let gl = length(gr);
    if (gl > 1.0e-6) {
      let n = transpose(R) * (gr / gl); let fn_ = max(ke * (u.margin - dist) - kdc * dot(vi - pv, n), 0.0);
      F += n * fn_; fsum += fn_; nsum += n * fn_; vsum += pv * fn_;
    }
  }
  for (var k = 0u; k < ${NB}u; k++) {                                // nodes of other cloths
    let j = NBR[${NB}u * i + k];
    if (j >= 0) {
      let ju = u32(j); let dv = xi - XA[2u * ju].xyz; let dl = length(dv); let d0 = nd.w + ND[4u * ju].w;
      if (dl < d0 && dl > 1.0e-6) {
        let n = dv / dl; let vj = XA[2u * ju + 1u].xyz; let fn_ = max(ke * (d0 - dl) - kdc * dot(vi - vj, n), 0.0);
        F += n * fn_; fsum += fn_; nsum += n * fn_; vsum += vj * fn_;
      }
    }
  }
  if (fsum > 1.0e-9) {
    let nl = length(nsum); var vr = vi - vsum / fsum;
    if (nl > 1.0e-9) { let nn = nsum / nl; vr -= dot(vr, nn) * nn; }
    let s = length(vr);
    if (s > 1.0e-6) { F -= vr * (min(u.mu * fsum, kt * s) / s); }
  }
  if (nd.z > 0.0) { aon = 0.0; }                                     // a grabbed node comes off its anchor
  if (aon > 0.0) {                                                   // static friction of the resting cloth
    let ka = mi * u.anch_w * u.anch_w; var fa = vec3f(0.0); var vb = pv;
    if (aref >= 0) { fa = ka * (XA[2u * u32(aref)].xyz + an.xyz - xi); vb = XA[2u * u32(aref) + 1u].xyz; } else { fa = transpose(R) * (ka * (an.xyz - xs)); }
    if (length(fa) > u.anch_g * mi * u.g) { aon = 0.0; } else { F += fa - 2.0 * mi * u.anch_w * (vi - vb); }
  }
  if (nd.z > 0.0) { let gk = u.c[c].gt.w; F += nd.z * (gk * (u.c[c].gt.xyz - xi) - 2.0 * sqrt(gk * mi) * vi); }
  vi = (vi + u.dt * F / mi) * (1.0 - u.drag * u.dt);
  let sp = length(vi); if (sp > 15.0) { vi *= 15.0 / sp; }           // a yank cannot throw nodes across the room
  if (!(sp == sp)) { vi = vec3f(0.0); }
  XB[2u * i] = vec4f(xi + u.dt * vi, aon); XB[2u * i + 1u] = vec4f(vi, 0.0);
}

@compute @workgroup_size(64) fn neighbours(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let n = arrayLength(&XA) / 2u; if (i >= n) { return; }
  let ci = bitcast<u32>(ND[4u * i + 3u].x); var cnt = 0u;
  if (u.c[ci].lo.w > 0.0) {
    let xi = XA[2u * i].xyz;
    for (var j = 0u; j < n; j++) {
      if (bitcast<u32>(ND[4u * j + 3u].x) != ci && cnt < ${NB}u && distance(XA[2u * j].xyz, xi) < u.nb_r) { NBR[${NB}u * i + cnt] = i32(j); cnt++; }
    }
  }
  for (var k = cnt; k < ${NB}u; k++) { NBR[${NB}u * i + k] = -1; }
}`;

// sim: the object of createSoftSim (demo_soft.js), its WebGPU device is shared.
// d: { n, mass, rad, cid, edges, L0, ks, kd, hinge, rest, kb, kbd, sdf (Float32Array, the grids one after the other) }, par: { dt, nb_every }
export function addClothWorld(sim, d, par) {
  const device = sim.device, B = GPUBufferUsage, n = d.n, ne = d.L0.length, nh = d.rest.length, C = Math.max(...d.cid) + 1;
  if (C > MAXC) throw new Error("too many cloths");
  if (!sim.clothP) {
    const module = device.createShaderModule({ code: WGSL });
    const ent = (binding, type) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } }), RW = (b) => ent(b, "storage"), RO = (b) => ent(b, "read-only-storage");
    const mk = (entries, entryPoint) => {
      const layout = device.createBindGroupLayout({ entries });
      return { layout, pipeline: device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint } }) };
    };
    sim.clothP = { hinges: mk([ent(0, "uniform"), RO(1), RW(3), RO(8), RO(9)], "hinges"), nodes: mk([ent(0, "uniform"), RO(1), RW(2), RW(3), RO(4), RO(5), RO(6), RW(7)], "nodes"),
                   neighbours: mk([ent(0, "uniform"), RO(1), RO(4), RW(7)], "neighbours") };
  }
  const P = sim.clothP, buf = (size, usage) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage }), w = (b, a, at = 0) => device.queue.writeBuffer(b, at, a);
  // per node: its springs (the other node, rest length, stiffness, damping), then its hinge entries, all in one list
  const sc = new Uint32Array(n + 1), hc = new Uint32Array(n + 1);
  for (let k = 0; k < 2 * ne; k++) sc[d.edges[k] + 1]++;
  for (let k = 0; k < 4 * nh; k++) hc[d.hinge[k] + 1]++;
  for (let i = 0; i < n; i++) { sc[i + 1] += sc[i]; hc[i + 1] += hc[i]; }
  const adj = new Float32Array(4 * (2 * ne + 4 * nh)), adju = new Uint32Array(adj.buffer), sf = sc.slice(0, n), hf = hc.slice(0, n), h0 = 2 * ne;
  for (let e = 0; e < ne; e++) for (let s = 0; s < 2; s++) {
    const i = d.edges[2 * e + s], j = d.edges[2 * e + 1 - s], k = 4 * sf[i]++; adju[k] = j; adj[k + 1] = d.L0[e]; adj[k + 2] = d.ks[e]; adj[k + 3] = d.kd[e];
  }
  for (let k = 0; k < 4 * nh; k++) adju[4 * (h0 + hf[d.hinge[k]]++)] = k;
  const hp = new Float32Array(4 * nh); for (let t = 0; t < nh; t++) { hp[4 * t] = d.rest[t]; hp[4 * t + 1] = d.kb[t]; hp[4 * t + 2] = d.kbd[t]; }
  const nd = new Float32Array(16 * n), ndu = new Uint32Array(nd.buffer), ndi = new Int32Array(nd.buffer);
  for (let i = 0; i < n; i++) {
    nd[16 * i] = d.mass[i]; nd[16 * i + 3] = d.rad[i]; ndu[16 * i + 4] = sc[i]; ndu[16 * i + 5] = sc[i + 1] - sc[i]; ndu[16 * i + 6] = h0 + hc[i]; ndu[16 * i + 7] = hc[i + 1] - hc[i];
    ndi[16 * i + 11] = -1; ndu[16 * i + 12] = d.cid[i];
  }
  const nb0 = new Int32Array(NB * n).fill(-1);
  const g = { A: buf(n * 32, B.STORAGE | B.COPY_SRC | B.COPY_DST), Bb: buf(n * 32, B.STORAGE | B.COPY_SRC | B.COPY_DST), HF: buf(nh * 64, B.STORAGE), ND: buf(n * 64, B.STORAGE | B.COPY_DST),
              ADJ: buf(adj.byteLength, B.STORAGE | B.COPY_DST), SDF: buf(d.sdf.byteLength, B.STORAGE | B.COPY_DST), NBR: buf(nb0.byteLength, B.STORAGE | B.COPY_DST), HI: buf(nh * 16, B.STORAGE | B.COPY_DST),
              HP: buf(nh * 16, B.STORAGE | B.COPY_DST), U: buf(48 + 144 * MAXC, B.UNIFORM | B.COPY_DST) };
  w(g.ADJ, adj); w(g.SDF, d.sdf); w(g.HI, d.hinge); w(g.HP, hp); w(g.ND, nd); w(g.NBR, nb0);
  const bg = (p, list) => device.createBindGroup({ layout: p.layout, entries: list.map(([binding, buffer]) => ({ binding, resource: { buffer } })) });
  const G = [[g.A, g.Bb], [g.Bb, g.A]].map(([a, b]) => ({ hinges: bg(P.hinges, [[0, g.U], [1, a], [3, g.HF], [8, g.HI], [9, g.HP]]),
                                                         nodes: bg(P.nodes, [[0, g.U], [1, a], [2, b], [3, g.HF], [4, g.ND], [5, g.ADJ], [6, g.SDF], [7, g.NBR]]) }));
  const GN = bg(P.neighbours, [[0, g.U], [1, g.A], [4, g.ND], [7, g.NBR]]);
  const stage = [0, 1, 2].map(() => ({ buf: buf(n * 32, B.MAP_READ | B.COPY_DST), busy: false })), ub = new Float32Array(12 + 36 * MAXC), ubu = new Uint32Array(ub.buffer);
  let seq = 0, done = 0, sub = 0, ndDirty = false;
  const world = { n, C, dt: par.dt, onResult: null, seq: () => seq };
  // nodes i0 .. i0 + cnt: positions x (Float32Array, 3 per node, world), anchored (0/1 per node or null = none). Their velocities are zero.
  world.setState = (i0, cnt, x, anchored) => {              // the state is in A between frames (an even number of substeps)
    const a = new Float32Array(8 * cnt);
    for (let i = 0; i < cnt; i++) { a[8 * i] = x[3 * i]; a[8 * i + 1] = x[3 * i + 1]; a[8 * i + 2] = x[3 * i + 2]; a[8 * i + 3] = anchored && anchored[i] ? 1 : 0; }
    w(g.A, a, i0 * 32);
  };
  world.setAnchor = (i, x, y, z, ref) => { nd[16 * i + 8] = x; nd[16 * i + 9] = y; nd[16 * i + 10] = z; ndi[16 * i + 11] = ref; ndDirty = true; };
  world.setLoad = (i, f) => { nd[16 * i + 1] = f; ndDirty = true; };
  world.setGrab = (i, wt) => { nd[16 * i + 2] = wt; ndDirty = true; };
  // un: { floor_z, margin, kc, mu, drag, hmin, cell, anch_g, anch_w, nb_r, cloths: per cloth { dim, off, lo, active, R (9 numbers, columns), p, p0, pv, gt, gk } }
  // Returns the number of this step (its result carries it), 0 if the GPU has not returned the last frames yet.
  world.step = (tsim, maxSub, un) => {
    const st = stage.find((s) => !s.busy); if (!st || sim.lost) return 0;
    if (ndDirty) { w(g.ND, nd); ndDirty = false; }
    const nsub = 2 * Math.max(1, Math.min(Math.ceil(tsim / par.dt / 2), Math.floor(maxSub / 2)));
    ub.set([par.dt, 9.81, un.floor_z, un.margin, un.kc, un.mu, un.drag, un.hmin, un.cell, un.anch_g, un.anch_w, un.nb_r]);
    un.cloths.forEach((c, k) => {
      const o = 12 + 36 * k; ub.set([...c.dim, 0, ...c.lo, c.active ? 1 : 0, c.R[0], c.R[1], c.R[2], 0, c.R[3], c.R[4], c.R[5], 0, c.R[6], c.R[7], c.R[8], 0, ...c.p, 0, ...c.p0, 0, ...c.pv, 0, ...c.gt, c.gk], o); ubu[o + 3] = c.off;
    });
    w(g.U, ub);
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass(), wn = Math.ceil(n / 64), wh = Math.ceil(nh / 64);
    for (let s = 0; s < nsub; s++, sub++) {
      if (C > 1 && sub % par.nb_every === 0 && (s & 1) === 0) { pass.setPipeline(P.neighbours.pipeline); pass.setBindGroup(0, GN); pass.dispatchWorkgroups(wn); }
      pass.setPipeline(P.hinges.pipeline); pass.setBindGroup(0, G[s & 1].hinges); pass.dispatchWorkgroups(wh);
      pass.setPipeline(P.nodes.pipeline); pass.setBindGroup(0, G[s & 1].nodes); pass.dispatchWorkgroups(wn);
    }
    pass.end(); enc.copyBufferToBuffer(g.A, 0, st.buf, 0, n * 32); device.queue.submit([enc.finish()]);
    const my = ++seq; st.busy = true;
    st.buf.mapAsync(GPUMapMode.READ).then(() => {
      const a = new Float32Array(st.buf.getMappedRange().slice(0)); st.buf.unmap(); st.busy = false;
      if (my > done && world.onResult) { done = my; world.onResult(a, my); }
    }).catch(() => { st.busy = false; });
    return my;
  };
  world.destroy = () => { Object.values(g).forEach((b) => b.destroy()); stage.forEach((s) => s.buf.destroy()); };
  return world;
}
