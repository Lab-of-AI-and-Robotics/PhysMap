// Deformable objects of the interactive demo: an explicit tetrahedral FEM on WebGPU compute shaders.
// The same model as our desktop viewer: stable Neo-Hookean elasticity (Smith et al. 2018) with the Lame parameters from the estimated
// Young's modulus and Poisson's ratio, node masses from the estimated density, strain-rate damping, symplectic Euler with substeps
// below the CFL limit, and a force-limited sphere (the press of the mouse) as a penalty contact. A body is simulated in the frame of
// its object, held by pinned nodes (where it touches its support), without gravity: its scanned shape already is the shape at rest.
// Per substep: one pass over the tetrahedra (elastic forces) and one over the nodes (gather, contact, integrate).
// Once per frame: the rotation of every tetrahedron (for the orientation of the Gaussians inside it), then nodes and rotations are read back.

const WGSL = /* wgsl */ `
struct U { mu: f32, lam: f32, kd: f32, dt: f32, ke: f32, mbar: f32, damp: f32, fr: f32, g: f32, floor_z: f32, kdc: f32, gk: f32, fc: vec4f, d: vec4f, box_lo: vec4f, box_hi: vec4f, gt: vec4f };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> X: array<vec4f>;     // node position, w: press force along d summed over the frame's substeps
@group(0) @binding(2) var<storage, read_write> V: array<vec4f>;     // node velocity
@group(0) @binding(3) var<storage, read> TI: array<vec4u>;          // tetrahedron nodes
@group(0) @binding(4) var<storage, read> TD: array<vec4f>;          // 3 per tetrahedron: columns of the inverse rest edge matrix, w of the first: rest volume
@group(0) @binding(5) var<storage, read_write> H: array<vec4f>;     // 3 per tetrahedron: forces on its nodes 1 to 3 (node 0: minus their sum)
@group(0) @binding(6) var<storage, read> NS: array<vec4u>;          // node: inverse mass (0: held) and mass as float bits, first entry and count in ADJ
@group(0) @binding(7) var<storage, read> ADJ: array<u32>;           // tetrahedron * 4 + corner
@group(0) @binding(8) var<storage, read_write> Q: array<vec4f>;     // rotation of each tetrahedron (quaternion xyzw)
@group(0) @binding(9) var<storage, read> GR: array<f32>;           // 1: the node is pulled toward gt (a body that lies free)
@group(0) @binding(10) var<storage, read> WL: array<vec4f>;        // walls of a body that lies free: [0].x = count, then segments (ax, ay, bx, by) of a closed outline

@compute @workgroup_size(64) fn tets(@builtin(global_invocation_id) id: vec3u) {
  let t = id.x; if (t >= arrayLength(&TI)) { return; }
  let n = TI[t]; let x0 = X[n.x].xyz; let v0 = V[n.x].xyz;
  let Dinv = mat3x3f(TD[3u * t].xyz, TD[3u * t + 1u].xyz, TD[3u * t + 2u].xyz); let vol = TD[3u * t].w;
  let F = mat3x3f(X[n.y].xyz - x0, X[n.z].xyz - x0, X[n.w].xyz - x0) * Dinv;
  let Fd = mat3x3f(V[n.y].xyz - v0, V[n.z].xyz - v0, V[n.w].xyz - v0) * Dinv;
  let c0 = cross(F[1], F[2]); let c1 = cross(F[2], F[0]); let c2 = cross(F[0], F[1]);
  let J = dot(F[0], c0); let lam_s = u.lam + u.mu; let alpha = 1.0 + u.mu / lam_s;   // stable Neo-Hookean: no singularity at J <= 0
  let P = u.mu * F + (lam_s * (J - alpha)) * mat3x3f(c0, c1, c2) + u.kd * Fd;
  let Hm = (-vol) * (P * transpose(Dinv));
  H[3u * t] = vec4f(Hm[0], 0.0); H[3u * t + 1u] = vec4f(Hm[1], 0.0); H[3u * t + 2u] = vec4f(Hm[2], 0.0);
}

@compute @workgroup_size(64) fn nodes(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= arrayLength(&X)) { return; }
  let s = NS[i]; let inv_m = bitcast<f32>(s.x); let m = bitcast<f32>(s.y);
  var f = vec3f(0.0, 0.0, -u.g * m);
  for (var k = s.z; k < s.z + s.w; k++) {
    let e = ADJ[k]; let t = e >> 2u; let c = e & 3u;
    if (c == 0u) { f -= H[3u * t].xyz + H[3u * t + 1u].xyz + H[3u * t + 2u].xyz; } else { f += H[3u * t + c - 1u].xyz; }
  }
  var xi = X[i]; var vi = V[i].xyz; let ke = u.ke * m / u.mbar; let kdc = u.kdc * m / u.mbar;   // the same contact frequency and damping ratio for every node
  var pen = 0.0;                                                     // a body that lies free: the top of its support box and the floor plane, with Coulomb-limited tangential damping
  if (xi.x > u.box_lo.x && xi.x < u.box_hi.x && xi.y > u.box_lo.y && xi.y < u.box_hi.y && xi.z < u.box_hi.z && xi.z > u.box_lo.z) { pen = u.box_hi.z - xi.z; }
  if (xi.z < u.floor_z) { pen = max(pen, u.floor_z - xi.z); }
  if (pen > 0.0) {
    let fn_ = ke * pen - kdc * min(vi.z, 0.0); let vt = vec3f(vi.xy, 0.0); let sl = length(vt); f.z += fn_;
    if (sl > 1.0e-6) { f -= vt * (min(0.6 * fn_, kdc * sl) / sl); }
  }
  let nw = u32(WL[0].x);                                             // outside the outline: pushed back to it like the floor (a real capture: the edge of its scanned floor)
  if (nw > 0u) {
    var inside = false; var best = 1.0e9; var bq = vec2f(0.0, 0.0); let p = xi.xy;
    for (var k = 1u; k <= nw; k++) {
      let sg = WL[k]; let a = sg.xy; let b = sg.zw;
      if ((a.y > p.y) != (b.y > p.y)) { if (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) { inside = !inside; } }
      let ab = b - a; let tt = clamp(dot(p - a, ab) / max(dot(ab, ab), 1.0e-9), 0.0, 1.0); let q = a + tt * ab; let dq = distance(p, q);
      if (dq < best) { best = dq; bq = q; }
    }
    if (!inside && best > 1.0e-6) { let nr = (bq - p) / best; f += vec3f(nr * (ke * best - kdc * min(dot(vi.xy, nr), 0.0)), 0.0); }
  }
  if (GR[i] > 0.0) { let gk = u.gk * m / u.mbar; f += gk * (u.gt.xyz - xi.xyz) - 0.05 * gk * vi; }   // the mouse pull, in proportion to the node's mass (the same
  // stiffness for every node made its damping term unstable on the lightest nodes, 0.07 g at a corner of the cage)
  if (u.fr > 0.0) {                                                  // the press: a sphere, the same contact frequency for every node
    let dd = xi.xyz - u.fc.xyz; let r = length(dd);
    if (r < u.fr && r > 1.0e-6) { let fp = ke * (u.fr - r) * dd / r; f += fp; xi.w += dot(fp, u.d.xyz); }
  }
  vi = (vi + u.dt * f * inv_m) * u.damp;
  X[i] = vec4f(xi.xyz + u.dt * vi, xi.w); V[i] = vec4f(vi, 0.0);
}

@compute @workgroup_size(64) fn clear(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= arrayLength(&X)) { return; }
  X[i].w = 0.0;
}

fn qmul(a: vec4f, b: vec4f) -> vec4f { return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
fn qrot(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }

@compute @workgroup_size(64) fn rots(@builtin(global_invocation_id) id: vec3u) {
  let t = id.x; if (t >= arrayLength(&TI)) { return; }
  let n = TI[t]; let x0 = X[n.x].xyz;
  let Dinv = mat3x3f(TD[3u * t].xyz, TD[3u * t + 1u].xyz, TD[3u * t + 2u].xyz);
  let F = mat3x3f(X[n.y].xyz - x0, X[n.z].xyz - x0, X[n.w].xyz - x0) * Dinv;
  var q = Q[t];                                                      // rotation part of F, started from the last frame's (Mueller et al. 2016)
  for (var k = 0; k < 8; k++) {
    let r0 = qrot(q, vec3f(1.0, 0.0, 0.0)); let r1 = qrot(q, vec3f(0.0, 1.0, 0.0)); let r2 = qrot(q, vec3f(0.0, 0.0, 1.0));
    let om = (cross(r0, F[0]) + cross(r1, F[1]) + cross(r2, F[2])) / (abs(dot(r0, F[0]) + dot(r1, F[1]) + dot(r2, F[2])) + 1.0e-9);
    let w = length(om); if (w < 1.0e-7) { break; }
    q = normalize(qmul(vec4f(om / w * sin(0.5 * w), cos(0.5 * w)), q));
  }
  if (!(q.w == q.w) || abs(dot(q, q) - 1.0) > 0.01) { q = vec4f(0.0, 0.0, 0.0, 1.0); }
  Q[t] = q;
}`;

const SLOT = 256, SLOTS = 4;                                        // the press ball moves in 4 parts per frame: one uniform block for each

// A WebGPU device with hardware acceleration, or null (no WebGPU, or only a software adapter: far too slow for the substeps).
export async function createSoftSim(allowSoftware = false) {
  if (!navigator.gpu) return null;
  let adapter = null;
  try { adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }); } catch (e) { return null; }
  if (!adapter) return null;
  const inf = adapter.info || {};
  if (!allowSoftware && (adapter.isFallbackAdapter || inf.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test((inf.architecture || "") + (inf.description || "") + (inf.device || "")))) return null;
  let device;
  try { device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 8) } }); } catch (e) { return null; }
  const module = device.createShaderModule({ code: WGSL }), sim = { device, lost: false, adapter: (inf.vendor || "") + " " + (inf.architecture || "") };
  device.lost.then(() => { sim.lost = true; });
  const ent = (binding, type, dyn = false) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type, hasDynamicOffset: dyn } });
  const U = (dyn) => ent(0, "uniform", dyn), RW = (b) => ent(b, "storage"), RO = (b) => ent(b, "read-only-storage");
  const mk = (entries, entryPoint) => {
    const layout = device.createBindGroupLayout({ entries });
    return { layout, pipeline: device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint } }) };
  };
  const P = { tets: mk([U(true), RW(1), RW(2), RO(3), RO(4), RW(5)], "tets"), nodes: mk([U(true), RW(1), RW(2), RW(5), RO(6), RO(7), RO(9), RO(10)], "nodes"),
              clear: mk([RW(1)], "clear"), rots: mk([RW(1), RO(3), RO(4), RW(8)], "rots") };
  const info = await module.getCompilationInfo();
  if (info.messages.some((m) => m.type === "error")) { console.error(info.messages); return null; }

  // verts: Float32Array nv*3, mass: Float32Array nv, tets: Uint32Array nt*4, par: { mu, lam, kd, dt, ke, mbar } and, for a body that lies free
  // under gravity instead of being held by pinned nodes, { g, floor_z, box_lo, box_hi, kdc }
  sim.add = (verts, mass, tets, par) => {
    const nv = mass.length, nt = tets.length / 4, B = GPUBufferUsage;
    const buf = (size, usage) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
    const x0 = new Float32Array(nv * 4); for (let i = 0; i < nv; i++) { x0[4 * i] = verts[3 * i]; x0[4 * i + 1] = verts[3 * i + 1]; x0[4 * i + 2] = verts[3 * i + 2]; }
    const td = new Float32Array(nt * 12);
    for (let t = 0; t < nt; t++) {                                 // inverse of the rest edge matrix (columns x1 - x0, x2 - x0, x3 - x0) and the rest volume
      const a = tets[4 * t] * 3, e = [1, 2, 3].map((k) => { const b = tets[4 * t + k] * 3; return [verts[b] - verts[a], verts[b + 1] - verts[a + 1], verts[b + 2] - verts[a + 2]]; });
      const [[a00, a10, a20], [a01, a11, a21], [a02, a12, a22]] = e, det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20), r = 1 / det;
      const inv = [[(a11 * a22 - a12 * a21) * r, (a02 * a21 - a01 * a22) * r, (a01 * a12 - a02 * a11) * r], [(a12 * a20 - a10 * a22) * r, (a00 * a22 - a02 * a20) * r, (a02 * a10 - a00 * a12) * r],
                   [(a10 * a21 - a11 * a20) * r, (a01 * a20 - a00 * a21) * r, (a00 * a11 - a01 * a10) * r]];   // rows
      for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) td[12 * t + 4 * c + k] = inv[k][c];
      td[12 * t + 3] = det / 6;
    }
    const cnt = new Uint32Array(nv + 1); for (let k = 0; k < tets.length; k++) cnt[tets[k] + 1]++;
    for (let i = 0; i < nv; i++) cnt[i + 1] += cnt[i];
    const adj = new Uint32Array(tets.length), fill = cnt.slice(0, nv); for (let k = 0; k < tets.length; k++) adj[fill[tets[k]]++] = k;   // k = tetrahedron * 4 + corner
    const ns = new Uint32Array(nv * 4), nsf = new Float32Array(ns.buffer);
    for (let i = 0; i < nv; i++) { nsf[4 * i] = 1 / mass[i]; nsf[4 * i + 1] = mass[i]; ns[4 * i + 2] = cnt[i]; ns[4 * i + 3] = cnt[i + 1] - cnt[i]; }
    const q0 = new Float32Array(nt * 4); for (let t = 0; t < nt; t++) q0[4 * t + 3] = 1;
    const g = { X: buf(nv * 16, B.STORAGE | B.COPY_SRC | B.COPY_DST), V: buf(nv * 16, B.STORAGE | B.COPY_DST), TI: buf(nt * 16, B.STORAGE | B.COPY_DST), TD: buf(nt * 48, B.STORAGE | B.COPY_DST),
                H: buf(nt * 48, B.STORAGE), NS: buf(nv * 16, B.STORAGE | B.COPY_DST), ADJ: buf(adj.byteLength, B.STORAGE | B.COPY_DST), Q: buf(nt * 16, B.STORAGE | B.COPY_SRC | B.COPY_DST),
                U: buf(SLOT * SLOTS, B.UNIFORM | B.COPY_DST), GR: buf(nv * 4, B.STORAGE | B.COPY_DST) };
    const wp = par.walls || [], wl = new Float32Array(4 + 4 * wp.length); wl[0] = wp.length;   // walls: count, then the closed outline as segments
    for (let k = 0; k < wp.length; k++) { const a = wp[k], b = wp[(k + 1) % wp.length]; wl.set([a[0], a[1], b[0], b[1]], 4 + 4 * k); }
    g.WL = buf(wl.byteLength, B.STORAGE | B.COPY_DST);
    const w = (b, a) => device.queue.writeBuffer(b, 0, a);
    w(g.TI, tets); w(g.TD, td); w(g.ADJ, adj); w(g.WL, wl);
    const bg = (p, list) => device.createBindGroup({ layout: p.layout, entries: list.map(([binding, buffer, size]) => ({ binding, resource: size ? { buffer, size } : { buffer } })) });
    const G = { tets: bg(P.tets, [[0, g.U, 128], [1, g.X], [2, g.V], [3, g.TI], [4, g.TD], [5, g.H]]), nodes: bg(P.nodes, [[0, g.U, 128], [1, g.X], [2, g.V], [5, g.H], [6, g.NS], [7, g.ADJ], [9, g.GR], [10, g.WL]]),
                clear: bg(P.clear, [[1, g.X]]), rots: bg(P.rots, [[1, g.X], [3, g.TI], [4, g.TD], [8, g.Q]]) };
    const stage = [0, 1, 2].map(() => ({ buf: buf((nv + nt) * 16, B.MAP_READ | B.COPY_DST), busy: false }));
    const zeros = new Float32Array(nv * 4), ub = new Float32Array((SLOT * SLOTS) / 4);
    let seq = 0, done = 0;
    const body = { nv, nt, dt: par.dt, x0, onResult: null, epoch: 0 };
    body.setGrab = (flags) => { w(g.GR, flags || new Float32Array(nv)); };
    body.setHeld = (held) => { for (let i = 0; i < nv; i++) nsf[4 * i] = held[i] ? 0 : 1 / mass[i]; w(g.NS, ns); };
    body.reset = () => { w(g.X, x0); w(g.V, zeros); w(g.Q, q0); body.epoch++; };
    // Advance by tsim seconds (at most maxSub substeps). balls: null or 4 [x, y, z] centres of the press sphere of radius fr, one per part
    // of the frame; dir: the press direction (the force along it comes back with the result, and so does tag). Returns the substeps queued, 0 if the
    // GPU has not returned the last frames yet (then nothing is queued: the body runs slower instead of piling up work).
    body.step = (tsim, maxSub, balls, fr, dir, tag, pull) => {   // pull: null or { k, t: [x, y, z] }, the spring of the nodes marked by setGrab
      const st = stage.find((s) => !s.busy); if (!st || sim.lost) return 0;
      const per = Math.max(1, Math.min(Math.ceil(tsim / par.dt / SLOTS), Math.floor(maxSub / SLOTS)));
      for (let k = 0; k < SLOTS; k++) {
        const o = (k * SLOT) / 4, c = balls ? balls[k] : null;
        ub.set([par.mu, par.lam, par.kd, par.dt, par.ke, par.mbar, 1.0, c ? fr : 0.0, par.g || 0, par.floor_z !== undefined ? par.floor_z : -1e9, par.kdc || 0, pull ? pull.k : 0,
                c ? c[0] : 0, c ? c[1] : 0, c ? c[2] : 0, 0, dir ? dir[0] : 0, dir ? dir[1] : 0, dir ? dir[2] : 0, 0, ...(par.box_lo || [0, 0, 0]), 0, ...(par.box_hi || [0, 0, 0]), 0, ...(pull ? pull.t : [0, 0, 0]), 0], o);
      }
      w(g.U, ub);
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass(), wn = Math.ceil(nv / 64), wt = Math.ceil(nt / 64);
      pass.setPipeline(P.clear.pipeline); pass.setBindGroup(0, G.clear); pass.dispatchWorkgroups(wn);
      for (let k = 0; k < SLOTS; k++) for (let s = 0; s < per; s++) {
        pass.setPipeline(P.tets.pipeline); pass.setBindGroup(0, G.tets, [k * SLOT]); pass.dispatchWorkgroups(wt);
        pass.setPipeline(P.nodes.pipeline); pass.setBindGroup(0, G.nodes, [k * SLOT]); pass.dispatchWorkgroups(wn);
      }
      pass.setPipeline(P.rots.pipeline); pass.setBindGroup(0, G.rots); pass.dispatchWorkgroups(wt);
      pass.end();
      enc.copyBufferToBuffer(g.X, 0, st.buf, 0, nv * 16); enc.copyBufferToBuffer(g.Q, 0, st.buf, nv * 16, nt * 16);
      device.queue.submit([enc.finish()]);
      const my = ++seq, epoch = body.epoch, nsub = per * SLOTS; st.busy = true;
      st.buf.mapAsync(GPUMapMode.READ).then(() => {
        const a = new Float32Array(st.buf.getMappedRange().slice(0)); st.buf.unmap(); st.busy = false;
        if (my > done && epoch === body.epoch && body.onResult) { done = my; body.onResult(a.subarray(0, nv * 4), a.subarray(nv * 4), nsub, tag); }
      }).catch(() => { st.busy = false; });
      return nsub;
    };
    body.destroy = () => { Object.values(g).forEach((b) => b.destroy()); stage.forEach((s) => s.buf.destroy()); };
    body.reset(); w(g.NS, ns);
    return body;
  };
  sim.destroy = () => device.destroy();
  return sim;
}
