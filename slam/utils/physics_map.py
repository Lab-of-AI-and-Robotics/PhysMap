"""Online physics map on the Gaussians.

Per keyframe (after the object mapping process returned the instance id map, in the mapper):
  DINOv3 keyframe feature (1024, 48, 48) -> the PhysMap head on every patch -> physics image
      (material log probabilities NC | per material mu * w (3 x NC) | w (3 x NC) | sigma^2 (3 x NC), w = 1 / sigma^2, calibrated sigma)
  The centres of the current Gaussians are projected into the keyframe. A Gaussian that agrees with the depth (6 cm) and has
  opacity > 0.1 adds the physics values of its patch to its statistics, votes for the object of its pixel, and adds the patch
  feature to the mean feature of that object (used by the category prior).
During mapping (query): objects are fused in memory from the statistics so far, with the current object list of the object process.
At the end (finalize): the Gaussians are grouped by their label (most votes) and fused per object with the category prior, which
  uses the mean object features above and the parent of the support graph.

The head, its calibration and the category prior are those of ../model (PHYSMAP_MODEL_DIR overrides the folder).

Gaussian count: new Gaussians are always appended, so the buffers grow with zeros before an accumulation (sync), and removals
arrive through the callback of GaussianModel.prune_points (on_prune) with the same mask.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

MODEL_DIR = os.environ.get('PHYSMAP_MODEL_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'model'))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
import prior as PR                                                        # noqa: E402
from physmap_model import load_head, decode, decode_sigma, CLASSES        # noqa: E402

# Temperature of the material probabilities of a Gaussian or object: softmax(mean log probability / T). T = 1.5 minimises the
# macro NLL on the validation split of the head's training data (T = 1 is overconfident and lets the category prior in less).
CLS_T = 1.5


class CategoryPrior:
    """Category of an object from its mean feature, and the prior on its material and parameters (as in physmap_model.PhysMap,
    here in numpy for one object at a time)."""

    def __init__(self):
        txt = np.load(os.path.join(MODEL_DIR, 'weights', 'category_text.npz'))
        names = [str(n) for n in txt['names']]
        self.text = txt['emb'][[names.index(n) for n in PR.VOCAB]].astype(np.float32)   # (V, 1024), unit norm, in the order of VOCAB
        self.table = PR.table_arrays()

    def categories(self, mean_feat, parent_mean=None):
        """unit mean feature -> [(index into VOCAB, weight)] of the TOP_K categories. The parent's share is taken out of the similarity."""
        s = self.text @ mean_feat
        if parent_mean is not None:
            s = s - PR.PARENT_CONTRAST * (self.text @ parent_mean)
        p = np.exp((s - s.max()) / PR.TEMPERATURE); p /= p.sum()
        top = np.argsort(-p)[:PR.TOP_K]
        return [(int(i), float(p[i])) for i in top]

    def prior(self, cats):
        """-> material prior (NC,), then (centre, half width) of log10 E, log10 density and nu"""
        idx = np.array([i for i, _ in cats]); w = np.array([x for _, x in cats], np.float64); w = w / w.sum()
        T = self.table; mix = lambda k: float((w * T[k][idx]).sum())
        return ((w[:, None] * T['material'][idx]).sum(0), (mix('e_c'), max(mix('e_hw'), PR.HW_MIN['log_e'])),
                (mix('r_c'), max(mix('r_hw'), PR.HW_MIN['log_density'])), (mix('nu_c'), max(mix('nu_hw'), PR.HW_MIN['nu'])))


def fuse(mu, sigma, centre, half_width):
    """mean of the product of two Gaussians: the head's (mu, sigma) and the prior's (centre, half width)"""
    a, b = 1.0 / sigma ** 2, 1.0 / half_width ** 2
    return (mu * a + centre * b) / (a + b)


class PhysicsMap:
    def __init__(self, fx, fy, cx, cy, W, H, ckpt=None, depth_tol=0.06, min_opacity=0.1, device='cuda'):
        self.CLASSES = CLASSES
        self.dev = torch.device(device)
        self.model, self.stats, self.tau = load_head(ckpt, self.dev)
        self.cat = CategoryPrior()
        self.NC = len(CLASSES)
        self.D = self.NC + 9 * self.NC
        self.fx, self.fy, self.cx, self.cy, self.W, self.H = fx, fy, cx, cy, int(W), int(H)
        self.depth_tol, self.min_opacity = depth_tol, min_opacity
        # The per-Gaussian buffers have spare capacity (_grow) and only the first n rows are used. Rebuilding them with
        # torch.cat at every growth allocates and frees about 1 GB each time, which fragments the CUDA cache.
        self.n = 0
        self._S = torch.zeros(0, self.D, device=self.dev)      # accumulated statistics per Gaussian
        self._cnt = torch.zeros(0, device=self.dev)            # observations per Gaussian
        # Object votes: instead of a (Gaussians x objects) matrix each Gaussian keeps its K most voted (column, count) pairs
        # (space saving). A Gaussian usually gets votes from the background and a few objects only.
        self.K = 8
        self._vl = torch.zeros(0, self.K, dtype=torch.int32, device=self.dev)   # column (0 = background)
        self._vc = torch.zeros(0, self.K, dtype=torch.int32, device=self.dev)   # count (0 = empty slot)
        self._views()
        self.col = {}                                          # instance id -> vote column (row of fsum)
        self.fsum = torch.zeros(1, 1024, device=self.dev)      # sum of the unit patch features of the object of each column
        self.fcnt = torch.zeros(1, device=self.dev)
        self.n_kf = 0

    # ---------------- Gaussian count ----------------
    def _views(self):
        self.S, self.cnt, self.vl, self.vc = self._S[:self.n], self._cnt[:self.n], self._vl[:self.n], self._vc[:self.n]

    def _grow(self, n):
        cap = len(self._cnt)
        if n <= cap:
            return
        cap = max(n, int(cap * 1.25), 65536)
        def g(buf, shape_tail, dtype):
            out = torch.zeros((cap,) + shape_tail, dtype=dtype, device=self.dev)
            out[:self.n] = buf[:self.n]
            return out
        self._S = g(self._S, (self.D,), torch.float32)
        self._cnt = g(self._cnt, (), torch.float32)
        self._vl = g(self._vl, (self.K,), torch.int32)
        self._vc = g(self._vc, (self.K,), torch.int32)

    def sync(self, n):
        k = n - self.n
        assert k >= 0, f'physics map has more rows ({self.n}) than gaussians ({n}): missed a prune'
        if k > 0:
            self._grow(n)
            for b in (self._S, self._cnt, self._vl, self._vc):   # reused rows may hold old content
                b[self.n:n] = 0
            self.n = n
            self._views()

    def on_prune(self, valid_mask):
        """Callback of GaussianModel.prune_points. valid_mask = Gaussians that stay (bool, current count).
        The rows are moved forward inside the same buffers. keep is ascending, so keep[j] >= j, and moving chunk by chunk from
        the front never overwrites a row that is still to be read."""
        n = len(valid_mask)
        if self.n < n:
            self.sync(n)                                       # Gaussians added since the last accumulation
        keep = torch.nonzero(valid_mask.to(self.dev)).squeeze(1)
        m, CH = len(keep), 262144
        for b in (self._S, self._cnt, self._vl, self._vc):
            for a in range(0, m, CH):
                k = keep[a:a + CH]
                b[a:a + len(k)] = b[k]
        self.n = m
        self._views()

    def _vote(self, sel, c):
        """One vote for column c from each Gaussian in sel (K most voted kept). sel has no duplicates within a keyframe."""
        L, C = self._vl[sel], self._vc[sel]
        match = (L == c[:, None]) & (C > 0)
        has = match.any(1)
        C = C + match.int()
        j = C.argmin(1)                                        # an empty slot or the least voted one takes the new column
        r = torch.nonzero(~has).squeeze(1)
        L[r, j[r]] = c[r].int()
        C[r, j[r]] = C[r, j[r]] + 1
        self._vl[sel], self._vc[sel] = L, C

    def top_col(self):
        """Most voted column of every Gaussian (0 = background if it has no vote)."""
        best = self.vc.argmax(1)
        col = self.vl.gather(1, best[:, None]).squeeze(1).long()
        col[self.vc.max(1).values == 0] = 0
        return col

    def _col_of(self, ids):
        """Gives every new instance id a vote column."""
        new = [int(i) for i in ids if int(i) not in self.col]
        if new:
            base = len(self.fcnt)
            for j, i in enumerate(new):
                self.col[i] = base + j
            self.fsum = torch.cat([self.fsum, torch.zeros(len(new), 1024, device=self.dev)])
            self.fcnt = torch.cat([self.fcnt, torch.zeros(len(new), device=self.dev)])

    # ---------------- keyframes ----------------
    @torch.no_grad()
    def physics_image(self, feat):
        """(1024, 48, 48) -> physics statistics per patch (2304, D) and the patch features (2304, 1024)."""
        f = feat.to(self.dev).float().reshape(1024, -1).T
        logit, reg, logvar = self.model(f)
        prob = torch.softmax(logit, 1)
        mu = torch.stack(decode(reg, self.stats), 1)                          # (P, 3, NC): log10 density, log10 E, nu
        sg = torch.stack(decode_sigma(logvar, self.stats), 1) * self.tau
        w = 1.0 / sg ** 2
        return torch.cat([torch.log(prob + 1e-8), (mu * w).flatten(1), w.flatten(1), (sg ** 2).flatten(1)], 1), f

    @torch.no_grad()
    def accumulate(self, xyz, opacity, feat, id_map, depth, c2w):
        """xyz (N, 3) and opacity (N,) of the current Gaussians. id_map (H, W) uint16 = instance id + 1 (0 background). depth (H, W)
        in metres. c2w (4, 4). id_map=None: a keyframe that object mapping skipped. Only the physics values are accumulated then,
        without object votes and object features."""
        if feat is None:
            return
        self.sync(len(xyz))
        full, f = self.physics_image(feat)
        fh, fw = feat.shape[1], feat.shape[2]
        w2c = torch.as_tensor(np.linalg.inv(np.asarray(c2w, dtype=np.float64)), dtype=torch.float32, device=self.dev)
        X = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = X[:, 2]
        m = (opacity > self.min_opacity) & (z > 0.05)
        zc = z.clamp(min=1e-6)
        u = (X[:, 0] * self.fx / zc + self.cx).long()
        v = (X[:, 1] * self.fy / zc + self.cy).long()
        m &= (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        sel = torch.nonzero(m).squeeze(1)
        u, v = u[sel], v[sel]
        d = torch.as_tensor(np.asarray(depth, dtype=np.float32).reshape(self.H, self.W), device=self.dev)[v, u]
        hit = (d > 0) & ((d - z[sel]).abs() < self.depth_tol)
        sel, u, v = sel[hit], u[hit], v[hit]
        if len(sel) == 0:
            return
        pidx = (v * fh // self.H).clamp(0, fh - 1) * fw + (u * fw // self.W).clamp(0, fw - 1)
        self.S.index_add_(0, sel, full[pidx])
        self.cnt.index_add_(0, sel, torch.ones(len(sel), device=self.dev))
        self.n_kf += 1
        if id_map is None:
            return
        ids = torch.as_tensor(np.asarray(id_map, dtype=np.int64), device=self.dev)[v, u] - 1   # -1 = background
        uniq = torch.unique(ids[ids >= 0]).tolist()
        self._col_of(uniq)
        lut = torch.zeros(int(max(uniq, default=0)) + 2, dtype=torch.long, device=self.dev)
        for i in uniq:
            lut[i + 1] = self.col[i]
        c = lut[ids + 1]                                       # background -> column 0
        self._vote(sel, c)
        ob = c > 0
        self.fsum.index_add_(0, c[ob], F.normalize(f[pidx[ob]], dim=1))
        self.fcnt.index_add_(0, c[ob], torch.ones(int(ob.sum()), device=self.dev))

    # ---------------- fusion per object ----------------
    @torch.no_grad()
    def _estimate(self, xyz, meta, min_gauss=20, per_gaussian=True):
        """Fusion per object. meta = {id: {gt_class, parent}}. per_gaussian=False: object values only (queries during mapping)."""
        self.sync(len(xyz))
        NC = self.NC
        glab_col = self.top_col()                              # most voted column of every Gaussian
        seen = self.cnt > 0
        col2id = {c: i for i, c in self.col.items()}
        means = {i: F.normalize(self.fsum[c] / self.fcnt[c], dim=0).cpu().numpy() for i, c in self.col.items() if self.fcnt[c] > 0}
        self.last_means = means                                # object features of this call, for the measurement update (utils/measurement.py)
        Sm = self.S / self.cnt.clamp(min=1)[:, None]
        prob = torch.softmax(Sm[:, :NC] / CLS_T, 1)
        mw, ww, s2 = (Sm[:, NC + j * 3 * NC: NC + (j + 1) * 3 * NC].reshape(-1, 3, NC) for j in range(3))
        mu, sg = mw / ww.clamp(min=1e-12), s2.sqrt()
        # per Gaussian: background and unlabelled Gaussians take the head's material without a prior
        N = len(xyz)
        g_mat = prob.argmax(1).clone(); ar = torch.arange(N, device=self.dev)
        g_val = mu[ar, :, g_mat].clone()                       # (N, 3) log10 density, log10 E, nu
        objects = []
        for oid in sorted(meta):
            c = self.col.get(oid)
            if c is None or oid not in means:
                continue
            ix = torch.nonzero((glab_col == c) & seen).squeeze(1)
            if len(ix) < min_gauss:
                continue
            par = meta[oid].get('parent')
            cats = self.cat.categories(means[oid], means.get(par) if par is not None else None)
            pm, (ec, ehw), (rc, rhw), (nc, nhw) = self.cat.prior(cats)
            pm_t = torch.from_numpy(pm).float().to(self.dev)
            p_obj = prob[ix].mean(0)
            post = p_obj * pm_t; post = post / post.sum(); cid = int(post.argmax())
            rms = lambda s: float((s[ix, cid] ** 2).mean().sqrt())
            lE = fuse(float(mu[ix, 1, cid].median()), rms(sg[:, 1]), ec, ehw)
            lR = fuse(float(mu[ix, 0, cid].median()), rms(sg[:, 0]), rc, rhw)
            nuF = fuse(float(mu[ix, 2, cid].median()), rms(sg[:, 2]), nc, nhw)
            fsd = lambda s_, h_: float((1.0 / (1.0 / s_ ** 2 + 1.0 / h_ ** 2)) ** 0.5)   # sd of the fused value (sum of the precisions)
            if per_gaussian:                                   # the same fusion for every Gaussian of the object, with the object's prior
                vp = prob[ix] * pm_t[None]; vc = vp.argmax(1)
                g_mat[ix] = vc
                g_val[ix, 0] = fuse(mu[ix, 0, vc], sg[ix, 0, vc], rc, rhw)
                g_val[ix, 1] = fuse(mu[ix, 1, vc], sg[ix, 1, vc], ec, ehw)
                g_val[ix, 2] = fuse(mu[ix, 2, vc], sg[ix, 2, vc], nc, nhw)
            objects.append({'id': int(oid), 'gt_class': meta[oid].get('gt_class', ''),
                            'material': CLASSES[cid], 'material_conf': round(float(post[cid]), 3),
                            'material_head': CLASSES[int(p_obj.argmax())],
                            'density': float(10 ** lR), 'young_modulus': float(10 ** lE), 'poisson_ratio': float(nuF),
                            'sigma_log_density': round(fsd(rms(sg[:, 0]), rhw), 4), 'sigma_log_young_modulus': round(fsd(rms(sg[:, 1]), ehw), 4),
                            'sigma_poisson_ratio': round(fsd(rms(sg[:, 2]), nhw), 4),
                            'category_top': [[PR.VOCAB[i], round(p, 3)] for i, p in cats], 'parent': par, 'n_gauss': int(len(ix))})
        return objects, (glab_col, seen, col2id, g_mat, g_val)

    @torch.no_grad()
    def query(self, xyz, objects, min_gauss=20):
        """Query during mapping: fusion per object from the statistics so far (the computation of finalize without the files and
        the per-Gaussian values). objects = current object list of the object process (id, gt_class, parent)."""
        objs = self._estimate(xyz, {o['id']: o for o in objects}, min_gauss, per_gaussian=False)[0]
        self.latest = {'n_keyframes': self.n_kf, 'objects': objs}
        return objs

    @torch.no_grad()
    def finalize(self, xyz, instances_dir, out_name='physics_online', min_gauss=20):
        """Writes, for the objects of instances.json (with their parents), the object parameters to <out_name>.json, the mean
        object features to <out_name>_object_features.npz and the per-Gaussian values (in the order of scene.ply) to
        <out_name>_gaussians.npz."""
        inst = json.load(open(os.path.join(instances_dir, 'instances.json')))['objects']
        objects, (glab_col, seen, col2id, g_mat, g_val) = self._estimate(xyz, {o['id']: o for o in inst}, min_gauss)
        N = len(xyz)
        json.dump({'classes': CLASSES, 'tau': self.tau, 'cls_T': CLS_T, 'n_keyframes': self.n_kf, 'n_objects': len(objects), 'objects': objects},
                  open(os.path.join(instances_dir, out_name + '.json'), 'w'), indent=1)
        np.savez_compressed(os.path.join(instances_dir, out_name + '_object_features.npz'), **{str(int(i)): f for i, f in self.last_means.items()})
        gl = torch.tensor([col2id.get(int(c), -1) for c in range(len(self.fcnt))], device=self.dev)[glab_col]
        gl[~seen] = -1
        np.savez_compressed(os.path.join(instances_dir, out_name + '_gaussians.npz'),
                            label=gl.cpu().numpy().astype(np.int32), seen=seen.cpu().numpy(),
                            material_id=g_mat.cpu().numpy().astype(np.int8),
                            density=(10 ** g_val[:, 0]).cpu().numpy().astype(np.float32),
                            young_modulus=(10 ** g_val[:, 1]).cpu().numpy().astype(np.float32),
                            poisson_ratio=g_val[:, 2].cpu().numpy().astype(np.float32),
                            classes=np.array(CLASSES))
        print(f'[PHYS] {len(objects)} objects, {int(seen.sum())}/{N} gaussians observed, {self.n_kf} keyframes '
              f'-> {out_name}.json', flush=True)
        return objects
