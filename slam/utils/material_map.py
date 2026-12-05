"""Per-Gaussian material probabilities for the loop registration.

Every keyframe: DINOv3 patch features -> PhysMap head -> material probability image (NC x 48 x 48). Gaussians visible in the
keyframe accumulate the probabilities of the patch they project into (running mean). At a loop candidate the submap Gaussians
are reprojected into the new keyframe and their accumulated probabilities are compared with its probability image
(LoopManager.material_coarse in utils/loop_closing.py).

Kept separate from utils/physics_map.py (the online physics output map): it needs no object mapping process and is updated
synchronously at each keyframe, so the next loop candidate can use it immediately.
"""
import torch

from utils.physics_map import load_head


class MaterialMap:
    def __init__(self, fx, fy, cx, cy, W, H, ckpt=None, acc_depth_tol=0.06, min_opacity=0.1, device='cuda'):
        self.dev = torch.device(device)
        self.model = load_head(ckpt, self.dev)[0]
        self.fx, self.fy, self.cx, self.cy, self.W, self.H = float(fx), float(fy), float(cx), float(cy), int(W), int(H)
        self.acc_depth_tol, self.min_opacity = acc_depth_tol, min_opacity
        self.n = 0
        self.NC = int(self.model.cls_head.out_features)
        self._cnt = torch.zeros(0, device=self.dev)             # observations of each Gaussian
        self._psum = torch.zeros(0, self.NC, device=self.dev)   # per-Gaussian material probability sum
        self.n_kf = 0

    # ---------------- per-Gaussian buffers (same growth / prune scheme as PhysicsMap) ----------------
    def sync(self, n):
        if n <= self.n:
            return
        if n > len(self._cnt):
            cap = max(n, int(len(self._cnt) * 1.25), 65536)
            def g(b):
                out = torch.zeros((cap,) + tuple(b.shape[1:]), dtype=b.dtype, device=self.dev)
                out[:self.n] = b[:self.n]
                return out
            self._cnt, self._psum = g(self._cnt), g(self._psum)
        for b in (self._cnt, self._psum):
            b[self.n:n] = 0
        self.n = n

    def on_prune(self, valid_mask):
        """GaussianModel.prune_points callback (valid_mask = Gaussians kept)."""
        if self.n < len(valid_mask):
            self.sync(len(valid_mask))
        keep = torch.nonzero(valid_mask.to(self.dev)).squeeze(1)
        m = len(keep)
        for b in (self._cnt, self._psum):
            b[:m] = b[keep]
        self.n = m

    @torch.no_grad()
    def gaussian_prob(self, n):
        """(n, NC) mean material probabilities of the first n Gaussians (zeros where never observed), CPU float16."""
        self.sync(n)
        cnt = self._cnt[:n, None]
        return torch.where(cnt > 0, self._psum[:n] / cnt.clamp(min=1), torch.zeros_like(self._psum[:n])).half().cpu()

    # ---------------- keyframe material image ----------------
    @torch.no_grad()
    def material_image(self, feat):
        """(1024, h, w) DINOv3 patch features -> material probabilities (NC, h, w)."""
        C, h, w = feat.shape
        f = feat.to(self.dev).float().reshape(C, -1).T
        prob = torch.softmax(self.model(f)[0], 1)
        return prob.T.reshape(-1, h, w).contiguous()

    @torch.no_grad()
    def prepare(self, cam):
        """Material probability image of the new keyframe: {'prob': (NC, h, w)}, or None without features."""
        feat = cam.get_semantic_feature_cuda()
        if feat is None:
            return None
        return dict(prob=self.material_image(feat))

    @torch.no_grad()
    def _visible(self, P, opacity, R, t, depth, tol):
        X = P @ R.T + t
        z = X[:, 2]
        zc = z.clamp(min=1e-6)
        u, v = X[:, 0] * self.fx / zc + self.cx, X[:, 1] * self.fy / zc + self.cy
        m = (opacity > self.min_opacity) & (z > 0.1) & (u >= 0) & (u < self.W - 1) & (v >= 0) & (v < self.H - 1)
        ui, vi = u.round().long().clamp(0, self.W - 1), v.round().long().clamp(0, self.H - 1)
        d = depth[vi, ui]
        m &= (d > 0) & ((d - z).abs() < tol)
        return m, u, v

    # ---------------- accumulation ----------------
    @torch.no_grad()
    def accumulate(self, gaussians, cam, ctx):
        """Add the keyframe's material probabilities to every Gaussian visible from its (refined) pose."""
        if ctx is None:
            return
        xyz = gaussians.get_xyz.detach()
        self.sync(len(xyz))
        depth = cam.original_depth_image.view(self.H, self.W)
        vis, u, v = self._visible(xyz, gaussians.get_opacity.detach().squeeze(-1), cam.R, cam.t, depth, self.acc_depth_tol)
        sel = torch.nonzero(vis).squeeze(1)
        if len(sel) == 0:
            return
        h, w = ctx['prob'].shape[1:]
        pidx = (v[sel].long() * h // self.H).clamp(0, h - 1) * w + (u[sel].long() * w // self.W).clamp(0, w - 1)
        self._psum[sel] += ctx['prob'].reshape(self.NC, -1).T[pidx]
        self._cnt[sel] += 1
        self.n_kf += 1
