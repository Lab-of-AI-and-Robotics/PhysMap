"""PhysMap model: an image -> material, density, Young's modulus and Poisson's ratio for every patch.

  image --DINOv3 ViT-L/16 (frozen)--> patch features (1024-D) --head--> material probabilities (15 classes)
                                                                        per material: log10 density, log10 E, Poisson's ratio, and their sigma
                                          \\--category prior (prior.py)--> fused material and values

The head is a small MLP (2.2 M parameters). For each of the 15 materials it has its own regression slot, and the slot of the chosen
material is read out. A second output gives the log variance of every slot (trained with beta-NLL), multiplied at inference by a
factor calibrated on held-out objects (tau95) before the fusion with the prior.

    from physmap_model import PhysMap
    model = PhysMap(dinov3_repo="path/to/dinov3", dinov3_weights="path/to/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
    out = model.predict(image)                 # image: HxWx3 uint8 RGB. out["density"]: (h, w) kg/m^3 on the patch grid
    obj = model.predict_object(image, mask)    # one estimate for the masked object

In the PhysMap SLAM system the same head runs on the features stored in the map, averaged over all views of an object."""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import prior as PR

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = PR.CLASSES
NC = len(CLASSES)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class PhysHead(nn.Module):
    """feature (d) -> material logits (NC), regression slots (NC, 3) and their log variances (NC, 3), in normalised units"""

    def __init__(self, d=1024, hidden=512, dropout=0.0):
        super().__init__()
        layers, prev = [nn.LayerNorm(d)], d
        for _ in range(3):
            layers += [nn.Linear(prev, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]; prev = hidden
        self.trunk = nn.Sequential(*layers)
        self.cls_head = nn.Linear(hidden, NC)
        self.reg_head = nn.Linear(hidden, NC * 3)
        self.var_head = nn.Linear(hidden, NC * 3)

    def forward(self, x):
        z = self.trunk(x)
        return self.cls_head(z), self.reg_head(z).view(-1, NC, 3), self.var_head(z).view(-1, NC, 3)


def decode(reg, stats):
    """regression slots -> log10 density [kg/m^3], log10 E [Pa], Poisson's ratio (0 to 0.5)"""
    return reg[..., 0] * stats["lr_std"] + stats["lr_mean"], reg[..., 1] * stats["le_std"] + stats["le_mean"], 0.5 * torch.sigmoid(reg[..., 2])


def decode_sigma(logvar, stats):
    """log variances -> sigma of log10 density, log10 E and Poisson's ratio"""
    s = torch.exp(0.5 * logvar)
    return s[..., 0] * stats["lr_std"], s[..., 1] * stats["le_std"], s[..., 2] * stats["nu_std"]


def load_head(path=None, device="cuda"):
    """-> head, stats (normalisation of the targets), tau (calibration factor of the sigmas)"""
    ck = torch.load(path or os.path.join(HERE, "weights", "physmap_head.pt"), map_location=device, weights_only=True)
    assert list(ck["classes"]) == CLASSES
    head = PhysHead(hidden=ck["hidden"]).to(device).eval(); head.load_state_dict(ck["model"])
    return head, ck["stats"], ck.get("tau95", 1.0)


def load_dinov3(repo=None, weights=None, device="cuda"):
    """DINOv3 ViT-L/16 from a local clone of github.com/facebookresearch/dinov3 and its checkpoint (DINOV3_REPO, DINOV3_WEIGHTS)"""
    repo = repo or os.environ.get("DINOV3_REPO"); weights = weights or os.environ.get("DINOV3_WEIGHTS")
    if not repo or not weights:
        raise SystemExit("DINOv3 is needed: set DINOV3_REPO (clone of facebookresearch/dinov3) and DINOV3_WEIGHTS (dinov3_vitl16_pretrain_lvd1689m-*.pth), see README.md")
    import sys
    if repo not in sys.path: sys.path.insert(0, repo)
    from dinov3.hub.backbones import dinov3_vitl16      # imported directly: the repo's hubconf.py also loads its segmentation code, which needs a newer torch
    model = dinov3_vitl16(pretrained=True, weights=weights).to(device).eval()
    return model.to(torch.bfloat16) if torch.device(device).type == "cuda" else model   # bf16 as in training (fp16 overflows in this backbone)


class PhysMap:
    def __init__(self, dinov3_repo=None, dinov3_weights=None, head=None, device="cuda"):
        self.device = device
        self.backbone = load_dinov3(dinov3_repo, dinov3_weights, device)
        self.head, self.stats, self.tau = load_head(head, device)
        txt = np.load(os.path.join(HERE, "weights", "category_text.npz"))
        names = [str(n) for n in txt["names"]]
        self.text = torch.tensor(txt["emb"][[names.index(n) for n in PR.VOCAB]], device=device)   # (V, 1024), unit norm, in the order of VOCAB
        self.table = {k: torch.tensor(v, device=device) for k, v in PR.table_arrays().items()}

    # ---------------------------------------------------------------- features
    @torch.no_grad()
    def features(self, image, size=768):
        """HxWx3 uint8 RGB -> (size/16, size/16, 1024) patch features. The image is resized to size x size as in training."""
        x = torch.from_numpy(np.array(image, np.uint8)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)
        x = (x - torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)) / torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        tok = self.backbone.forward_features(x.to(next(self.backbone.parameters()).dtype))["x_norm_patchtokens"]
        return tok.reshape(size // 16, size // 16, -1).float()

    # ---------------------------------------------------------------- prior
    def category(self, feat, parent=None):
        """unit-norm features (N, 1024) -> weights over the TOP_K most similar categories: (N, K) weights and (N, K) indices into VOCAB"""
        s = feat @ self.text.T
        if parent is not None: s = s - PR.PARENT_CONTRAST * (parent @ self.text.T)
        p = torch.softmax((s - s.max(1, keepdim=True).values) / PR.TEMPERATURE, 1)
        w, idx = p.topk(PR.TOP_K, 1)
        return w / w.sum(1, keepdim=True), idx

    def prior(self, w, idx):
        """category weights -> material prior (N, 15) and (centre, half width) of log10 E, log10 density and nu, each (N,)"""
        T = self.table; mix = lambda k: (w * T[k][idx]).sum(1)
        return ((w[..., None] * T["material"][idx]).sum(1), (mix("e_c"), mix("e_hw").clamp(min=PR.HW_MIN["log_e"])),
                (mix("r_c"), mix("r_hw").clamp(min=PR.HW_MIN["log_density"])), (mix("nu_c"), mix("nu_hw").clamp(min=PR.HW_MIN["nu"])))

    @staticmethod
    def fuse(mu, sigma, centre, half_width):
        """mean of the product of two Gaussians: the head's (mu, sigma) and the prior's (centre, half width)"""
        a, b = 1.0 / sigma ** 2, 1.0 / half_width ** 2
        return (mu * a + centre * b) / (a + b)

    def _head(self, feat):
        logit, reg, logvar = self.head(feat)
        return torch.softmax(logit, 1), decode(reg, self.stats), [s * self.tau for s in decode_sigma(logvar, self.stats)]

    # ---------------------------------------------------------------- per patch
    @torch.no_grad()
    def predict(self, image, prior=True, size=768):
        """-> dict of arrays on the (size/16, size/16) patch grid:
        material (class index), material_prob (.., 15), density [kg/m^3], young_modulus [Pa], poisson_ratio,
        sigma_log_density, sigma_log_e, sigma_nu (calibrated sigma of the head for the chosen material), category (index into prior.VOCAB)"""
        f = self.features(image, size); g = f.shape[0]; f = f.reshape(-1, f.shape[-1])
        prob, (lr, le, nu), (s_lr, s_le, s_nu) = self._head(f); ar = torch.arange(len(f), device=f.device)
        w, idx = self.category(F.normalize(f, dim=1))
        if prior:
            pm, (ec, ehw), (rc, rhw), (nc, nhw) = self.prior(w, idx)
            prob = prob * pm; prob = prob / prob.sum(1, keepdim=True); c = prob.argmax(1)
            lr_, le_, nu_ = self.fuse(lr[ar, c], s_lr[ar, c], rc, rhw), self.fuse(le[ar, c], s_le[ar, c], ec, ehw), self.fuse(nu[ar, c], s_nu[ar, c], nc, nhw)
        else:
            c = prob.argmax(1); lr_, le_, nu_ = lr[ar, c], le[ar, c], nu[ar, c]
        out = dict(material=c, material_prob=prob, density=10 ** lr_, young_modulus=10 ** le_, poisson_ratio=nu_,
                   sigma_log_density=s_lr[ar, c], sigma_log_e=s_le[ar, c], sigma_nu=s_nu[ar, c], category=idx[:, 0])
        return {k: v.reshape(g, g, *v.shape[1:]).cpu().numpy() for k, v in out.items()}

    # ---------------------------------------------------------------- per object
    @torch.no_grad()
    def predict_object(self, image, mask, parent_mask=None, prior=True, size=768):
        """One estimate for the object under mask (HxW bool), from the patches that the mask covers by more than half.
        As for an object of the map: the material probabilities are averaged over the patches, the category is read from the mean
        feature, and the values are the median of the chosen material's slot fused with the prior.
        parent_mask: the object it rests on; its share is taken out of the category similarity."""
        f = self.features(image, size); g = f.shape[0]

        def patches(m):
            m = F.interpolate(torch.from_numpy(np.asarray(m, np.float32))[None, None].to(self.device), size=(g, g), mode="area")[0, 0] > 0.5
            if not m.any(): raise ValueError("the mask covers no patch: use a larger size")
            return f[m]

        fo = patches(mask); prob, (lr, le, nu), (s_lr, s_le, s_nu) = self._head(fo); p = prob.mean(0)
        mean = F.normalize(F.normalize(fo, dim=1).mean(0), dim=0)[None]
        par = F.normalize(F.normalize(patches(parent_mask), dim=1).mean(0), dim=0)[None] if parent_mask is not None else None
        w, idx = self.category(mean, par); rms = lambda s: (s ** 2).mean().sqrt()
        if prior:
            pm, (ec, ehw), (rc, rhw), (nc, nhw) = self.prior(w, idx)
            p = p * pm[0]; p = p / p.sum(); c = int(p.argmax())
            lr_, le_, nu_ = (self.fuse(lr[:, c].median(), rms(s_lr[:, c]), rc[0], rhw[0]), self.fuse(le[:, c].median(), rms(s_le[:, c]), ec[0], ehw[0]),
                             self.fuse(nu[:, c].median(), rms(s_nu[:, c]), nc[0], nhw[0]))
        else:
            c = int(p.argmax()); lr_, le_, nu_ = lr[:, c].median(), le[:, c].median(), nu[:, c].median()
        return dict(material=CLASSES[c], material_prob={CLASSES[i]: round(float(p[i]), 4) for i in range(NC)}, density=float(10 ** lr_), young_modulus=float(10 ** le_),
                    poisson_ratio=float(nu_), sigma_log_density=float(rms(s_lr[:, c])), sigma_log_e=float(rms(s_le[:, c])), sigma_nu=float(rms(s_nu[:, c])),
                    category=[(PR.VOCAB[int(i)], round(float(x), 3)) for x, i in zip(w[0], idx[0])], patches=int(len(fo)))
