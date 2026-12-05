"""Training of the PhysMap head: DINOv3 feature -> material (15 classes) and, per material, log10 density, log10 E and Poisson's ratio
with their variances.

Data: one or more .npz files (--data, a pattern), each with one row per sample
  feat      (N, 1024) float16   DINOv3 ViT-L/16 patch feature (a patch token, or the mean of the tokens that see a voxel)
  class_id  (N,)                index into physmap_model.CLASSES
  log_rho   (N,)                log10 density [kg/m^3]
  log_e     (N,)                log10 Young's modulus [Pa]
  nu        (N,)                Poisson's ratio
  group     (N,)                id of the object or object part the sample comes from (unique within the file)
  split     (N,)                0 train, 1 validation, 2 test (split by object)

Model: LayerNorm, three blocks of Linear + LayerNorm + GELU + Dropout, then three linear outputs (material logits, one regression
slot of 3 values per material, the log variance of every slot). The regression loss is taken only on the slot of the true material,
at inference the slot of the chosen material is read out.
Targets: log_rho and log_e are z-scored with the training statistics, nu is 0.5 x sigmoid(output), scaled by its training std.
Sampling: uniform over materials, then over groups of that material, then within the group. Samples of one group have nearly the same
feature, so the group is the effective unit.
Loss: cross entropy (label smoothing 0.05) + beta-NLL of the regression (Seitzer et al. 2022). A plain NLL learns the mean of
high-variance samples less well.
Selection: the epoch with the lowest (1 - macro accuracy) + MAE(log_rho) + MAE(log_e) + MAE(nu) / 0.05 on validation.
Calibration: on the test split, tau95 = (95 % quantile of |error| / sigma of log E) / 2. Inference uses tau95 x sigma.

  python train_head.py --data "data/unified_*.npz" --out runs/head

The run writes model.pt (the format of weights/physmap_head.pt) and metrics.json. It takes about a minute on one GPU."""
import argparse, glob, json, os, time

import numpy as np
import torch
import torch.nn as nn

from physmap_model import PhysHead, CLASSES, NC, decode, decode_sigma


def load_all(pattern):
    """-> {train, val, test}: dicts of arrays. Group ids are made unique over the files."""
    parts = {0: [], 1: [], 2: []}; files = sorted(glob.glob(pattern))
    if not files: raise SystemExit(f"no file matches {pattern}")
    for k, f in enumerate(files):
        d = np.load(f)
        for s in (0, 1, 2):
            m = d["split"] == s
            if m.any():
                parts[s].append(dict(feat=d["feat"][m], cls=d["class_id"][m].astype(np.int64), lr=d["log_rho"][m], le=d["log_e"][m], nu=d["nu"][m],
                                     grp=d["group"][m].astype(np.int64) * len(files) + k))
    return {name: {key: np.concatenate([p[key] for p in parts[s]]) for key in parts[s][0]} for s, name in ((0, "train"), (1, "val"), (2, "test"))}


class BalancedSampler:
    """uniform over materials -> over groups -> within the group"""

    def __init__(self, cls, grp, seed=0):
        self.rng = np.random.default_rng(seed); self.by_class = []
        for c in range(NC):
            ci = np.nonzero(cls == c)[0]; order = np.argsort(grp[ci], kind="stable"); ci, gs = ci[order], grp[ci][order]
            self.by_class.append((ci, np.r_[np.nonzero(np.r_[True, gs[1:] != gs[:-1]])[0], len(gs)]))

    def batch(self, n):
        cs = self.rng.integers(0, NC, n); out = np.empty(n, np.int64)
        for c in range(NC):
            m = cs == c
            if not m.any(): continue
            ci, bounds = self.by_class[c]; g = self.rng.integers(0, len(bounds) - 1, m.sum()); lo, hi = bounds[g], bounds[g + 1]
            out[m] = ci[lo + (self.rng.random(m.sum()) * (hi - lo)).astype(np.int64)]
        return out


def evaluate(model, ds, stats, dev, bs=8192):
    """macro (mean over materials) accuracy and MAE. *_gt: slot of the true material, *_pr: slot of the predicted material.
    Also returns |error| / sigma of the true slot for the calibration."""
    model.eval(); hit, cnt = np.zeros(NC), np.zeros(NC); mae = {k: np.zeros(NC) for k in ("lr_gt", "le_gt", "nu_gt", "lr_pr", "le_pr", "nu_pr")}; ratio = []
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().to(dev)
    with torch.no_grad():
        for i in range(0, len(ds["cls"]), bs):
            sl = slice(i, i + bs); y = torch.from_numpy(ds["cls"][sl]).to(dev); logit, reg, logvar = model(t(ds["feat"][sl]))
            pred = logit.argmax(1); ar = torch.arange(len(y), device=dev); val = decode(reg, stats); sig = decode_sigma(logvar, stats); gt = (t(ds["lr"][sl]), t(ds["le"][sl]), t(ds["nu"][sl]))
            err = {f"{k}_{w}": (v[ar, idx] - g).abs() for k, v, g in zip(("lr", "le", "nu"), val, gt) for w, idx in (("gt", y), ("pr", pred))}
            ratio.append((err["le_gt"] / sig[1][ar, y]).cpu().numpy())
            for c in range(NC):
                m = y == c
                if not m.any(): continue
                cnt[c] += int(m.sum()); hit[c] += float((pred[m] == c).sum())
                for k in mae: mae[k][c] += float(err[k][m].sum())
    has = cnt > 0; r = dict(acc_macro=float((hit[has] / cnt[has]).mean()), acc_overall=float(hit.sum() / cnt.sum()),
                            per_class_acc={CLASSES[c]: round(hit[c] / cnt[c], 4) for c in range(NC) if has[c]})
    r.update({f"mae_{k}": float((v[has] / cnt[has]).mean()) for k, v in mae.items()})
    return r, np.concatenate(ratio)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/unified_*.npz"); ap.add_argument("--out", default="runs/head")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--steps", type=int, default=200); ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--hidden", type=int, default=512); ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=0.5, help="exponent of the beta-NLL weight (0: plain NLL)"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); dev = "cuda"

    data = load_all(a.data); tr = data["train"]; print({k: len(v["cls"]) for k, v in data.items()}, flush=True)
    stats = dict(lr_mean=float(tr["lr"].mean()), lr_std=float(tr["lr"].std()), le_mean=float(tr["le"].mean()), le_std=float(tr["le"].std()), nu_std=float(tr["nu"].std()))
    model = PhysHead(hidden=a.hidden, dropout=a.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * a.steps)
    sampler = BalancedSampler(tr["cls"], tr["grp"], seed=a.seed); ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().to(dev)
    feat = torch.from_numpy(tr["feat"]).to(dev); cls = torch.from_numpy(tr["cls"]).to(dev)       # the training set stays on the GPU
    target = torch.stack([(t(tr["lr"]) - stats["lr_mean"]) / stats["lr_std"], (t(tr["le"]) - stats["le_mean"]) / stats["le_std"], t(tr["nu"]) / stats["nu_std"]], 1)

    best, t0 = (1e9, -1), time.time()
    for ep in range(a.epochs):
        model.train(); total = 0.0
        for _ in range(a.steps):
            idx = torch.from_numpy(sampler.batch(a.bs)).to(dev); y = cls[idx]; logit, reg, logvar = model(feat[idx].float())
            ar = torch.arange(len(y), device=dev); slot = reg[ar, y]; lv = logvar[ar, y].clamp(-6, 4)
            pred = torch.stack([slot[:, 0], slot[:, 1], 0.5 * torch.sigmoid(slot[:, 2]) / stats["nu_std"]], 1)
            nll = 0.5 * torch.exp(-lv) * (pred - target[idx]) ** 2 + 0.5 * lv
            if a.beta > 0: nll = nll * torch.exp(a.beta * lv).detach()
            loss = ce(logit, y) + nll.mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); total += float(loss)
        v, _ = evaluate(model, data["val"], stats, dev)
        score = (1 - v["acc_macro"]) + v["mae_lr_gt"] + v["mae_le_gt"] + v["mae_nu_gt"] / 0.05; mark = ""
        if score < best[0]: best = (score, ep); state = {k: x.detach().clone() for k, x in model.state_dict().items()}; mark = " *"
        print(f"epoch {ep:2d} loss {total / a.steps:.3f} | val acc macro {v['acc_macro']:.3f} overall {v['acc_overall']:.3f}, MAE log_rho {v['mae_lr_gt']:.3f} "
              f"log_e {v['mae_le_gt']:.3f} nu {v['mae_nu_gt']:.3f} | {time.time() - t0:.0f} s{mark}", flush=True)

    model.load_state_dict(state); res = {}
    for s in ("val", "test"): res[s], ratio = evaluate(model, data[s], stats, dev)
    tau95 = float(np.quantile(ratio, 0.95) / 2); res["tau95"] = tau95; res["best_epoch"] = best[1]
    torch.save(dict(model=state, stats=stats, classes=CLASSES, hidden=a.hidden, tau95=tau95), f"{a.out}/model.pt"); json.dump(res, open(f"{a.out}/metrics.json", "w"), indent=1)
    te = res["test"]
    print(f"best epoch {best[1]}, tau95 {tau95:.3f}\ntest: acc macro {te['acc_macro']:.3f}, overall {te['acc_overall']:.3f}\n"
          f"  MAE with the true material's slot       log_rho {te['mae_lr_gt']:.3f}, log_e {te['mae_le_gt']:.3f}, nu {te['mae_nu_gt']:.3f}\n"
          f"  MAE with the predicted material's slot  log_rho {te['mae_lr_pr']:.3f}, log_e {te['mae_le_pr']:.3f}, nu {te['mae_nu_pr']:.3f}\n-> {a.out}/model.pt")


if __name__ == "__main__":
    main()
