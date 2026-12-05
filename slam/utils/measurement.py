"""Measurement propagation and selection.

A measured value of an object (from an interaction, e.g. a lifted mass or a pressed stiffness) is stored per object and parameter.
After every query of the physics map and at the end of the run, the Gaussian process update is recomputed from all stored
measurements on the current fused estimates, so objects that enter the map later and objects whose material or estimate changed
are updated as well. Without stored measurements the update is the identity.

Model, per parameter p (log10 density, log10 E, nu):
  theta_o = fused estimate of object o, s_o = its fused standard deviation (sigma_* of the physics map)
  cov(o, o') = s_o s_o' [ w 1(c_o = c_o') + (1 - w) exp(-(1 - cos(f_o, f_o')) / (l median(1 - cos))) ]
  f_o = mean DINOv3 feature of the object in the physics map, c_o = fused material
  measurement noise 0.05 dex (log density, log E), 0.01 (nu)
Selection: greedy mutual information (Krause et al. 2008).

Use:   store.add(oid, 'log_density' | 'log_young_modulus' | 'poisson_ratio', value)
       store.add_mass(oid, mass_kg, volume_m3)     density from the mesh volume at measurement time
       store.update(objects, features)             objects: list of the physics map, features: {id: mean feature}
       store.select(objects, features, candidate_ids, k)

During mapping the mapper runs it when PHYS_MEASURE is set (SimulatedInteraction below stands in for a robot):
  PHYS_MEASURE=<json {object id: [log10 density, log10 E, nu]}>   reference values that a measurement returns
  PHYS_MEASURE_AT=<query index at which the measurements are taken, default 3>, PHYS_MEASURE_K=<number of objects, default 3>
  PHYS_MEASURE_SEL=mi|random (default mi), PHYS_GP_W (default 0.5), PHYS_GP_L (default 0.5)
"""
import json
import os
import time

import numpy as np

try:                                                   # small matrices: one BLAS thread avoids contention with the SLAM threads
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

PARAMS = ("log_density", "log_young_modulus", "poisson_ratio")
NOISE = (0.05, 0.05, 0.01)


def _theta_sd(objs):
    th = np.array([[np.log10(o["density"]), np.log10(o["young_modulus"]), o["poisson_ratio"]] for o in objs]).T
    sd = np.array([[o["sigma_log_density"], o["sigma_log_young_modulus"], o["sigma_poisson_ratio"]] for o in objs]).T
    return th, np.maximum(sd, 1e-6)


class MeasurementStore:
    def __init__(self, w=None, lscale=None, noise=NOISE):
        self.w = float(os.environ.get("PHYS_GP_W", 0.5)) if w is None else w
        self.lscale = float(os.environ.get("PHYS_GP_L", 0.5)) if lscale is None else lscale
        self.noise = np.asarray(noise, float)
        self.meas = {}                                         # oid -> [3] values, nan = parameter not measured

    def __len__(self):
        return len(self.meas)

    def add(self, oid, param, value):
        self.meas.setdefault(int(oid), [np.nan] * 3)[PARAMS.index(param)] = float(value)

    def add_mass(self, oid, mass, volume):
        self.add(oid, "log_density", np.log10(mass / volume))

    # ---------------- GP ----------------
    def _corr(self, objs, feats):
        """correlation matrix (N, N) over the given objects. Objects without a feature keep only the material term and the identity."""
        n = len(objs); ids = [o["id"] for o in objs]
        has = np.array([i in feats for i in ids])
        Kf = np.eye(n)
        if has.sum() > 1:
            F = np.stack([feats[i] for i in np.array(ids)[has]]).astype(float); F /= np.linalg.norm(F, axis=1, keepdims=True)
            D = np.clip(1.0 - F @ F.T, 0.0, 2.0); med = np.median(D[np.triu_indices(len(F), 1)])
            Kf[np.ix_(has, has)] = np.exp(-D / max(self.lscale * med, 1e-6))
        mat = np.array([o["material"] for o in objs])
        return self.w * (mat[:, None] == mat[None, :]) + (1 - self.w) * Kf

    def update(self, objs, feats):
        """posterior estimate / sd of every object given the stored measurements -> (list of dicts, ms)"""
        if threadpool_limits is not None:
            with threadpool_limits(1):
                return self._update(objs, feats)
        return self._update(objs, feats)

    def _update(self, objs, feats):
        t0 = time.perf_counter()
        th, sd = _theta_sd(objs); R = self._corr(objs, feats)
        pos = {o["id"]: a for a, o in enumerate(objs)}
        mu, var = th.copy(), sd ** 2
        for p in range(3):
            obs = [pos[i] for i, v in self.meas.items() if i in pos and np.isfinite(v[p])]
            if not obs:
                continue
            y = np.array([self.meas[objs[a]["id"]][p] for a in obs])
            C = sd[p][:, None] * sd[p][None, :] * R
            A = C[np.ix_(obs, obs)] + self.noise[p] ** 2 * np.eye(len(obs))
            G = np.linalg.solve(A, C[obs])                     # (|obs|, N)
            mu[p] = th[p] + G.T @ (y - th[p][obs])
            var[p] = np.maximum(np.diag(C) - np.einsum("mn,mn->n", C[obs], G), 1e-12)
        out = [{"id": o["id"], "measured": o["id"] in self.meas,
                "density": float(10 ** mu[0, a]), "young_modulus": float(10 ** mu[1, a]), "poisson_ratio": float(mu[2, a]),
                "sigma_log_density": float(np.sqrt(var[0, a])), "sigma_log_young_modulus": float(np.sqrt(var[1, a])),
                "sigma_poisson_ratio": float(np.sqrt(var[2, a]))} for a, o in enumerate(objs)]
        return out, (time.perf_counter() - t0) * 1000

    def select(self, objs, feats, cand_ids, k, how="mi", rng=None):
        """greedy choice of k objects among cand_ids, given the measurements already stored -> (ids, ms)"""
        if threadpool_limits is not None:
            with threadpool_limits(1):
                return self._select(objs, feats, cand_ids, k, how, rng)
        return self._select(objs, feats, cand_ids, k, how, rng)

    def _select(self, objs, feats, cand_ids, k, how, rng):
        t0 = time.perf_counter()
        cand_ids = [i for i in cand_ids if i not in self.meas]
        if how == "random":
            picks = list((rng or np.random.default_rng(0)).permutation(cand_ids)[:k])
            return [int(i) for i in picks], (time.perf_counter() - t0) * 1000
        th, sd = _theta_sd(objs); R = self._corr(objs, feats); N = len(objs)
        pos = {o["id"]: a for a, o in enumerate(objs)}
        C = []
        for p in range(3):                                     # posterior covariance after the stored measurements
            Cp = sd[p][:, None] * sd[p][None, :] * R
            obs = [pos[i] for i, v in self.meas.items() if i in pos and np.isfinite(v[p])]
            if obs:
                A = Cp[np.ix_(obs, obs)] + self.noise[p] ** 2 * np.eye(len(obs))
                Cp = Cp - Cp[:, obs] @ np.linalg.solve(A, Cp[obs])
            C.append(Cp)
        picked = [a for a in (pos[i] for i in self.meas if i in pos)]; picks = []
        cand = [pos[i] for i in cand_ids if i in pos]
        for _ in range(min(k, len(cand))):
            rest = [i for i in range(N) if i not in picked]
            g = np.zeros(len(cand))
            for p in range(3):                                 # 0.5 log var(j | A) / var(j | rest \ j), noise included
                Pr = np.linalg.inv(C[p][np.ix_(rest, rest)] + self.noise[p] ** 2 * np.eye(len(rest)))
                loc = {i: a for a, i in enumerate(rest)}
                g += np.array([0.5 * np.log((C[p][j, j] + self.noise[p] ** 2) * Pr[loc[j], loc[j]]) for j in cand])
            j = cand[int(np.argmax(g))]; picks.append(j); picked.append(j); cand.remove(j)
            for p in range(3):
                C[p] = C[p] - np.outer(C[p][:, j], C[p][j]) / (C[p][j, j] + self.noise[p] ** 2)
        return [int(objs[a]["id"]) for a in picks], (time.perf_counter() - t0) * 1000


class SimulatedInteraction:
    """Stands in for a robot: at query PHYS_MEASURE_AT it measures K selected objects, a measurement returns the reference value."""

    def __init__(self, store):
        self.store = store
        self.oracle = {int(k): v for k, v in json.load(open(os.environ["PHYS_MEASURE"])).items()}
        self.at = int(os.environ.get("PHYS_MEASURE_AT", 3)); self.k = int(os.environ.get("PHYS_MEASURE_K", 3))
        self.how = os.environ.get("PHYS_MEASURE_SEL", "mi"); self.done = False

    def on_query(self, qi, objs, feats):
        if self.done or qi < self.at:
            return None
        cand = [o["id"] for o in objs if any(v is not None for v in self.oracle.get(o["id"], []))]   # objects with a reference value
        ids, ms = self.store.select(objs, feats, cand, self.k, self.how)
        for i in ids:
            for p, v in zip(PARAMS, self.oracle[i]):
                if v is not None and np.isfinite(v):
                    self.store.add(i, p, v)
        self.done = True
        return {"query": qi, "measured": ids, "select_ms": round(ms, 3), "n_candidates": len(cand)}
