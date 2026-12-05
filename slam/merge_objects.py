"""Joins the pieces of one object after mapping. With SAM 2 masks one object is often mapped as several objects.

Two mapped objects are linked if at least 20 % of the mesh vertices of one of them lie within 3 cm of the mesh of the other and
the cosine of their mean DINOv3 features is at least 0.8. The merged objects are the connected components of the links.
A merged object takes the density and Young's modulus of its members as a mean in log space weighted by their numbers of
Gaussians, their weighted mean Poisson's ratio, and the material and category of its largest member.

  python merge_objects.py experiments/room/physics_sam2/instances

It reads objects/objNNN.ply, object_features.npz and physics_online.json and writes physics_online_merged.json."""
import argparse, json, os

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def merge_groups(verts, feats, dist=0.03, share=0.2, cos_min=0.8):
    """verts {id: (n, 3)}, feats {id: (d,)} -> groups of ids (connected components of the links, single objects included)"""
    ids = sorted(i for i in verts if i in feats); parent = {i: i for i in ids}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    tree = {i: cKDTree(verts[i]) for i in ids}; lo = {i: verts[i].min(0) for i in ids}; hi = {i: verts[i].max(0) for i in ids}
    unit = {i: feats[i] / (np.linalg.norm(feats[i]) + 1e-12) for i in ids}
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            i, j = ids[a], ids[b]
            if (np.minimum(hi[i], hi[j]) + dist < np.maximum(lo[i], lo[j])).any() or float(unit[i] @ unit[j]) < cos_min:
                continue
            near = lambda p, q: np.isfinite(tree[q].query(verts[p], distance_upper_bound=dist)[0]).mean()
            if max(near(i, j), near(j, i)) >= share:
                parent[find(i)] = find(j)
    groups = {}
    for i in ids: groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instances", help="the instances folder of a run")
    ap.add_argument("--dist", type=float, default=0.03); ap.add_argument("--share", type=float, default=0.2); ap.add_argument("--cos", type=float, default=0.8)
    a = ap.parse_args(); D = a.instances
    run = json.load(open(os.path.join(D, "physics_online.json"))); P = {o["id"]: o for o in run["objects"]}
    F = np.load(os.path.join(D, "object_features.npz")); feats = {int(k): F[k].astype(np.float64) for k in F.files if int(k) in P}
    verts = {}
    for i in P:
        p = os.path.join(D, "objects", f"obj{i:03d}.ply")
        if os.path.isfile(p):
            v = np.asarray(o3d.io.read_triangle_mesh(p).vertices)
            if len(v): verts[i] = v
    out = [P[i] for i in sorted(P) if i not in verts or i not in feats]          # objects without a mesh or a feature stay as they are
    for g in merge_groups(verts, feats, a.dist, a.share, a.cos):
        g = sorted(g, key=lambda i: -P[i]["n_gauss"]); o = dict(P[g[0]])
        if len(g) > 1:
            w = np.array([max(P[i]["n_gauss"], 1) for i in g], float); w /= w.sum()
            o.update(density=float(10 ** (w @ np.log10([P[i]["density"] for i in g]))),
                     young_modulus=float(10 ** (w @ np.log10([P[i]["young_modulus"] for i in g]))),
                     poisson_ratio=float(w @ [P[i]["poisson_ratio"] for i in g]), n_gauss=int(sum(P[i]["n_gauss"] for i in g)), members=g)
        out.append(o)
    out.sort(key=lambda o: o["id"]); n_groups = sum("members" in o for o in out)
    json.dump({**run, "n_objects": len(out), "objects": out}, open(os.path.join(D, "physics_online_merged.json"), "w"), indent=1)
    print(f"{len(P)} objects -> {len(out)} ({n_groups} merged groups) -> {os.path.join(D, 'physics_online_merged.json')}")


if __name__ == "__main__":
    main()
