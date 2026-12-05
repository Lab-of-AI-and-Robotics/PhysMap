"""Render per-frame GT instance-id maps for Replica from the vMAP habitat
instance meshes.

For each frame: backproject the depth image with the GT pose (traj.txt),
label every point by nearest instance-mesh vertex (cKDTree, 5cm gate), and
save a uint16 PNG where pixel value = gt_id + 1 (0 = unlabeled/no-depth).
Also writes info.json {"id_to_class", "structural_ids"} consumed by
InstanceTSDFMapper GT mode (structural ids fall into the background volume).

Usage (room0):
  python utils/make_gt_instance_maps.py \
      --habitat_dir data/vMAP/vmap/room_0/habitat \
      --dataset_path data/Replica/room0 \
      --out_dir data/Replica/room0/gt_instance
"""
import argparse
import glob
import json
import os
import re
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

# Classes routed to the background volume (not physical objects to simulate).
# 'rug' and 'picture' are flat-on-surface, 'undefined' is kept as object
# (extent demotion in the mapper is the safety net for wall-scale pieces).
STRUCTURAL_CLASSES = {
    "wall", "floor", "ceiling", "window", "door", "blinds", "pillar",
    "vent", "wall-plug", "switch", "rug", "picture",
}


def load_instance_points(habitat_dir):
    """All instance-mesh vertices with their gt ids."""
    import open3d as o3d
    pts_all, ids_all = [], []
    files = sorted(glob.glob(os.path.join(habitat_dir, "mesh_semantic.ply_*.ply")))
    for f in files:
        m = re.search(r"ply_(\d+)\.ply$", f)
        if m is None:
            continue
        gid = int(m.group(1))
        mesh = o3d.io.read_triangle_mesh(f)
        v = np.asarray(mesh.vertices)
        if len(v) == 0:
            continue
        pts_all.append(v)
        ids_all.append(np.full(len(v), gid, dtype=np.int32))
    pts = np.concatenate(pts_all).astype(np.float32)
    ids = np.concatenate(ids_all)
    print(f"loaded {len(files)} instance meshes, {len(pts)} vertices, "
          f"{len(np.unique(ids))} ids")
    return pts, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--habitat_dir", required=True)
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--stride", type=int, default=2, help="pixel stride for KD queries")
    ap.add_argument("--dist", type=float, default=0.05, help="max point-to-vertex distance (m)")
    ap.add_argument("--depth_scale", type=float, default=6553.5)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # info.json (id -> class, structural ids)
    with open(os.path.join(args.habitat_dir, "info_semantic.json")) as f:
        info = json.load(f)
    id_to_class = {int(o["id"]): o["class_name"] for o in info["objects"]}
    pts, ids = load_instance_points(args.habitat_dir)
    for gid in np.unique(ids):
        id_to_class.setdefault(int(gid), "undefined")
    structural_ids = sorted(g for g, c in id_to_class.items()
                            if c in STRUCTURAL_CLASSES)
    with open(os.path.join(args.out_dir, "info.json"), "w") as f:
        json.dump({"id_to_class": {str(k): v for k, v in sorted(id_to_class.items())},
                   "structural_ids": structural_ids}, f, indent=1)
    print(f"info.json: {len(id_to_class)} ids, {len(structural_ids)} structural")

    tree = cKDTree(pts)

    poses = np.loadtxt(os.path.join(args.dataset_path, "traj.txt")).reshape(-1, 4, 4)
    n_frames = len(poses)
    end = n_frames if args.end < 0 else min(args.end, n_frames)

    # Replica camera
    H, W = 680, 1200
    fx = fy = 600.0
    cx, cy = 599.5, 339.5
    s = args.stride
    us, vs = np.meshgrid(np.arange(0, W, s), np.arange(0, H, s))
    us_f, vs_f = us.ravel().astype(np.float32), vs.ravel().astype(np.float32)
    hs, ws = us.shape

    t0 = time.time()
    for fi in range(args.start, end):
        depth = cv2.imread(
            os.path.join(args.dataset_path, "depth_images", f"depth{fi:06d}.png"),
            cv2.IMREAD_UNCHANGED).astype(np.float32) / args.depth_scale
        z = depth[::s, ::s].ravel()
        valid = z > 0
        x = (us_f - cx) / fx * z
        y = (vs_f - cy) / fy * z
        pw = poses[fi] @ np.stack(
            [x, y, z, np.ones_like(z)], axis=0).astype(np.float64)
        d, idx = tree.query(pw[:3].T[valid], distance_upper_bound=args.dist,
                            workers=-1)
        lab_v = np.zeros(valid.sum(), dtype=np.uint16)
        hit = np.isfinite(d)
        lab_v[hit] = ids[idx[hit]].astype(np.uint16) + 1
        lab = np.zeros(hs * ws, dtype=np.uint16)
        lab[valid] = lab_v
        lab = lab.reshape(hs, ws)
        full = np.repeat(np.repeat(lab, s, axis=0), s, axis=1)[:H, :W]
        cv2.imwrite(os.path.join(args.out_dir, f"frame{fi:06d}.png"), full)
        if fi == args.start or (fi + 1) % 100 == 0:
            dt = time.time() - t0
            done = fi - args.start + 1
            print(f"frame {fi}: {dt/done:.3f}s/frame, "
                  f"eta {(end-args.start-done)*dt/done/60:.1f} min", flush=True)
    print(f"done: {end - args.start} frames -> {args.out_dir}")


if __name__ == "__main__":
    main()
