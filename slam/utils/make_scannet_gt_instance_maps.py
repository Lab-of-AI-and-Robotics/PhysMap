"""Convert official ScanNet 2D instance-filt annotations into the gt_instance
format consumed by instance_tsdf_utils GT mode.

instance-filt PNGs are in the color camera frame (1296x968, uint8,
value = aggregation segGroup id + 1, 0 = unannotated; verified by projecting
the 3D aggregation onto frame 0: 90% pixel agreement for id+1, 0% for id).

The SLAM pipeline resizes color to the depth resolution and then undistorts
with the depth intrinsics from configs/ScanNet/caminfo.txt (nice-slam style,
color/depth intrinsic mismatch ignored). GT maps get the identical transform
with nearest interpolation so labels stay crisp.

Output: <out_dir>/frame%06d.png (uint16) + info.json {id_to_class, structural_ids}.

Usage:
  python utils/make_scannet_gt_instance_maps.py \
      --instance_filt_dir <extracted instance-filt/> \
      --aggregation_json <scene>.aggregation.json \
      --caminfo configs/ScanNet/caminfo.txt \
      --out_dir <SCANNET_ROOT>/scene0000_00/gt_instance
"""
import argparse
import json
import os

import cv2
import numpy as np
from tqdm import tqdm

# Built-in / immovable classes routed to the background TSDF volume
# (counterpart of the Replica structural set).
STRUCTURAL_CLASSES = {
    "wall", "walls", "floor", "ceiling", "window", "windows", "door", "doors", "closet doors", "doorframe",
    "curtain", "mirror", "shower", "shower walls", "shower curtain rod", "rail", "kitchen cabinet", "kitchen cabinets",
    "kitchen counter", "pillar", "column", "beam", "stairs", "pipe", "ceiling fan",
}   # ScanNet spells the same class several ways (door / doors / closet doors, kitchen cabinet / kitchen cabinets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance_filt_dir", required=True)
    ap.add_argument("--aggregation_json", required=True)
    ap.add_argument("--caminfo", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    with open(args.caminfo) as f:
        params = f.readlines()[2].split()
    W, H = int(params[0]), int(params[1])
    fx, fy, cx, cy = (float(p) for p in params[2:6])
    k1, k2, p1, p2, k3 = (float(p) for p in params[9:14])
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    dist = np.array([k1, k2, p1, p2, k3])
    map1x, map1y = cv2.initUndistortRectifyMap(
        K, dist, np.eye(3), K, (W, H), cv2.CV_32FC1)

    agg = json.load(open(args.aggregation_json))
    id_to_class = {str(g["id"]): g["label"] for g in agg["segGroups"]}
    structural_ids = sorted(
        int(i) for i, c in id_to_class.items() if c in STRUCTURAL_CLASSES)

    os.makedirs(args.out_dir, exist_ok=True)
    frames = sorted(
        (f for f in os.listdir(args.instance_filt_dir) if f.endswith(".png")),
        key=lambda x: int(os.path.splitext(x)[0]))
    for f in tqdm(frames):
        idx = int(os.path.splitext(f)[0])
        im = cv2.imread(os.path.join(args.instance_filt_dir, f),
                        cv2.IMREAD_UNCHANGED)
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_NEAREST)
        im = cv2.remap(im, map1x, map1y, cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(args.out_dir, "frame%06d.png" % idx),
                    im.astype(np.uint16))

    with open(os.path.join(args.out_dir, "info.json"), "w") as f:
        json.dump({"id_to_class": id_to_class,
                   "structural_ids": structural_ids}, f, indent=1)
    print("wrote", len(frames), "maps +", len(structural_ids),
          "structural ids to", args.out_dir)


if __name__ == "__main__":
    main()
