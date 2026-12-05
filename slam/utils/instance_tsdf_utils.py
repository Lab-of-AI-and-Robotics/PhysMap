"""Per-object instance TSDF mapping and the support graph.

Per keyframe:
  1. Instance masks come from the GT instance maps or from SAM2 (LocalSAM2Masker).
  2. Existing map objects are associated to masks geometrically: each object's
     cached 3D points are projected into the keyframe with a depth-consistency
     (visibility) check, and the mask that captures most of the visible
     projection wins. Matching is greedy, one mask per object.
  3. Matched masks are fused into that object's own ScalableTSDFVolume,
     unmatched large masks spawn new objects, and everything else goes into a
     shared background volume (the static collider).

The per-keyframe instance-id maps are stored (PNG-compressed) so that after a
loop closure the volumes can be rebuilt with corrected poses without re-running
segmentation or association.

This module is the computation only. It runs inside the object mapping process
(mp_ObjectMapper.py), SAM2 included, so neither segmentation nor TSDF fusion
takes the mapper's GIL away from Gaussian optimization.
"""
import json
import os
import time

import cv2
import numpy as np
import open3d as o3d

class LocalSAM2Masker:
    """SAM2 automatic mask generation inside the object mapping process. Lazily builds
    the model so the checkpoint cost is paid by that process, not at SLAM startup."""

    def __init__(self, ckpt, model_cfg="configs/sam2.1/sam2.1_hiera_b+.yaml",
                 points_per_side=16, pred_iou_thresh=0.8,
                 stability_score_thresh=0.9, min_mask_region_area=500):
        self.ckpt = ckpt
        self.model_cfg = model_cfg
        self.kwargs = dict(points_per_side=points_per_side,
                           pred_iou_thresh=pred_iou_thresh,
                           stability_score_thresh=stability_score_thresh,
                           min_mask_region_area=min_mask_region_area)
        self.gen = None

    def get_masks(self, rgb_uint8):
        if self.gen is None:
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            sam = build_sam2(self.model_cfg, self.ckpt, device="cuda", mode="eval")
            self.gen = SAM2AutomaticMaskGenerator(sam, **self.kwargs)
        anns = self.gen.generate(rgb_uint8)
        if len(anns) == 0:
            H, W, _ = rgb_uint8.shape
            return np.zeros((0, H, W), dtype=bool), [], []
        masks = np.stack([a['segmentation'] for a in anns])
        areas = [int(a['area']) for a in anns]
        ious = [float(a['predicted_iou']) for a in anns]
        return masks, areas, ious


class InstanceObject:
    def __init__(self, oid, volume, created_kf, feat_dim=1024):
        self.id = oid
        self.volume = volume
        self.points = np.zeros((0, 3), dtype=np.float32)  # world-frame cache
        self.n_integrated = 0
        self.demoted = False  # grew to wall/floor scale -> merged into bg at save
        self.created_kf = created_kf
        self.last_kf = created_kf
        rng = np.random.default_rng(oid)
        self.color = rng.uniform(0.2, 0.95, 3)
        self.feat_sum = np.zeros(feat_dim, dtype=np.float32)
        self.feat_n = 0
        # support graph: the parent candidates of the last keyframes vote, the winner becomes the parent
        self.parent = None            # id of the supporting object (None: on the floor or background, or not decided yet)
        self.parent_votes = []        # candidates of the last keyframes (id or None)
        self.parent_contact = False   # whether surface points of the parent lay right under the bottom of this object
        self.bbox = None              # (lo, hi) running box: min / max over the frames of the 2 / 98 percentiles


class InstanceTSDFMapper:
    def __init__(self, H, W, fx, fy, cx, cy, voxel_size=0.02, depth_trunc=8.0,
                 min_mask_frac=0.0012, max_mask_frac=0.30,
                 min_new_frac=0.004, match_th=0.4, vis_tau=0.10,
                 max_obj_extent=2.5, point_cache=4096,
                 mask_source='sam2', gt_mask_dir=None, sam2_ckpt=None):
        """Synchronous core, owned by the object mapping process (mp_ObjectMapper.py)."""
        self.H, self.W = H, W
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.intrinsic = o3d.camera.PinholeCameraIntrinsic(W, H, fx, fy, cx, cy)
        self.voxel_size = float(voxel_size)
        self.depth_trunc = float(depth_trunc)
        self.min_mask_px = min_mask_frac * H * W
        self.max_mask_px = max_mask_frac * H * W
        self.min_new_px = min_new_frac * H * W
        self.match_th = match_th
        self.vis_tau = vis_tau
        self.max_obj_extent = max_obj_extent
        # gravity direction for the support graph: the running mean of the camera's up direction (-y axis of c2w) in the world
        # gives the vertical axis and its sign (+z is up in Replica, -z in the ScanNet poses)
        self._up_acc = np.zeros(3); self._up_n = 0; self.up_axis = 2; self.up_sign = 1.0
        self.point_cache = point_cache
        # c2w actually used to integrate each keyframe (overwritten with the
        # loop-corrected pose on rebuild), saved so downstream consumers can
        # project into keyframes without depending on GT-trajectory alignment
        self.kf_poses = {}

        # mask source: 'gt' reads per-frame uint16 instance-id PNGs (value =
        # gt_id + 1, 0 = unlabeled) from gt_mask_dir. GT ids are the object
        # identities, so no cross-frame association is needed. 'sam2' runs SAM 2
        # in this process.
        self.mask_source = mask_source
        self.gt_mask_dir = gt_mask_dir
        self.gt_id_to_class = {}
        self.gt_structural = set()
        if mask_source == 'gt':
            assert gt_mask_dir and os.path.isdir(gt_mask_dir), \
                f"gt mask dir not found: {gt_mask_dir}"
            with open(os.path.join(gt_mask_dir, "info.json")) as f:
                gi = json.load(f)
            self.gt_id_to_class = {int(k): v for k, v in gi["id_to_class"].items()}
            self.gt_structural = set(gi["structural_ids"])
            self.client = None
        else:
            assert sam2_ckpt and os.path.exists(sam2_ckpt), f"sam2 checkpoint not found: {sam2_ckpt}"
            self.client = LocalSAM2Masker(sam2_ckpt)
        self.bg_volume = self._make_volume()
        self.objects = {}  # id -> InstanceObject
        self.next_id = 0
        self.id_maps = {}  # cam_idx -> png bytes of uint16 map (0 = bg, id+1)
        self.n_processed = 0
        self.n_failed = 0

        # cached pixel grid for backprojection (stride 4)
        s = 4
        vs, us = np.mgrid[0:H:s, 0:W:s]
        self._grid = (vs.ravel(), us.ravel())

    # ---------------- online support graph ----------------
    # Each keyframe every object gets a parent candidate from the box geometry (_support_candidate, O(n^2) over a few dozen
    # objects, below 1 ms). A candidate that wins SG_MIN of the last SG_WIN votes becomes the parent.
    SG_WIN, SG_MIN, SG_MIN_PTS = 5, 3, 100
    # with GT masks: classes that cannot support anything / cannot rest on anything (things fixed to a wall or the ceiling)
    NON_SUPPORT_PARENT = {"anonymize_picture", "anonymize_text", "tv-screen", "picture", "window", "blinds",
                          "camera", "clock", "pipe", "lamp", "ceiling-light", "vent", "switch", "wall-plug",
                          "tv", "mirror", "curtain", "doorframe", "door", "whiteboard"}
    NON_SUPPORT_CHILD = {"anonymize_picture", "anonymize_text", "tv-screen", "picture", "window", "blinds", "pipe", "vent", "switch", "wall-plug", "camera", "clock",
                         "tv", "mirror", "curtain", "doorframe", "door", "whiteboard"}   # the last 6 are ScanNet names

    SG_VOX = 0.05
    def _update_bbox(self, obj):
        """The running box is updated in _update_points. With too few points the object has no box yet."""
        if len(obj.points) < self.SG_MIN_PTS:
            obj.bbox = None

    _VOX_OFF, _VOX_M = 1 << 19, 1 << 20
    def _vox_key(self, pts):
        v = np.floor(np.asarray(pts) / self.SG_VOX).astype(np.int64) + self._VOX_OFF
        return (v[:, 0] * self._VOX_M + v[:, 1]) * self._VOX_M + v[:, 2]

    def _g(self, X):
        """World coordinates (N, 3) -> gravity-aligned coordinates: the last column points up, the first two are horizontal."""
        X = np.asarray(X); h = [a for a in range(3) if a != self.up_axis]
        return np.stack([X[..., h[0]], X[..., h[1]], self.up_sign * X[..., self.up_axis]], axis=-1)

    def _gbox(self, bbox):
        a, b = self._g(bbox[0]), self._g(bbox[1])
        return np.minimum(a, b), np.maximum(a, b)

    def gravity_up(self):
        u = np.zeros(3); u[self.up_axis] = self.up_sign
        return u.tolist()

    def _support_candidate(self, c):
        """Parent candidate of object c -> (id or None, contact).
        (1) The footprint of the parent is at least 0.01 m^2 and the bottom of the child is above the bottom of the parent by a
            margin of min(max(5 cm, 0.25 h_p), 0.5 h_p). This excludes neighbours on the same floor and a chair under a table
            and still allows stacked thin boxes.
        (2) The bottom of the child is at most 15 cm above the top of the parent and the centre of the child is above 15 % of
            the parent's height.
        (3) Contact: inside the footprint of the child (+3 cm), the highest parent point below the child's bottom is within 5 cm.
        (4) Accepted if [normal] at least half of the child's footprint is inside the parent's box (+5 cm) and the parent's
            footprint is at least half the child's, or [pedestal] at least 80 % of the parent's footprint is inside the child's,
            they are in contact and the whole parent is below the child's bottom (a plant on its pot, a pot on its stand).
        (5) Among several candidates contact comes first. With contact the larger supporting area wins (share of the child's
            footprint that the parent's contact surface covers), then the smaller footprint. Without contact the smaller gap
            to the local top of the parent wins."""
        lo_c, hi_c = self._gbox(c.bbox); cen = 0.5 * (lo_c + hi_c); ext_c = hi_c - lo_c   # gravity-aligned coordinates (z up)
        area_c = max(ext_c[0] * ext_c[1], 1e-6)
        # a thin plate on a wall (picture, screen): the thinnest axis is horizontal and below 6 cm, no support relation
        if np.argmin(ext_c) != 2 and ext_c.min() < 0.06:
            return None, False
        if self.gt_id_to_class.get(c.id) in self.NON_SUPPORT_CHILD:
            return None, False
        best = None   # (no_contact, tie, area, id, contact)
        for p in self.objects.values():
            if p is c or p.demoted or p.bbox is None:
                continue
            if p.parent == c.id:                     # no cycles (two overlapping duplicates supporting each other)
                continue
            if self.gt_id_to_class.get(p.id) in self.NON_SUPPORT_PARENT:
                continue
            lo_p, hi_p = self._gbox(p.bbox); area_p = max((hi_p[0] - lo_p[0]) * (hi_p[1] - lo_p[1]), 1e-6); h_p = hi_p[2] - lo_p[2]
            if area_p < 0.01:
                continue
            # the bottom of the child is above the bottom of the parent by the margin. If only the top plate of the parent
            # is mapped, its box is thin and the margin falls below the noise, so "within 3 cm of the parent's top" also passes
            if lo_c[2] < min(lo_p[2] + min(max(0.05, 0.25 * h_p), 0.5 * h_p), hi_p[2] - 0.03):
                continue
            # duplicates with nearly the same box (IoU > 0.7) do not support each other
            inter = np.prod(np.clip(np.minimum(hi_c, hi_p) - np.maximum(lo_c, lo_p), 0, None))
            union = np.prod(hi_c - lo_c) + np.prod(hi_p - lo_p) - inter
            if union > 0 and inter / union > 0.7:
                continue
            if not (lo_c[2] <= hi_p[2] + 0.15 and cen[2] >= lo_p[2] + 0.15 * h_p):
                continue
            ox = max(0.0, min(hi_c[0], hi_p[0] + 0.05) - max(lo_c[0], lo_p[0] - 0.05))
            oy = max(0.0, min(hi_c[1], hi_p[1] + 0.05) - max(lo_c[1], lo_p[1] - 0.05))
            cover_c = ox * oy / area_c
            px = max(0.0, min(hi_c[0], hi_p[0]) - max(lo_c[0], lo_p[0]))
            py = max(0.0, min(hi_c[1], hi_p[1]) - max(lo_c[1], lo_p[1]))
            cover_p = px * py / area_p
            P = self._g(p.points)
            foot = (P[:, 0] >= lo_c[0] - 0.03) & (P[:, 0] <= hi_c[0] + 0.03) & (P[:, 1] >= lo_c[1] - 0.03) & (P[:, 1] <= hi_c[1] + 0.03)
            under = foot & (P[:, 2] <= lo_c[2] + 0.02)
            if under.sum() >= 5:
                gap = float(lo_c[2] - P[under, 2].max())      # gap between the child's bottom and the local top of the parent
            else:
                gap = float(lo_c[2] - hi_p[2])
            # contact: the local gap is within 5 cm and the top of the parent's box is not more than 5 cm below the child's bottom
            contact = under.sum() >= 5 and gap <= 0.05 and lo_c[2] - hi_p[2] <= 0.05
            # supporting area: share of the 5 cm cells of the child's footprint that hold parent points near the child's
            # bottom (-5 cm to +2 cm). It ranks the candidates that are in contact.
            cells = self._vox_key(np.concatenate([P[foot][:, :2], np.zeros((int(foot.sum()), 1))], 1))   # ids of the 5 cm cells in xy
            zf = P[foot][:, 2]
            n_touch = len(np.unique(cells[(zf >= lo_c[2] - 0.05) & (zf <= lo_c[2] + 0.02)]))
            n_cells = max(1, int(np.ceil(ext_c[0] / self.SG_VOX)) * int(np.ceil(ext_c[1] / self.SG_VOX)))
            coverage = min(1.0, n_touch / n_cells)
            normal = cover_c >= 0.5 and area_p >= 0.5 * area_c
            cen_p = 0.5 * (lo_p + hi_p)
            centered = abs(cen_p[0] - cen[0]) <= 0.3 * ext_c[0] and abs(cen_p[1] - cen[1]) <= 0.3 * ext_c[1]   # a pedestal sits under the middle of the child
            pedestal = cover_p >= 0.8 and contact and hi_p[2] <= lo_c[2] + 0.02 and centered
            if not (normal or pedestal):
                continue
            # with contact: larger supporting area (in steps of 0.25), then smaller footprint. Without: smaller gap
            key = (not contact, -round(coverage * 4) / 4 if contact else abs(gap), area_p, p.id, contact)
            if best is None or key < best:
                best = key
        if best is None:
            return None, False
        return best[3], best[4]

    def update_support_graph(self, touched_ids=None):
        """Called after a keyframe: updates the parent votes of the objects in touched_ids (all objects if None)."""
        for o in self.objects.values():
            self._update_bbox(o)
        ids = list(self.objects) if touched_ids is None else touched_ids
        for oid in ids:
            c = self.objects.get(oid)
            if c is None or c.demoted or c.bbox is None:
                continue
            cand, contact = self._support_candidate(c)
            c.parent_votes = (c.parent_votes + [cand])[-self.SG_WIN:]
            vals = [v for v in c.parent_votes if v is not None]
            if vals:
                top = max(set(vals), key=vals.count)
                if vals.count(top) >= self.SG_MIN:
                    if c.parent != top:
                        print(f"[SG] obj{oid:03d} parent -> obj{top:03d} (contact={contact})")
                    c.parent, c.parent_contact = top, contact
                    continue
            if c.parent is not None and c.parent_votes.count(None) >= self.SG_MIN:
                print(f"[SG] obj{oid:03d} parent cleared")
                c.parent, c.parent_contact = None, False

    def support_graph(self):
        return {int(o.id): {"parent": (None if o.parent is None else int(o.parent)),
                            "contact": bool(o.parent_contact),
                            "votes": [None if v is None else int(v) for v in o.parent_votes],
                            "bbox": (None if o.bbox is None else [o.bbox[0].round(3).tolist(), o.bbox[1].round(3).tolist()])}
                for o in self.objects.values() if not o.demoted}

    def object_meta(self, min_integrations=3):
        """Current object set for the online physics query (same fields as instances.json objects that the physics map reads).
        Same survival rule as save() but without extracting meshes: the point cache stands in for the mesh vertices,
        so it takes a few ms. Parents outside the kept set are dropped, as in save()."""
        if self.mask_source == 'gt':
            min_integrations = 1
        kept = [o for o in self.objects.values()
                if not o.demoted and o.n_integrated >= min_integrations and len(o.points) >= 30
                and not self._is_structural(o.points, o.id)]
        ids = {o.id for o in kept}
        return [{"id": int(o.id), "gt_class": self.gt_id_to_class.get(o.id),
                 "parent": (int(o.parent) if o.parent is not None and o.parent in ids else None)} for o in sorted(kept, key=lambda o: o.id)]

    def _make_volume(self):
        return o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=self.voxel_size,
            sdf_trunc=self.voxel_size * 4.0,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

    # ---------------- core processing ----------------

    def _process_item(self, item):
        if self.mask_source == 'gt':
            return self._process_item_gt(item)
        cam_idx, img_t, depth_t, c2w, feat_t = item
        self.kf_poses[cam_idx] = np.asarray(c2w, dtype=np.float64)
        rgb = (img_t.detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        depth = np.squeeze(depth_t.detach().cpu().numpy()).astype(np.float32)
        t0 = time.time()
        masks, areas, ious = self.client.get_masks(rgb)

        # keep object-sized masks, paint largest first so small objects on top
        # of big ones win the overlaps
        keep = [i for i in range(len(masks))
                if self.min_mask_px <= areas[i] <= self.max_mask_px]
        keep.sort(key=lambda i: areas[i], reverse=True)
        label_map = np.full((self.H, self.W), -1, dtype=np.int32)
        for li, mi in enumerate(keep):
            label_map[masks[mi]] = li
        n_labels = len(keep)
        label_px = np.bincount(label_map[label_map >= 0], minlength=n_labels) \
            if n_labels else np.zeros(0, dtype=np.int64)

        # associate existing objects to labels via visible projected points
        candidates = []  # (score, obj_id, label)
        claim = np.zeros((self.H, self.W), dtype=np.uint8)
        for obj in self.objects.values():
            if len(obj.points) < 30:
                continue
            u, v = self._project_visible(obj.points, c2w, depth)
            if len(u) < 30:
                continue
            claim[v, u] = 1
            lbl = label_map[v, u]
            lbl = lbl[lbl >= 0]
            if len(lbl) == 0:
                continue
            counts = np.bincount(lbl, minlength=n_labels)
            best = int(np.argmax(counts))
            score = counts[best] / len(u)
            if score >= self.match_th and counts[best] >= 20:
                candidates.append((float(score), obj.id, best))

        candidates.sort(reverse=True)
        assigned_obj, assigned_lbl = set(), {}
        for score, oid, lbl in candidates:
            if oid in assigned_obj or lbl in assigned_lbl:
                continue
            assigned_obj.add(oid)
            assigned_lbl[lbl] = oid

        # integrate matched objects
        id_map = np.zeros((self.H, self.W), dtype=np.uint16)
        n_matched = 0
        for lbl, oid in assigned_lbl.items():
            mask2d = label_map == lbl
            obj = self.objects[oid]
            self._integrate(obj.volume, rgb, depth, c2w, mask2d)
            self._update_points(obj, depth, c2w, mask2d)
            # walls/floors reveal themselves by growing past object scale as
            # more views arrive; demoted objects keep absorbing their masks
            # (so no duplicate spawns) but end up in the background mesh
            if not obj.demoted and self._is_structural(obj.points):
                obj.demoted = True
                print(f"[INST] obj{obj.id} demoted to background "
                      f"(extent {self._robust_extent(obj.points).round(2)})")
            if not obj.demoted:
                self._pool_feature(obj, feat_t, mask2d)
            obj.n_integrated += 1
            obj.last_kf = cam_idx
            id_map[mask2d] = obj.id + 1
            n_matched += 1

        # spawn new objects from large unmatched masks. A physics object must
        # be sub-room-scale: wall/floor/ceiling fragments produce huge or
        # plane-thin 3D extents and are left to the background volume.
        # pixels near any object's visible projection: a mask mostly inside an
        # existing object must not spawn a duplicate even if the match score
        # fell short this frame (SAM regrouping the object's parts)
        claim = cv2.dilate(claim, np.ones((9, 9), np.uint8)).astype(bool)
        n_new = 0
        for lbl in range(n_labels):
            if lbl in assigned_lbl or label_px[lbl] < self.min_new_px:
                continue
            mask2d = label_map == lbl
            if claim[mask2d].mean() > 0.3:
                continue
            pts = self._backproject(depth, c2w, mask2d)
            if len(pts) < 30 or self._is_structural(pts):
                continue
            obj = InstanceObject(self.next_id, self._make_volume(), cam_idx)
            self.next_id += 1
            self.objects[obj.id] = obj
            self._integrate(obj.volume, rgb, depth, c2w, mask2d)
            obj.points = pts[:self.point_cache]
            self._pool_feature(obj, feat_t, mask2d)
            obj.n_integrated = 1
            id_map[mask2d] = obj.id + 1
            n_new += 1

        # background: everything not claimed by an object this keyframe
        bg_mask = id_map == 0
        self._integrate(self.bg_volume, rgb, depth, c2w, bg_mask)

        ok, png = cv2.imencode('.png', id_map)
        if ok:
            self.id_maps[cam_idx] = png.tobytes()
        self.update_support_graph()
        self.n_processed += 1
        n_live = sum(1 for o in self.objects.values() if not o.demoted)
        print(f"[INST] kf {cam_idx}: {n_labels} masks -> {n_matched} matched, "
              f"{n_new} new, {n_live} objects (+{len(self.objects)-n_live} bg), "
              f"{time.time()-t0:.2f}s")

    def _process_item_gt(self, item):
        """GT-mask path: dataset-provided instance ids are the object
        identities (vMAP protocol), so association is unnecessary. Structural
        classes (wall/floor/...) and unlabeled pixels go to the background."""
        cam_idx, img_t, depth_t, c2w, feat_t = item
        self.kf_poses[cam_idx] = np.asarray(c2w, dtype=np.float64)
        rgb = (img_t.detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        depth = np.squeeze(depth_t.detach().cpu().numpy()).astype(np.float32)
        t0 = time.time()

        gt_path = os.path.join(self.gt_mask_dir, f"frame{cam_idx:06d}.png")
        gt_map = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
        if gt_map is None:
            raise FileNotFoundError(gt_path)

        id_map = np.zeros((self.H, self.W), dtype=np.uint16)
        n_objs_here = 0
        for val in np.unique(gt_map):
            if val == 0:
                continue
            gid = int(val) - 1
            if gid in self.gt_structural:
                continue  # stays in the background mask below
            mask2d = gt_map == val
            if mask2d.sum() < 50:  # too few px to integrate meaningfully
                continue
            obj = self.objects.get(gid)
            if obj is None:
                obj = InstanceObject(gid, self._make_volume(), cam_idx)
                self.objects[gid] = obj
            self._integrate(obj.volume, rgb, depth, c2w, mask2d)
            self._update_points(obj, depth, c2w, mask2d)
            self._pool_feature(obj, feat_t, mask2d)
            obj.n_integrated += 1
            obj.last_kf = cam_idx
            id_map[mask2d] = gid + 1
            n_objs_here += 1

        bg_mask = id_map == 0
        self._integrate(self.bg_volume, rgb, depth, c2w, bg_mask)
        self.update_support_graph()

        ok, png = cv2.imencode('.png', id_map)
        if ok:
            self.id_maps[cam_idx] = png.tobytes()
        self.n_processed += 1
        print(f"[INST/gt] kf {cam_idx}: {n_objs_here} gt objects, "
              f"{len(self.objects)} total, {time.time()-t0:.2f}s")

    # ---------------- geometry helpers ----------------

    def _project_visible(self, points, c2w, depth):
        """Project world points into the frame; keep only points consistent
        with the observed depth (handles occlusion)."""
        w2c = np.linalg.inv(c2w)
        pc = points @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        ok = z > 0.05
        pc, z = pc[ok], z[ok]
        u = np.round(self.fx * pc[:, 0] / z + self.cx).astype(np.int64)
        v = np.round(self.fy * pc[:, 1] / z + self.cy).astype(np.int64)
        ok = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        u, v, z = u[ok], v[ok], z[ok]
        d_obs = depth[v, u]
        vis = (d_obs > 0) & (np.abs(z - d_obs) < np.maximum(self.vis_tau, 0.05 * z))
        return u[vis], v[vis]

    @staticmethod
    def _robust_extent(pts):
        return (np.percentile(pts, 98, axis=0) - np.percentile(pts, 2, axis=0))

    def _is_structural(self, pts, oid=None):
        """True for wall/floor/ceiling-like geometry: larger than any movable
        object, or a large thin plane. With GT masks a named class (e.g. sofa) is
        exempt from the size rule (an L-shaped sofa longer than 3 m would become
        background and its cushions would lose their parent). The thin-plane rule still applies."""
        ext = np.sort(self._robust_extent(pts))  # ascending
        named = (oid is not None and self.mask_source == 'gt' and
                 self.gt_id_to_class.get(oid) not in (None, "undefined", "non-plane"))
        if ext[2] > self.max_obj_extent and not named:
            return True
        return ext[0] < 0.05 and ext[2] > 1.2

    def _backproject(self, depth, c2w, mask2d):
        """Masked depth -> world points at the cached stride-4 grid."""
        vs, us = self._grid
        sel = mask2d[vs, us] & (depth[vs, us] > 0) & (depth[vs, us] < self.depth_trunc)
        z = depth[vs[sel], us[sel]]
        x = (us[sel] - self.cx) * z / self.fx
        y = (vs[sel] - self.cy) * z / self.fy
        pts_cam = np.stack([x, y, z], axis=1)
        return (pts_cam @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)

    def _update_points(self, obj, depth, c2w, mask2d):
        pts_w = self._backproject(depth, c2w, mask2d)
        self._up_acc += -np.asarray(c2w)[:3, 1]; self._up_n += 1
        if self._up_n <= 200 or self._up_n % 50 == 0:
            m = self._up_acc / self._up_n; self.up_axis = int(np.argmax(np.abs(m))); self.up_sign = float(np.sign(m[self.up_axis]) or 1.0)
        if len(pts_w) >= 20:                         # running box for the support graph
            lo = np.percentile(pts_w, 2, axis=0); hi = np.percentile(pts_w, 98, axis=0)
            obj.bbox = (lo, hi) if obj.bbox is None else (np.minimum(obj.bbox[0], lo), np.maximum(obj.bbox[1], hi))
        merged = np.concatenate([obj.points, pts_w])
        if len(merged) > self.point_cache:
            idx = np.random.default_rng(obj.n_integrated).choice(
                len(merged), self.point_cache, replace=False)
            merged = merged[idx]
        obj.points = merged

    def _integrate(self, volume, rgb, depth, c2w, mask2d):
        depth_m = np.where(mask2d, depth, 0.0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)),
            o3d.geometry.Image(np.ascontiguousarray(depth_m)),
            depth_scale=1.0, depth_trunc=self.depth_trunc,
            convert_rgb_to_intensity=False)
        volume.integrate(rgbd, self.intrinsic, np.linalg.inv(c2w.astype(np.float64)))

    def _pool_feature(self, obj, feat_t, mask2d):
        """Masked average of the keyframe's language feature map."""
        if feat_t is None:
            return
        # size the accumulator to the feature dimension of the extractor
        if obj.feat_n == 0 and obj.feat_sum.shape[0] != feat_t.shape[0]:
            obj.feat_sum = np.zeros(feat_t.shape[0], dtype=np.float32)
        fh, fw = feat_t.shape[-2], feat_t.shape[-1]
        m = cv2.resize(mask2d.astype(np.uint8), (fw, fh),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
        if m.sum() < 4:
            return
        feat = feat_t.detach().cpu().numpy()  # (C, fh, fw) float16
        obj.feat_sum += feat[:, m].mean(axis=1).astype(np.float32)
        obj.feat_n += 1

    # ---------------- loop closure / saving ----------------

    def rebuild(self, cams):
        """Re-integrate all volumes from the surviving keyframes using their
        (loop-corrected) poses and the stored per-keyframe instance-id maps.
        Association decisions are replayed, not recomputed."""
        self._rebuild_reset()
        for cam in cams:
            self._rebuild_cam(cam)

    def _rebuild_reset(self):
        self.bg_volume = self._make_volume()
        for obj in self.objects.values():
            obj.volume = self._make_volume()
            obj.n_integrated = 0

    def _rebuild_cam(self, cam):
        if True:
            cam_idx = int(cam.cam_idx[0])
            png = self.id_maps.get(cam_idx)
            if png is None:
                return
            id_map = cv2.imdecode(np.frombuffer(png, dtype=np.uint8),
                                  cv2.IMREAD_UNCHANGED)
            rgb = (cam.original_image.detach().cpu().numpy()
                   .transpose(1, 2, 0) * 255).astype(np.uint8)
            depth = np.squeeze(cam.original_depth_image.detach().cpu().numpy())
            c2w = cam.c2w.detach().cpu().numpy()
            self.kf_poses[cam_idx] = np.asarray(c2w, dtype=np.float64)
            for val in np.unique(id_map):
                if val == 0:
                    continue
                obj = self.objects.get(int(val) - 1)
                if obj is None:
                    continue
                self._integrate(obj.volume, rgb, depth, c2w, id_map == val)
                obj.n_integrated += 1
            self._integrate(self.bg_volume, rgb, depth, c2w, id_map == 0)

    def save(self, outdir, min_integrations=3, min_verts=300):
        if self.mask_source == 'gt':
            # GT masks produce no spurious objects, so even briefly seen
            # small ones (books, plates) are kept. The structural check below stays as
            # a safety net for wall-scale 'undefined' GT instances.
            min_integrations, min_verts = 1, 50
        os.makedirs(outdir, exist_ok=True)
        obj_dir = os.path.join(outdir, "objects")
        os.makedirs(obj_dir, exist_ok=True)

        # pass 1: decide which objects survive, structural leftovers go to the background.
        # (demotion can also fire here: the point-cache percentile may miss
        # late structural growth, so the actual mesh geometry is checked too)
        bg = self.bg_volume.extract_triangle_mesh()
        n_demoted = 0
        kept = []  # (obj, mesh)
        for oid in sorted(self.objects):
            obj = self.objects[oid]
            mesh = obj.volume.extract_triangle_mesh()
            if len(mesh.vertices) == 0:
                continue
            if obj.demoted or self._is_structural(np.asarray(mesh.vertices), obj.id):
                bg += mesh
                n_demoted += 1
                obj.demoted = True
                continue
            if obj.n_integrated < min_integrations or len(mesh.vertices) < min_verts:
                # too briefly seen to trust as an object, the surface stays in the background
                bg += mesh
                obj.demoted = True
                continue
            kept.append((obj, mesh))
        # a parent that is not saved is dropped from its children, so that instances.json and support_graph.json agree
        kept_ids = {obj.id for obj, _ in kept}
        for obj, _ in kept:
            if obj.parent is not None and obj.parent not in kept_ids:
                obj.parent, obj.parent_contact = None, False
        bg.compute_vertex_normals()
        o3d.io.write_triangle_mesh(os.path.join(outdir, "mesh_bg.ply"), bg)

        # pass 2: write per-object meshes, the instance-colored combined mesh,
        # and the summary
        combined = o3d.geometry.TriangleMesh(bg)
        combined.paint_uniform_color([0.6, 0.6, 0.6])
        summary = []
        feats = {}
        for obj, mesh in kept:
            mesh.compute_vertex_normals()
            o3d.io.write_triangle_mesh(
                os.path.join(obj_dir, f"obj{obj.id:03d}.ply"), mesh)
            inst = o3d.geometry.TriangleMesh(mesh)
            inst.paint_uniform_color(obj.color)
            combined += inst
            bbox = mesh.get_axis_aligned_bounding_box()
            summary.append({
                "id": obj.id,
                "n_integrated": obj.n_integrated,
                "vertices": len(mesh.vertices),
                "triangles": len(mesh.triangles),
                "center": np.asarray(bbox.get_center()).round(3).tolist(),
                "extent": np.asarray(bbox.get_extent()).round(3).tolist(),
                "created_kf": obj.created_kf,
                "last_kf": obj.last_kf,
                "feat_n": obj.feat_n,
                "gt_class": self.gt_id_to_class.get(obj.id),
                "parent": (None if obj.parent is None else int(obj.parent)),
                "parent_contact": bool(obj.parent_contact),
            })
            if obj.feat_n > 0:
                feats[str(obj.id)] = obj.feat_sum / obj.feat_n
        o3d.io.write_triangle_mesh(
            os.path.join(outdir, "mesh_instances.ply"), combined)
        with open(os.path.join(outdir, "instances.json"), "w") as f:
            json.dump({
                "mask_source": self.mask_source,
                "n_keyframes_processed": self.n_processed,
                "n_failed": self.n_failed,
                "n_objects_total": len(self.objects),
                "n_objects_demoted": n_demoted,
                "n_objects_saved": len(summary),
                "gravity_up": self.gravity_up(),
                "objects": summary,
            }, f, indent=2)
        if feats:
            np.savez(os.path.join(outdir, "object_features.npz"), **feats)
        with open(os.path.join(outdir, "support_graph.json"), "w") as f:
            json.dump(self.support_graph(), f, indent=1)
        with open(os.path.join(outdir, "keyframe_poses.json"), "w") as f:
            json.dump({str(k): v.reshape(-1).tolist()
                       for k, v in sorted(self.kf_poses.items())}, f)
        print(f"[INST] saved {len(summary)} objects + background to {outdir} "
              f"({self.n_processed} kf processed, {self.n_failed} failed)")
        return summary
