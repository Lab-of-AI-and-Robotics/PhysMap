"""Loop closing: candidate detection (DINOv3 codebook histograms or projection overlap), registration (coarse alignment by the
material probabilities of the Gaussians or by G-ICP, then fine G-ICP and an overlap check) and pose graph optimisation.
It is not a separate process. The mapper owns a LoopManager and calls it synchronously at each keyframe (mp_Mapper.py).
"""
import os
import torch
import torch.nn.functional as F
import sys
import numpy as np
import rerun as rr
import pygicp
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root (arguments)
from arguments import SLAMParameters
from utils.PGO import PoseGraphManager

def _blur(z, sigma):
    """Separable Gaussian blur of a (C, h, w) tensor, sigma in pixels of that image (patches)."""
    if sigma <= 0:
        return z
    r = int(np.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=z.dtype, device=z.device)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    C = z.shape[0]
    z = F.pad(z[None], (r, r, r, r), mode="replicate")
    z = F.conv2d(z, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    z = F.conv2d(z, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    return z[0]


class LoopManager(SLAMParameters):
    def __init__(self, slam):
        # the mapper, for its keyframe histograms (language loop detection)
        self.mapper = slam
        
        self.downsample_idxs = slam.downsample_idxs
        self.x_pre = slam.x_pre
        self.y_pre = slam.y_pre
        self.downsample_idxs_sparse = slam.downsample_idxs_sparse
        self.x_pre_sparse = slam.x_pre_sparse
        self.y_pre_sparse = slam.y_pre_sparse
        self.depth_trunc = slam.depth_trunc
        self.depth_scale = 1.0
        self.rerun_viewer = slam.rerun_viewer
        
        self.W = slam.W
        self.H = slam.H
        self.fx = slam.fx
        self.fy = slam.fy
        self.cx = slam.cx
        self.cy = slam.cy
        self.loop_closing_start = slam.loop_closing_start
        
        self.loop_candidates = []
        self.collected_loops = []   # value1, value2, relative_T
        self.num_updated_loops = 0
        self.loop_closing_trigger = False
        
        self.loopclosing_global_correspondence_distance = slam.loopclosing_global_correspondence_distance
        self.loopclosing_local_correspondence_distance = slam.loopclosing_local_correspondence_distance
        self.loop_constraint_noise = slam.loop_constraint_noise
        
        self.submap_margin = 5
        
        self.kf_poses_before_pgo = []
        self.kf_poses_after_pgo = []

        self.material_loop = getattr(slam, 'material_loop', False)   # coarse stage by 2D material reprojection instead of G-ICP
        self.map_prob = None        # (N, NC) per-Gaussian material probabilities, set by the mapper
        self.new_kf_prob = None     # (NC, h, w) material probabilities of the new keyframe

        # 'lang': cosine similarity of the keyframe histograms the mapper builds from its DINOv3 codebook
        # (mapper.histograms), 'geo': projection overlap of past keyframes' Gaussians
        self.loop_detector = getattr(slam, 'loop_detector', 'lang')
        print("LoopManager: " + ("Language-based (DINOv3 codebook histograms)" if self.loop_detector == 'lang'
                                 else "Geometric (projection-overlap)") + " loop detection enabled")
        
        if self.rerun_viewer:
            rr.init("3dgsviewer")
            rr.connect()
    
    def depth2pc(self, depth_img):
        '''
        input: depth img (tensor)
        output: point cloud (numpy)
        '''

        z_values = depth_img.flatten()[self.downsample_idxs]/self.depth_scale
        zero_filter = torch.where(z_values!=0)
        z_values = z_values[zero_filter]
        x = self.x_pre[zero_filter] * z_values
        y = self.y_pre[zero_filter] * z_values
        points = torch.stack([x,y,z_values], dim=-1)
        
        z_values_sparse = depth_img.flatten()[self.downsample_idxs_sparse]/self.depth_scale
        zero_filter_sparse = z_values_sparse!=0
        z_filter_sparse = z_values_sparse<=self.depth_trunc
        filter_sparse = zero_filter_sparse & z_filter_sparse
        z_values_sparse = z_values_sparse[filter_sparse]
        x_sparse = self.x_pre_sparse[filter_sparse] * z_values_sparse
        y_sparse = self.y_pre_sparse[filter_sparse] * z_values_sparse
        points_sparse = torch.stack([x_sparse,y_sparse,z_values_sparse], dim=-1)
        
        return points.numpy(), points_sparse.numpy()
    
    def input_gs_map(self, points, rots, scales, trackable_mask, kf_idxs):
        # CPU copies from GaussianModel.get_gaussians_tensor()
        self.map_points = points
        self.map_rots = rots
        self.map_scales = scales
        self.map_trackable_mask = trackable_mask
        self.map_kf_idxs = kf_idxs
    
    def insert_new_kf(self, new_kf_pose, kf_depth, kf_idx, all_kf_poses, tracking_kf_idxs):

        # point cloud of inserted keyframe
        self.new_kf_pose = torch.from_numpy(new_kf_pose)
        self.new_kf_pc, self.new_kf_pc_sparse = self.depth2pc(kf_depth.detach().cpu())
        self.new_kf_idx = kf_idx
        self.all_kf_poses = all_kf_poses
        self.tracking_kf_idxs = tracking_kf_idxs

        # remove recent N keyframes
        self.tracking_kf_idxs_cropped = tracking_kf_idxs[:-self.loop_closing_start]
        
        self.loop_closing_trigger = True
    
    def loop_detection_naive(self):
        if self.loop_detector == 'geo':
            self.loop_detection_geometric()
        else:
            self.loop_detection_language_feature()

    def loop_detection_geometric(self):
        """Geometric loop detection (no features).
        A past keyframe is a candidate when more than 30 % of the Gaussians it created project into the new
        keyframe's image. The top 3 by that ratio go to the same G-ICP verification and PGO as the language path."""
        new_kf_pose_c2w = self.new_kf_pose
        new_kf_pose_w2c = torch.linalg.inv(new_kf_pose_c2w)
        self.loop_candidates.clear()
        new_loop_candidates = []
        scores = []
        for idx_in_tracking_kfs, kf_idx in enumerate(self.tracking_kf_idxs_cropped):
            kf_points = self.map_points[self.map_kf_idxs.squeeze(1) == kf_idx]
            if kf_points.shape[0] == 0:
                continue
            R = new_kf_pose_w2c[:3, :3].to(kf_points.device, kf_points.dtype)
            t = new_kf_pose_w2c[:3, 3].to(kf_points.device, kf_points.dtype)
            points_cam = (R @ kf_points.T).T + t
            x, y, z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]
            valid_z = z > 1e-5
            u = self.fx * x / z + self.cx
            v = self.fy * y / z + self.cy
            in_image = valid_z & (u > 0) & (u < self.W) & (v > 0) & (v < self.H)
            pro = float(in_image.sum()) / kf_points.shape[0]
            if pro > 0.3:
                new_loop_candidates.append([idx_in_tracking_kfs, self.all_kf_poses[kf_idx]])
                scores.append(pro)
        for i in np.argsort(np.array(scores))[-3:][::-1]:
            self.loop_candidates.append(new_loop_candidates[i])
    
    def loop_detection_language_feature(self):
        """Loop detection by the cosine similarity of the keyframes' codebook histograms."""
        if not hasattr(self.mapper, 'histograms') or self.mapper.histograms is None:
            print("No histograms available from mapper")
            return
        
        current_histogram = self.mapper.histograms.get(self.new_kf_idx, None)
        if current_histogram is None:
            print(f"No histogram found for keyframe {self.new_kf_idx}")
            return
            
        new_kf_pose_c2w = self.new_kf_pose
        self.loop_candidates.clear()
        
        current_hist_tensor = torch.from_numpy(current_histogram).float().cuda()
        current_norm = F.normalize(current_hist_tensor, dim=0)
        
        new_loop_candidates = []
        scores = []
        
        new_kf_position = new_kf_pose_c2w[:3, 3]
        
        # find loop candidates
        for idx_in_tracking_kfs, kf_idx in enumerate(self.tracking_kf_idxs_cropped):
            kf_pose = self.all_kf_poses[kf_idx]
            
            # only keyframes within 1 m of the new one
            pose_diff = new_kf_position - kf_pose[:3, 3]
            pose_dist_sq = torch.sum(pose_diff * pose_diff)
            
            if pose_dist_sq > 1.0:
                continue
            
            if kf_idx not in self.mapper.histograms:
                continue
            
            candidate_histogram = self.mapper.histograms[kf_idx]
            candidate_hist_tensor = torch.from_numpy(candidate_histogram).float().cuda()
            candidate_norm = F.normalize(candidate_hist_tensor, dim=0)
            
            similarity = torch.dot(current_norm, candidate_norm).item()
            
            if similarity > 0.7:
                new_loop_candidates.append([idx_in_tracking_kfs, self.all_kf_poses[kf_idx]])
                scores.append(similarity)
        
        if len(scores) == 0:
            return
            
        # the two most similar keyframes
        scores_tensor = torch.tensor(scores, device='cuda')
        _, topk_indices = torch.topk(scores_tensor, min(2, len(scores)), largest=True)
        for i in topk_indices.cpu():
            if i < len(new_loop_candidates):
                self.loop_candidates.append(new_loop_candidates[i])

    def get_projection_filtered_score(self,
                                    source_pc,
                                    target_pc,
                                    pose_T_target_source,
                                    gicp_distances_sq):
        """
        Filter GICP distance results using a projection mask and compute a score.

        1. Project target PC onto source camera plane to create an overlap 2D mask.
        2. Project source PC and filter points using the overlap mask.
        3. Compute overlap score and RMSE using only the filtered GICP distances.

        Args:
            source_pc (np.array): Source point cloud.
            target_pc (np.array): Target point cloud (submap).
            pose_T_target_source (np.array): GICP transform matrix (Source -> Target).
            gicp_distances_sq (np.array): Squared distances from reg.get_source_correspondence().

        Returns:
            tuple: (overlap_score, rmse)
        """
        # 1. Project target PC to create a 2D occupancy mask
        T_source_target = np.linalg.inv(pose_T_target_source)
        R_st, t_st = T_source_target[:3, :3], T_source_target[:3, 3]
        target_in_source_frame = (R_st @ target_pc.T).T + t_st

        z_t = target_in_source_frame[:, 2]
        u_t = np.round((self.fx * target_in_source_frame[:, 0] / z_t) + self.cx).astype(int)
        v_t = np.round((self.fy * target_in_source_frame[:, 1] / z_t) + self.cy).astype(int)

        valid_proj_t = (u_t >= 0) & (u_t < self.W) & (v_t >= 0) & (v_t < self.H) & (z_t > 0) & (z_t < 5.0)
        valid_u_t = u_t[valid_proj_t]
        valid_v_t = v_t[valid_proj_t]

        # 2D mask: True where a target point was projected
        projection_mask = np.full((self.H, self.W), False, dtype=bool)
        projection_mask[valid_v_t, valid_u_t] = True

        # 2. Project source PC and filter using the mask
        z_s = source_pc[:, 2]
        u_s = np.round((self.fx * source_pc[:, 0] / z_s) + self.cx).astype(int)
        v_s = np.round((self.fy * source_pc[:, 1] / z_s) + self.cy).astype(int)
        
        valid_proj_s = (u_s >= 0) & (u_s < self.W) & (v_s >= 0) & (v_s < self.H) & (z_s > 0)
        source_filter = np.full(len(source_pc), False, dtype=bool)
        valid_indices_s = np.where(valid_proj_s)[0]
        
        # Check mask only for valid projected indices
        projected_pixels_are_valid = projection_mask[v_s[valid_indices_s], u_s[valid_indices_s]]
        source_filter[valid_indices_s[projected_pixels_are_valid]] = True

        if source_filter.sum() < 100:
            return 0.0, np.inf

        # Dynamic inlier threshold based on depth
        filtered_distances_sq = gicp_distances_sq[source_filter]
        filtered_source_depths = source_pc[source_filter, 2]
        
        min_inlier_threshold = 0.005
        max_inlier_threshold = 0.1
        depth_factor = (max_inlier_threshold - min_inlier_threshold)/5.
        
        # Per-point dynamic threshold (linear model)
        dynamic_thresholds = min_inlier_threshold + depth_factor * filtered_source_depths
        
        # Clamp thresholds
        dynamic_thresholds = np.clip(dynamic_thresholds, 
                                    min_inlier_threshold, 
                                    0.08)

        inlier_mask = filtered_distances_sq < (dynamic_thresholds**2)
        
        num_inliers = inlier_mask.sum()
        num_filtered_points = len(filtered_distances_sq)

        overlap_score = num_inliers / num_filtered_points

        # 3. Compute score from filtered GICP distances
        
        if num_inliers == 0:
            rmse = np.inf
        else:
            rmse = np.sqrt(filtered_distances_sq[inlier_mask].mean())
            
        return overlap_score, rmse
    
    def material_coarse(self, submap_points, submap_prob, T0, iters=(30, 30), sigmas=(2.0, 0.5), lr=(0.01, 0.01), max_pts=8000):
        """Coarse loop registration by materials: the submap Gaussians seen from the initial guess T0 (c2w) are projected
        into the new keyframe's material-probability image. The pose minimising the squared Hellinger distance between the
        image there and the Gaussians' accumulated probabilities is found with Adam on left-perturbation deltas, first on a
        blurred image (wide basin), then on a sharper one, with at most max_pts visible Gaussians. Returns the source c2w,
        or None without enough visible Gaussians."""
        from scene.shared_objs import SE3_exp
        dev = torch.device('cuda')
        with torch.enable_grad():
            Q = torch.as_tensor(np.asarray(submap_points), dtype=torch.float32, device=dev)
            g = torch.as_tensor(np.asarray(submap_prob, dtype=np.float32), device=dev)
            W2C = torch.linalg.inv(torch.as_tensor(np.asarray(T0, dtype=np.float64), dtype=torch.float32, device=dev))
            X = Q @ W2C[:3, :3].T + W2C[:3, 3]
            z = X[:, 2]
            u = self.fx * X[:, 0] / z.clamp(min=1e-6) + self.cx; v = self.fy * X[:, 1] / z.clamp(min=1e-6) + self.cy
            m = (z > 0.1) & (z < 6.0) & (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H) & (g.sum(1) > 0.5)
            if int(m.sum()) < 200:
                return None
            idx = torch.nonzero(m).squeeze(1)
            if len(idx) > max_pts:   # a random subset of the visible Gaussians is as accurate and about 10x faster
                idx = idx[torch.randperm(len(idx), device=dev)[:max_pts]]
            Q, g = Q[idx], g[idx]
            img0 = self.new_kf_prob.to(dev).float()
            lr_t, lr_r = lr
            for n_it, sig in zip(iters, sigmas):
                img = _blur(img0, sig)
                trans = torch.zeros(3, device=dev, requires_grad=True); rot = torch.zeros(3, device=dev, requires_grad=True)
                opt = torch.optim.Adam([{"params": [rot], "lr": lr_r}, {"params": [trans], "lr": lr_t}])
                for _ in range(n_it):
                    opt.zero_grad()
                    T = SE3_exp(torch.cat([trans, rot])) @ W2C
                    X = Q @ T[:3, :3].T + T[:3, 3]
                    zc = X[:, 2].clamp(min=1e-3)
                    u = X[:, 0] * self.fx / zc + self.cx; v = X[:, 1] * self.fy / zc + self.cy
                    inside = ((u > 0) & (u < self.W) & (v > 0) & (v < self.H) & (X[:, 2] > 0.1)).float()
                    grid = torch.stack([2 * (u + 0.5) / self.W - 1, 2 * (v + 0.5) / self.H - 1], -1).view(1, 1, -1, 2)
                    s = F.grid_sample(img[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T
                    h = 1 - (s.clamp(min=1e-6) * g.clamp(min=1e-6)).sqrt().sum(1)
                    loss = (h * inside).sum() / inside.sum().clamp(min=1)
                    loss.backward(); opt.step()
                with torch.no_grad():
                    W2C = SE3_exp(torch.cat([trans, rot])) @ W2C
                lr_t, lr_r = lr_t / 3, lr_r / 3
            return torch.linalg.inv(W2C.detach().double()).cpu().numpy()

    def calculate_loop_constraints(self):
        
        reg = pygicp.FastGICP()
        reg.set_max_correspondence_distance(0.3)
        reg.set_max_knn_distance(9999.0)
        reg.set_num_threads(16)
        reg.set_edge_weight(-1.0)   # deactivate edge matching
        reg.set_sparse_weight(0.0)
        
        if len(self.loop_candidates) == 0:
            return
        
        reg.set_input_source(self.new_kf_pc)
        num_trackable_points = self.new_kf_pc.shape[0]
        input_filter = np.arange(1, num_trackable_points + 1, dtype=np.int32)
        reg.set_source_filter(num_trackable_points, input_filter)
        pseudo_filter = np.zeros(self.new_kf_pc.shape[0], dtype=np.int32)
        reg.set_source_edge_invalid_mask(pseudo_filter)
        
        best_set = None
        best_score = -1
        
        for idx_in_tracking_kfs, kf_pose in self.loop_candidates:
            reg.set_max_correspondence_distance(self.loopclosing_global_correspondence_distance)
            reg.set_edge_weight(-1.0)   # deactivate edge matching
            reg.set_sparse_weight(0.0)
            reg.set_max_iteration(40)
            
            # submap: Gaussians created by the keyframes around the candidate
            mid_idx = self.tracking_kf_idxs[idx_in_tracking_kfs]
            crop_start_idx = max(0, mid_idx-self.submap_margin)
            crop_end_idx = mid_idx + self.submap_margin
            submap_filter = torch.logical_and(self.map_kf_idxs.squeeze(-1) > crop_start_idx, self.map_kf_idxs.squeeze(-1) < crop_end_idx)
            
            submap_points = self.map_points[submap_filter].numpy()
            submap_rots = self.map_rots[submap_filter].numpy()
            submap_scales = self.map_scales[submap_filter].numpy()
            
            # set submap as target
            reg.set_input_target(submap_points)
            reg.set_target_covariances_fromqs(submap_rots.flatten(), submap_scales.flatten())
            
            # match to the submap
            initial_pose = self.new_kf_pose
            if self.material_loop and self.map_prob is not None and self.new_kf_prob is not None:
                # material reprojection replaces the coarse G-ICP, whose wide correspondence radius can slide a
                # near-correct guess into a wrong, high-overlap solution. The fine G-ICP and the overlap check stay.
                result_T_coarse = self.material_coarse(submap_points, self.map_prob[submap_filter].numpy(), initial_pose)
                is_converged = result_T_coarse is not None
                if result_T_coarse is None:
                    result_T_coarse = np.asarray(initial_pose, dtype=np.float64)
            else:
                result_T_coarse = reg.align(initial_pose)
                is_converged = reg.is_converged()
            if not is_converged:
                continue
            
            reg.set_max_correspondence_distance(self.loopclosing_local_correspondence_distance)
            reg.set_sparse_weight(0.0)
            reg.set_max_iteration(40)
            
            result_T_final = reg.align(result_T_coarse)
            
            _, distances_sq = reg.get_source_correspondence()
            overlap_ratio, rmse = self.get_projection_filtered_score(
                source_pc=self.new_kf_pc,
                target_pc=submap_points,
                pose_T_target_source=result_T_final,
                gicp_distances_sq=distances_sq
            )
            
            if overlap_ratio > 0.9 and overlap_ratio > best_score:
                best_score = overlap_ratio
                relative_pose = np.linalg.inv(kf_pose) @ result_T_final
                target_kf_idx = self.tracking_kf_idxs[idx_in_tracking_kfs]
                best_set = [target_kf_idx, self.new_kf_idx, relative_pose]
        
        if best_set is not None:
            self.collected_loops.append(best_set)
        
        del reg
        self.loop_candidates.clear()
    
    def pgo_update(self):
        PGM = PoseGraphManager(self.loop_constraint_noise)
        
        # check if new loop collected
        if self.num_updated_loops >= len(self.collected_loops):
            return False
        
        # tracking + mapping keyframes
        for i, kf_pose in enumerate(self.all_kf_poses):
            if i == 0:
                PGM.addPriorFactor(0, kf_pose)
            else:
                prev_kf_pose = self.all_kf_poses[i-1]
                relative_pose = np.linalg.inv(prev_kf_pose) @ kf_pose
                PGM.addOdometryFactor(i-1, i, relative_T=relative_pose, initial_T=kf_pose)
        
        # tracking keyframes
        for idx in range(len(self.tracking_kf_idxs)-1):
            kf_idx = self.tracking_kf_idxs[idx]
            kf_idx_next = self.tracking_kf_idxs[idx+1]
            
            pose = self.all_kf_poses[kf_idx]
            pose_next = self.all_kf_poses[kf_idx_next]
            
            relative_pose = np.linalg.inv(pose) @ pose_next
            PGM.addOdometryFactor_re(kf_idx, kf_idx_next, relative_T=relative_pose)
        
        # loop constraints
        for target_idx, source_idx, relative_pose in self.collected_loops:
            PGM.addLoopFactor(target_idx, source_idx, relative_T=relative_pose)
        
        PGM.optimizePoseGraph()
        
        optimized_poses = PGM.getValues(len(self.all_kf_poses))
        
        self.kf_poses_before_pgo = []
        self.kf_poses_after_pgo = []
        for i, kf_pose in enumerate(self.all_kf_poses):
            self.kf_poses_before_pgo.append(kf_pose)
            self.kf_poses_after_pgo.append(optimized_poses[i])
        
        self.num_updated_loops = len(self.collected_loops)

        return True