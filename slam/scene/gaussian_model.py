#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from utils.general_utils import strip_symmetric, build_scaling_rotation


class GaussianModel(nn.Module):

    def build_covariance_from_scaling_rotation(self, scaling, scaling_modifier, rotation):
        L = build_scaling_rotation(scaling_modifier * scaling, rotation)
        actual_covariance = L @ L.transpose(1, 2)
        symm = strip_symmetric(actual_covariance)
        return symm

    def setup_functions(self):
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = self.build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree : int, semantic_feature_size = 512):
        super().__init__()
        
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        
        self.keyframe_idx = torch.empty(0)     # index of the keyframe that created each Gaussian
        self.trackable_mask = torch.empty(0)   # Gaussians used as G-ICP targets
        self.edge_mask = torch.empty(0)        # Gaussians created at depth edges
        
        self.optimizer = None
        self.spatial_lr_scale = 0
        self.semantic_feature_size = semantic_feature_size  
        self.setup_functions()
        self._semantic_feature = torch.empty(0) 

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_semantic_feature(self):
        return self._semantic_feature 
    

    def create_from_pcd2_tensor(self, points, colors, rots_, scales_, z_vals_, trackable_idxs, semantic_feature, edge_mask):
        # Create the initial Gaussian map, with the rotations and scales from G-ICP
        fused_point_cloud = points
        fused_color = RGB2SH(colors)
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        if semantic_feature == None:
            semantic_feature = torch.zeros(fused_point_cloud.shape[0], self.semantic_feature_size).float().cuda()   # the point features start at zero
        
        # scales shrink with the depth of the point
        z_vals = torch.clamp_min((z_vals_**1.5)*2., 1.).unsqueeze(-1).repeat(1,3)
        scales_withz = scales_ / z_vals
        scales = torch.log(scales_withz)
        rots = rots_
        
        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
    
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        
        self.trackable_mask = torch.zeros((self.get_xyz.shape[0]), dtype=torch.bool, device="cuda")
        self.trackable_mask[(trackable_idxs)] = 1
        
        self.edge_mask = torch.tensor(edge_mask, dtype=torch.bool, device="cuda")
        
        self.keyframe_idx = torch.zeros((self.get_xyz.shape[0],1), dtype=torch.int32, device="cuda")
        self._semantic_feature = nn.Parameter(semantic_feature.unsqueeze(1).contiguous().requires_grad_(True))
        
        torch.cuda.empty_cache()
    
    def add_from_pcd2_tensor(self, points, colors, rots_, scales_, z_vals_, trackable_idxs, semantic_feature, keyframe_idx, edge_mask):
        # Add new Gaussians to the map, with the rotations and scales from G-ICP
        fused_point_cloud = points
        fused_color = RGB2SH(colors)
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0
        
        if semantic_feature == None:
            semantic_feature = torch.zeros(fused_point_cloud.shape[0], self.semantic_feature_size).float().cuda()   # the point features start at zero
        
        z_vals = torch.clamp_min((z_vals_**1.5)*2., 1.).unsqueeze(-1).repeat(1,3)
        scales_withz = scales_ / z_vals
        scales = torch.log(scales_withz)
        rots = rots_

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
        self.new_xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self.new_features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self.new_features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self.new_scaling = nn.Parameter(scales.requires_grad_(True))
        self.new_rotation = nn.Parameter(rots.requires_grad_(True))
        self.new_opacities = nn.Parameter(opacities.requires_grad_(True))
        self.new_semantic_feature = nn.Parameter(semantic_feature.unsqueeze(1).contiguous().requires_grad_(True))

        self.new_trackable_mask = torch.zeros((self.new_xyz.shape[0]), dtype=torch.bool, device="cuda")
        if len(trackable_idxs) != 0:
            self.new_trackable_mask[(trackable_idxs)] = 1
        
        self.new_edge_mask = torch.tensor(edge_mask, dtype=torch.bool, device="cuda")
        
        self.densification_postfix(self.new_xyz, self.new_features_dc, 
                                   self.new_features_rest, self.new_opacities,
                                   self.new_scaling, self.new_rotation, self.new_trackable_mask, self.new_semantic_feature, self.new_edge_mask)
        new_keyframe_idx = torch.ones((self.new_xyz.shape[0], self.keyframe_idx.shape[1]), device="cuda", dtype=torch.int32) * keyframe_idx
        self.keyframe_idx = torch.concat([  self.keyframe_idx,
                                            new_keyframe_idx], dim=0)
        
        torch.cuda.empty_cache()


    def get_trackable_gaussians_tensor(self, opacity_th, trackable_kf_idx):
        with torch.no_grad():
            opacity_filter = self.get_opacity > opacity_th
            idx_filter = self.keyframe_idx > trackable_kf_idx
            target_idxs = torch.logical_and(torch.logical_and(self.trackable_mask, idx_filter.squeeze(-1)), opacity_filter.squeeze(-1))
            
            target_points = self.get_xyz[target_idxs]
            target_rots = self.get_rotation[target_idxs]
            target_scales = self.get_scaling[target_idxs]
            target_kf_idxs = self.keyframe_idx[target_idxs]
            
            edge_filter = self.edge_mask[target_idxs] == 1
            
            return target_points.cpu(), target_rots.cpu(), target_scales.cpu(), target_kf_idxs.cpu(), edge_filter.cpu()

    def apply_rotation_to_quaternions(self, selected_quat, transform_R):
        """
        selected_quat: [N,4] (w,x,y,z)
        transform_R: [3,3]
        """
        # R -> quaternion conversion
        def rot_to_quat(R):
            tr = R.trace()
            if tr > 0:
                S = torch.sqrt(tr + 1.0) * 2
                qw = 0.25 * S
                qx = (R[2,1] - R[1,2]) / S
                qy = (R[0,2] - R[2,0]) / S
                qz = (R[1,0] - R[0,1]) / S
            else:
                if (R[0,0] > R[1,1]) and (R[0,0] > R[2,2]):
                    S = torch.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2
                    qw = (R[2,1] - R[1,2]) / S
                    qx = 0.25 * S
                    qy = (R[0,1] + R[1,0]) / S
                    qz = (R[0,2] + R[2,0]) / S
                elif R[1,1] > R[2,2]:
                    S = torch.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2
                    qw = (R[0,2] - R[2,0]) / S
                    qx = (R[0,1] + R[1,0]) / S
                    qy = 0.25 * S
                    qz = (R[1,2] + R[2,1]) / S
                else:
                    S = torch.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2
                    qw = (R[1,0] - R[0,1]) / S
                    qx = (R[0,2] + R[2,0]) / S
                    qy = (R[1,2] + R[2,1]) / S
                    qz = 0.25 * S
            return torch.tensor([qw,qx,qy,qz], device=R.device, dtype=R.dtype)

        qR = rot_to_quat(transform_R)  # [4]

        # quaternion product qR * Q, with qR: [4] and selected_quat: [N,4]
        w1, x1, y1, z1 = qR
        w2, x2, y2, z2 = selected_quat.T

        new_q = torch.stack([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ], dim=1)

        # normalize to unit quaternion
        new_q = new_q / new_q.norm(dim=1, keepdim=True)

        return new_q

    def transform_gaussians(self, kf_idx, transform):
        select_filter = self.keyframe_idx == kf_idx
        select_filter = select_filter.squeeze(-1)
        
        all_xyz = self._xyz.clone()  # [N,3]
        selected_xyz = all_xyz[select_filter]
        
        all_quats = self.get_rotation.clone()
        selected_quats = all_quats[select_filter]

        transform = torch.tensor(transform, dtype=selected_xyz.dtype).cuda()
        transform_R = transform[:3,:3]
        transform_t = transform[:3,3]

        transformed_xyz = (transform_R @ selected_xyz.T).T + transform_t.unsqueeze(0)

        transformed_quats = self.apply_rotation_to_quaternions(selected_quats, transform_R)

        all_xyz[select_filter] = transformed_xyz
        optimizable_tensors_xyz = self.replace_tensor_to_optimizer(all_xyz, "xyz")

        all_quats[select_filter] = transformed_quats
        optimizable_tensors_quats = self.replace_tensor_to_optimizer(all_quats, "rotation")

        self._xyz = optimizable_tensors_xyz["xyz"]
        self._rotation = optimizable_tensors_quats["rotation"]

    def get_gaussians_tensor(self):
        """All Gaussians of the map (CPU copies): points, rots, scales, trackable_mask, kf_idxs"""
        with torch.no_grad():
            target_idxs = self.trackable_mask
            
            target_points = self.get_xyz
            target_rots = self.get_rotation
            target_scales = self.get_scaling
            
            return target_points.cpu(), target_rots.cpu(), target_scales.cpu(), target_idxs.cpu(), self.keyframe_idx.cpu()

    def training_setup(self, training_args):
        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._semantic_feature], 'lr':training_args.semantic_feature_lr, "name": "semantic_feature"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        for i in range(self._semantic_feature.shape[1]*self._semantic_feature.shape[2]):  
            l.append('semantic_{}'.format(i))
        return l

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        if getattr(self, 'prune_callback', None) is not None:   # per-Gaussian statistics kept elsewhere follow the same mask
            self.prune_callback(valid_points_mask)
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._semantic_feature = optimizable_tensors["semantic_feature"]

        self.trackable_mask = self.trackable_mask[valid_points_mask]
        self.edge_mask = self.edge_mask[valid_points_mask]
        
        try:
            self.keyframe_idx = self.keyframe_idx[valid_points_mask]
        except Exception:
            pass


    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_trackable_mask, new_semantic_feature, new_edge_mask):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation,
        "semantic_feature": new_semantic_feature}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._semantic_feature = optimizable_tensors["semantic_feature"] 

        self.trackable_mask = torch.concat([self.trackable_mask, new_trackable_mask], dim=0)
        self.edge_mask = torch.concat([self.edge_mask, new_edge_mask], dim=0)

    def prune_large_and_transparent(self, min_opacity, extent):
        """Geometric pruning: low opacity or abnormally large scaling."""
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        
        if extent != None:
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(prune_mask, big_points_ws)
        self.prune_points(prune_mask)


    def prune_large_transparent_and_lang(self, min_opacity, extent, dist_threshold, sim_threshold, max_sample_size=18000, sample_ratio=0.60, k_nearest=180):
        """
        GPU-only pruning:
        1) Low opacity
        2) Abnormally large scaling
        3) Redundant meaning (nearby + high semantic similarity), vectorized
        """
        import torch.nn.functional as F

        eps = 1e-8

        # ------------ Basic tensors (stay on GPU) -----------
        xyz      = self.get_xyz.detach()               # (N, 3)
        opacity  = self.get_opacity.detach().squeeze() # (N,)
        scaling  = self.get_scaling.detach()           # (N, d_scale)
        device   = xyz.device
        N        = xyz.shape[0]

        # 1) transparent / large masks  (O(N))
        transparent_mask = (opacity < min_opacity)
        if extent is not None:
            large_mask = scaling.max(dim=1).values > (0.1 * extent)
        else:
            large_mask = torch.zeros_like(transparent_mask, dtype=torch.bool)

        # ------------ Sampling ----------------
        if N <= max_sample_size:
            sample_size = N
        else:
            sample_size = min(max_sample_size, int(N * sample_ratio))

        sample_indices = torch.randperm(N, device=device)[:sample_size]
        sample_xyz     = xyz[sample_indices]  # (S, 3)

        # ------------ Semantic features -------
        sem = self._semantic_feature.detach()  # (N, D) or (N,1,D)/(N,D,1)
        if sem.ndim == 3:
            if sem.shape[1] == 1:
                sem = sem.squeeze(1)
            elif sem.shape[2] == 1:
                sem = sem.squeeze(2)
            else:
                sem = sem.reshape(sem.shape[0], -1)
        sample_sem = sem[sample_indices]                     # (S, D)
        sample_sem = F.normalize(sample_sem, dim=1, eps=eps) # cosine norm

        # ------------ KNN (torch.cdist + topk) ----------------
        dist_mat = torch.cdist(sample_xyz, sample_xyz, p=2)          # (S, S)
        dists, nn_idx = torch.topk(dist_mat, k=k_nearest + 1, dim=1, largest=False)
        dists  = dists[:, 1:]     # (S, k), remove self
        nn_idx = nn_idx[:, 1:]    # (S, k)

        # ------------ Cosine similarities (vectorized) --------
        sims_full = sample_sem @ sample_sem.t()                       # (S, S)
        row_ids   = torch.arange(sample_size, device=device).unsqueeze(1).expand_as(nn_idx)
        sims      = sims_full[row_ids, nn_idx]                        # (S, k)

        redundant_mask_local = (dists < dist_threshold) & (sims > sim_threshold)  # (S, k)

        if redundant_mask_local.any():
            redundant_local  = nn_idx[redundant_mask_local]
            redundant_global = sample_indices[redundant_local].unique()
        else:
            redundant_global = torch.empty(0, dtype=torch.long, device=device)

        redundant_meaning_mask = torch.zeros(N, dtype=torch.bool, device=device)
        if redundant_global.numel() > 0:
            redundant_meaning_mask[redundant_global] = True

        # ------------ Combine & prune ----------
        prune_mask = transparent_mask | large_mask | redundant_meaning_mask
        self.prune_points(prune_mask)


    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        semantic_feature = self._semantic_feature.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy() 

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation, semantic_feature), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)
