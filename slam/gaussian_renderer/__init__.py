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
import math
from diff_gaussian_rasterization_32 import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel


def _rasterize(viewpoint_camera, pc, bg_color, scaling_modifier, fovx, fovy, width, height):
    """Rasterize the Gaussians of pc into a width x height image of the camera: colour, feature map, depth and alpha.
    The pose deltas of the camera (cam_rot_delta, cam_trans_delta) receive gradients."""
    # Zero tensor that makes pytorch return the gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    raster_settings = GaussianRasterizationSettings(
        image_height=height,
        image_width=width,
        tanfovx=math.tan(fovx * 0.5),
        tanfovy=math.tan(fovy * 0.5),
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        projmatrix_raw=viewpoint_camera.projection_matrix,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # the rasterizer computes the 3D covariances from scaling and rotation, and the colours from the SH coefficients
    rendered_image, feature_map, radii, depth_image, alpha_image = rasterizer(
        means3D = pc.get_xyz,
        means2D = screenspace_points,
        shs = pc.get_features,
        colors_precomp = None,
        semantic_feature = pc.get_semantic_feature,
        opacities = pc.get_opacity,
        scales = pc.get_scaling,
        rotations = pc.get_rotation,
        cov3D_precomp = None,
        theta=viewpoint_camera.cam_rot_delta,
        rho=viewpoint_camera.cam_trans_delta)

    return {"render": rendered_image,
            "render_depth": depth_image,
            "viewspace_points": screenspace_points,
            "semantic_feature": feature_map,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "alpha": alpha_image
            }


def render(viewpoint_camera, pc : GaussianModel, bg_color : torch.Tensor, scaling_modifier = 1.0):
    """Render the scene from a keyframe camera (scene.shared_objs.SharedCam). The background tensor (bg_color) must be on the GPU."""
    return _rasterize(viewpoint_camera, pc, bg_color, scaling_modifier, float(viewpoint_camera.FoVx[0]), float(viewpoint_camera.FoVy[0]),
                      int(viewpoint_camera.image_width[0]), int(viewpoint_camera.image_height[0]))
