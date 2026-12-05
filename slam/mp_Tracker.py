"""Tracking process: G-ICP of every frame against the map Gaussians, keyframe selection and hand-over to the mapper."""
import copy
import os
import sys
import time

import cv2
import numpy as np
import open3d as o3d
import pygicp
import rerun as rr
import torch
from scipy.spatial.transform import Rotation
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))
from arguments import SLAMParameters
from utils.traj_utils import TrajManager

class Tracker(SLAMParameters):
    def __init__(self, slam):
        super().__init__()
        self.dataset_path = slam.dataset_path
        self.output_path = slam.output_path
        os.makedirs(self.output_path, exist_ok=True)
        self.keyframe_th = slam.keyframe_th
        self.knn_max_distance = slam.knn_max_distance
        self.overlapped_th = slam.overlapped_th
        self.overlapped_th2 = slam.overlapped_th2
        self.downsample_rate = slam.downsample_rate
        self.rerun_viewer = slam.rerun_viewer
        self.iter_shared = slam.iter_shared
        self.given_poses = slam.given_poses
        
        self.camera_parameters = slam.camera_parameters
        self.W = slam.W
        self.H = slam.H
        self.fx = slam.fx
        self.fy = slam.fy
        self.cx = slam.cx
        self.cy = slam.cy
        self.depth_scale = slam.depth_scale
        self.depth_trunc = slam.depth_trunc
        self.cam_intrinsic = np.array([[self.fx, 0., self.cx],
                                       [0., self.fy, self.cy],
                                       [0.,0.,1.]])
        
        self.k1 = float(self.camera_parameters[9])
        self.k2 = float(self.camera_parameters[10])
        self.p1 = float(self.camera_parameters[11])
        self.p2 = float(self.camera_parameters[12])
        self.k3 = float(self.camera_parameters[13])
        
        self.dist_coeffs = np.array(
            [
                self.k1,
                self.k2,
                self.p1,
                self.p2,
                self.k3,
            ]
        )
        
        self.map1x, self.map1y = cv2.initUndistortRectifyMap(
            self.cam_intrinsic,
            self.dist_coeffs,
            np.eye(3),
            self.cam_intrinsic,
            (self.W, self.H),
            cv2.CV_32FC1,
        )
        
        self.system_fps_limit = slam.system_fps_limit
        self.keyframe_freq = slam.keyframe_freq
        self.max_correspondence_distance = slam.max_correspondence_distance
        self.reg = pygicp.FastGICP()
        
        self.edge_weight = slam.edge_weight
        self.sparse_weight = slam.sparse_weight
        self.edge_targets = slam.edge_targets
        self.source_cov_norm = slam.source_cov_norm
        
        # Camera poses
        self.trajmanager = TrajManager(self.camera_parameters[8], self.dataset_path)
        self.poses = [self.trajmanager.gt_poses[0]]
        self.iteration_images = 0
        self.from_last_tracking_keyframe = 0
        
        self.downsample_idxs, self.x_pre, self.y_pre, self.downsample_idxs_sparse, self.x_pre_sparse, self.y_pre_sparse = self.set_downsample_filter_multires(self.downsample_rate)

        self.border_size = 40

        # Shared with the mapper
        self.shared_cam = slam.shared_cam
        self.shared_new_gaussians = slam.shared_new_gaussians
        self.shared_target_gaussians = slam.shared_target_gaussians
        self.end_of_dataset = slam.end_of_dataset
        self.is_tracking_keyframe_shared = slam.is_tracking_keyframe_shared
        self.is_mapping_keyframe_shared = slam.is_mapping_keyframe_shared
        self.target_gaussians_ready = slam.target_gaussians_ready
        self.final_pose = slam.final_pose
        self.refined_pose_shared = slam.refined_pose_shared
    
    def run(self):
        from utils.general_utils import register_stack_dump
        register_stack_dump('tracker')   # kill -USR1 <pid>: dump all thread stacks
        self.tracking()
    
    def tracking(self):
        torch.zeros((1,1)).float().cuda()   # initialise CUDA in this process
        
        if self.rerun_viewer:
            rr.init("3dgsviewer")
            rr.connect()
        
        self.rgb_images, self.depth_images = self.get_images()
        self.num_images = len(self.rgb_images)
        self.reg.set_max_correspondence_distance(self.max_correspondence_distance)
        self.reg.set_max_knn_distance(self.knn_max_distance)
        self.reg.set_num_threads(16)
        self.reg.set_edge_weight(self.edge_weight)
        self.reg.set_sparse_weight(self.sparse_weight)
        self.reg.set_source_cov_mid(self.source_cov_norm == "mid")
        if self.trajmanager.which_dataset == "tum":
            self.reg.set_min_iteration(20)

        if_mapping_keyframe = False

        self.total_start_time = time.time()
        # keyframe cost on the tracker side (System FPS drops below the limit when these exceed the slack)
        kf_time = {'dino': 0.0, 'wait_tracking': 0.0, 'wait_mapping': 0.0, 'n_tracking': 0, 'n_mapping': 0, 'idle': 0.0}
        pbar = tqdm(total=self.num_images)

        for ii in range(self.num_images):
            self.iter_shared[0] = ii
            
            current_image = self.rgb_images.pop(0)
            depth_image = self.depth_images.pop(0)
        
            current_image = cv2.cvtColor(current_image, cv2.COLOR_RGB2BGR)
                
            # Make pointcloud
            points, colors, z_values, trackable_filter, zero_filter, invalid_filter, points_sparse = self.downsample_and_make_pointcloud2(depth_image, current_image)
            
            # GICP
            if self.iteration_images == 0:
                current_c2w = self.poses[-1]
                
                if self.rerun_viewer:
                    rr.set_time_seconds("log_time", time.time() - self.total_start_time)
                    rr.log(
                        "cam/current",
                        rr.Transform3D(translation=self.poses[-1][:3,3],
                                    rotation=rr.Quaternion(xyzw=(Rotation.from_matrix(self.poses[-1][:3,:3])).as_quat()))
                    )
                    rr.log(
                        "cam/current",
                        rr.Pinhole(
                            resolution=[self.W, self.H],
                            image_from_camera=self.cam_intrinsic,
                            camera_xyz=rr.ViewCoordinates.RDF,
                        )
                    )
                    
                # Update Camera pose #
                T = current_c2w[:3,3]
                R = current_c2w[:3,:3]
                
                # transform current points
                points = (R @ points.T).T + T
                # Set initial pointcloud to target points
                self.reg.set_input_target(points)
                
                num_trackable_points = trackable_filter.shape[0]
                input_filter = np.zeros(points.shape[0], dtype=np.int32)
                input_filter[(trackable_filter)] = [range(1, num_trackable_points+1)]
                
                self.reg.set_target_filter(num_trackable_points, input_filter)
                self.reg.set_target_edge_invalid_mask(invalid_filter)
                
                self.reg.calculate_target_covariance_with_filter()

                rots = self.reg.get_target_rotationsq()
                scales = self.reg.get_target_scales()
                rots = np.reshape(rots, (-1,4))
                scales = np.reshape(scales, (-1,3))
                
                edge_filter = self.reg.get_target_edge_mask()
                
                # Assign first gaussian to shared memory
                self.shared_new_gaussians.input_values(torch.tensor(points), torch.tensor(colors), 
                                                    torch.tensor(rots), torch.tensor(scales), 
                                                    torch.tensor(z_values), torch.tensor(trackable_filter),
                                                    torch.tensor(zero_filter), torch.tensor(edge_filter))
                
                # Add first keyframe
                depth_image = depth_image.astype(np.float32)/self.depth_scale
                self.shared_cam.setup_cam(R, T, current_image, depth_image)
                self.shared_cam.cam_idx[0] = self.iteration_images
                
                self.is_tracking_keyframe_shared[0] = 1
                
            else:
                self.reg.set_input_source(points)
                self.reg.set_input_source_sparse(points_sparse)
                num_trackable_points = trackable_filter.shape[0]
                input_filter = np.zeros(points.shape[0], dtype=np.int32)
                input_filter[(trackable_filter)] = [range(1, num_trackable_points+1)]
                self.reg.set_source_filter(num_trackable_points, input_filter)
                self.reg.set_source_edge_invalid_mask(invalid_filter)
                
                initial_pose = self.poses[-1]
                if self.given_poses:
                    initial_pose = np.array(self.trajmanager.gt_poses[ii], dtype=np.float64)

                current_c2w = self.reg.align(initial_pose)
                if self.given_poses:   # keep the external pose, G-ICP only provides the correspondences for the keyframe selection
                    current_c2w = np.array(self.trajmanager.gt_poses[ii], dtype=np.float64)
                self.poses.append(current_c2w)

                if self.rerun_viewer:
                    rr.set_time_seconds("log_time", time.time() - self.total_start_time)
                    rr.log(
                        "cam/current",
                        rr.Transform3D(translation=self.poses[-1][:3,3],
                                    rotation=rr.Quaternion(xyzw=(Rotation.from_matrix(self.poses[-1][:3,:3])).as_quat()))
                    )
                    rr.log(
                        "cam/current",
                        rr.Pinhole(
                            resolution=[self.W, self.H],
                            image_from_camera=self.cam_intrinsic,
                            camera_xyz=rr.ViewCoordinates.RDF,
                        )
                    )

                # Update Camera pose #
                T = current_c2w[:3,3]
                R = current_c2w[:3,:3]

                # transform current points
                points = (R @ points.T).T + T
                # Use only trackable points when tracking
                _, distances = self.reg.get_source_correspondence()   # distance of every source point to its associated map point
                
                # Keyframe selection #
                # Tracking keyframe
                len_corres = len(np.where(distances<self.overlapped_th)[0])
                
                if  (self.iteration_images >= self.num_images-1 \
                    or len_corres/distances.shape[0] < self.keyframe_th):
                    if_tracking_keyframe = True
                    self.from_last_tracking_keyframe = 0
                else:
                    if_tracking_keyframe = False
                    self.from_last_tracking_keyframe += 1
                
                # Mapping keyframe
                if (self.from_last_tracking_keyframe) % self.keyframe_freq == 0:
                    if_mapping_keyframe = True
                else:
                    if_mapping_keyframe = False
                
                # Gaussian processing and synchronization
                if if_tracking_keyframe:
                    # Synchronization wait
                    while self.is_tracking_keyframe_shared[0] or self.is_mapping_keyframe_shared[0]:
                        time.sleep(1e-15)
                    
                    rots = np.array(self.reg.get_source_rotationsq())
                    rots = np.reshape(rots, (-1,4))

                    R_d = Rotation.from_matrix(R)    # from camera R
                    R_d_q = R_d.as_quat()            # xyzw
                    rots = self.quaternion_multiply(R_d_q, rots)
                    
                    scales = np.array(self.reg.get_source_scales())
                    scales = np.reshape(scales, (-1,3))
                    
                    edge_filter = self.reg.get_source_edge_mask()
                    
                    # Erase overlapped points from current pointcloud before adding to map gaussian #
                    # Using filter
                    not_overlapped_indices_of_trackable_points = self.eliminate_overlapped2(distances, self.overlapped_th2)
                    trackable_filter = trackable_filter[not_overlapped_indices_of_trackable_points]
                    
                    # Add new gaussians
                    self.shared_new_gaussians.input_values(torch.tensor(points), torch.tensor(colors), 
                                                        torch.tensor(rots), torch.tensor(scales), 
                                                        torch.tensor(z_values), torch.tensor(trackable_filter),
                                                        torch.tensor(zero_filter), torch.tensor(edge_filter))

                    # Add new keyframe
                    depth_image = depth_image.astype(np.float32)/self.depth_scale
                    _t0 = time.time()
                    self.shared_cam.setup_cam(R, T, current_image, depth_image)   # includes DINOv3 extraction
                    self.shared_cam.cam_idx[0] = self.iteration_images
                    _t1 = time.time()
                    
                    self.is_tracking_keyframe_shared[0] = 1
                    
                    # wait for mapper process
                    while not self.target_gaussians_ready[0]:
                        time.sleep(1e-15)
                    kf_time['dino'] += _t1 - _t0; kf_time['wait_tracking'] += time.time() - _t1; kf_time['n_tracking'] += 1
                    
                    # Get new target gaussians
                    target_points, target_rots, target_scales, target_edge_mask = self.shared_target_gaussians.get_values_np()
                    self.reg.set_input_target(target_points)
                    if not self.edge_targets:
                        self.reg.set_target_covariances_fromqs(target_rots.flatten(), target_scales.flatten())
                    else:
                        target_edge_mask = target_edge_mask.astype(int)
                        self.reg.set_target_covariances_fromqs_additional(target_rots.flatten(), target_scales.flatten(), target_edge_mask.flatten())
                    
                    # get refined pose
                    refined_c2w = copy.deepcopy(self.refined_pose_shared)
                    self.poses[-1] = refined_c2w.numpy()
                    
                    self.target_gaussians_ready[0] = 0
                    
                    del target_points, target_rots, target_scales

                elif if_mapping_keyframe:
                    # Synchronization wait
                    while self.is_tracking_keyframe_shared[0] or self.is_mapping_keyframe_shared[0]:
                        time.sleep(1e-15)
                    
                    rots = np.array(self.reg.get_source_rotationsq())
                    rots = np.reshape(rots, (-1,4))

                    R_d = Rotation.from_matrix(R)    # from camera R
                    R_d_q = R_d.as_quat()            # xyzw
                    rots = self.quaternion_multiply(R_d_q, rots)
                                        
                    scales = np.array(self.reg.get_source_scales())
                    scales = np.reshape(scales, (-1,3))
                    
                    edge_filter = self.reg.get_source_edge_mask()

                    self.shared_new_gaussians.input_values(torch.tensor(points), torch.tensor(colors), 
                                                        torch.tensor(rots), torch.tensor(scales), 
                                                        torch.tensor(z_values), torch.tensor(trackable_filter),
                                                        torch.tensor(zero_filter), torch.tensor(edge_filter))
                    
                    # Add new keyframe
                    depth_image = depth_image.astype(np.float32)/self.depth_scale
                    _t0 = time.time()
                    self.shared_cam.setup_cam(R, T, current_image, depth_image)   # includes DINOv3 extraction
                    self.shared_cam.cam_idx[0] = self.iteration_images
                    _t1 = time.time()
                    
                    self.is_mapping_keyframe_shared[0] = 1
                    
                    while self.is_mapping_keyframe_shared[0]:
                        time.sleep(1e-15)
                    kf_time['dino'] += _t1 - _t0; kf_time['wait_mapping'] += time.time() - _t1; kf_time['n_mapping'] += 1
                        
                    # get refined pose
                    refined_c2w = copy.deepcopy(self.refined_pose_shared)
                    self.poses[-1] = refined_c2w.numpy()
                    
            pbar.update(1)
            
            # FPS limit
            _t0 = time.time()
            while 1/((time.time() - self.total_start_time)/(self.iteration_images+1)) > self.system_fps_limit:
                time.sleep(1e-15)
            kf_time['idle'] += time.time() - _t0
            
            self.iteration_images += 1
        
        # Tracking end
        pbar.close()
        self.final_pose[:,:,:] = torch.tensor(self.poses).float()
        self.end_of_dataset[0] = 1
        
        system_fps = 1/((time.time()-self.total_start_time)/self.num_images)
        print(f"System FPS: {system_fps:.2f}")
        print(f"Tracker time: {time.time() - self.total_start_time:.1f} s, idle (FPS limit) {kf_time['idle']:.1f} s, "
              f"DINOv3 at keyframes {kf_time['dino']:.1f} s, waiting for mapper {kf_time['wait_tracking']:.1f} s "
              f"({kf_time['n_tracking']} tracking kf) + {kf_time['wait_mapping']:.1f} s ({kf_time['n_mapping']} mapping kf)")
        with open(os.path.join(self.output_path, "system_fps.txt"), "w") as f:   # the mapper copies it into metrics.txt
            f.write(f"{system_fps:.4f}\n")

    def get_images(self):
        rgb_images = []
        depth_images = []
        if self.trajmanager.which_dataset == "replica" or self.trajmanager.which_dataset == "custom":
            image_files = os.listdir(os.path.join(self.dataset_path, "images"))
            image_files = sorted(image_files.copy())
            # custom: images/*.png and depth/, replica: images/*.jpg and depth_images/
            img_ext = ".png" if self.trajmanager.which_dataset == "custom" else ".jpg"
            depth_folder = "depth" if self.trajmanager.which_dataset == "custom" else "depth_images"
            for key in tqdm(image_files):
                image_name = key.split(".")[0]
                depth_image_name = f"depth{image_name[5:]}"
                rgb_image = cv2.imread(f"{self.dataset_path}/images/{image_name}{img_ext}")

                rgb_image = cv2.remap(rgb_image, self.map1x, self.map1y, cv2.INTER_LINEAR)
                depth_image = np.array(o3d.io.read_image(f"{self.dataset_path}/{depth_folder}/{depth_image_name}.png"))
                
                rgb_images.append(rgb_image)
                depth_images.append(depth_image)
            return rgb_images, depth_images
        elif self.trajmanager.which_dataset == "tum":
            for i in tqdm(range(len(self.trajmanager.color_paths))):
                rgb_image = cv2.imread(self.trajmanager.color_paths[i])
                
                rgb_image = cv2.remap(rgb_image, self.map1x, self.map1y, cv2.INTER_LINEAR)
                depth_image = np.array(o3d.io.read_image(self.trajmanager.depth_paths[i]))
                
                rgb_images.append(rgb_image)
                depth_images.append(depth_image)
            return rgb_images, depth_images
        elif self.trajmanager.which_dataset == "scannet":
            color_folder = os.path.join(self.dataset_path, "color")
            depth_folder = os.path.join(self.dataset_path, "depth")
            
            # Get sorted file lists by numerical order
            color_files = sorted([f for f in os.listdir(color_folder) if f.endswith('.jpg')], 
                                key=lambda x: int(os.path.splitext(x)[0]))
            depth_files = sorted([f for f in os.listdir(depth_folder) if f.endswith('.png')], 
                                key=lambda x: int(os.path.splitext(x)[0]))
            
            for i in tqdm(range(min(len(color_files), len(depth_files)))):
                color_file = color_files[i]
                depth_file = depth_files[i]
                
                rgb_image = cv2.imread(os.path.join(color_folder, color_file))
                depth_image = np.array(o3d.io.read_image(os.path.join(depth_folder, depth_file))).astype(np.float32)
                
                # The RGB image is resized to the resolution of the depth image
                depth_h, depth_w = depth_image.shape
                rgb_image = cv2.resize(rgb_image, (depth_w, depth_h))
                
                rgb_image = cv2.remap(rgb_image, self.map1x, self.map1y, cv2.INTER_LINEAR)
                
                rgb_images.append(rgb_image)
                depth_images.append(depth_image)
            return rgb_images, depth_images

    def quaternion_multiply(self, q1, Q2):
        # q1*Q2
        x0, y0, z0, w0 = q1
        
        return np.array([w0*Q2[:,0] + x0*Q2[:,3] + y0*Q2[:,2] - z0*Q2[:,1],
                        w0*Q2[:,1] + y0*Q2[:,3] + z0*Q2[:,0] - x0*Q2[:,2],
                        w0*Q2[:,2] + z0*Q2[:,3] + x0*Q2[:,1] - y0*Q2[:,0],
                        w0*Q2[:,3] - x0*Q2[:,0] - y0*Q2[:,1] - z0*Q2[:,2]]).T

    def set_downsample_filter_multires( self, downsample_scale):
        # Get sampling idxs
        sample_interval = downsample_scale
        sample_interval_sparse = downsample_scale*2
        
        h_val = sample_interval * torch.arange(0,int(self.H/sample_interval)+1)
        h_val = h_val-1
        h_val[0] = 0
        h_val = h_val*self.W
        a, b = torch.meshgrid(h_val, torch.arange(0,self.W,sample_interval))
        # For tensor indexing, we need tuple
        pick_idxs = ((a+b).flatten(),)
        # Get u, v values
        v, u = torch.meshgrid(torch.arange(0,self.H), torch.arange(0,self.W))
        u = u.flatten()[pick_idxs]
        v = v.flatten()[pick_idxs]
        
        self.u_downsampled = u
        self.v_downsampled = v
        
        # Pixel rays (x/z, y/z)
        x_pre = (u-self.cx)/self.fx
        y_pre = (v-self.cy)/self.fy
        
        # sparse
        h_val_sparse = sample_interval_sparse * torch.arange(0,int(self.H/sample_interval_sparse)+1)
        h_val_sparse = h_val_sparse-1
        h_val_sparse[0] = 0
        h_val_sparse = h_val_sparse*self.W
        a_sparse, b_sparse = torch.meshgrid(h_val_sparse, torch.arange(0,self.W,sample_interval_sparse))
        # For tensor indexing, we need tuple
        pick_idxs_sparse = ((a_sparse+b_sparse).flatten(),)
        # Get u, v values
        v_sparse, u_sparse = torch.meshgrid(torch.arange(0,self.H), torch.arange(0,self.W))
        u_sparse = u_sparse.flatten()[pick_idxs_sparse]
        v_sparse = v_sparse.flatten()[pick_idxs_sparse]
        
        x_pre_sparse = (u_sparse-self.cx)/self.fx
        y_pre_sparse = (v_sparse-self.cy)/self.fy
        
        return pick_idxs, x_pre, y_pre, pick_idxs_sparse, x_pre_sparse, y_pre_sparse

    def downsample_and_make_pointcloud2(self, depth_img, rgb_img):
        colors = torch.from_numpy(rgb_img).reshape(-1,3).float()[self.downsample_idxs]/255  # RGB

        raw_z_values = torch.from_numpy(depth_img.astype(np.float32)).flatten()
        z_values = raw_z_values[self.downsample_idxs]/self.depth_scale
        zero_filter = torch.where(z_values!=0)
        filter = torch.where(z_values[zero_filter]<=self.depth_trunc)
        # Trackable gaussians (will be used in tracking)
        z_values = z_values[zero_filter]
        x = self.x_pre[zero_filter] * z_values
        y = self.y_pre[zero_filter] * z_values
        points = torch.stack([x,y,z_values], dim=-1)
        colors = colors[zero_filter]
        
        min_intensity_threshold = 0.15
        max_intensity_threshold = 0.85
        
        weights = torch.tensor([0.299, 0.587, 0.114], device=colors.device, dtype=colors.dtype)
        intensity = torch.matmul(colors, weights)
        
        u_unsafe = (self.u_downsampled < self.border_size) | (self.u_downsampled > self.W - self.border_size)
        v_unsafe = (self.v_downsampled < self.border_size) | (self.v_downsampled > self.H - self.border_size)
        
        image_border_mask = u_unsafe | v_unsafe
        image_border_mask = image_border_mask[zero_filter]
        noisy_region = z_values > 2.0
        intensity_mask = (intensity > max_intensity_threshold) | (intensity < min_intensity_threshold)
        invalid_mask = image_border_mask | noisy_region | intensity_mask
        
        # low resolution
        z_values_sparse = raw_z_values[self.downsample_idxs_sparse]/self.depth_scale
        zero_filter_sparse = z_values_sparse!=0
        z_filter_sparse = z_values_sparse<=self.depth_trunc
        filter_sparse = zero_filter_sparse & z_filter_sparse
        z_values_sparse = z_values_sparse[filter_sparse]
        x_sparse = self.x_pre_sparse[filter_sparse] * z_values_sparse
        y_sparse = self.y_pre_sparse[filter_sparse] * z_values_sparse
        points_sparse = torch.stack([x_sparse,y_sparse,z_values_sparse], dim=-1)
        
        return points.numpy(), colors.numpy(), z_values.numpy(), filter[0].numpy(), zero_filter[0].numpy(), invalid_mask.numpy().astype(int), points_sparse.numpy()
    
    def eliminate_overlapped2(self, distances, threshold):
        new_p_indices = np.where(distances>threshold)
        
        return new_p_indices
        