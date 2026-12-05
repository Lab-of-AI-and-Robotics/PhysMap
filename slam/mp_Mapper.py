import os
import torch
import copy
import random
import sys
import cv2
import numpy as np
import time
import rerun as rr
import pickle
import glob
import json
# object-level physics query every N keyframes of the object mapping process during mapping (0: only at the end)
PHYS_QUERY_EVERY = int(os.environ.get('PHYS_QUERY_EVERY', 10))
PHYS_MEASURE = os.environ.get('PHYS_MEASURE', '')   # set to run the measurement propagation during mapping (utils/measurement.py)
sys.path.append(os.path.dirname(__file__))
from arguments import SLAMParameters
from utils.traj_utils import TrajManager
from utils.loss_utils import l1_loss, ssim
from scene import GaussianModel
from gaussian_renderer import render
from tqdm import tqdm
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
import torch.nn.functional as F
from utils.loop_closing import LoopManager   # runs inside the mapper process
from evo.core.trajectory import PoseTrajectory3D
from evo.core.metrics import APE, PoseRelation
from evo.core import sync
from scipy.spatial.transform import Rotation

class Mapper(SLAMParameters):
    def __init__(self, slam):   
        super().__init__()
        self.dataset_path = slam.dataset_path
        self.output_path = slam.output_path
        os.makedirs(self.output_path, exist_ok=True)
        self.keyframe_th = float(slam.keyframe_th)
        self.trackable_opacity_th = slam.trackable_opacity_th
        self.save_results = slam.save_results
        self.rerun_viewer = slam.rerun_viewer
        self.geo_only = getattr(slam, 'geo_only', False)            # geometry stage: no feature loss, decoder or feature evaluation
        self.loop_detector = getattr(slam, 'loop_detector', 'lang')  # 'lang' (codebook histograms) or 'geo' (projection overlap)
        self.max_mapping_keyframes = slam.max_mapping_keyframes
        self.post_training_iter = slam.post_training_iter
        self.dist_threshold = slam.dist_threshold
        self.sim_threshold = slam.sim_threshold
        self.max_sample_size = slam.max_sample_size
        self.sample_ratio = slam.sample_ratio
        self.k_nearest = slam.k_nearest
        self.prune_min_opacity = slam.prune_min_opacity
        self.lang_prune = getattr(slam, 'lang_prune', False)   # language-based redundancy pruning on top of the geometric pruning
        self.loopclosing_global_correspondence_distance = slam.loopclosing_global_correspondence_distance
        self.loopclosing_local_correspondence_distance = slam.loopclosing_local_correspondence_distance
        self.loop_constraint_noise = slam.loop_constraint_noise
        
        # Loop closing configuration from main SLAM system
        self.enable_loop_closing = getattr(slam, 'enable_loop_closing', False)
        if self.enable_loop_closing and self.loop_detector == 'geo':
            print("Loop Closing: ENABLED (Geometric, projection overlap)")
            self.histograms = None
            self.vocabulary = None
            self.vocabulary_gpu = None
        elif self.enable_loop_closing:
            print("Loop Closing: ENABLED (Language-based)")
            # Initialize histograms dictionary for loop closure
            self.histograms = {}

            # DINOv3 codebook (64 clusters x 1024) for the keyframe histograms used by language loop detection
            self.codebook_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved", "feature_codebook.pkl")
            self.vocabulary = None
            self.vocabulary_gpu = None  # Cache for GPU vocabulary
            self.num_clusters = 64
            self.load_codebook()
        else:
            print("Loop Closing: DISABLED")
            self.histograms = None
            self.vocabulary = None
            self.vocabulary_gpu = None

        self.iter_shared = slam.iter_shared
        self.semantic_feature_dim = slam.semantic_feature_dim
        self.point_feature_dim = slam.point_feature_dim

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
                                       [0.,0.,1]])

        # TSDF mesh mapping
        self.enable_tsdf = getattr(slam, 'enable_tsdf', False)
        self.tsdf_voxel_size = getattr(slam, 'tsdf_voxel_size', 0.02)
        self.tsdf_mesher = None
        self.tsdf_poses_stale = False  # set when loop closing corrects kf poses
        # Object mapping (GT masks or SAM 2, one TSDF volume per object)
        self.enable_instance_tsdf = getattr(slam, 'enable_instance_tsdf', False)
        self.physics_online = getattr(slam, 'physics_online', False) and self.enable_instance_tsdf
        self.physics_map = None
        self.instance_mask_dir = getattr(slam, 'instance_mask_dir', '')
        self.sam2_ckpt = getattr(slam, 'sam2_ckpt', '')
        self.object_mapper = None

        # Distortion coefficients for camera undistortion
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

        # Initialize undistortion maps
        self.map1x, self.map1y = cv2.initUndistortRectifyMap(
            self.cam_intrinsic,
            self.dist_coeffs,
            np.eye(3),
            self.cam_intrinsic,
            (self.W, self.H),
            cv2.CV_32FC1,
        )

        self.downsample_rate = slam.downsample_rate
        self.keyframe_freq = slam.keyframe_freq
        
        # Camera poses
        self.trajmanager = TrajManager(self.camera_parameters[8], self.dataset_path)
        self.poses = [self.trajmanager.gt_poses[0]]
        # Keyframes(added to map gaussians)
        self.keyframe_idxs = []
        self.last_t = time.time()
        self.iteration_images = 0
        self.end_trigger = False
        self.covisible_keyframes = []
        self.new_target_trigger = False
        self.start_trigger = False
        self.if_mapping_keyframe = False
        self.cam_t = []
        self.cam_R = []
        self.points_cat = []
        self.colors_cat = []
        self.rots_cat = []
        self.scales_cat = []
        self.trackable_mask = []
        self.from_last_tracking_keyframe = 0
        self.from_last_mapping_keyframe = 0
        self.scene_extent = 2.5
        self.opacity_threshold = 0.95
        
        if self.trajmanager.which_dataset == "replica":
            self.prune_th = 2.5
        else:
            self.prune_th = 10.0
        if getattr(slam, "prune_th_cli", -1.0) > 0:
            self.prune_th = slam.prune_th_cli
        
        
        
        self.downsample_idxs, self.x_pre, self.y_pre, self.downsample_idxs_sparse, self.x_pre_sparse, self.y_pre_sparse = self.set_downsample_filter_multires(self.downsample_rate)

        self.gaussians = GaussianModel(self.sh_degree, self.point_feature_dim)
        self.background = torch.zeros(3, dtype=torch.float32, device="cuda")   # black
        self.train_iter = 0
        self.mapping_cams = []
        self.mapping_losses = []
        self.new_keyframes = []

        # Initialize ATE metrics
        self.ate_rmse = None
        self.ate_mean = None
        self.ate_max = None
        self.ate_min = None
        self.ate_median = None
        self.ate_sse = None
        self.ate_std = None
        
        self.all_kf_poses = []      # c2w
        self.all_kf_poses_idxs = [] # for trajectory evaluation
        self.tracking_kf_idxs = []  # in the all_kf_poses list
        self.mapping_kf_idxs = []
        self.n_trackable_keyframes = slam.n_trackable_keyframes
        self.loop_closing_start = slam.loop_closing_start
        self.pose_lr_rate = slam.pose_lr_rate
        self.material_loop = getattr(slam, 'material_loop', False)   # loop registration: coarse stage by material reprojection
        self.material_map = None
        self._prune_cbs = []
        
        self.shared_cam = slam.shared_cam
        self.shared_new_gaussians = slam.shared_new_gaussians
        self.shared_target_gaussians = slam.shared_target_gaussians
        self.end_of_dataset = slam.end_of_dataset
        self.is_tracking_keyframe_shared = slam.is_tracking_keyframe_shared
        self.is_mapping_keyframe_shared = slam.is_mapping_keyframe_shared
        self.target_gaussians_ready = slam.target_gaussians_ready
        self.final_pose = slam.final_pose
        self.is_mapping_process_started = slam.is_mapping_process_started
        self.refined_pose_shared = slam.refined_pose_shared
        self.from_last_loop_closed = 100
        self.loop_time = {'detect': 0.0, 'verify': 0.0, 'pgo': 0.0, 'calls': 0, 'closed': 0}   # wall time spent inside the mapper loop
        self.kf_time = {'tracking': 0.0, 'mapping': 0.0, 'object_enqueue': 0.0}   # mapper time while the tracker waits on a keyframe
        
        # 32-D rendered feature -> 1024-D DINOv3 teacher dim, trained from scratch online (no encoder)
        self.cnn_decoder = slam.cnn_decoder
        
        # Initialize LoopManager only if loop closing is enabled
        if self.enable_loop_closing:
            self.loop_manager = LoopManager(self)
        else:
            self.loop_manager = None

    def run(self):
        import sys, traceback, faulthandler
        sys.stdout.reconfigure(line_buffering=True)
        faulthandler.enable(all_threads=True)       # fatal signals (segfault/abort) leave a stack in the log
        from utils.general_utils import register_stack_dump
        register_stack_dump('mapper')   # kill -USR1 <pid>: dump all thread stacks
        try:
            self.mapping()
        except BaseException as e:      # includes SystemExit / KeyboardInterrupt, which multiprocessing would swallow silently
            print(f"[MAPPER] mapping() ended with {type(e).__name__}: {e}\n" + traceback.format_exc(), flush=True)
            raise
    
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
        
        # Calculate xy values, not multiplied with z_values
        x_pre = (u-self.cx)/self.fx # * z_values
        y_pre = (v-self.cy)/self.fy # * z_values
        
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
        
        self.u_downsampled_sparse = u_sparse
        self.v_downsampled_sparse = v_sparse
        
        # Calculate xy values, not multiplied with z_values
        x_pre_sparse = (u_sparse-self.cx)/self.fx # * z_values
        y_pre_sparse = (v_sparse-self.cy)/self.fy # * z_values
        
        return pick_idxs, x_pre, y_pre, pick_idxs_sparse, x_pre_sparse, y_pre_sparse
    
    def load_codebook(self):
        """Load language codebook for histogram generation"""
        if not os.path.exists(self.codebook_path):
            print(f"Warning: Codebook file not found: {self.codebook_path}")
            print("   Loop closing will be disabled")
            self.enable_loop_closing = False
            return
        
        try:
            with open(self.codebook_path, 'rb') as f:
                codebook_data = pickle.load(f)
            
            self.vocabulary = codebook_data['vocabulary']
            self.num_clusters = codebook_data['num_clusters']
            
            print(f"Codebook loaded: {self.num_clusters} clusters x {self.vocabulary.shape[1]} dimensions")
        except Exception as e:
            print(f"Error loading codebook: {e}")
            self.vocabulary = None
            self.enable_loop_closing = False
    
    def assign_pixels_to_codebook(self, feature_tensor):
        """
        Assign each pixel to the most similar codebook entry using cosine similarity
        
        Args:
            feature_tensor: [C, H, W] torch tensor (on GPU)
        
        Returns:
            assignments: [H, W] numpy array (codebook indices)
        """
        if self.vocabulary is None:
            return None
        
        if feature_tensor.dtype == torch.float16:
            feature_tensor = feature_tensor.float()
        
        C, H, W = feature_tensor.shape
        pixels_gpu = feature_tensor.permute(1, 2, 0).reshape(-1, C)  # [H*W, C]
        
        if self.vocabulary_gpu is None:
            self.vocabulary_gpu = torch.from_numpy(self.vocabulary).float().cuda()  # [num_clusters, C]
        
        # cosine similarity to every codebook entry
        pixels_normalized = F.normalize(pixels_gpu, dim=1)
        vocab_normalized = F.normalize(self.vocabulary_gpu, dim=1)
        
        similarities = torch.mm(pixels_normalized, vocab_normalized.t())  # [H*W, 64]
        
        # Find most similar codebook (highest similarity)
        assignments = torch.argmax(similarities, dim=1)  # [H*W]
        assignments = assignments.reshape(H, W).cpu().numpy()
        
        return assignments
    
    def create_histogram(self, assignments):
        """
        Create histogram from assignments
        
        Args:
            assignments: [H, W] numpy array
        
        Returns:
            histogram: [64] numpy array (normalized)
        """
        if assignments is None:
            return None
            
        # Calculate histogram
        histogram, _ = np.histogram(assignments.flatten(), 
                                 bins=self.num_clusters, 
                                 range=(0, self.num_clusters))
        
        # Normalize (convert to probability)
        histogram = histogram.astype(np.float32)
        if histogram.sum() > 0:
            histogram = histogram / histogram.sum()
        
        return histogram
    
    def generate_and_store_histogram(self, kf_idx):
        """
        Generate histogram for current keyframe and store it
        
        Args:
            kf_idx: keyframe index
        """
        if not self.enable_loop_closing or self.vocabulary is None:
            return
            
        try:
            # Get semantic feature from current keyframe
            gt_semantic_feature = self.shared_cam.get_semantic_feature_cuda()
            if gt_semantic_feature is None:
                return
            
            # Assign pixels to codebook
            assignments = self.assign_pixels_to_codebook(gt_semantic_feature)
            if assignments is None:
                return
            
            # Create histogram
            histogram = self.create_histogram(assignments)
            if histogram is None:
                return
            
            # Store in dictionary
            self.histograms[kf_idx] = histogram
            
        except Exception as e:
            print(f"Error generating histogram for keyframe {kf_idx}: {e}")
    


    def tsdf_integrate(self, cam):
        """Fuse one keyframe into the TSDF volume (CPU, a few ms)."""
        if self.enable_tsdf:
            if self.tsdf_mesher is None:
                from utils.tsdf_utils import TSDFMesher
                self.tsdf_mesher = TSDFMesher(
                    self.H, self.W, self.fx, self.fy, self.cx, self.cy,
                    voxel_size=self.tsdf_voxel_size, depth_trunc=self.depth_trunc)
            self.tsdf_mesher.integrate(cam.original_image, cam.original_depth_image, cam.c2w)
        if self.enable_instance_tsdf:
            if self.object_mapper is None:
                # masks (SAM 2 or GT), object TSDF volumes, matching and the support graph run in one separate process
                from mp_ObjectMapper import ObjectMapper
                self.object_mapper = ObjectMapper(
                    H=self.H, W=self.W, fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy,
                    voxel_size=self.tsdf_voxel_size, depth_trunc=self.depth_trunc,
                    mask_source=('gt' if self.instance_mask_dir else 'sam2'),
                    gt_mask_dir=self.instance_mask_dir, sam2_ckpt=self.sam2_ckpt)
            if self.physics_online and self.physics_map is None:
                import collections
                from utils.physics_map import PhysicsMap
                self.physics_map = PhysicsMap(self.fx, self.fy, self.cx, self.cy, self.W, self.H)
                if PHYS_MEASURE:
                    from utils.measurement import MeasurementStore, SimulatedInteraction
                    self.measure = MeasurementStore(); self.interaction = SimulatedInteraction(self.measure)
                    print(f"[PHYS] measurement propagation on (simulated interaction, w {self.measure.w}, l {self.measure.lscale})")
                self.object_mapper.phys_ready = collections.deque()
                self.add_prune_callback(self.physics_map.on_prune)
                print(f"[PHYS] online physics map on (tau {self.physics_map.tau:.2f})")
            _t0 = time.time()
            self.object_mapper.enqueue(cam)
            if self.physics_map is not None and PHYS_QUERY_EVERY > 0 and self.object_mapper.n_seen % PHYS_QUERY_EVERY == 0:
                self.object_mapper.request_meta()   # the reply triggers the object-level query in physics_drain
            self.kf_time['object_enqueue'] += time.time() - _t0

    def add_prune_callback(self, cb):
        """Per-Gaussian side buffers (physics map, material probabilities) follow GaussianModel.prune_points."""
        self._prune_cbs.append(cb)
        self.gaussians.prune_callback = lambda valid: [f(valid) for f in self._prune_cbs]

    def material_ctx(self, cam):
        """Material probabilities of this keyframe for the loop registration (None when it is off or in the geometry stage)."""
        if not self.material_loop or self.geo_only:
            return None
        if self.material_map is None:
            from utils.material_map import MaterialMap
            self.material_map = MaterialMap(self.fx, self.fy, self.cx, self.cy, self.W, self.H)
            self.add_prune_callback(self.material_map.on_prune)
            print("[LOOP] per-Gaussian material probabilities on (coarse loop registration)", flush=True)
        _t0 = time.time()
        ctx = self.material_map.prepare(cam)
        self.kf_time['material_image'] = self.kf_time.get('material_image', 0.0) + time.time() - _t0
        return ctx

    def material_add(self, cam, ctx):
        if ctx is not None:
            self.material_map.accumulate(self.gaussians, cam, ctx)

    def to_teacher_grid(self, x, size):
        """Rendered full-resolution map (1, C, H, W) -> DINOv3 patch grid (1, C, h, w), bilinear."""
        return F.interpolate(x, size=size, mode='bilinear', align_corners=True)

    def refine_keyframe_pose(self, cam):
        """Refine the pose of a new keyframe on the rendering loss (colour and depth) against the current map, up to 10 steps.
        Only pixels where the map is opaque and agrees with the frame (depth within 5 cm, colour within 0.1) count. The
        refinement stops when they are fewer than 30 % of the valid pixels or the mean depth residual exceeds 0.1 m."""
        with torch.no_grad():
            cam.cam_rot_delta.data.fill_(0)
            cam.cam_trans_delta.data.fill_(0)
        pose_optimizer = torch.optim.Adam([{'params': [cam.cam_rot_delta], 'lr': 0.003 * self.pose_lr_rate, "name": "rot_cam"},
                                           {'params': [cam.cam_trans_delta], 'lr': 0.001 * self.pose_lr_rate, "name": "trans_cam"}])
        gt_image = cam.original_image
        gt_depth_image = cam.original_depth_image
        mask_shape = (1,) + tuple(gt_image.shape[1:])
        mask = (gt_depth_image > 0.01).view(*mask_shape).detach()
        rgb_pixel_mask = (gt_image.sum(dim=0) > 0.01).view(*mask_shape)
        depth_filter = gt_depth_image < 5.0
        for refine_iter in range(10):
            pose_optimizer.zero_grad()
            render_pkg = render(cam, self.gaussians, self.background)
            depth_image = render_pkg["render_depth"]
            image = render_pkg["render"]
            alpha_mask = (render_pkg["alpha"] > self.opacity_threshold).view(*mask_shape)

            depth_residual = torch.abs(depth_image - gt_depth_image) * alpha_mask * depth_filter * mask
            distance_filter = depth_residual < 0.05
            color_filter = torch.abs(image - gt_image).mean(0) < 0.1 * rgb_pixel_mask
            total_filter = (mask * distance_filter * color_filter).detach()
            if (total_filter.sum() / mask.sum()).item() < 0.3 or depth_residual.mean().item() > 0.1:
                break

            Ll1_map, Ll1 = l1_loss(image * total_filter, gt_image * total_filter)
            _, Ll1_d = l1_loss(depth_image * total_filter, gt_depth_image * total_filter)
            loss = Ll1 + 0.1 * Ll1_d
            loss.backward()
            with torch.no_grad():
                pose_optimizer.step()
                cam.update_pose()
                pose_optimizer.zero_grad()
                if self.rerun_viewer and refine_iter in (0, 9):
                    rr.log("refinement/errormap", rr.Image(np.clip(Ll1_map.detach().cpu().numpy().transpose(1, 2, 0), 0., 1.0) * 255))
                    rr.log("refinement/rendered", rr.Image(np.clip((image * total_filter).detach().cpu().numpy().transpose(1, 2, 0), 0., 1.0) * 255))
        self.all_kf_poses[-1] = cam.c2w.detach().cpu().numpy()

    def physics_drain(self):
        """Accumulate the keyframes that the object mapping process has finished on the current Gaussians (mapper thread only)."""
        if self.physics_map is None or self.object_mapper is None or self.object_mapper.phys_ready is None:
            return
        q = self.object_mapper.phys_ready
        while q:
            cam_idx, c2w, depth, feat, id_map = q.popleft()
            self.physics_map.accumulate(self.gaussians.get_xyz.detach(), self.gaussians.get_opacity.detach().squeeze(-1),
                                        feat, id_map, depth, c2w)
        meta = self.object_mapper.meta
        if meta is not None and meta[0] != getattr(self, '_phys_meta_used', None):
            # query during mapping: fuse what has been accumulated so far per object, with the current object list
            self._phys_meta_used = meta[0]
            _t0 = time.time()
            objs = self.physics_map.query(self.gaussians.get_xyz.detach(), meta[2])
            dt = time.time() - _t0
            print(f"[PHYS] query {meta[0]}: {len(objs)}/{len(meta[2])} objects after {self.physics_map.n_kf} keyframes "
                  f"({meta[1]} object kf) in {dt * 1000:.0f} ms", flush=True)
            rec = {'query': meta[0], 'n_keyframes': self.physics_map.n_kf, 'object_kf': meta[1], 'ms': round(dt * 1000, 1), 'objects': objs}
            if getattr(self, 'measure', None) is not None:   # measurement propagation, only with PHYS_MEASURE
                ev = self.interaction.on_query(meta[0], objs, self.physics_map.last_means)
                if ev is not None:
                    rec['interaction'] = ev
                if len(self.measure):
                    upd, ms = self.measure.update(objs, self.physics_map.last_means)
                    rec['updated'] = upd; rec['update_ms'] = round(ms, 3)
            if self.output_path:
                os.makedirs(self.output_path, exist_ok=True)
                with open(os.path.join(self.output_path, "physics_queries.jsonl"), "a") as f:
                    f.write(json.dumps(rec) + "\n")

    def mapping(self):
        if self.rerun_viewer:
            rr.init("3dgsviewer")
            rr.connect()
        
        # Mapping Process is ready to receive first frame
        self.is_mapping_process_started[0] = 1
        
        # Wait for initial gaussians
        while not self.is_tracking_keyframe_shared[0]:
            time.sleep(1e-15)
        
        self.total_start_time_viewer = time.time()
        
        points, colors, rots, scales, z_values, trackable_filter, zero_filter, edge_mask = self.shared_new_gaussians.get_values()
        
        semantic_feature_point = None   # Gaussian features start empty and are learned from rendering

        newcam = copy.deepcopy(self.shared_cam)
        newcam.on_cuda()
        newcam.keyframe_type = 'tracking'  # This is a tracking keyframe

        self.all_kf_poses.append(newcam.c2w.numpy())
        self.tracking_kf_idxs.append(len(self.all_kf_poses)-1)
        self.all_kf_poses_idxs.append(newcam.cam_idx[0])
        
        # Generate histogram for initial keyframe
        if self.enable_loop_closing:
            self.generate_and_store_histogram(len(self.all_kf_poses)-1)
        
        self.gaussians.create_from_pcd2_tensor(points, colors, rots, scales, z_values, trackable_filter, semantic_feature_point, edge_mask)
        self.gaussians.spatial_lr_scale = self.scene_extent
        self.gaussians.training_setup(self)
        self.gaussians.update_learning_rate(1)
        self.gaussians.active_sh_degree = self.gaussians.max_sh_degree
        self.material_add(newcam, self.material_ctx(newcam))

        self.mapping_cams.append(newcam)
        self.keyframe_idxs.append(newcam.cam_idx[0])
        self.new_keyframes.append(len(self.mapping_cams)-1)
        self.tsdf_integrate(newcam)

        self.is_tracking_keyframe_shared[0] = 0

        new_keyframe = False

        while True:
            try_loop_closing = False

            if self.end_of_dataset[0]:
                # Record the iteration count when dataset ends
                if not hasattr(self, 'dataset_end_iter'):
                    self.dataset_end_iter = self.train_iter
                # Break after post_training_iter additional iterations
                if self.train_iter - self.dataset_end_iter > self.post_training_iter:
                    break
 
            self.physics_drain()   # online physics map: accumulate the finished keyframes

            if self.is_tracking_keyframe_shared[0]:
                _kf_t0 = time.time()
                if len(self.all_kf_poses) % 20 == 0:   # GPU memory trace (cheap)
                    print(f"[MEM] kf {len(self.all_kf_poses)} cams {len(self.mapping_cams)} gaussians {self.gaussians.get_xyz.shape[0]:,} "
                          f"alloc {torch.cuda.memory_allocated() / 2**30:.2f} GiB reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB "
                          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
                # get shared gaussians
                points, colors, rots, scales, z_values, trackable_filter, zero_filter, edge_mask = self.shared_new_gaussians.get_values()
                
                semantic_feature_point = None   # Gaussian features start empty and are learned from rendering

                # Add new keyframe
                newcam = copy.deepcopy(self.shared_cam)
                newcam.on_cuda()
                newcam.keyframe_type = 'tracking'  # This is a tracking keyframe

                self.all_kf_poses.append(newcam.c2w.numpy())
                self.tracking_kf_idxs.append(len(self.all_kf_poses)-1)
                self.all_kf_poses_idxs.append(newcam.cam_idx[0])
                
                # Generate histogram for new tracking keyframe
                current_kf_idx = len(self.all_kf_poses) - 1
                if self.enable_loop_closing:
                    self.generate_and_store_histogram(current_kf_idx)
            
                mat_ctx = self.material_ctx(newcam)   # material probabilities of this keyframe (None if off)
                self.refine_keyframe_pose(newcam)
            
                self.mapping_cams.append(newcam)
                self.keyframe_idxs.append(newcam.cam_idx[0])
                self.new_keyframes.append(len(self.mapping_cams)-1)
                self.tsdf_integrate(newcam)

                # Add new gaussians to map gaussians
                self.gaussians.add_from_pcd2_tensor(points, colors, rots, scales, z_values, trackable_filter, semantic_feature_point, 
                                                    keyframe_idx = len(self.all_kf_poses)-1, edge_mask = edge_mask)
                self.material_add(newcam, mat_ctx)

                if self.enable_loop_closing and len(self.tracking_kf_idxs) > self.loop_closing_start:
                    if len(self.tracking_kf_idxs) > self.n_trackable_keyframes:
                        cut_idx = self.tracking_kf_idxs[-self.n_trackable_keyframes]
                    else:
                        cut_idx = 0
                    
                    try_loop_closing = True
                else:
                    cut_idx = 0
                
            
                self.from_last_loop_closed = self.from_last_loop_closed + 1

                if try_loop_closing and self.enable_loop_closing and self.loop_manager is not None and self.from_last_loop_closed > 3:
                    # get all trackable gaussians
                    _t0 = time.time()
                    target_points, target_rots, target_scales, target_mask, target_kf_idxs  = self.gaussians.get_gaussians_tensor()
                    self.loop_manager.input_gs_map(target_points, target_rots, target_scales, target_mask, target_kf_idxs)
                    if self.material_map is not None:   # material probabilities of the map and of the new keyframe
                        self.loop_manager.map_prob = self.material_map.gaussian_prob(len(target_points))
                        self.loop_manager.new_kf_prob = mat_ctx['prob'].half().cpu() if mat_ctx is not None and 'prob' in mat_ctx else None

                    # update all_kf_poses (after BA)

                    self.loop_manager.insert_new_kf(newcam.c2w.detach().cpu().numpy(), newcam.original_depth_image, len(self.all_kf_poses)-1, self.all_kf_poses, self.tracking_kf_idxs)
                    self.loop_manager.loop_detection_naive()
                    _t1 = time.time()

                    self.loop_manager.calculate_loop_constraints()
                    _t2 = time.time()

                    loop_closed = self.loop_manager.pgo_update()

                    if loop_closed:
                        self.update_gs_mapper(self.loop_manager.kf_poses_after_pgo)
                        self.from_last_loop_closed = 0
                        self.loop_time['closed'] += 1
                    _t3 = time.time()
                    self.loop_time['detect'] += _t1 - _t0; self.loop_time['verify'] += _t2 - _t1; self.loop_time['pgo'] += _t3 - _t2
                    self.loop_time['calls'] += 1

                # Visualize Gaussian map in rerun (after loop closing if it happened)
                if self.rerun_viewer:
                    points_vis = self.gaussians.get_xyz[::5].detach().cpu().numpy()
                    colors_vis = self.gaussians._features_dc[::5, 0, :].detach().cpu().numpy()
                    colors_vis = np.clip(colors_vis * 0.2821 + 0.5, 0.0, 1.0)
                    rr.set_time_seconds("log_time", time.time() - self.total_start_time_viewer)
                    rr.log("pt/gaussian_map", rr.Points3D(points_vis, colors=colors_vis, radii=0.02))
                
                # get trackable gaussians of recent n keyframes
                target_points, target_rots, target_scales, target_kf_idxs, target_edge_mask  = self.gaussians.get_trackable_gaussians_tensor(self.trackable_opacity_th, cut_idx)
                self.shared_target_gaussians.input_values(target_points, target_rots, target_scales, target_edge_mask)
                
                # send refined pose (with loop closing or rendering-loss refinement) to tracker
                self.refined_pose_shared[:,:] = self.mapping_cams[-1].c2w
                
                self.target_gaussians_ready[0] = 1
                self.kf_time['tracking'] += time.time() - _kf_t0
                
                self.is_tracking_keyframe_shared[0] = 0
                
                del semantic_feature_point

            elif self.is_mapping_keyframe_shared[0]:
                _kf_t0 = time.time()
                # get shared gaussians
                points, colors, rots, scales, z_values, _, zero_filter, edge_mask = self.shared_new_gaussians.get_values()
                
                # Add new keyframe
                newcam = copy.deepcopy(self.shared_cam)
                newcam.on_cuda()
                newcam.keyframe_type = 'mapping'  # This is a mapping keyframe

                self.all_kf_poses.append(newcam.c2w.numpy())
                self.all_kf_poses_idxs.append(newcam.cam_idx[0])
                
                mat_ctx = self.material_ctx(newcam)   # material probabilities of this keyframe (None if off)
                self.refine_keyframe_pose(newcam)
                
                self.mapping_cams.append(newcam)
                self.keyframe_idxs.append(newcam.cam_idx[0])
                self.new_keyframes.append(len(self.mapping_cams)-1)
                self.tsdf_integrate(newcam)

                semantic_feature_point = None   # Gaussian features start empty and are learned from rendering

                # Add new gaussians to map gaussians
                self.gaussians.add_from_pcd2_tensor(points, colors, rots, scales, z_values, [], semantic_feature_point, 
                                                    keyframe_idx = len(self.all_kf_poses)-1, edge_mask = edge_mask)
                self.material_add(newcam, mat_ctx)
                
                self.refined_pose_shared[:,:] = self.mapping_cams[-1].c2w
                self.kf_time['mapping'] += time.time() - _kf_t0
                
                self.is_mapping_keyframe_shared[0] = 0
                
                del semantic_feature_point
        
            if len(self.mapping_cams)>0:
                
                # train once on new keyframe, and random
                if len(self.new_keyframes) > 0:
                    train_idx = self.new_keyframes.pop(0)
                    viewpoint_cam = self.mapping_cams[train_idx]
                    new_keyframe = True
                elif len(self.mapping_cams) > self.max_mapping_keyframes:
                    # Smart keyframe removal logic
                    # 1. Try to remove mapping keyframes first
                    mapping_indices = [i for i, cam in enumerate(self.mapping_cams) if cam.keyframe_type == 'mapping']

                    if mapping_indices:
                        # Remove oldest mapping keyframe
                        remove_idx = mapping_indices[0]
                        self.mapping_cams.pop(remove_idx)
                    else:
                        # No mapping keyframes left, remove from older half of tracking keyframes randomly
                        half_count = len(self.mapping_cams) // 2
                        remove_idx = random.randint(0, max(0, half_count - 1))
                        self.mapping_cams.pop(remove_idx)

                    train_idx = random.choice(range(len(self.mapping_cams)))
                    viewpoint_cam = self.mapping_cams[train_idx]
                else:
                    train_idx = random.choice(range(len(self.mapping_cams)))
                    viewpoint_cam = self.mapping_cams[train_idx]
                
                l = [
                    {'params': [viewpoint_cam.cam_rot_delta], 'lr': 0.003 * self.pose_lr_rate, "name": "rot_cam"},
                    {'params': [viewpoint_cam.cam_trans_delta], 'lr': 0.001 * self.pose_lr_rate, "name": "trans_cam"}
                ]
                
                pose_optimizer = torch.optim.Adam(l)
                pose_optimizer.zero_grad()
                
                gt_image = viewpoint_cam.original_image.cuda()
                gt_depth_image = viewpoint_cam.original_depth_image.cuda()
                # Use preloaded semantic feature instead of loading from disk
                gt_semantic_feature = viewpoint_cam.get_semantic_feature_cuda()

                self.training=True
                render_pkg = render(viewpoint_cam, self.gaussians, self.background)
                
                depth_image = render_pkg["render_depth"]
                image = render_pkg["render"]
                semantic_feature = render_pkg["semantic_feature"]
                
                mask = (gt_depth_image>0.)
                mask = mask.detach()
                gt_image = gt_image * mask
                
                ## feature interpolation (geo stage: no teacher feature, no feature loss)
                if not self.geo_only:
                    semantic_feature = self.to_teacher_grid(semantic_feature.unsqueeze(0), (gt_semantic_feature.shape[1], gt_semantic_feature.shape[2])).squeeze(0)
                    semantic_feature = self.cnn_decoder(semantic_feature.unsqueeze(0)).squeeze(0)  # 32-D -> 1024-D teacher dim
                
                Ll1_map, Ll1 = l1_loss(image, gt_image)
                L_ssim_map, L_ssim = ssim(image, gt_image)

                Ll1_d_map, Ll1_d = l1_loss(depth_image, gt_depth_image)

                loss_rgb = (1.0 - self.lambda_dssim) * Ll1 + self.lambda_dssim * (1.0 - L_ssim)
                loss_d = Ll1_d
                
                # Feature loss: decoded rendered feature vs DINOv3 teacher (none in the geo stage)
                if self.geo_only:
                    loss = loss_rgb + 0.1*loss_d
                else:
                    Ll1_feature_map, Ll1_feature = l1_loss(semantic_feature, gt_semantic_feature)
                    loss = loss_rgb + 0.1*loss_d + Ll1_feature

                del semantic_feature, gt_semantic_feature

                loss.backward()
                
                with torch.no_grad():
                    rendered_alpha = render_pkg["alpha"]
                    alpha_mask = rendered_alpha > self.opacity_threshold
                    depth_filter = gt_depth_image < 5.0
                    filtered_distance = Ll1_d_map * mask * alpha_mask * depth_filter
                    distance_filter = filtered_distance < 0.05
                    total_filter = mask * alpha_mask * distance_filter
                    valid_pro = total_filter.sum() / mask.sum()
                
                    if self.train_iter % 200 == 0:
                        if self.lang_prune and not self.geo_only:   # --lang_prune: + redundant (nearby and semantically similar) Gaussians
                            self.gaussians.prune_large_transparent_and_lang(self.prune_min_opacity, self.prune_th, self.dist_threshold, self.sim_threshold, self.max_sample_size, self.sample_ratio, self.k_nearest)
                        else:                                       # default: low opacity and oversized Gaussians only
                            self.gaussians.prune_large_and_transparent(self.prune_min_opacity, self.prune_th)

                    self.gaussians.optimizer.step()
                    self.gaussians.optimizer.zero_grad(set_to_none = True)
                    if len(self.mapping_cams) > 3 and valid_pro.item() > 0.5 and filtered_distance.mean().item() < 0.1:
                        pose_optimizer.step()
                        viewpoint_cam.update_pose()
                        
                        current_cam_idx = viewpoint_cam.cam_idx[0]
                        idx_in_list = self.all_kf_poses_idxs.index(current_cam_idx)
                        self.all_kf_poses[idx_in_list] = viewpoint_cam.c2w.numpy()
                        
                        pose_optimizer.zero_grad()
                    
                    if not self.geo_only:
                        self.cnn_decoder.optimizer.step()
                        self.cnn_decoder.optimizer.zero_grad(set_to_none = True)
                    
                    if new_keyframe and self.rerun_viewer:
                        rgb_np = image.cpu().numpy().transpose(1,2,0)
                        rgb_np = np.clip(rgb_np, 0., 1.0) * 255
                        rr.set_time_seconds("log_time", time.time() - self.total_start_time_viewer)
                        rr.log("rendered_rgb", rr.Image(rgb_np))
                        new_keyframe = False


                self.training = False
                self.train_iter += 1

        # End of data
        if self.save_results and not self.rerun_viewer:
            self.gaussians.save_ply(os.path.join(self.output_path, "scene.ply"))
            if self.enable_tsdf and self.tsdf_mesher is not None:
                # online mesh, fused incrementally as keyframes arrived
                self.tsdf_mesher.save_mesh(os.path.join(self.output_path, "mesh_online.ply"))
                if self.tsdf_poses_stale:
                    # loop closing corrected kf poses, re-fuse surviving keyframes
                    self.tsdf_mesher.rebuild(self.mapping_cams)
                    self.tsdf_mesher.save_mesh(os.path.join(self.output_path, "mesh_loopfixed.ply"))
            if self.enable_instance_tsdf and self.object_mapper is not None:
                # wait for the object mapping process to finish queued keyframes, then save per-object meshes
                self.object_mapper.flush()
                self.object_mapper.save(os.path.join(self.output_path, "instances"))
                if self.physics_map is not None and not os.path.isfile(os.path.join(self.output_path, "instances", "instances.json")):
                    print("[PHYS] no instances.json (object mapping failed), per-object physics skipped", flush=True)
                elif self.physics_map is not None:
                    # accumulate the remaining keyframes, then fuse per object (same Gaussian order as scene.ply)
                    self.physics_drain()
                    if PHYS_QUERY_EVERY > 0:   # last query during mapping, with the object list after all keyframes
                        self.object_mapper.request_meta(); _t0 = time.time()
                        while (self.object_mapper.meta is None or self.object_mapper.meta[0] != self.object_mapper._meta_req) and time.time() - _t0 < 60:
                            time.sleep(0.1)
                        self.physics_drain()
                    fin = self.physics_map.finalize(self.gaussians.get_xyz.detach(), os.path.join(self.output_path, "instances"))
                    if getattr(self, 'measure', None) is not None and len(self.measure):
                        upd, ms = self.measure.update(fin, self.physics_map.last_means)
                        json.dump({'measurements': {str(k): v for k, v in self.measure.meas.items()}, 'update_ms': round(ms, 3),
                                   'w': self.measure.w, 'lscale': self.measure.lscale, 'objects': upd},
                                  open(os.path.join(self.output_path, "instances", "physics_online_measured.json"), "w"), indent=1)
                if self.tsdf_poses_stale:
                    # replay stored per-kf instance maps with loop-corrected poses
                    self.object_mapper.rebuild(self.mapping_cams)
                    lf = os.path.join(self.output_path, "instances_loopfixed")
                    self.object_mapper.save(lf)
                    if self.physics_map is not None and os.path.isfile(os.path.join(lf, "instances.json")):
                        # same Gaussians and object ids, but the loop-corrected object set and support graph (parents)
                        self.physics_map.finalize(self.gaussians.get_xyz.detach(), lf)
                self.object_mapper.close()
            if not self.geo_only:
                    torch.save({
                        'model_state_dict': self.cnn_decoder.state_dict(),
                        'input_dim': self.point_feature_dim,
                        'output_dim': self.semantic_feature_dim,
                    }, os.path.join(self.output_path, "cnn_decoder.pth"))

        self.save_trajectory()
        # evaluate trajectory (only if GT poses exist)
        if self.camera_parameters[8] != "custom":
            self.eval_ate()
        else:
            print("\n" + "="*50)
            print("Custom dataset: Skipping ATE evaluation (no GT poses available)")
            print("="*50)
        
        
        print(f"\n{'='*50}")
        print("MAPPING COMPLETED")
        print(f"Training iterations: {self.train_iter}")
        lt = self.loop_time
        print(f"Loop closing time: {lt['detect'] + lt['verify'] + lt['pgo']:.1f} s in mapper "
              f"(detect {lt['detect']:.1f}, verify {lt['verify']:.1f}, pgo+map update {lt['pgo']:.1f}; {lt['calls']} calls, {lt['closed']} loops closed)")
        kt = self.kf_time
        print(f"Mapper keyframe handling: tracking kf {kt['tracking']:.1f} s, mapping kf {kt['mapping']:.1f} s "
              f"(of which object-mapping enqueue {kt['object_enqueue']:.1f} s)")
        print(f"Total keyframes: {len(self.mapping_cams)}")
        print(f"Total Gaussians: {self.gaussians._xyz.shape[0]:,}")
        print(f"{'='*50}")
        

        self.calc_2d_metric()

    def save_trajectory(self):
        """Save the estimated keyframe trajectory (the poses used for the ATE, after loop closure). TUM format, the first column is the frame index."""
        path = os.path.join(self.output_path, "traj_est.txt")
        with open(path, "w") as f:
            f.write("# frame_idx tx ty tz qx qy qz qw  (camera-to-world, keyframes, after loop closure)\n")
            for c2w, idx in zip(self.all_kf_poses, self.all_kf_poses_idxs):
                c2w = np.asarray(c2w)
                q = Rotation.from_matrix(c2w[:3, :3]).as_quat()   # x y z w
                f.write(f"{int(idx)} {c2w[0, 3]:.6f} {c2w[1, 3]:.6f} {c2w[2, 3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
        print(f"[EVAL] trajectory -> {path}", flush=True)

    def write_metrics(self, psnr=None, ssim_v=None, lpips_v=None, acc=None, iou=None):
        """metrics.txt: ATE (cm), system FPS, rendering quality, feature fidelity, map size."""
        fps_file = os.path.join(self.output_path, "system_fps.txt")
        for _ in range(60):                       # wait up to 30 s for the tracker to write the FPS
            if os.path.isfile(fps_file):
                break
            time.sleep(0.5)
        fps = open(fps_file).read().strip() if os.path.isfile(fps_file) else "n/a"
        L = ["PhysMap evaluation", ""]
        if getattr(self, "ate_rmse", None) is not None:
            L += ["ATE (cm, keyframes, aligned)",
                  f"  rmse   {self.ate_rmse * 100:.4f}", f"  mean   {self.ate_mean * 100:.4f}",
                  f"  median {self.ate_median * 100:.4f}", f"  std    {self.ate_std * 100:.4f}",
                  f"  max    {self.ate_max * 100:.4f}", ""]
        else:
            L += ["ATE: n/a (no ground-truth poses)", ""]
        L += [f"System FPS: {fps}", ""]
        if psnr is not None:
            L += ["Rendering (keyframes)", f"  PSNR  {psnr:.2f}", f"  SSIM  {ssim_v:.3f}", f"  LPIPS {lpips_v:.3f}", ""]
        if acc is not None:
            L += ["Feature fidelity vs DINOv3 teacher (150-class argmax)", f"  Acc {acc:.3f}", f"  IoU {iou:.3f}", ""]
        L += [f"Keyframes: {len(self.all_kf_poses)}", f"Gaussians: {self.gaussians.get_xyz.shape[0]:,}"]
        path = os.path.join(self.output_path, "metrics.txt")
        with open(path, "w") as f:
            f.write("\n".join(L) + "\n")
        print(f"[EVAL] metrics -> {path}", flush=True)

    def associate_frames(self, tstamp_image, tstamp_depth, tstamp_pose, max_dt=0.08):
        associations = []
        for i, t in enumerate(tstamp_image):
            if tstamp_pose is None:
                j = np.argmin(np.abs(tstamp_depth - t))
                if (np.abs(tstamp_depth[j] - t) < max_dt):
                    associations.append((i, j))

            else:
                j = np.argmin(np.abs(tstamp_depth - t))
                k = np.argmin(np.abs(tstamp_pose - t))

                if (np.abs(tstamp_depth[j] - t) < max_dt) and \
                        (np.abs(tstamp_pose[k] - t) < max_dt):
                    associations.append((i, j, k))

        return associations

    def pose_matrix_from_quaternion(self, pvec):
        from scipy.spatial.transform import Rotation

        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(pvec[3:]).as_matrix()
        pose[:3, 3] = pvec[:3]
        return pose

    def parse_list(self, filepath, skiprows=0):
        data = np.loadtxt(filepath, delimiter=' ',
                          dtype=np.unicode_, skiprows=skiprows)
        return data

    def eval_ate(self):
        def loadReplicaPose():
            gt_file = os.path.join(self.dataset_path, 'traj.txt')
            
            pose_quat = []
            timestamps = []
            with open(gt_file, "r") as f:
                lines = f.readlines()
            for i in range(len(lines)):
                line = lines[i]
                c2w = np.array(list(map(float, line.split()))).reshape(4, 4)
                quat = np.zeros(7)
                quat[:3] = c2w[:3, 3]
                quat[3:] = Rotation.from_matrix(c2w[:3, :3]).as_quat()
                timestamps.append(float(i))
                pose_quat.append(quat)
                
            return np.array(pose_quat), np.array(timestamps)
        
        def loadScannetPose():
            # pose/<frame>.txt, one 4x4 camera-to-world matrix per frame. Frames without a valid pose (inf) are left out.
            pose_quat = []
            timestamps = []
            for path in sorted(glob.glob(os.path.join(self.dataset_path, 'pose', '*.txt')), key=lambda x: int(os.path.basename(x)[:-4])):
                c2w = np.loadtxt(path).reshape(4, 4)
                if not np.isfinite(c2w).all():
                    continue
                quat = np.zeros(7)
                quat[:3] = c2w[:3, 3]
                quat[3:] = Rotation.from_matrix(c2w[:3, :3]).as_quat()
                timestamps.append(float(os.path.basename(path)[:-4]))
                pose_quat.append(quat)
            return np.array(pose_quat), np.array(timestamps)

        def loadTUMPose():
            frame_rate = 32

            if os.path.isfile(os.path.join(self.dataset_path, 'groundtruth.txt')):
                pose_list = os.path.join(self.dataset_path, 'groundtruth.txt')
            elif os.path.isfile(os.path.join(self.dataset_path, 'pose.txt')):
                pose_list = os.path.join(self.dataset_path, 'pose.txt')

            image_list = os.path.join(self.dataset_path, 'rgb.txt')
            depth_list = os.path.join(self.dataset_path, 'depth.txt')

            image_data = self.parse_list(image_list)
            depth_data = self.parse_list(depth_list)
            pose_data = self.parse_list(pose_list, skiprows=1)
            pose_vecs = pose_data[:, 1:].astype(np.float64)

            tstamp_image = image_data[:, 0].astype(np.float64)
            tstamp_depth = depth_data[:, 0].astype(np.float64)
            tstamp_pose = pose_data[:, 0].astype(np.float64)
            associations = self.associate_frames(
                tstamp_image, tstamp_depth, tstamp_pose)

            indicies = [0]
            for i in range(1, len(associations)):
                t0 = tstamp_image[associations[indicies[-1]][0]]
                t1 = tstamp_image[associations[i][0]]
                if t1 - t0 > 1.0 / frame_rate:
                    indicies += [i]

            pose_quat = []
            timestamps = []
            for idx, ix in enumerate(indicies):
                (i, j, k) = associations[ix]

                c2w = self.pose_matrix_from_quaternion(pose_vecs[k])
                
                quat = np.zeros(7)
                quat[:3] = c2w[:3, 3]
                quat[3:] = Rotation.from_matrix(c2w[:3, :3]).as_quat()
                pose_quat.append(quat)
                timestamps.append(float(idx))
            
            pose_quat = np.array(pose_quat)
            timestamps = np.array(timestamps)
            
            return pose_quat, timestamps
        
        # est
        est_quats = []
        est_tstamps = []
        for idx, est_c2w in enumerate(self.all_kf_poses):
            est_quat = np.zeros(7)
            est_quat[:3] = est_c2w[:3,3]
            est_quat[3:] = Rotation.from_matrix(est_c2w[:3, :3]).as_quat()
            est_quats.append(est_quat)
            est_tstamps.append(self.all_kf_poses_idxs[idx])
        est_quats = np.array(est_quats)
        est_tstamps = np.array(est_tstamps)
        
        est_traj_evo = PoseTrajectory3D(positions_xyz=est_quats[:,:3],         
                                        orientations_quat_wxyz=est_quats[:,3:],         
                                        timestamps=est_tstamps)

        # gt
        which_dataset = self.camera_parameters[8]
        if which_dataset == "scannet":
            pose_quat, timestamps = loadScannetPose()
        elif which_dataset == "tum":
            pose_quat, timestamps = loadTUMPose()
        elif which_dataset == "replica":
            pose_quat, timestamps = loadReplicaPose()
        
        traj_ref = PoseTrajectory3D(positions_xyz=pose_quat[:,:3],         
                                        orientations_quat_wxyz=pose_quat[:,3:],         
                                        timestamps=timestamps)
        
        traj_ref, traj_est = sync.associate_trajectories(traj_ref, est_traj_evo, max_diff=0.1)

        # absolute trajectory error of the translations after a rigid alignment (no scale)
        traj_est.align(traj_ref, correct_scale=False)
        ape = APE(PoseRelation.translation_part)
        ape.process_data((traj_ref, traj_est))
        stats = ape.get_all_statistics()
        self.ate_rmse = stats["rmse"]
        self.ate_mean = stats["mean"]
        self.ate_max = stats["max"]
        self.ate_min = stats["min"]
        self.ate_median = stats["median"]
        self.ate_sse = stats["sse"]
        self.ate_std = stats["std"]

        print("ATE (m): " + ", ".join(f"{k} {v:.6f}" for k, v in stats.items()))
        # one line for the run scripts (cm)
        print(f"ATE_RMSE_CM: {self.ate_rmse*100:.4f}", flush=True)
        # error of every keyframe (cm) against the frame index
        ts = list(traj_est.timestamps)
        for i in sorted(range(len(ts)), key=lambda i: ts[i]):
            print(f"APE_FRAME {int(ts[i])} {ape.error[i]*100:.3f}", flush=True)

    def update_gs_mapper(self, refined_kf_poses):
        '''
        propagate pgo update result to slam system
        1. correct poses of the living keyframe in the gs mapper (living kf)
        2. correct mean/rotations of the Gaussians (all kf)
        '''
        
        for idx, refined_pose in enumerate(refined_kf_poses):
            original_pose = self.all_kf_poses[idx]  # c2w
            
            delta_T = refined_pose @ np.linalg.inv(original_pose)

            # correct mean/rotations of the Gaussians (all kf)
            self.gaussians.transform_gaussians(idx, delta_T)

        # update kf poses
        self.all_kf_poses = refined_kf_poses
        
        for idx in range(len(self.mapping_cams)):
            cam_idx = self.mapping_cams[idx].cam_idx[0]
            cam_idx_in_list = self.all_kf_poses_idxs.index(cam_idx)
            
            T_ = torch.from_numpy(self.all_kf_poses[cam_idx_in_list])
            T = T_.inverse()
            R = T[:3,:3]
            t = T[:3,3]
            
            self.mapping_cams[idx].update_RT(R, t)
            self.mapping_cams[idx].update_matrix()

        # TSDF volume was fused with pre-correction poses
        self.tsdf_poses_stale = True

    def get_image_dirs(self, images_folder):
        color_paths = []
        depth_paths = []
        if self.trajmanager.which_dataset == "replica" or self.trajmanager.which_dataset == "custom":
            images_folder = os.path.join(images_folder, "images")
            image_files = os.listdir(images_folder)
            image_files = sorted(image_files.copy())
            # Use png for custom, jpg for replica
            img_ext = ".png" if self.trajmanager.which_dataset == "custom" else ".jpg"
            # Use depth/ for custom, depth_images/ for replica
            depth_folder = "depth" if self.trajmanager.which_dataset == "custom" else "depth_images"
            for key in tqdm(image_files):
                image_name = key.split(".")[0]
                depth_image_name = f"depth{image_name[5:]}"
                color_paths.append(f"{self.dataset_path}/images/{image_name}{img_ext}")
                depth_paths.append(f"{self.dataset_path}/{depth_folder}/{depth_image_name}.png")

            return color_paths, depth_paths
        elif self.trajmanager.which_dataset == "tum":
            return self.trajmanager.color_paths, self.trajmanager.depth_paths
        elif self.trajmanager.which_dataset == "scannet":
            color_folder = os.path.join(self.dataset_path, "color")
            depth_folder = os.path.join(self.dataset_path, "depth")
            
            # Get sorted file lists by numerical order
            color_files = sorted([f for f in os.listdir(color_folder) if f.endswith('.jpg')], 
                                key=lambda x: int(os.path.splitext(x)[0]))
            depth_files = sorted([f for f in os.listdir(depth_folder) if f.endswith('.png')], 
                                key=lambda x: int(os.path.splitext(x)[0]))
            
            for i in range(min(len(color_files), len(depth_files))):
                color_file = color_files[i]
                depth_file = depth_files[i]
                
                color_path = os.path.join(color_folder, color_file)
                depth_path = os.path.join(depth_folder, depth_file)
                
                color_paths.append(color_path)
                depth_paths.append(depth_path)

            return color_paths, depth_paths

    def calc_2d_metric(self):
        """Keyframe evaluation with the final poses: rendering PSNR/SSIM/LPIPS and, except in the geo stage, the fidelity
        of the decoded rendered feature to the DINOv3 feature of the frame (agreement of their ADE20K-150 argmax labels,
        which needs the Talk2DINO text encoder and is skipped without it)."""
        cal_lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to("cuda")
        image_names, depth_image_names = self.get_image_dirs(self.dataset_path)
        print(f"Evaluating {len(self.all_kf_poses)} keyframes")
        ade_labels = []
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs', 'ade20k_objectInfo150.txt')) as lf:
            for line in lf.readlines():
                ade_labels.append(line.strip().split(',')[-1].split(';')[0])
        ade_labels = ade_labels[1:]  # drop the header
        from utils.dino_features import extract as teacher_extract, get_text_features, text_available
        feature_eval = not self.geo_only and text_available()
        if feature_eval:
            text_feature = get_text_features([f"a photo of a {l}." for l in ade_labels])  # (150, 1024) normalized
        elif not self.geo_only:
            print("TALK2DINO_REPO is not set: the feature fidelity (accuracy, IoU) is skipped")
        torch.cuda.empty_cache()
        teacher_res = 48

        def _argmax_class(fmap):  # (C,H,W) -> (1,H,W) argmax class map
            fs = fmap.shape
            v = fmap.permute(1, 2, 0).reshape(-1, fs[0])
            v = v / torch.clamp(v.norm(dim=-1, keepdim=True).to(torch.float32), min=1e-8)
            logits = v.float() @ text_feature.t()
            return logits.argmax(-1).reshape(fs[1], fs[2]).cpu().numpy()[None]

        cam = self.mapping_cams[0]
        o_psnrs, o_ssims, o_lpips = [], [], []
        o_accs, o_ious = [], []
        for i, c2w in tqdm(enumerate(self.all_kf_poses), desc="online eval"):
            kf_idx = self.all_kf_poses_idxs[i]
            # --- GT rgb/depth ---
            gt_rgb = cv2.imread(image_names[kf_idx])
            gt_depth = cv2.imread(depth_image_names[kf_idx], cv2.IMREAD_UNCHANGED).astype(np.float32)
            if self.trajmanager.which_dataset == "scannet":
                dh, dw = gt_depth.shape
                gt_rgb = cv2.resize(gt_rgb, (dw, dh))
            gt_rgb = cv2.remap(gt_rgb, self.map1x, self.map1y, cv2.INTER_LINEAR, borderValue=[0, 0, 0])
            gt_mask = np.ones_like(gt_rgb, dtype=np.float32)
            gt_mask = cv2.remap(gt_mask, self.map1x, self.map1y, cv2.INTER_LINEAR, borderValue=[0, 0, 0])
            gt_mask_torch = torch.from_numpy(gt_mask).float().cuda().permute(2, 0, 1)
            gt_rgb = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2BGR) / 255
            gt_rgb_ = torch.from_numpy(gt_rgb).float().cuda().permute(2, 0, 1)
            gt_depth_ = torch.from_numpy(gt_depth).float().cuda().unsqueeze(0)
            # --- render ---
            w2c = np.linalg.inv(c2w)
            cam.R = torch.tensor(w2c[:3, :3])
            cam.t = torch.tensor(w2c[:3, 3])
            cam.update_matrix()
            render_pkg = render(cam, self.gaussians, self.background)
            ours_rgb_ = torch.clamp(render_pkg["render"], 0., 1.).cuda()
            total_valid_mask = gt_mask_torch * (gt_depth_ > 0)
            gt_m = gt_rgb_ * total_valid_mask
            ours_m = ours_rgb_ * total_valid_mask
            mse_error = torch.mean(torch.mean((gt_m - ours_m) ** 2, axis=2))
            o_psnrs.append(mse2psnr(mse_error).detach().cpu())
            _, ssim_error = ssim(ours_m, gt_m)
            o_ssims.append(ssim_error.detach().cpu())
            o_lpips.append(cal_lpips(gt_m.unsqueeze(0), ours_m.unsqueeze(0)).detach().cpu())
            if not feature_eval:   # rendering metrics only
                continue
            # --- rendered low-dim feature map -> decode to teacher dim ---
            fm = torch.nan_to_num(render_pkg["semantic_feature"], nan=0.0, posinf=0.0, neginf=0.0)
            fm = self.to_teacher_grid(fm.unsqueeze(0), (teacher_res, teacher_res)).squeeze(0)
            fm = self.cnn_decoder(fm)  # low-dim feature -> teacher dim
            # --- feature fidelity Acc/IoU: argmax class of the teacher feature vs of the decoded rendered feature ---
            with torch.no_grad():
                teacher_in = (gt_rgb * 255).astype(np.uint8)  # RGB uint8, the input the tracker gives the extractor
                gt_fm = teacher_extract(np.ascontiguousarray(teacher_in)).float().cuda()  # (C,teacher_res,teacher_res)
                gt_fm = torch.nan_to_num(gt_fm, nan=0.0, posinf=0.0, neginf=0.0)
                pred_predict = _argmax_class(fm.detach().float().cuda())
                gt_predict = _argmax_class(gt_fm)
            for element in (pred_predict, gt_predict):  # merge labels that are hard to tell apart
                element[element == 90] = 15   # TV -> door
                element[element == 29] = 4    # rug -> floor
                element[element == 58] = 40   # pillow -> cushion
            m = F.interpolate(gt_mask_torch[0].unsqueeze(0).unsqueeze(0), size=(teacher_res, teacher_res),
                              mode='nearest').squeeze().bool().cpu().numpy()[None]
            o_accs.append(calculate_accuracy(gt_predict[m], pred_predict[m]))
            o_ious.append(calculate_iou(gt_predict[m], pred_predict[m], 7))
            del gt_fm
            torch.cuda.empty_cache()
        o_psnrs = np.array(o_psnrs); o_ssims = np.array(o_ssims); o_lpips = np.array(o_lpips)
        print(f"PSNR: {o_psnrs.mean():.2f}\nSSIM: {o_ssims.mean():.3f}\nLPIPS: {o_lpips.mean():.3f}")
        if not feature_eval:
            self.write_metrics(o_psnrs.mean(), o_ssims.mean(), o_lpips.mean())
            return
        print(f"accuracy: {np.mean(o_accs):.3f}\nIOU: {np.mean(o_ious):.3f}")
        self.write_metrics(o_psnrs.mean(), o_ssims.mean(), o_lpips.mean(), float(np.mean(o_accs)), float(np.mean(o_ious)))

def mse2psnr(x):
    return -10.*torch.log(x)/torch.log(torch.tensor(10.))


def calculate_accuracy(teacher, student):
    correct_predictions = np.sum(teacher == student)
    total_pixels = np.prod(teacher.shape)
    return correct_predictions / total_pixels

def calculate_iou(teacher, student, num_classes):
    iou = []

    unique_labels, counts = np.unique(np.concatenate((teacher, student)), return_counts=True)
    sorted_indices = np.argsort(-counts)
    sorted_labels = unique_labels[sorted_indices]

    for i in sorted_labels[:num_classes]:
        true_labels = teacher == i
        predicted_labels = student == i
        intersection = np.logical_and(true_labels, predicted_labels)
        union = np.logical_or(true_labels, predicted_labels)
        iou_score = np.sum(intersection) / np.sum(union)
        iou.append(iou_score)
    return np.nanmean(iou)  
