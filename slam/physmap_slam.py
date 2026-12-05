"""PhysMap SLAM: RGB-D tracking (G-ICP) and Gaussian mapping with a language feature map and an online physics map.

The tracker and the mapper run as two processes that exchange keyframes and Gaussians through shared memory.
See run_replica.sh, run_tum.sh and run_scannet.sh for the settings of each dataset."""
import os
import sys
from argparse import ArgumentParser

import cv2
import numpy as np
import open3d as o3d
import rerun as rr
import rerun.blueprint as rrb
import torch
import torch.multiprocessing as mp

# The child processes are spawned and must find the modules of this folder
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
os.environ['PYTHONPATH'] = current_dir + ':' + os.environ.get('PYTHONPATH', '')

from arguments import SLAMParameters
from utils.traj_utils import TrajManager
from utils.graphics_utils import focal2fov
from scene.shared_objs import SharedCam, SharedGaussians, SharedTargetPoints, CNN_decoder
from mp_Tracker import Tracker
from mp_Mapper import Mapper

torch.multiprocessing.set_sharing_strategy('file_system')


class PhysMapSLAM(SLAMParameters):
    def __init__(self, args):
        super().__init__()
        # Stage. --geo_only runs tracking and RGB/depth mapping only: no DINOv3 extraction, no feature distillation,
        # geometric pruning and loop detection by projection overlap. The feature channels of the rasterizer still
        # run, they are simply not supervised.
        self.geo_only = args.geo_only
        self.loop_detector = args.loop_detector if args.loop_detector != "auto" else ("geo" if self.geo_only else "lang")
        if self.geo_only and self.loop_detector == "lang":
            raise SystemExit("--geo_only has no language features: use --loop_detector geo (or auto)")
        if self.geo_only and (args.enable_instance_tsdf or args.physics_online):
            raise SystemExit("--geo_only cannot be combined with --enable_instance_tsdf / --physics_online (they need DINOv3 features)")
        if self.geo_only and args.material_loop:
            raise SystemExit("--geo_only cannot be combined with --material_loop (it needs DINOv3 features)")
        self.dataset_path = args.dataset_path
        self.config = args.config
        self.output_path = args.output_path
        os.makedirs(self.output_path, exist_ok=True)
        self.keyframe_th = float(args.keyframe_th)
        self.keyframe_freq = int(args.keyframe_freq)
        self.knn_max_distance = float(args.knn_maxd)
        self.overlapped_th = float(args.overlapped_th)
        self.max_correspondence_distance = float(args.max_correspondence_distance)
        self.trackable_opacity_th = float(args.trackable_opacity_th)
        self.overlapped_th2 = float(args.overlapped_th2)
        self.downsample_rate = int(args.downsample_rate)
        self.semantic_feature_dim = 1024   # DINOv3 ViT-L/16 patch features
        self.point_feature_dim = int(args.point_feature_dim)
        self.save_results = args.save_results
        self.rerun_viewer = args.rerun_viewer
        self.max_mapping_keyframes = int(args.max_mapping_keyframes)
        self.post_training_iter = int(args.post_training_iter)
        self.enable_tsdf = args.enable_tsdf
        self.tsdf_voxel_size = float(args.tsdf_voxel_size)
        self.enable_instance_tsdf = args.enable_instance_tsdf
        self.physics_online = args.physics_online
        self.given_poses = bool(args.given_poses)
        # Instance masks: ground-truth instance maps if available, SAM 2 otherwise.
        #   --instance_mask_dir auto   use <dataset_path>/gt_instance when it exists
        #   --instance_mask_dir <dir>  ground-truth maps of that folder
        #   --instance_mask_dir none   SAM 2
        self.sam2_ckpt = args.sam2_ckpt
        mask_dir = args.instance_mask_dir
        if mask_dir == "auto":
            cand = os.path.join(args.dataset_path, "gt_instance")
            mask_dir = cand if os.path.isdir(cand) else ""
        elif mask_dir in ("none", ""):
            mask_dir = ""
        self.instance_mask_dir = mask_dir
        if self.enable_instance_tsdf:
            if self.instance_mask_dir:
                print(f"[INST] mask source: GT instance maps ({self.instance_mask_dir})")
            else:
                print("[INST] mask source: SAM2 (no GT instance maps found)")
        self.dist_threshold = float(args.dist_threshold)
        self.sim_threshold = float(args.sim_threshold)
        self.max_sample_size = int(args.max_sample_size)
        self.sample_ratio = float(args.sample_ratio)
        self.k_nearest = int(args.k_nearest)
        self.prune_min_opacity = float(args.prune_min_opacity)
        self.prune_th_cli = float(args.prune_th)
        self.system_fps_limit = float(args.system_fps_limit)
        self.lang_prune = args.lang_prune
        self.edge_weight = float(args.edge_weight)
        self.sparse_weight = float(args.sparse_weight)
        self.edge_targets = bool(args.edge_targets)
        self.source_cov_norm = args.source_cov_norm
        self.n_trackable_keyframes = int(args.n_trackable_keyframes)
        self.pose_lr_rate = float(args.pose_lr_rate)
        self.material_loop = bool(args.material_loop)
        self.loopclosing_global_correspondence_distance = float(args.loopclosing_global_correspondence_distance)
        self.loopclosing_local_correspondence_distance = float(args.loopclosing_local_correspondence_distance)
        self.loop_constraint_noise = float(args.loop_constraint_noise)
        self.loop_closing_start = int(args.loop_closing_start)

        if self.rerun_viewer:
            rr.init("3dgsviewer", spawn=True)
            rr.send_blueprint(rrb.Spatial3DView(background=[1.0, 1.0, 1.0, 1.0]))

        # Camera file: the third line holds W H fx fy cx cy depth_scale depth_trunc dataset_type k1 k2 p1 p2 k3
        with open(self.config) as f:
            self.camera_parameters = f.readlines()[2].split()
        self.W = int(self.camera_parameters[0])
        self.H = int(self.camera_parameters[1])
        self.fx = float(self.camera_parameters[2])
        self.fy = float(self.camera_parameters[3])
        self.cx = float(self.camera_parameters[4])
        self.cy = float(self.camera_parameters[5])
        self.depth_scale = float(self.camera_parameters[6])
        self.depth_trunc = float(self.camera_parameters[7])

        self.downsample_idxs, self.x_pre, self.y_pre, self.downsample_idxs_sparse, self.x_pre_sparse, self.y_pre_sparse = self.set_downsample_filter_multires(self.downsample_rate)

        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass

        self.trajmanager = TrajManager(self.camera_parameters[8], self.dataset_path)

        # The first frame gives the sizes of the shared buffers
        test_rgb_img, test_depth_img = self.get_test_image()
        test_points, _, _, _ = self.downsample_and_make_pointcloud(test_depth_img, test_rgb_img)
        num_final_poses = len(self.trajmanager.gt_poses)

        # Shared objects
        self.shared_cam = SharedCam(FoVx=focal2fov(self.fx, self.W), FoVy=focal2fov(self.fy, self.H),
                                    image=test_rgb_img, depth_image=test_depth_img,
                                    cx=self.cx, cy=self.cy, fx=self.fx, fy=self.fy,
                                    extract_features=not self.geo_only)
        self.shared_new_gaussians = SharedGaussians(test_points.shape[0])
        self.shared_target_gaussians = SharedTargetPoints(10000000)
        self.end_of_dataset = torch.zeros((1)).int()
        self.is_tracking_keyframe_shared = torch.zeros((1)).int()
        self.is_mapping_keyframe_shared = torch.zeros((1)).int()
        self.target_gaussians_ready = torch.zeros((1)).int()
        self.final_pose = torch.zeros((num_final_poses,4,4)).float()
        self.is_mapping_process_started = torch.zeros((1)).int()
        self.iter_shared = torch.zeros((1)).int()
        self.refined_pose_shared = torch.eye(4).float()

        self.cnn_decoder = CNN_decoder(self.point_feature_dim, self.semantic_feature_dim)   # map feature -> DINOv3 feature
        self.cnn_decoder.share_memory()

        self.shared_cam.share_memory()
        self.shared_new_gaussians.share_memory()
        self.shared_target_gaussians.share_memory()
        self.end_of_dataset.share_memory_()
        self.is_tracking_keyframe_shared.share_memory_()
        self.is_mapping_keyframe_shared.share_memory_()
        self.target_gaussians_ready.share_memory_()
        self.final_pose.share_memory_()
        self.is_mapping_process_started.share_memory_()
        self.iter_shared.share_memory_()
        self.refined_pose_shared.share_memory_()


        # Loop closing runs inside the mapper process (utils/loop_closing.py)
        self.enable_loop_closing = args.enable_loop_closing
        self.mapper = Mapper(self)
        self.tracker = Tracker(self)

    def tracking(self, rank):
        self.tracker.run()

    def mapping(self, rank):
        self.mapper.run()

    def run(self):
        processes = []
        for rank in range(2):
            if rank == 0:
                p = mp.Process(target=self.tracking, args=(rank, ))
            elif rank == 1:
                p = mp.Process(target=self.mapping, args=(rank, ))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()

    def get_test_image(self):
        """First RGB and depth image of the sequence"""
        dataset = self.camera_parameters[8]
        if dataset == "replica" or dataset == "custom":
            image_files = sorted(os.listdir(os.path.join(self.dataset_path, "images")))
            image_name = image_files[0].split(".")[0]
            depth_image_name = f"depth{image_name[5:]}"
            # custom: images/*.png and depth/, replica: images/*.jpg and depth_images/
            img_ext = ".png" if dataset == "custom" else ".jpg"
            depth_folder = "depth" if dataset == "custom" else "depth_images"
            rgb_image = cv2.imread(f"{self.dataset_path}/images/{image_name}{img_ext}")
            depth_image = np.array(o3d.io.read_image(f"{self.dataset_path}/{depth_folder}/{depth_image_name}.png")).astype(np.float32)
        elif dataset == "tum":
            rgb_folder = os.path.join(self.dataset_path, "rgb")
            depth_folder = os.path.join(self.dataset_path, "depth")
            rgb_file = os.listdir(rgb_folder)[0]
            depth_file = os.listdir(depth_folder)[0]
            rgb_image = cv2.imread(os.path.join(rgb_folder, rgb_file))
            depth_image = np.array(o3d.io.read_image(os.path.join(depth_folder, depth_file))).astype(np.float32)
        elif dataset == "scannet":
            color_folder = os.path.join(self.dataset_path, "color")
            depth_folder = os.path.join(self.dataset_path, "depth")
            color_files = sorted([f for f in os.listdir(color_folder) if f.endswith('.jpg')],
                                key=lambda x: int(os.path.splitext(x)[0]))
            depth_files = sorted([f for f in os.listdir(depth_folder) if f.endswith('.png')],
                                key=lambda x: int(os.path.splitext(x)[0]))
            rgb_image = cv2.imread(os.path.join(color_folder, color_files[0]))
            depth_image = np.array(o3d.io.read_image(os.path.join(depth_folder, depth_files[0]))).astype(np.float32)
            # The RGB image is resized to the resolution of the depth image
            depth_h, depth_w = depth_image.shape
            rgb_image = cv2.resize(rgb_image, (depth_w, depth_h))

        return rgb_image, depth_image

    def set_downsample_filter_multires(self, downsample_scale):
        """Pixel indices of the regular sampling grid and of a grid twice as coarse, with the pixel rays (x/z, y/z)"""
        sample_interval = downsample_scale
        sample_interval_sparse = downsample_scale*2

        h_val = sample_interval * torch.arange(0,int(self.H/sample_interval)+1)
        h_val = h_val-1
        h_val[0] = 0
        h_val = h_val*self.W
        a, b = torch.meshgrid(h_val, torch.arange(0,self.W,sample_interval))
        # a tuple, for tensor indexing
        pick_idxs = ((a+b).flatten(),)
        v, u = torch.meshgrid(torch.arange(0,self.H), torch.arange(0,self.W))
        u = u.flatten()[pick_idxs]
        v = v.flatten()[pick_idxs]

        x_pre = (u-self.cx)/self.fx
        y_pre = (v-self.cy)/self.fy

        h_val_sparse = sample_interval_sparse * torch.arange(0,int(self.H/sample_interval_sparse)+1)
        h_val_sparse = h_val_sparse-1
        h_val_sparse[0] = 0
        h_val_sparse = h_val_sparse*self.W
        a_sparse, b_sparse = torch.meshgrid(h_val_sparse, torch.arange(0,self.W,sample_interval_sparse))
        pick_idxs_sparse = ((a_sparse+b_sparse).flatten(),)
        v_sparse, u_sparse = torch.meshgrid(torch.arange(0,self.H), torch.arange(0,self.W))
        u_sparse = u_sparse.flatten()[pick_idxs_sparse]
        v_sparse = v_sparse.flatten()[pick_idxs_sparse]

        x_pre_sparse = (u_sparse-self.cx)/self.fx
        y_pre_sparse = (v_sparse-self.cy)/self.fy

        return pick_idxs, x_pre, y_pre, pick_idxs_sparse, x_pre_sparse, y_pre_sparse

    def downsample_and_make_pointcloud(self, depth_img, rgb_img):
        colors = torch.from_numpy(rgb_img).reshape(-1,3).float()[self.downsample_idxs]/255
        z_values = torch.from_numpy(depth_img.astype(np.float32)).flatten()[self.downsample_idxs]/self.depth_scale
        filter = torch.where((z_values!=0)&(z_values<=self.depth_trunc))
        x = self.x_pre * z_values
        y = self.y_pre * z_values
        points = torch.stack([x,y,z_values], dim=-1)

        return points.numpy(), colors.numpy(), z_values.numpy(), filter[0].numpy()


if __name__ == "__main__":
    parser = ArgumentParser(description="PhysMap SLAM")

    ## Basic configuration
    parser.add_argument("--dataset_path", help="dataset path", default="dataset/Replica/room0")
    parser.add_argument("--config", help="camera file", default="configs/Replica/caminfo.txt")
    parser.add_argument("--output_path", help="output path", default="output/room0")
    parser.add_argument("--save_results", action='store_true', default=None)
    parser.add_argument("--given_poses", action="store_true", default=False,
                        help="use the camera poses of <dataset_path>/traj.txt (one row-major 4x4 camera-to-world matrix per frame) instead of the tracked poses")

    ## Tracking and mapping
    parser.add_argument("--keyframe_th", default=0.7)
    parser.add_argument("--keyframe_freq", type=int, default=30, help="mapping keyframe every N frames after the last tracking keyframe (run_replica.sh: 10, run_tum.sh / run_scannet.sh: 30)")
    parser.add_argument("--knn_maxd", default=99999.0)
    parser.add_argument("--overlapped_th", default=5e-4)
    parser.add_argument("--max_correspondence_distance", default=0.02)
    parser.add_argument("--trackable_opacity_th", default=0.05)
    parser.add_argument("--overlapped_th2", default=5e-5)

    ## Features
    parser.add_argument("--downsample_rate", default=10)
    # The rasterizer (submodules/diff-gaussian-rasterization-feature-32) is built with 32 feature channels,
    # so point_feature_dim must stay 32.
    parser.add_argument("--point_feature_dim", default=32)

    ## System
    parser.add_argument("--rerun_viewer", action="store_true", default=False)
    parser.add_argument("--system_fps_limit", default=15.0, help="system FPS limit")
    parser.add_argument("--max_mapping_keyframes", type=int, default=130, help="maximum number of keyframes to keep in mapping memory (lower it when GPU memory is short)")

    ## Training
    parser.add_argument("--post_training_iter", default=0, help="number of post training iterations after dataset ends")

    ## Pruning
    parser.add_argument("--lang_prune", action="store_true", default=False, help="also prune nearby, semantically similar Gaussians . Default: geometric pruning only")
    parser.add_argument("--dist_threshold", default=0.05, help="distance threshold for language-based pruning")
    parser.add_argument("--sim_threshold", default=0.92, help="similarity threshold for language-based pruning")
    parser.add_argument("--max_sample_size", default=3000, type=int, help="maximum sample size for language-based pruning")
    parser.add_argument("--prune_min_opacity", default=0.005, help="min opacity threshold for geometric pruning (raise to make geo pruning aggressive)")
    parser.add_argument("--prune_th", default=-1.0, help="size pruning extent override (lower=more aggressive size pruning); -1 uses dataset default")
    parser.add_argument("--sample_ratio", default=0.1, type=float, help="sample ratio for language-based pruning")
    parser.add_argument("--k_nearest", default=100, type=int, help="k nearest neighbors for language-based pruning")

    ## TSDF mesh, object map and physics map
    parser.add_argument("--enable_tsdf", action="store_true", default=True, help="online TSDF mesh mapping (default: True)")
    parser.add_argument("--disable_tsdf", dest="enable_tsdf", action="store_false", help="disable TSDF mesh mapping")
    parser.add_argument("--tsdf_voxel_size", default=0.02, type=float, help="TSDF voxel size in meters")
    parser.add_argument("--enable_instance_tsdf", action="store_true", default=False, help="per-object instance TSDF and support graph in a separate process (GT instance maps or SAM2 masks)")
    parser.add_argument("--physics_online", action="store_true", default=False, help="online physics map on the Gaussians (needs --enable_instance_tsdf); writes instances/physics_online.json")
    parser.add_argument("--instance_mask_dir", default="auto", type=str, help="GT instance mask dir; 'auto' = use <dataset_path>/gt_instance if present, 'none' = force SAM2")
    parser.add_argument("--sam2_ckpt", default="weights/sam2.1_hiera_base_plus.pt", type=str, help="SAM2 checkpoint (SAM2 mask mode, runs in the object mapping process)")

    ## Loop closing
    parser.add_argument("--enable_loop_closing", action="store_true", default=True, help="enable loop closing (default: True, all scenes)")
    parser.add_argument("--disable_loop_closing", dest="enable_loop_closing", action="store_false", help="disable loop closing")
    parser.add_argument("--geo_only", action="store_true", default=False, help="geometry stage: tracking + RGB/depth mapping, no DINOv3 features")
    parser.add_argument("--loop_detector", default="auto", choices=["auto", "geo", "lang"],
                        help="loop candidate detection: lang = DINOv3 codebook histograms, geo = projection overlap of past keyframe map points, auto = geo with --geo_only else lang")
    parser.add_argument("--material_loop", action="store_true", default=False,
                        help="coarse loop registration by reprojecting the material probabilities of the Gaussians into the new keyframe, then G-ICP")
    parser.add_argument("--edge_weight", help="weight of the matching factor of the edge points in the tracker (0 disables it)", default=-1)
    parser.add_argument("--sparse_weight", default=1.0, help="weight of the matching factor of the sparse source points in the tracker (0 disables it)")
    parser.add_argument("--edge_targets", type=int, default=1, choices=[0, 1],
                        help="1: the map Gaussians on depth edges form a second target set for the edge factor. "
                             "0: one target set, and map Gaussians below about 3 cm get an isotropic covariance")
    parser.add_argument("--source_cov_norm", default="max", choices=["max", "mid"],
                        help="singular value that normalises the covariances of the source points: the largest or the middle one")
    parser.add_argument("--n_trackable_keyframes", default=25)
    parser.add_argument("--pose_lr_rate", default=0.5)
    parser.add_argument("--loopclosing_global_correspondence_distance", default=0.5)
    parser.add_argument("--loopclosing_local_correspondence_distance", default=0.5)
    parser.add_argument("--loop_constraint_noise", default=1e-3)
    parser.add_argument("--loop_closing_start", default=25)

    args = parser.parse_args()

    slam = PhysMapSLAM(args)
    slam.run()
