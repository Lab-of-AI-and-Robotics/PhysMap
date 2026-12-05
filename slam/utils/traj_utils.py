import glob
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation


class TrajManager:
    def __init__(self, which_dataset, dataset_path):
        """Reference camera poses of a sequence (camera-to-world, one 4x4 matrix per frame).

        which_dataset : "replica", "tum", "scannet" or "custom" (own captures, with or without poses)
        dataset_path  : folder of the sequence"""
        self.which_dataset = which_dataset
        self.dataset_path = dataset_path

        if self.which_dataset == "tum":
            self.gt_poses = self.tum_load_poses(self.dataset_path + '/traj.txt')
        elif self.which_dataset == "replica":
            self.gt_poses = self.replica_load_poses(self.dataset_path + '/traj.txt')
        elif self.which_dataset == "scannet":
            self.gt_poses = self.scannet_load_poses(os.path.join(self.dataset_path, 'pose'))
        elif self.which_dataset == "custom" and os.path.isfile(os.path.join(self.dataset_path, "traj.txt")):
            # Poses of an external odometry, one row-major 4x4 camera-to-world matrix per line (used by --given_poses)
            self.gt_poses = self.replica_load_poses(os.path.join(self.dataset_path, "traj.txt"))
            print(f"Custom dataset: loaded {len(self.gt_poses)} given poses from traj.txt")
        elif self.which_dataset == "custom":
            # No reference poses: one identity per image, only the number of frames is used
            images_folder = os.path.join(self.dataset_path, "images")
            if os.path.exists(images_folder):
                image_files = [f for f in os.listdir(images_folder) if f.endswith('.png') or f.endswith('.jpg')]
                num_images = len(image_files)
                self.gt_poses = [np.eye(4) for _ in range(num_images)]
                print(f"Custom dataset: Initialized {num_images} poses (no GT available)")
            else:
                self.gt_poses = [np.eye(4)]
                print("Warning: images folder not found, using single pose")
        else:
            print("Unknown dataset!")
            sys.exit()

    def replica_load_poses(self, path):
        poses = []
        with open(path, "r") as f:
            lines = f.readlines()
        for i in range(len(lines)):
            line = lines[i]
            c2w = np.array(list(map(float, line.split()))).reshape(4, 4)
            poses.append(c2w)
        return np.array(poses)

    def pose_matrix_from_quaternion(self, pvec):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(pvec[3:]).as_matrix()
        pose[:3, 3] = pvec[:3]
        return pose

    def tum_load_poses(self, path):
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

        self.color_paths, poses, self.depth_paths, = [], [], []
        for ix in indicies:
            (i, j, k) = associations[ix]
            self.color_paths += [os.path.join(self.dataset_path, image_data[i, 1])]
            self.depth_paths += [os.path.join(self.dataset_path, depth_data[j, 1])]
            c2w = self.pose_matrix_from_quaternion(pose_vecs[k])
            poses += [c2w]
        
        return np.array(poses)
    
    def parse_list(self, filepath, skiprows=0):
        data = np.loadtxt(filepath, delimiter=' ',
                          dtype=np.unicode_, skiprows=skiprows)
        return data
    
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
    
    def scannet_load_poses(self, path):
        """One .txt file per frame with a 4x4 camera-to-world matrix"""
        poses = []
        pose_paths = sorted(glob.glob(os.path.join(path, '*.txt')),
                            key=lambda x: int(os.path.basename(x)[:-4]))
        for pose_path in pose_paths:
            with open(pose_path, "r") as f:
                lines = f.readlines()
            ls = []
            for line in lines:
                l = list(map(float, line.split(' ')))
                ls.append(l)
            c2w = np.array(ls).reshape(4, 4)
            # Flip the y and z axes of the camera
            c2w[:3, 1] *= -1
            c2w[:3, 2] *= -1
            poses.append(c2w)
        return np.array(poses)
