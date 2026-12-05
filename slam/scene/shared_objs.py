import torch
import numpy as np
import torch.nn as nn
import copy
import math


def get_semantic_feature(rgb_image):
    """DINOv3 ViT-L/16 patch features (1024, 48, 48) of an RGB frame."""
    from utils.dino_features import extract
    return extract(rgb_image)


def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
    Rt = torch.zeros((4, 4))
    Rt[:3, :3] = R
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0

    return Rt


def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P

def getProjectionMatrix2(znear, zfar, cx, cy, fx, fy, W, H):
    left = ((2 * cx - W) / W - 1.0) * W / 2.0
    right = ((2 * cx - W) / W + 1.0) * W / 2.0
    top = ((2 * cy - H) / H + 1.0) * H / 2.0
    bottom = ((2 * cy - H) / H - 1.0) * H / 2.0
    left = znear / fx * left
    right = znear / fx * right
    top = znear / fy * top
    bottom = znear / fy * bottom
    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)

    return P

def skew_sym_mat(x):
    device = x.device
    dtype = x.dtype
    ssm = torch.zeros(3, 3, device=device, dtype=dtype)
    ssm[0, 1] = -x[2]
    ssm[0, 2] = x[1]
    ssm[1, 0] = x[2]
    ssm[1, 2] = -x[0]
    ssm[2, 0] = -x[1]
    ssm[2, 1] = x[0]
    return ssm

def SO3_exp(theta):
    device = theta.device
    dtype = theta.dtype

    W = skew_sym_mat(theta)
    W2 = W @ W
    angle = torch.norm(theta)
    I = torch.eye(3, device=device, dtype=dtype)
    if angle < 1e-5:
        return I + W + 0.5 * W2
    else:
        return (
            I
            + (torch.sin(angle) / angle) * W
            + ((1 - torch.cos(angle)) / (angle**2)) * W2
        )

def V(theta):
    dtype = theta.dtype
    device = theta.device
    I = torch.eye(3, device=device, dtype=dtype)
    W = skew_sym_mat(theta)
    W2 = W @ W
    angle = torch.norm(theta)
    if angle < 1e-5:
        V = I + 0.5 * W + (1.0 / 6.0) * W2
    else:
        V = (
            I
            + W * ((1.0 - torch.cos(angle)) / (angle**2))
            + W2 * ((angle - torch.sin(angle)) / (angle**3))
        )
    return V

def SE3_exp(tau):
    dtype = tau.dtype
    device = tau.device

    rho = tau[:3]
    theta = tau[3:]
    R = SO3_exp(theta)
    t = V(theta) @ rho

    T = torch.eye(4, device=device, dtype=dtype)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

class SharedGaussians(nn.Module):
    def __init__(self, num_points):
        super().__init__()
        self.xyz = torch.zeros((num_points, 3)).float().cuda()
        self.colors = torch.zeros((num_points, 3)).float().cuda()
        self.rots = torch.zeros((num_points, 4)).float().cuda()
        self.scales = torch.zeros((num_points, 3)).float().cuda()
        self.z_values = torch.zeros((num_points)).float().cuda()
        self.trackable_filter = torch.zeros((num_points)).long().cuda()
        self.using_idx = torch.zeros((1)).int().cuda()
        self.filter_size = torch.zeros((1)).int().cuda()
        self.zero_filter = torch.zeros((num_points)).long().cuda()
        self.zero_filter_size = torch.zeros((1)).int().cuda()
        self.edge_mask = torch.zeros((num_points)).long().cuda()
        self.edge_mask_size = torch.zeros((1)).int().cuda()

    def input_values(self, new_xyz, new_colors, new_rots, new_scales, new_z_values, new_trackable_filter, new_zero_filter, new_edge_mask):
        # on CPU memory
        self.using_idx[0] = new_xyz.shape[0]
        self.xyz[:self.using_idx[0],:] = new_xyz
        self.colors[:self.using_idx[0],:] = new_colors
        self.rots[:self.using_idx[0],:] = new_rots
        self.scales[:self.using_idx[0],:] = new_scales
        self.z_values[:self.using_idx[0]] = new_z_values
        
        self.filter_size[0] = new_trackable_filter.shape[0]
        self.trackable_filter[:self.filter_size[0]] = new_trackable_filter
        
        self.zero_filter_size[0] = new_zero_filter.shape[0]
        self.zero_filter[:self.zero_filter_size[0]] = new_zero_filter
        
        self.edge_mask_size[0] = new_edge_mask.shape[0]
        self.edge_mask[:self.edge_mask_size[0]] = new_edge_mask
    
    def get_values(self):
        return  copy.deepcopy(self.xyz[:self.using_idx[0],:]),\
                copy.deepcopy(self.colors[:self.using_idx[0],:]),\
                copy.deepcopy(self.rots[:self.using_idx[0],:]),\
                copy.deepcopy(self.scales[:self.using_idx[0],:]),\
                copy.deepcopy(self.z_values[:self.using_idx[0]]),\
                copy.deepcopy(self.trackable_filter[:self.filter_size[0]]),\
                copy.deepcopy(self.zero_filter[:self.zero_filter_size[0]]),\
                copy.deepcopy(self.edge_mask[:self.edge_mask_size[0]])

class SharedTargetPoints(nn.Module):
    def __init__(self, num_points):
        super().__init__()
        self.num_points = num_points
        self.xyz = torch.zeros((num_points, 3)).float()
        self.rots = torch.zeros((num_points, 4)).float()
        self.scales = torch.zeros((num_points, 3)).float()
        self.using_idx = torch.zeros((1)).int()
        self.edge_mask = torch.zeros((num_points)).long()

    def input_values(self, new_xyz, new_rots, new_scales, new_edge_mask):
        self.using_idx[0] = new_xyz.shape[0]
        if self.using_idx[0]>self.num_points:
            print("Too many target points")
        self.xyz[:self.using_idx[0],:] = new_xyz
        self.rots[:self.using_idx[0],:] = new_rots
        self.scales[:self.using_idx[0],:] = new_scales
        self.edge_mask[:self.using_idx[0]] = new_edge_mask
    

    def get_values_np(self):
        return  copy.deepcopy(self.xyz[:self.using_idx[0],:].numpy()),\
                copy.deepcopy(self.rots[:self.using_idx[0],:].numpy()),\
                copy.deepcopy(self.scales[:self.using_idx[0],:].numpy()),\
                copy.deepcopy(self.edge_mask[:self.using_idx[0]].numpy())

class SharedCam(nn.Module):
    def __init__(self, FoVx, FoVy, image, depth_image,
                 cx, cy, fx, fy,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, extract_features=True):
        super().__init__()
        
        self.device = "cuda"
        self.cam_idx = torch.zeros((1)).int()
        self.R = torch.eye(3,3).float()
        self.t = torch.zeros((3)).float()
        self.FoVx = torch.tensor([FoVx])
        self.FoVy = torch.tensor([FoVy])
        self.image_width = torch.tensor([image.shape[1]])
        self.image_height = torch.tensor([image.shape[0]])
        self.cx = torch.tensor([cx])
        self.cy = torch.tensor([cy])
        self.fx = torch.tensor([fx])
        self.fy = torch.tensor([fy])
        self.extract_features = extract_features   # False in the geo stage: no DINOv3 at all
        self.c2w = torch.eye(4,4).float()
        
        self.original_image = torch.from_numpy(image).float().permute(2,0,1)/255
        self.original_depth_image = torch.from_numpy(depth_image).float().unsqueeze(0)

        # Shared buffer for the current keyframe's DINOv3 feature. Only its shape is needed here: running the extractor
        # would load DINOv3 into the main process's GPU memory (1.3 GB) for nothing, the tracker fills the buffer.
        if extract_features:
            from utils.dino_features import feature_shape
            self.semantic_feature_image = torch.zeros(feature_shape(), dtype=torch.float16)
        else:
            self.semantic_feature_image = None


        if self.semantic_feature_image is not None:
            self.semantic_height = torch.tensor([self.semantic_feature_image.shape[1]])
            self.semantic_width = torch.tensor([self.semantic_feature_image.shape[2]])
        else:
            self.semantic_height = torch.tensor([0])
            self.semantic_width = torch.tensor([0])
        
        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = getWorld2View2(self.R, self.t, trans, scale).transpose(0, 1)
        self.projection_matrix = getProjectionMatrix2(
            znear=self.znear,
            zfar=self.zfar,
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            W=self.image_width,
            H=self.image_height,
        ).transpose(0, 1)
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        
        
    def update_pose(self):
        tau = torch.cat([self.cam_trans_delta, self.cam_rot_delta], axis=0)

        T_w2c = torch.eye(4, device=tau.device)
        T_w2c[0:3, 0:3] = self.R
        T_w2c[0:3, 3] = self.t
        

        new_w2c = SE3_exp(tau) @ T_w2c

        new_R = new_w2c[0:3, 0:3]
        new_T = new_w2c[0:3, 3]


        self.update_RT(new_R, new_T)
        
        self.update_matrix()

        with torch.no_grad():
            self.cam_rot_delta.data.fill_(0)
            self.cam_trans_delta.data.fill_(0)
            
            self.cam_trans_delta.grad.zero_()
            self.cam_rot_delta.grad.zero_()
    
    def update_RT(self, R, t):
        self.R[:,:] = R.to(device=self.device)
        self.t[:] = t.to(device=self.device)
        
        w2c = torch.eye(4,4)
        w2c[:3,:3] = self.R
        w2c[:3,3] = self.t
        self.c2w[:,:] = w2c.inverse()
    
    def update_matrix(self):
        self.world_view_transform[:,:] = getWorld2View2(self.R, self.t, self.trans, self.scale).transpose(0, 1)
        self.full_proj_transform[:,:] = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center[:] = self.world_view_transform.inverse()[3, :3]
    
    def setup_cam(self, R, t, rgb_img, depth_img):
        # Set pose, projection matrix
        c2w = torch.eye(4,4)
        c2w[:3,:3] = torch.from_numpy(R)
        c2w[:3,3] = torch.from_numpy(t)
        self.c2w[:,:] = c2w
        
        w2c = c2w.inverse()
        
        self.R[:,:] = w2c[:3,:3]
        self.t[:] = w2c[:3,3]
        
        self.update_matrix()
        
        # Update image
        self.original_image[:,:,:] = torch.from_numpy(rgb_img).float().permute(2,0,1)/255
        self.original_depth_image[:,:,:] = torch.from_numpy(depth_img).float().unsqueeze(0)

        if self.extract_features:   # live DINOv3 on the keyframe RGB (tracker process, keyframes only)
            self.semantic_feature_image[:,:,:] = get_semantic_feature(rgb_img)


    def get_semantic_feature_cuda(self):
        """Get semantic feature moved to CUDA device"""
        if self.semantic_feature_image is not None:
            return self.semantic_feature_image.cuda()
        else:
            return None
    
    def on_cuda(self):
        self.world_view_transform = self.world_view_transform.cuda()
        self.projection_matrix = self.projection_matrix.cuda()
        self.full_proj_transform = self.full_proj_transform.cuda()
        self.camera_center = self.camera_center.cuda()
        
        self.R = self.R.cuda()
        self.t = self.t.cuda()
        
        self.original_image = self.original_image.cuda()
        self.original_depth_image = self.original_depth_image.cuda()
        # Pin memory for efficient transfer to GPU when needed
        if self.semantic_feature_image is not None:
            self.semantic_feature_image = self.semantic_feature_image.pin_memory()
            
        self.cam_rot_delta = torch.zeros(3, requires_grad=True, device="cuda", dtype=torch.float32)
        self.cam_trans_delta = torch.zeros(3, requires_grad=True, device="cuda", dtype=torch.float32)


class CNN_decoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        
        # Define the convolutional layers
        # wider hidden for the 1024-D teacher: a 128-wide hidden layer
        # bottlenecks the 32 -> 1024 decode
        hidden = 256 if output_dim > 768 else 128
        self.conv1 = nn.Conv2d(input_dim, hidden, kernel_size=1).cuda()
        self.conv2 = nn.Conv2d(hidden, output_dim, kernel_size=1).cuda()
        
        # ReLU activation function
        self.relu = nn.ReLU()
        
        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.0001)
        
        # Store inverse matrices for each layer
        self.conv1_invmatrix = torch.linalg.pinv(self.conv1.weight.data.squeeze(-1).squeeze(-1))
        self.conv2_invmatrix = torch.linalg.pinv(self.conv2.weight.data.squeeze(-1).squeeze(-1))

    def forward(self, x):
        # input_dim -> 128
        x = self.conv1(x)
        x = self.relu(x)
        
        # 128 -> output_dim
        x = self.conv2(x)
        
        return x

        


