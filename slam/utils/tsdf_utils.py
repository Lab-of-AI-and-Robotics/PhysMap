import numpy as np
import open3d as o3d
import torch


class TSDFMesher:
    """Incremental TSDF fusion over keyframe depth maps.

    Runs on CPU independently of the Gaussian map (a few ms per keyframe).
    The mesh is extracted with marching cubes at save time. After a loop
    closure updates keyframe poses, rebuild() re-integrates the surviving
    keyframes with their corrected poses.
    """

    def __init__(self, H, W, fx, fy, cx, cy, voxel_size=0.02, depth_trunc=8.0):
        self.intrinsic = o3d.camera.PinholeCameraIntrinsic(W, H, fx, fy, cx, cy)
        self.voxel_size = float(voxel_size)
        self.depth_trunc = float(depth_trunc)
        self.n_integrated = 0
        self.volume = self._make_volume()

    def _make_volume(self):
        return o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=self.voxel_size,
            sdf_trunc=self.voxel_size * 4.0,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

    @staticmethod
    def _depth_to_numpy(depth):
        if isinstance(depth, torch.Tensor):
            depth = depth.detach().cpu().numpy()
        depth = np.squeeze(depth).astype(np.float32)
        return np.ascontiguousarray(np.clip(depth, 0.0, None))

    @staticmethod
    def _color_to_numpy(color, shape_hw):
        if color is None:
            return np.zeros((*shape_hw, 3), dtype=np.uint8)
        if isinstance(color, torch.Tensor):
            color = color.detach().cpu().numpy()
        if color.ndim == 3 and color.shape[0] == 3:  # (3,H,W) -> (H,W,3)
            color = color.transpose(1, 2, 0)
        if color.dtype != np.uint8:
            color = (np.clip(color, 0.0, 1.0) * 255).astype(np.uint8)
        return np.ascontiguousarray(color)

    def integrate(self, color, depth, c2w):
        """color: (3,H,W) float [0,1] tensor/array or None
        depth: (1,H,W) or (H,W) tensor/array, metric meters
        c2w:   4x4 camera-to-world tensor/array"""
        depth_np = self._depth_to_numpy(depth)
        color_np = self._color_to_numpy(color, depth_np.shape)
        if isinstance(c2w, torch.Tensor):
            c2w = c2w.detach().cpu().numpy()
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color_np), o3d.geometry.Image(depth_np),
            depth_scale=1.0, depth_trunc=self.depth_trunc,
            convert_rgb_to_intensity=False)
        self.volume.integrate(rgbd, self.intrinsic,
                              np.linalg.inv(c2w.astype(np.float64)))
        self.n_integrated += 1

    def rebuild(self, cams):
        """Re-integrate from scratch using the (loop-corrected) poses of the
        keyframes still held in mapping memory."""
        self.volume = self._make_volume()
        self.n_integrated = 0
        for cam in cams:
            self.integrate(cam.original_image, cam.original_depth_image, cam.c2w)

    def extract_mesh(self):
        mesh = self.volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        return mesh

    def save_mesh(self, path):
        mesh = self.extract_mesh()
        o3d.io.write_triangle_mesh(path, mesh)
        print(f"[TSDF] saved {path} ({self.n_integrated} kf, "
              f"{len(mesh.vertices):,} verts, {len(mesh.triangles):,} tris)")
        return mesh
