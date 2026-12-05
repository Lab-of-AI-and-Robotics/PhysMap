"""Binding of Gaussians to a tetrahedral cage.
embed():  for each Gaussian centre the tetrahedron that contains it and its barycentric weights (once). A centre outside the cage
          takes the nearest tetrahedron (the weights extrapolate).
TetGSDeformer.deform():  cage nodes of a frame -> Gaussian centres, orientations and scales (the covariance is transformed by the
          deformation gradient of the tetrahedron and decomposed again)."""
import torch


def _bary_of(points, tet_verts):
    """points (N,3), tet_verts (N,4,3) → barycentric (N,4)"""
    v0 = tet_verts[:, 0]
    Dm = (tet_verts[:, 1:] - v0[:, None]).transpose(1, 2)     # (N,3,3), columns = edges
    b = torch.linalg.solve(Dm, (points - v0).unsqueeze(-1)).squeeze(-1)
    return torch.cat([1.0 - b.sum(-1, keepdim=True), b], dim=-1)


@torch.no_grad()
def embed(means, rest_verts, tets, k_cand=24, chunk=8192, return_inside=False):
    """means (N,3), rest_verts (M,3), tets (K,4) → (tet_id (N,), bary (N,4))
    return_inside=True: (tet_id, bary, inside (N,)), inside = the centre lies in the cage"""
    device = means.device
    tets = tets.to(device)
    V = rest_verts.to(device)
    centroids = V[tets].mean(dim=1)                            # (K,3)
    chunk = max(256, min(chunk, int(2e8 // max(1, len(centroids)))))   # keep the (n,K) distance block under ~0.8 GB (large objects)

    tet_id = torch.empty(len(means), dtype=torch.long, device=device)
    bary = torch.empty(len(means), 4, device=device)
    inside_all = torch.empty(len(means), dtype=torch.bool, device=device)
    n_out = 0
    for s in range(0, len(means), chunk):
        mu = means[s:s + chunk]                                # (n,3)
        d = torch.cdist(mu, centroids)                         # (n,K)
        cand = d.topk(min(k_cand, len(centroids)), largest=False).indices  # (n,k)
        tv = V[tets[cand]]                                     # (n,k,4,3)
        b = _bary_of(mu[:, None].expand(-1, cand.shape[1], -1).reshape(-1, 3),
                     tv.reshape(-1, 4, 3)).reshape(len(mu), -1, 4)  # (n,k,4)
        inside = (b > -1e-4).all(dim=-1)                       # (n,k)
        # the first tetrahedron that contains the point, else the nearest one (extrapolation)
        first = inside.float().argmax(dim=1)
        has = inside.any(dim=1)
        pick = torch.where(has, first, torch.zeros_like(first))
        n_out += (~has).sum().item()
        idx = torch.arange(len(mu), device=device)
        tet_id[s:s + chunk] = cand[idx, pick]
        bary[s:s + chunk] = b[idx, pick]
        inside_all[s:s + chunk] = has
    print(f"[embed] {len(means)} gaussians, {n_out} outside the cage (extrapolated) "
          f"({100 * n_out / len(means):.1f}%)")
    if return_inside:
        return tet_id, bary, inside_all
    return tet_id, bary


def _quat_to_R(q):
    """(N,4) wxyz → (N,3,3)"""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


def _R_to_quat(R):
    """(N,3,3) → (N,4) wxyz (Shepperd's method)"""
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    q = torch.empty(len(R), 4, device=R.device)
    # all four branches, then the one with the largest pivot (numerically stable)
    q0 = torch.stack([1 + tr, m21 - m12, m02 - m20, m10 - m01], -1)
    q1 = torch.stack([m21 - m12, 1 + m00 - m11 - m22, m01 + m10, m02 + m20], -1)
    q2 = torch.stack([m02 - m20, m01 + m10, 1 - m00 + m11 - m22, m12 + m21], -1)
    q3 = torch.stack([m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22], -1)
    diag = torch.stack([tr, m00, m11, m22], -1)
    pick = diag.argmax(-1)
    allq = torch.stack([q0, q1, q2, q3], 1)                    # (N, 4 branches, 4)
    q = allq[torch.arange(len(R), device=R.device), pick]
    return q / q.norm(dim=-1, keepdim=True)


class TetGSDeformer:
    """Holds the binding to the rest cage and deforms the Gaussians with the cage of a frame."""

    def __init__(self, gs, rest_verts, tets, device="cuda"):
        self.device = device
        self.means0 = gs["means"].to(device)
        self.quats0 = gs["quats"].to(device)                   # wxyz
        self.scales0 = gs["scales"].to(device)
        self.opacities = gs["opacities"].to(device)
        self.colors = gs["colors"].to(device)
        self.tets = tets.to(device)
        V0 = rest_verts.to(device)

        self.tet_id, self.bary, self.inside = embed(
            self.means0, V0, self.tets, return_inside=True)
        # inverse rest edge matrix (for F)
        tv0 = V0[self.tets]                                    # (K,4,3)
        Dm = (tv0[:, 1:] - tv0[:, :1]).transpose(1, 2)         # (K,3,3)
        self.Dm_inv = torch.linalg.inv(Dm)
        # rest orientation and scale matrix A0 = R(q0) diag(s0)
        self.RS0 = _quat_to_R(self.quats0) * self.scales0[:, None, :]

    @torch.no_grad()
    def deform(self, verts):
        """verts (M,3) of the current cage -> (means, quats, scales)"""
        V = verts.to(self.device)
        tv = V[self.tets]                                      # (K,4,3)
        # centres: barycentric sum
        means = (self.bary[:, :, None] * tv[self.tet_id]).sum(dim=1)
        # deformation gradient F = Ds Dm^-1, per Gaussian
        Ds = (tv[:, 1:] - tv[:, :1]).transpose(1, 2)           # (K,3,3)
        F = torch.bmm(Ds, self.Dm_inv)[self.tet_id]            # (N,3,3)
        # covariance: Sigma' = A A^T = U S^2 U^T (SVD of A = F R0 S0)
        # -> new rotation U, new scales S (U @ Vh would not reproduce Sigma')
        A = torch.bmm(F, self.RS0)
        U, S, _ = torch.linalg.svd(A)
        # det(U) = -1 (a reflection): flip the last column, U S^2 U^T stays the same
        det = torch.det(U)
        U[:, :, 2] *= torch.where(det < 0, -1.0, 1.0)[:, None]
        quats = _R_to_quat(U)
        scales = S.clamp(min=1e-6)
        # Gaussians outside the cage are distorted by the extrapolated F (stretched, smeared):
        # they only move, orientation and scales stay
        out = ~self.inside
        if out.any():
            quats = torch.where(out[:, None], self.quats0, quats)
            scales = torch.where(out[:, None], self.scales0, scales)
        return means, quats, scales
