import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
from opencood.models.bev_pool import bev_pool

def gen_dx_bx(xbound, ybound, zbound, device=None):
    dx = torch.tensor([row[2] for row in [xbound, ybound, zbound]],device=device)
    bx = torch.tensor([row[0] + row[2] / 2.0 for row in [xbound, ybound, zbound]],device=device)
    nx = torch.tensor(
        [(row[1] - row[0]) / row[2] for row in [xbound, ybound, zbound]],
        dtype=torch.long
    )
    return dx, bx, nx

class LSSProjection(nn.Module):
    def __init__(self, opacity_value=1.0,use_bevfusion=True, dbound =[-2.0, 0.0, 90] , of_h_w=[512, 512], original_size=[1200, 1920]):
        super().__init__()
        self.opacity_value = opacity_value
        self.use_bevfusion = use_bevfusion
        self.dbound = dbound
        self.D = self.dbound[2]
        self.oih = original_size[0]
        self.oiw = original_size[1]
        self.ofh = of_h_w[0]
        self.ofw = of_h_w[1]
        self.scale_x = self.ofw / self.oiw
        self.scale_y = self.ofh / self.oih
        self.depthnet = nn.Conv2d(64, self.D + 64, 1)

    def adjust_intrinsics(self, intrinsics):

        B = intrinsics.shape[0]
        scale_x = self.scale_x
        scale_y = self.scale_y

        intrinsics_adj = intrinsics.clone()
        intrinsics_adj[:, 0, 0] *= scale_x  # fx
        intrinsics_adj[:, 1, 1] *= scale_y  # fy
        intrinsics_adj[:, 0, 2] *= scale_x  # cx
        intrinsics_adj[:, 1, 2] *= scale_y  # cy

        return intrinsics_adj

    def convert_extrinsics_lidar2cam_to_cam2world(self, extrinsics):

        extrinsics_adj = torch.inverse(extrinsics)
        return extrinsics_adj
    
    def get_denorm(self,lidar2cam):

        B = lidar2cam.shape[0]
        device = lidar2cam.device

        # [3, 4] -> 3 ground points in homogeneous coords
        ground_points = torch.tensor([[0.0, 0.0, 0.0, 1.0],
                                    [0.0, 1.0, 0.0, 1.0],
                                    [1.0, 1.0, 0.0, 1.0]], device=device).T  # [4, 3]

        ground_points = ground_points.unsqueeze(0).expand(B, 4, 3)  # [B, 4, 3]
        transformed = torch.bmm(lidar2cam, ground_points)  # [B, 4, 3]
        points = transformed[:, :3, :].permute(0, 2, 1)  # [B, 3, 3]

        v1 = points[:, 1] - points[:, 0]  # [B, 3]
        v2 = points[:, 2] - points[:, 0]
        normal = torch.cross(v1, v2, dim=1)  # [B, 3]
        normal = F.normalize(normal, dim=1)  # 单位化

        d = -torch.sum(normal * points[:, 0], dim=1, keepdim=True)  # [B, 1]
        denorm = torch.cat([normal, d], dim=1)  # [B, 4]
        return denorm
    
    
    def create_frustum(self, D, H, W):

        ogfh, ogfw = self.ofh, self.ofw
        dowsample_factior = int(ogfh / H)
        fh, fw = ogfh // dowsample_factior, ogfw // dowsample_factior

        xs = np.linspace(0, ogfw - 1, fw)
        ys = np.linspace(0, ogfh - 1, fh)  
        xs, ys = np.meshgrid(xs, ys)
        zs = np.ones_like(xs)
        ws = np.ones_like(xs)

        rays = torch.from_numpy(np.stack([xs, ys, zs, ws], axis=-1).astype(np.float32)) # [H, W, 4]
        d_start, d_end = 0, 1

        alpha = 1.5
        d_coords = torch.arange(D, dtype=torch.float32) / D
        d_coords = torch.pow(d_coords, alpha)
        d_coords = d_start + d_coords * (d_end - d_start)
        d_coords = d_coords.view(-1, 1, 1).expand(-1, fh, fw).to(torch.float32)  # [D, H, W]


        x_coords = torch.linspace(0, ogfw - 1, fw, dtype=torch.float).view(1, 1, fw).expand(D, fh, fw)
        y_coords = torch.linspace(0, ogfh - 1, fw, dtype=torch.float).view(1, fh, 1).expand(D, fh, fw)
        padding = torch.ones_like(d_coords)

        frustum = torch.stack((x_coords, y_coords, d_coords, padding), -1)  # [D, H, W, 4]
        return frustum, rays  
    
    def bev_pool(self,geom_coods, feats, cam_range):
        device = geom_coods.device
        B, D, H, W, C = feats.shape
        Nprime = B * D * H * W
        xbound, ybound, zbound = cam_range 
        dx, bx, nx = gen_dx_bx(xbound, ybound, zbound, device=device)
        dx = nn.Parameter(dx, requires_grad=False)
        bx = nn.Parameter(bx, requires_grad=False)
        nx = nn.Parameter(nx, requires_grad=False)
       


        # flatten feats
        feats = feats.reshape(Nprime, C)
       

        # flatten indices
        geom_coods = ((geom_coods - (bx - dx / 2.0)) / dx).long()
        geom_coods = geom_coods.view(Nprime,3)
        batch_ix = torch.cat(
            [
                torch.full([Nprime // B, 1], ix, device=feats.device, dtype=torch.long)
                    for ix in range(B)
            ]
        )
        geom_coods = torch.cat((geom_coods, batch_ix), 1)
     
        kept = (
            (geom_coods[:, 0] >= 0)
            & (geom_coods[:, 0] < nx[0])
            & (geom_coods[:, 1] >= 0)
            & (geom_coods[:, 1] < nx[1])
            & (geom_coods[:, 2] >= 0)
            & (geom_coods[:, 2] < nx[2])
        )
        feats = feats[kept]
        geom_coods = geom_coods[kept]
        

        feats = bev_pool(feats, geom_coods, B, nx[2], nx[0], nx[1])
        final = torch.cat(feats.unbind(dim=2), 1)
        return final
    
    def bevfusion_projection(self, image_feats, intrinsics, extrinsics, bev_shape, cam_range, denorm):

        B, C, H, W = image_feats.shape
        device = image_feats.device
        D = self.D

 
        self.depthnet = self.depthnet.to(device)
        x = self.depthnet(image_feats)  # [B, D+C, H, W]
        depth_prob = F.softmax(x[:, :D], dim=1)  # [B, D, H, W]
        img_feat = x[:, D:]                     # [B, C, H, W]

        volume = depth_prob.unsqueeze(1) * img_feat.unsqueeze(2)  # [B, C, D, H, W]
        volume = volume.permute(0, 2, 3, 4, 1).contiguous()        # [B, D, H, W, C]
        # volume = volume.view(B, -1, C)                             # [B, D*H*W, C]

 
        frustum, rays = self.create_frustum(D, H, W) 
        frustum = frustum.to(device)  # [D, H, W, 4]
        rays = rays.to(device)        # [H, W, 4]


        lidar2cam = extrinsics.inverse()  # [B, 4, 4]

        intrinsics_scale = self.adjust_intrinsics(intrinsics) # [B, 3, 3]
        K_4x4 = torch.eye(4, device=device).unsqueeze(0).repeat(B, 1, 1)  # [B, 4, 4]
        K_4x4[:, :3, :3] = intrinsics_scale  # [B, 4, 4]
        k_inv = K_4x4.inverse()  # [B, 4, 4]

        O = (lidar2cam @ torch.tensor([0, 0, 0, 1], dtype=torch.float32, device=device).view(1, 4, 1).expand(B, 4, 1))[..., :3, 0].view(B, 1, 1, 3, 1)  # [B, 1, 1, 3, 1]

        n = (denorm[:, :3] / torch.norm(denorm[:, :3], dim=1, keepdim=True)).view(B, 1, 1, 1, 3)  # [B, 1, 1, 1, 3]
        P0 = O + self.dbound[0] * n.view(B, 1, 1, 3, 1)  # [B, 1, 1, 3, 1]
        P1 = O + self.dbound[1] * n.view(B, 1, 1, 3, 1)  # [B, 1, 1, 3, 1]


        rays = (rays.to(device).view(1, H, W, 4) @ k_inv.permute(0, 2, 1).unsqueeze(1))[..., :3]  # [B, H, W, 4]
        dirs = (rays / torch.norm(rays, dim=-1, keepdim=True)).unsqueeze(-1)  # [B, H, W, 4, 1]
 

        tmp_0 = (n @ P0) / (n @ dirs)
        tmp_1 = (n @ P1) / (n @ dirs)
        tmp_diff  = tmp_0 - tmp_1

        points_cam = frustum.view(1, D, H, W, 4).repeat(B, 1, 1, 1, 1)
        points_cam[..., 2] = (tmp_0.view(B, 1, H, W) - points_cam[..., 2] * tmp_diff.view(B, 1, H, W)) * dirs[..., 2, 0].view(B, 1, H, W)

        scale_matrix = torch.eye(4, device=intrinsics.device).unsqueeze(0).repeat(B, 1, 1)
        scale_matrix[:, 0, 0] *= self.scale_x  
        scale_matrix[:, 1, 1] *= self.scale_y  

        points_cam = points_cam @ scale_matrix.inverse().permute(0, 2, 1).reshape(B, 1, 1, 4, 4)  # [B, D, H, W, 4]
        points_cam[..., :2] *= points_cam[..., [2]] #

        intri_homo = torch.eye(4, device=intrinsics.device).unsqueeze(0).repeat(B, 1, 1)
        intri_homo[:, :3, :3] = intrinsics

        matrix = extrinsics @ intri_homo.inverse()  # [B, 4, 4]
        points_cam= (points_cam @ matrix.permute(0, 2, 1).reshape(B, 1, 1, 4, 4) )[..., :3]  # [B, D, H, W, 3]

        bev_feat = self.bev_pool(points_cam, volume, cam_range)  # [B, C, H_bev, W_bev]
        
        return bev_feat
    
    def forward(self, image_feats, lidar_tensor, intrinsics, extrinsics, bev_shape, pc_range):
        """
        Args:
            image_feats (Tensor): [B, C, H, W]
            lidar_tensor (Tensor): [B, N, 5]
            intrinsics (Tensor): [B, 3, 3]
            extrinsics (Tensor): [B, 4, 4]

        Returns:
            bev_feat (Tensor): [B, C, H_bev, W_bev]
        """
        B, _, H, W = image_feats.shape
        cam2lidar = self.convert_extrinsics_lidar2cam_to_cam2world(extrinsics)
        denorms = self.get_denorm(extrinsics)
        
        if self.use_bevfusion:
            bev_feat = self.bevfusion_projection(image_feats, intrinsics, cam2lidar, bev_shape, pc_range, denorms)
            bev_feat = F.interpolate(bev_feat,size=(400,400),mode='bilinear',align_corners=False)
            return bev_feat
        