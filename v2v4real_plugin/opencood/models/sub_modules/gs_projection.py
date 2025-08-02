import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from einops import rearrange, repeat
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from opencood.utils.viz_depth import visualize_weighted_depth

class GSProjection(nn.Module):
    def __init__(self,
                 embed_dims=128, 
                 depth_num = 64,    
                 opacity_filter = 0.05,  
                 error_tolerance = 1.0,  
                 img_h = 512,
                 img_w = 512,
                 depth_start = 1,  
                 depth_max = 61  
                 ): 
        super().__init__()

        self.depth_num = depth_num
        self.opacity_filter = opacity_filter

        self.error_tolerance = error_tolerance
        self.lambda_max = 1.5
        self.wd_lambda = 1e-4
        self.lambda_mlp = nn.Sequential(
                nn.Linear(12, 32), nn.ReLU(inplace=True),
                nn.Linear(32, 1)   
        )
        self.img_h = img_h
        self.img_w = img_w
        self.depth_start = depth_start
        self.depth_max = depth_max
        self.min_f = 2650
        self.max_f = 2750
        self.depth_head = nn.Sequential(
            nn.Conv2d(embed_dims, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, depth_num, kernel_size=1)  
        )

        self.gs_render = GaussianRenderer(embed_dims, opacity_filter)

        bins = self.init_bin_centers()
        self.register_buffer('bins', bins, persistent=False)
    
    def init_bin_centers(self):
        """
        Initialize the bin centers for depth projection.
        """
        depth_range = self.depth_max - self.depth_start
        interval = depth_range / self.depth_num
        interval = interval * torch.ones((self.depth_num + 1))
        interval[0] = self.depth_start
        bin_edges  = torch.cumsum(interval, 0)
        bins_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        return bins_centers
    
    def pred_depth(self, lidar2img, depth, coords_3d=None, true_depth=None):
        # B, C, H, W = depth.shape
        depth_prob = depth.softmax(1)  # B depth H W
        if coords_3d is None:
            coords_3d, coords_d = get_pixel_coords_3d(self.bins, 
                                                      depth_prob, 
                                                      lidar2img, 
                                                      depth_num = self.depth_num, 
                                                      depth_start = self.depth_start, 
                                                      depth_max = self.depth_max, 
                                                      img_h = self.img_h, 
                                                      img_w = self.img_w,
                                                      true_depth=true_depth
                                                      )
            coords_3d = rearrange(coords_3d, 'b w h d c -> b d h w c')
        
        
        pred_coords_3d = (depth_prob.unsqueeze(-1) * coords_3d).sum(1)  # B H W 3
        

        delta_3d = pred_coords_3d.unsqueeze(1) - coords_3d  # B 1 H W 3
        cov = (depth_prob.unsqueeze(-1).unsqueeze(-1) * (delta_3d.unsqueeze(-1) @ delta_3d.unsqueeze(-2))).sum(1)  # B H W 3 3

        return pred_coords_3d, cov
    

    def geo_guided_depth(self, vis_depth, pre_height, intrinsics, extrinsics): 
        """
        Args:
            vis_depth: [B, 1, H, W] -- predicted horizontal depth d
            pre_height: [B, 1, H, W] -- predicted height H
            intrinsics: [B, 4, 4]   -- camera intrinsic matrix
            extrinsics: [B, 4, 4]   -- camera extrinsic matrix
        Returns:
            geo_guided_depth: [B, 1, H, W] -- final z depth
        """
        device = vis_depth.device
        B, D, H, W = vis_depth.shape
        
        vis_depth = torch.sigmoid(vis_depth)  # normalize d
        pre_height = torch.sigmoid(pre_height)  # normalize H

        fx = intrinsics[:, 0, 0]
        fy = intrinsics[:, 1, 1]
        cy = intrinsics[:, 1, 2]

        cy = cy.view(B, 1, 1, 1).expand(B, D, H, W)
        fy = fy.view(B, 1, 1, 1).expand(B, D, H, W)

        v_range = torch.linspace(0, H - 1, steps=H, device=device).view(1, 1, H, 1)
        v_maps = v_range.expand(B, D, H, W)
        tan_sigma = (v_maps - cy) / fy  # tan(σ)
        sigma = torch.atan(tan_sigma)

        R = extrinsics[:, :3, :3]
        pitch_rad = torch.asin(-R[:, 2, 0])  # shape: [B]
        pitch_rad = pitch_rad.view(B, 1, 1, 1)

        tan_theta_sigma = torch.tan(pitch_rad + sigma)
        sin_theta = torch.sin(pitch_rad)
        cos_theta = torch.cos(pitch_rad)

        geo_term = tan_theta_sigma * sin_theta + cos_theta  # shape: [B, 1, H, W]
        geo_guided_depth = vis_depth * geo_term - pre_height * sin_theta  # shape: [B, D, H, W]
        return geo_guided_depth
         


    def forward(self, batch_dict):
        B, _, _, _ = batch_dict['ego']['processed_image']['processed_image'].shape
        lidar2cam = batch_dict['ego']['extrinsics']
        intrinsics = batch_dict['ego']['intrinsics']
        intrinsics = adjust_intrinsics(intrinsics, original_size=[1920,1200], resize=[512, 512])

        lidar2img = torch.matmul(intrinsics, lidar2cam)  # B, 4, 4
        extr_12   = lidar2cam[:, :3, :4].reshape(B, -1)     # [B,12]
        lambda_raw  = self.lambda_mlp(extr_12)              # [B,1]
        lambda_view = self.lambda_max * torch.sigmoid(lambda_raw)  # [B,1] in [0, lambda_max]
        lambda_view = torch.clamp(lambda_view, min=0.25)
        lambda_map  = lambda_view.view(B, 1, 1, 1, 1)       #  [B,H,W,3,3]

 
        feats = batch_dict['ego']['img_feats']  
        vis_depth = batch_dict['ego']['depth']
        height = batch_dict['ego']['height']
       
        true_depth = self.geo_guided_depth(vis_depth, height, intrinsics, lidar2cam)  # [B, 1, H, W]
        depth_dist = self.depth_head(feats)  # [B, D, H, W] 
 
        opacity = batch_dict['ego']['opacity']


        means3D, cov3D = self.pred_depth(lidar2img, depth_dist, true_depth=true_depth)  
        cov3D = cov3D * lambda_map  
        cov3D = cov3D.flatten(-2, -1)
        cov3D = torch.cat((cov3D[...,0:3], cov3D[...,4:6], cov3D[...,8:9]),dim=-1)

        feats = rearrange(feats, 'b d h w -> b (h w) d', b = B)
        means3D = rearrange(means3D, 'b h w d -> b (h w) d', b = B)
        cov3D = rearrange(cov3D, 'b h w d -> b (h w) d', b = B)
        opacity = rearrange(opacity, 'b d h w -> b (h w) d', b = B)

        reg_lambda = self.wd_lambda * (lambda_raw.pow(2).mean())
        batch_dict.setdefault('loss_aux', 0.0)
        batch_dict['loss_aux'] = batch_dict['loss_aux'] + reg_lambda

        batch_dict['lambda_view'] = lambda_view.detach()

        x = self.gs_render(feats, means3D, cov3D, opacity)
        return x

class BEVCamera():
    def __init__(self, x_range = (-200, 200), y_range = (-200, 200), image_size=800):
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.image_height = image_size 
        self.image_width = image_size

        self.FoVx = self.x_max - self.x_min
        self.FoVy = self.y_max - self.y_min

        self.camera_center = torch.tensor([0, 0, 0], dtype=torch.float32)
        self.set_transform()

    def set_transform(self, h=200, w=200, h_meters=100, w_meters=100):
        
        sh = h / h_meters
        sw = w / w_meters

        self.world_view_transform = torch.tensor([
        [sw, 0., 0., 0.],  
        [0., sh, 0., 0.],  
        [0., 0., 0., 0.],
        [0., 0., 0., 0.]
    ], dtype=torch.float32)
        
        self.full_proj_transform = torch.tensor([
        [sw, 0., 0., w / 2],   
        [0., sh, 0., h / 2],   
        [0.,  0., 0.,  1.],
        [0.,  0., 0.,  1.],
    ], dtype=torch.float32)

    def set_size(self, h, w):
        self.image_height = h
        self.image_width = w


class GaussianRenderer(nn.Module):
    def __init__(self, embed_dims, threshold = 0.05):
        super().__init__()
        self.viewpoint_camera = BEVCamera()    
        self.rasterizer = GaussianRasterizer()  
        self.embed_dims = embed_dims
        self.threshold = threshold

    def forward(self, feats, means3D, cov3D, opacity):

        b = feats.shape[0]
        device = means3D.device

        bev_out = []
        mask = (opacity > self.threshold)
        mask = mask.squeeze(-1)
        self.set_render_scale(800, 800, 400, 400)
        self.set_Rasterizer(device)

        for i in range(b):
            rendered, _ = self.rasterizer(
                means3D=means3D[i][mask[i]],
                means2D=None,
                shs=None,
                colors_precomp=feats[i][mask[i]],
                opacities=opacity[i][mask[i]],
                scales=None,
                rotations=None,
                cov3D_precomp=cov3D[i][mask[i]],
            )
            bev_out.append(rendered)
        
        x = torch.stack(bev_out, dim=0)  # b d h w
        num_guassians = (mask.detach().float().sum(1)).mean().cpu()
        
        return x, num_guassians
    
    @torch.no_grad()
    def set_Rasterizer(self, device):
        tanfovx = math.tan(self.viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(self.viewpoint_camera.FoVy * 0.5)

        bg_color = torch.zeros((self.embed_dims)).to(device)

        raster_settings = GaussianRasterizationSettings( 
            image_height = int(self.viewpoint_camera.image_height),
            image_width = int(self.viewpoint_camera.image_width),
            tanfovx = tanfovx,
            tanfovy = tanfovy,
            bg = bg_color,
            scale_modifier = 1.0,
            viewmatrix = self.viewpoint_camera.world_view_transform.to(device),
            projmatrix = self.viewpoint_camera.full_proj_transform.to(device),
            sh_degree=0,
            campos = self.viewpoint_camera.camera_center.to(device),
            prefiltered = False,
            debug = False
        )
        self.rasterizer.set_raster_settings(raster_settings)
    
    @torch.no_grad()
    def set_render_scale(self, h, w, h_meters, w_meters):
        self.viewpoint_camera.set_size(h, w) 
        self.viewpoint_camera.set_transform(h, w, h_meters, w_meters)


@torch.no_grad()
def get_pixel_coords_3d(
    coords_d,            
    depth_prob,          
    lidar2img,           
    depth_num = 64,
    depth_start = 1.0,
    depth_max = 61.0,
    img_h = 512,
    img_w = 512,
    true_depth=None,                 # [B, 1, H, W] 
    true_depth_is_normalized=True,  
    eps = 1e-5
):
    B, Dp, H, W = depth_prob.shape
    device = depth_prob.device
    assert Dp == coords_d.shape[0], "wrong depth bin number, expect {}, got {}"


    coords_h = torch.linspace(0, 1, H, device=device).float() * img_h   # [H]
    coords_w = torch.linspace(0, 1, W, device=device).float() * img_w   # [W]

    u = coords_w.view(W, 1, 1).expand(W, H, Dp)  # [W,H,D]
    v = coords_h.view(1, H, 1).expand(W, H, Dp)  # [W,H,D]


    base_d = coords_d.to(device).view(1, 1, 1, Dp).expand(B, W, H, Dp)  # [B,W,H,D]

    depths_out = base_d.clone()  # [B,W,H,D] 

    if true_depth is not None:
        if true_depth.dim() == 4 and true_depth.shape[1] == 1:
            true_depth_m = true_depth.squeeze(1)       # [B,H,W]
        else:
            true_depth_m = true_depth                   # [B,H,W]
        true_depth_m = true_depth_m.to(device).float()

        if true_depth_is_normalized:
            true_depth_m = depth_start + true_depth_m.clamp(0, 1) * (depth_max - depth_start)

        prob_whd = depth_prob.permute(0, 3, 2, 1)  # [B,W,H,D]
        idx = prob_whd.argmax(dim=-1, keepdim=True)  # [B,W,H,1]

        depths_out.scatter_(-1, idx, true_depth_m.unsqueeze(-1))  # 

    u_b = u.unsqueeze(0).expand(B, -1, -1, -1)  # [B,W,H,D]
    v_b = v.unsqueeze(0).expand(B, -1, -1, -1)  # [B,W,H,D]
    z_b = depths_out                             # [B,W,H,D]

    ones = torch.ones_like(z_b)
    uv_scaled = torch.stack([u_b * torch.clamp(z_b, min=eps),
                             v_b * torch.clamp(z_b, min=eps),
                             z_b,
                             ones], dim=-1)      # [B,W,H,D,4]

    img2lidar = lidar2img.inverse()  # [B,4,4]
    T = img2lidar.view(B, 1, 1, 1, 4, 4).expand(B, W, H, Dp, 4, 4)
    coords = uv_scaled.unsqueeze(-1)                               # [B,W,H,D,4,1]
    coords_3d_h = torch.matmul(T, coords)                          # [B,W,H,D,4,1]
    coords_3d = coords_3d_h.squeeze(-1)[..., :3]                   # [B,W,H,D,3]

    return coords_3d, depths_out  

@torch.no_grad()
def adjust_intrinsics(intrinsics, original_size=[1920,1200], resize=[512, 512]):
        B, _, _= intrinsics.shape
        scale_x = resize[0] / original_size[0]
        scale_y = resize[1] / original_size[1]

        intrinsics_adj = intrinsics.clone()
        intrinsics_adj[:, 0, 0] *= scale_x  # fx
        intrinsics_adj[:, 1, 1] *= scale_y  # fy
        intrinsics_adj[:, 0, 2] *= scale_x  # cx
        intrinsics_adj[:, 1, 2] *= scale_y  # cy

        # 转为齐次形式
        K_4x4 = torch.eye(4, device=intrinsics.device).unsqueeze(0).repeat(B, 1, 1)  # [B, 4, 4]
        K_4x4[:, :3, :3] = intrinsics_adj[:, :3, :3]

        return K_4x4
    