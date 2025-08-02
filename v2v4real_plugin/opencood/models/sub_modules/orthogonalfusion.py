import torch
import torch.nn as nn

class Orthogonalfusion(nn.Module):
    def __init__(self, in_channels_lidar = 64, in_channels_image = 128, fuse_channels = 64):
        super().__init__()
        self.image_proj = nn.Conv2d(in_channels_image, fuse_channels, kernel_size=1)
        self.attention_conv = nn.Sequential(
            nn.Conv2d(in_channels_lidar + fuse_channels, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, feat_lidar, feat_image):

        assert feat_lidar.shape[2:] == feat_image.shape[2:], "BEV size must match"

        feat_image = self.image_proj(feat_image)        # [B, C1, H, W]
        x = torch.cat([feat_lidar, feat_image], dim=1)  # [B, C1+C2, H, W]
        attention = self.attention_conv(x)              # [B, 1, H, W]
        fused = feat_lidar + attention * feat_image     # [B, C1, H, W]

        loss_orth = self.orthogonal_loss(feat_lidar, feat_image)  # [B] 
        return fused, loss_orth

    def orthogonal_loss(self, feat_lidar, feat_image):

        assert feat_lidar.shape[2:] == feat_image.shape[2:], "bev size must match"
        B, C, H, W = feat_lidar.shape

        lidar_flat = feat_lidar.view(B, C, -1)     # [B, C, H*W]
        image_flat = feat_image.view(B, C, -1)     # [B, C, H*W]
        dot = (lidar_flat * image_flat).sum(dim=1)  # [B, H*W]
        
        loss_orth = dot.abs().mean() + (dot ** 2).mean()  # [B]
        return loss_orth