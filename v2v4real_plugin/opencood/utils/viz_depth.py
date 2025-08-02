import torch
import numpy as np
import matplotlib.pyplot as plt
import os

def visualize_weighted_depth(depth_tensor, depth_bins, save_dir=None, cmap='plasma'):
    """
    将 [B, D, H, W] 的深度分布转为期望深度图并可视化

    Args:
        depth_tensor: torch.Tensor [B, D, H, W]
        depth_bins: torch.Tensor [D]，每个通道代表的深度值
        save_dir: 如果设置路径，则保存图像到该目录
        cmap: 颜色映射
    """
    assert depth_tensor.ndim == 4, "Expected shape [B, D, H, W]"
    B, D, H, W = depth_tensor.shape
    depth_bins = depth_bins.view(1, D, 1, 1).to(depth_tensor.device)  # 广播到 [1, D, 1, 1]

    weighted_depth = (depth_tensor * depth_bins).sum(dim=1)  # [B, H, W]

    for b in range(B):
        img = weighted_depth[b].detach().cpu().numpy()
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        plt.imshow(img, cmap=cmap)
        plt.title(f"Expected Depth | Batch {b}")
        plt.colorbar()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, f"expected_depth_batch{b}.png")
            plt.savefig(path)
        else:
            plt.show()
        plt.close()