import torch
import matplotlib.pyplot as plt
import wandb
from io import BytesIO
from PIL import Image

def visualize_bev_feature_wandb(bev_feats: torch.Tensor,
                                epoch: int = 0,
                                batch_idx: int = 0, 
                                tag: str = "BEV",
                                obj_bbx_mask: torch.Tensor = None,
                                obj_bbx_center: torch.Tensor = None):
    """
    将 BEV 特征图以 heatmap 形式上传到 wandb。

    Args:
        bev_feats (Tensor): [B, C, H, W] 或 [C, H, W] 的 BEV 特征图。
        epoch (int): 当前训练 epoch。
        batch_idx (int): 当前 batch 编号。
        tag (str): 可选的标签前缀。
    """
    # 处理 shape
    if bev_feats.dim() == 4:
        bev = bev_feats[0].detach().cpu()
    elif bev_feats.dim() == 3:
        bev = bev_feats.detach().cpu()
    else:
        raise ValueError(f"Unsupported tensor shape: {bev_feats.shape}")

    logs = {}

    plt.figure()
    plt.imshow(bev.mean(dim=0).numpy(), cmap='hot')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.title(f'{tag} Mean Heatmap (Epoch {epoch} | Batch {batch_idx})')
    plt.colorbar()

    # 如果有提供 gt 中心点，则叠加绘制
    if obj_bbx_center is not None and obj_bbx_mask is not None:
        obj_bbx_center = obj_bbx_center.cpu()
        obj_bbx_mask = obj_bbx_mask.cpu()

        valid_mask = obj_bbx_mask.squeeze(-1).bool()

        for center in obj_bbx_center[valid_mask]:
            x, y = center[0].item(), center[1].item()

            # 在 (x,y) 位置画一个小圆点
            plt.scatter(x, y, s=40, color='cyan', marker='o', edgecolors='black')

    buf = BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    img = Image.open(buf)
    logs[f"{tag}_mean"] = wandb.Image(img, caption=f"{tag} Mean")
    plt.close()

    wandb.log(logs)
