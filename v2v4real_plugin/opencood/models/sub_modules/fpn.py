import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Iterable, Optional


class FPN(nn.Module):
    def __init__(
        self,
        mode = "upsample",
        scale_factor: Iterable[int] = [1,2],
    ):
        super().__init__()
        self.layer = nn.ModuleList()
        if mode == "upsample":
            for s in scale_factor:
                if s != 1:
                    self.layer.append(nn.Upsample(scale_factor=s, mode="bilinear", align_corners=False))
                else:
                    self.layer.append(nn.Identity())

        else:
            raise NotImplementedError
        return

        

    def forward(self, inputs):
        # inputs: [C3, C4] from ResNet
        inputs = list(inputs)

        return [self.layer[i](xi) for i,xi in enumerate(inputs)]  # [upsampled_C3, upsampled_C4]