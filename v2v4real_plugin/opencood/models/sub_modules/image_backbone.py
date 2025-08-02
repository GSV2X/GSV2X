import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet50_Weights
from torchvision.models.resnet import Bottleneck

from opencood.models.sub_modules.fpn import FPN  
from typing import Iterable, Optional

BottleneckBlock = lambda x: Bottleneck(x, x//4)    

class ResNetImageBackbone(nn.Module):
    def __init__(self,
                pretrained=True,
                group_method=lambda x: torch.cat(x, dim=1),
                list_output=False,
                in_c = 1536,
                interm_c=128,
                out_c: Optional[int] = 128,
                depth_num=64,
                 ):
        super(ResNetImageBackbone, self).__init__()
        self.pretrained = pretrained
        self.list_output = list_output
        self.in_c = in_c
        self.interm_c = interm_c
        self.out_c = out_c
        self.depth_num = depth_num

        resnet = models.resnet50(weights=ResNet50_Weights.DEFAULT)

        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1  # C2
        self.layer2 = resnet.layer2  # C3
        self.layer3 = resnet.layer3  # C4
        self.layer4 = resnet.layer4  # C5

        self.fpn = FPN()
        self.group_method = group_method

        self.feats = nn.Sequential(
            nn.Conv2d(self.in_c, self.interm_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.interm_c),
            nn.ReLU(inplace=True),
            BottleneckBlock(self.interm_c),
            BottleneckBlock(self.interm_c),
            nn.Conv2d(self.interm_c, self.out_c, kernel_size=1, padding=0)
            )
        
        self.depth = nn.Sequential(
            nn.Conv2d(self.in_c, self.interm_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(self.interm_c),
            nn.ReLU(inplace=True),
            BottleneckBlock(self.interm_c),
            BottleneckBlock(self.interm_c),
            nn.Conv2d(self.interm_c, 1, kernel_size=1, padding=0)
            )
        self.height = nn.Sequential(
            nn.Conv2d(self.in_c, self.interm_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(self.interm_c),
            nn.ReLU(inplace=True),
            BottleneckBlock(self.interm_c),
            BottleneckBlock(self.interm_c),
            nn.Conv2d(self.interm_c, 1, kernel_size=1, padding=0)
            )
        
        self.opacity = nn.Sequential(
            nn.Conv2d(self.in_c, self.interm_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(self.interm_c),
            nn.ReLU(inplace=True),
            BottleneckBlock(self.interm_c),
            BottleneckBlock(self.interm_c),
            nn.Conv2d(self.interm_c, 1, kernel_size=1, padding=0)
            )


    def forward(self, x):
        assert x.ndim == 4, "Input must be a 4D tensor (B, C, H, W)"
        assert self.depth_num != 0, "depth_num must be greater than 0"

        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        fpn_outs = self.fpn([c3, c4])  # [P3, P4]
        fpn_outs = self.group_method(fpn_outs)  # [P3+P4]

        
        feats = self.feats(fpn_outs)
        vis_depth = self.depth(fpn_outs) # [batch_size, depth_num, h, w]
        height = self.height(fpn_outs)
        
        opacity = self.opacity(fpn_outs).sigmoid() 
        if self.list_output:
            feats = [feats]
        return feats, vis_depth, height, opacity  

