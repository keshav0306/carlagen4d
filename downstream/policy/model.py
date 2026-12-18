"""Compact driving policy: ImageNet-pretrained ResNet backbone (the only pretrained component, identical
across every run) + speed and target-point MLPs + command-conditioned MLP heads predicting waypoints at
1 s / 2 s / 3 s in the ego frame.

No driving-pretrained weights are used. The ImageNet initialisation is identical across all mixes and
seeds; the heads' random initialisation is seeded, identically per seed index across mixes (mix A seed 0
and mix B seed 0 start from the same weights), so only the data mix differs.
"""
import torch
import torch.nn as nn
import torchvision

N_CMD = 6
N_WP = 3  # 1s, 2s, 3s


BACKBONES = {
    'resnet18': (torchvision.models.resnet18, 'ResNet18_Weights', 512),
    'resnet34': (torchvision.models.resnet34, 'ResNet34_Weights', 512),
    'resnet50': (torchvision.models.resnet50, 'ResNet50_Weights', 2048),
}


class PolicyNet(nn.Module):
    def __init__(self, pretrained_backbone=True, backbone_name='resnet18'):
        super().__init__()
        ctor, weights_attr, feat_dim = BACKBONES[backbone_name]
        weights_cls = getattr(torchvision.models, weights_attr)
        backbone = ctor(weights=weights_cls.IMAGENET1K_V1 if pretrained_backbone else None)
        self.stem = nn.Sequential(*list(backbone.children())[:-2])  # -> (B,feat_dim,H/32,W/32)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.speed_mlp = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32))
        self.tp_mlp = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32))
        in_dim = feat_dim + 32 + 32
        # command-conditioned heads (standard TF++/CIL-style branching)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.1),
                          nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, N_WP * 2))
            for _ in range(N_CMD)
        ])

    def forward(self, img, speed, target_point, command):
        f = self.pool(self.stem(img)).flatten(1)
        s = self.speed_mlp(speed.unsqueeze(-1))
        t = self.tp_mlp(target_point)
        x = torch.cat([f, s, t], dim=-1)
        out = torch.zeros(img.shape[0], N_WP * 2, device=img.device)
        for c in range(N_CMD):
            mask = command == c
            if mask.any():
                out[mask] = self.heads[c](x[mask])
        return out.view(-1, N_WP, 2)
