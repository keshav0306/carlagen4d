import torch
import torch.nn as nn
import torchvision.models as tvm
from dataset import NUM_CLASSES, BEV_HW


class RGB2BEV(nn.Module):
    """ResNet{18,34,50} encoder -> column-wise MLP view transform (image columns -> BEV columns)
    -> conv decoder. The column MLP is built lazily on the first forward pass (its input width depends
    on the image size): run one dummy forward before creating the optimiser or loading a state dict."""

    def __init__(self, num_classes=NUM_CLASSES, bev_hw=BEV_HW, backbone_name="resnet34", height_bins=8):
        super().__init__()
        if backbone_name == "resnet18":
            backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
            feat_ch = 256
        elif backbone_name == "resnet34":
            backbone = tvm.resnet34(weights=tvm.ResNet34_Weights.IMAGENET1K_V1)
            feat_ch = 256
        elif backbone_name == "resnet50":
            backbone = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
            feat_ch = 1024
        else:
            raise ValueError(backbone_name)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3  # output: feat_ch, H/16, W/16
        self.bev_hw = bev_hw
        self.feat_ch = feat_ch

        # View transform: for each output BEV column (width bev_hw), attend over image columns via MLP
        self.col_reduce = nn.Conv2d(self.feat_ch, 128, kernel_size=1)
        # the column-MLP view transform mixes over a small, fixed number of height rows
        self.height_pool = nn.AdaptiveAvgPool2d((height_bins, None))

        self.col_mlp = None
        self._wf = None

        self.decoder = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Upsample(size=(bev_hw, bev_hw), mode="bilinear", align_corners=False),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1),
        )

    def _build_col_mlp(self, wf, device):
        self.col_mlp = nn.Sequential(
            nn.Linear(wf, 256), nn.ReLU(inplace=True), nn.Linear(256, self.bev_hw)
        ).to(device)

    def forward(self, x):
        f = self.stem(x)
        f = self.layer1(f)
        f = self.layer2(f)
        f = self.layer3(f)
        f = self.col_reduce(f)
        f = self.height_pool(f)
        b, c, h, wf = f.shape
        if self.col_mlp is None:
            self._build_col_mlp(wf, x.device)
            self._wf = wf
        assert wf == self._wf, f"width mismatch {wf} vs {self._wf}"
        f = f.reshape(b, c * h, wf)
        f = self.col_mlp(f)
        f = f.reshape(b, c, h, self.bev_hw)
        logits = self.decoder(f)
        return logits
