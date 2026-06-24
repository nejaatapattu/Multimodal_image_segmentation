import torch
import torch.nn as nn
import torch.nn.functional as F

from models.CMFFN_encoder import CMFFNEncoder
from models.decoder import SegFormerDecoder


class CMFFN(nn.Module):
    """
    Full CMFFN segmentation model.

    Pipeline
    --------
    Image + LiDAR
        ↓
    CMFFNEncoder (RGB encoder + pointcloud encoder + CMSSF fusion)
        ↓
    SegFormerDecoder
        ↓
    segmentation logits
    """

    def __init__(self, num_classes=19, use_lidar: bool = True):
        super().__init__()

        self.use_lidar = use_lidar
        self.encoder = CMFFNEncoder(use_lidar=use_lidar)

        self.decoder = SegFormerDecoder(
            in_channels=self.encoder.rgb_encoder.out_channels,
            embed_dim=256,
            num_classes=num_classes
        )

    def forward(self, image, points=None):

        # encoder produces fused multi-scale features
        fused_feats = self.encoder(image, points)

        # decoder produces segmentation logits
        logits = self.decoder(fused_feats)

        # upsample to original resolution
        logits = F.interpolate(
            logits,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        return logits
