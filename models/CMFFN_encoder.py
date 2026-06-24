"""
Main encoder module for the CMFFN architecture.

This module combines the two modality-specific encoders:
    1) RGB encoder
    2) Point cloud encoder

and performs cross-modal fusion between their features using CMSSF blocks.
Input:
    - RGB image
    - 3D point cloud
    
Outputs:
-------
Returns the fused feature hierarchy:

    fused_feats = [F1, F2, F3, F4]

where

    F1 : (B, C1, H/4,  W/4)
    F2 : (B, C2, H/8,  W/8)
    F3 : (B, C3, H/16, W/16)
    F4 : (B, C4, H/32, W/32)

These fused features are passed to the decoder for semantic segmentation.
"""
import torch
import torch.nn as nn

from models.rgb_encoder import MiTEncoder
from models.cmssf import CMSSFBlock


class CMFFNEncoder(nn.Module):

    def __init__(self, use_lidar: bool = True):
        super().__init__()

        self.use_lidar = use_lidar
        self.rgb_encoder = MiTEncoder(variant="convnext_tiny.fb_in1k", pretrained=True)
        self.embed_dims = self.rgb_encoder.out_channels

        if self.use_lidar:
            from models.pointcloud_encoder import PointCloudBackbone

            self.pc_encoder = PointCloudBackbone(embed_dims=self.embed_dims)
            self.fusion_blocks = nn.ModuleList([
                CMSSFBlock(self.embed_dims[0]),
                CMSSFBlock(self.embed_dims[1]),
                CMSSFBlock(self.embed_dims[2]),
                CMSSFBlock(self.embed_dims[3]),
            ])
        else:
            self.pc_encoder = None
            self.fusion_blocks = None

    def forward(self, image, points=None):

        #RGB encoder.
        rgb_feats = self.rgb_encoder(image)

        if not self.use_lidar:
            return rgb_feats

        if points is None:
            raise ValueError("LiDAR is enabled, but no point cloud input was provided to CMFFNEncoder.")
        #Point cloud encoder
        xyz_list, pc_feats = self.pc_encoder(points)

        #Cross-modal fusion
        fused_feats = []

        for i in range(4):
            fused = self.fusion_blocks[i](rgb_feats[i], pc_feats[i])
            fused_feats.append(fused)

        return fused_feats
