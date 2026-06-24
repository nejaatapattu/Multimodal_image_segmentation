"""
SegFormer-style linear decoder used after the CMFFN encoder.

Purpose
-------
Takes the 4 fused feature maps from the CMFFN encoder and converts them
into per-pixel semantic segmentation logits.

Input feature hierarchy
-----------------------
The encoder returns 4 fused feature maps:

    F1 : (B, C1, H/4,  W/4)
    F2 : (B, C2, H/8,  W/8)
    F3 : (B, C3, H/16, W/16)
    F4 : (B, C4, H/32, W/32)

Decoder pipeline
----------------
1) Linear channel unification
   Each stage is projected to a shared embedding dimension D.

2) Upsampling
   Lower-resolution stages (F2, F3, F4) are bilinearly upsampled
   to the spatial size of F1.

3) Feature concatenation
   All projected features are concatenated along the channel dimension.

4) Fusion
   A 1x1 convolution mixes the concatenated multi-scale features.

5) Classification head
   A final 1x1 convolution maps the fused feature map to per-class logits.

Output
------
logits : (B, num_classes, H/4, W/4)

You can optionally upsample this again in the full model to match the
original image size.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPProjection(nn.Module):
    """
    Per-stage linear projection used in the SegFormer decoder.

    Takes a feature map of shape (B, C, H, W), flattens spatial dimensions,
    applies a linear layer C -> embed_dim, and reshapes back to a feature map.
    """

    def __init__(self, in_channels: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_channels, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)

        Returns:
            out: (B, embed_dim, H, W)
        """
        B, C, H, W = x.shape

        # (B, C, H, W) -> (B, HW, C)
        x = x.flatten(2).transpose(1, 2)

        # Linear projection of channel dimension
        x = self.proj(x)  # (B, HW, embed_dim)

        # (B, HW, embed_dim) -> (B, embed_dim, H, W)
        x = x.transpose(1, 2).reshape(B, -1, H, W)
        return x


class SegFormerDecoder(nn.Module):
    """
    Fully linear decoder for multi-scale fused features.

    This module expects a list of 4 fused feature maps from the CMFFN encoder.
    Each stage is projected to the same embedding dimension, resized to the
    highest decoder resolution, concatenated, fused, and classified.
    """

    def __init__(
        self,
        in_channels=(64, 128, 320, 512),
        embed_dim: int = 256,
        num_classes: int = 19,
        dropout: float = 0.1,
    ):
        super().__init__()

        assert len(in_channels) == 4, "Decoder expects 4 feature stages."

        # Per-stage linear projections to shared decoder dimension
        self.proj1 = MLPProjection(in_channels[0], embed_dim)
        self.proj2 = MLPProjection(in_channels[1], embed_dim)
        self.proj3 = MLPProjection(in_channels[2], embed_dim)
        self.proj4 = MLPProjection(in_channels[3], embed_dim)

        # Fuse concatenated multi-scale features
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

        # Final classifier
        self.dropout = nn.Dropout2d(dropout)
        self.classifier = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, fused_feats: list[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            fused_feats:
                list of 4 feature maps
                [
                    F1: (B, C1, H/4,  W/4),
                    F2: (B, C2, H/8,  W/8),
                    F3: (B, C3, H/16, W/16),
                    F4: (B, C4, H/32, W/32),
                ]

        Returns:
            logits: (B, num_classes, H/4, W/4)
        """
        assert len(fused_feats) == 4, "Expected 4 fused feature maps."

        f1, f2, f3, f4 = fused_feats

        # Target decoder resolution = highest-resolution stage (stage 1)
        target_size = f1.shape[-2:]  # (H/4, W/4)

        # Project each stage to common decoder dimension
        p1 = self.proj1(f1)
        p2 = self.proj2(f2)
        p3 = self.proj3(f3)
        p4 = self.proj4(f4)

        # Upsample lower-resolution features to match stage 1 resolution
        p2 = F.interpolate(p2, size=target_size, mode="bilinear", align_corners=False)
        p3 = F.interpolate(p3, size=target_size, mode="bilinear", align_corners=False)
        p4 = F.interpolate(p4, size=target_size, mode="bilinear", align_corners=False)

        # Concatenate multi-scale features along channel dimension
        x = torch.cat([p1, p2, p3, p4], dim=1)

        # Fuse and classify
        x = self.fuse(x)
        x = self.dropout(x)
        logits = self.classifier(x)

        return logits