"""
RGB branch of the encoder. Uses a timm feature backbone to produce a
4-stage feature pyramid for the segmentation model.
Follows pyramid feature extraction structure:
Output feature shapes for input (B, 3, H, W):
  Stage 1: (B, C1, H/4,  W/4)
  Stage 2: (B, C2, H/8,  W/8)
  Stage 3: (B, C3, H/16, W/16)
  Stage 4: (B, C4, H/32, W/32)

"""
import torch
import torch.nn as nn
import timm

class MiTEncoder(nn.Module):
    def __init__(self, variant: str = "convnext_tiny.fb_in1k", pretrained: bool = True):
        super().__init__()

        self.variant = variant

        self.backbone = timm.create_model(
            variant,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        self.embed_dims = list(self.backbone.feature_info.channels())

    @property
    def out_channels(self):
        """List of output channel counts for stages 1-4."""
        return self.embed_dims

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        Args:
            x: (B, 3, H, W) — RGB image, typically 1408×376 for KITTI-360

        Returns:
            List of 4 feature tensors at 1/4, 1/8, 1/16, 1/32 resolution.
        """
        return self.backbone(x)   # list of 4 tensors


def build_rgb_encoder(variant: str = "convnext_tiny.fb_in1k", pretrained: bool = True) -> nn.Module:
    """
    Module called by higher level file to build RGB encoder
    """  
    return MiTEncoder(variant=variant, pretrained=pretrained)
