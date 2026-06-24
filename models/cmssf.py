"""
Cross-Modal Semantic Selection Fusion (CMSSF) block from the CMFFN paper.

Purpose
-------
Fuses information from the RGB branch and the point-cloud branch at each encoder stage.
The RGB branch is treated as the primary modality, and point-cloud features provide
additional geometric context.

Inputs
------
rgb_feat : (B, C, H, W)
    Feature map from the RGB encoder at stage i

pc_feat : (B, N, C)
    Point-cloud features from the point encoder at stage i

Output
------
fused_feat : (B, C, H, W)
    RGB feature map enhanced with geometric information from point-cloud features
"""
import torch
import torch.nn as nn

def batched_index_select(x, idx):
    # x: (B, N, C), idx: (B, K)
    idx_exp = idx.unsqueeze(-1).expand(-1, -1, x.size(-1))
    return torch.gather(x, 1, idx_exp)

class CMSSFBlock(nn.Module):
    """
    One stage of cross-modal fusion between RGB and point-cloud features.

    Structure
    ---------
    1. Point token scoring MLP
    2. Top-K semantic selection
    3. Cross-attention (RGB queries, point keys/values)
    4. Feed-forward refinement with depthwise convolution

    Designed to operate stage-wise between corresponding encoder levels.
    """
    def __init__(self, dim, num_heads=4, attn_drop=0.0, proj_drop=0.0):
        super().__init__()

        # point scoring branch
        self.score_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(dim),
            nn.Linear(dim, 1)
        )

        # cross attention: Q=rgb, K/V=lidar
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attn_drop,
            batch_first=True
        )

        # FFN with DWConv
        self.norm_ffn = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.dwconv = nn.Conv2d(4 * dim, 4 * dim, kernel_size=3, stride=1,
                                padding=1, groups=4 * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * dim, dim)
        self.drop = nn.Dropout(proj_drop)

    def forward(self, rgb_feat, pc_feat):
        """
        rgb_feat: (B, C, H, W)
        pc_feat:  (B, N, C)
        returns:  (B, C, H, W)
        """
        B, C, H, W = rgb_feat.shape

        # RGB -> tokens
        rgb_tokens = rgb_feat.flatten(2).transpose(1, 2)  

        # score point tokens and keep top half
        scores = torch.sigmoid(self.score_mlp(pc_feat)).squeeze(-1) 
        k = max(1, pc_feat.shape[1] // 2)
        top_idx = scores.topk(k, dim=1).indices
        pc_keep = batched_index_select(pc_feat, top_idx)           

        # cross attention
        q = self.norm_q(rgb_tokens)
        kv = self.norm_kv(pc_keep)
        attn_out, _ = self.cross_attn(q, kv, kv)
        x = rgb_tokens + self.drop(attn_out)

        # FFN + DWConv
        y = self.norm_ffn(x)
        y = self.fc1(y)                                            
        y = y.transpose(1, 2).reshape(B, 4 * C, H, W)
        y = self.dwconv(y)
        y = y.flatten(2).transpose(1, 2)                           
        y = self.act(y)
        y = self.fc2(y)                                            
        x = x + self.drop(y)

        fused = x.transpose(1, 2).reshape(B, C, H, W)
        return fused