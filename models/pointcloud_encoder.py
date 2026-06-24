"""
Pointcloud branch of the encoder. Progressively lowers the dimension of the representation space (lower resolution) over 4 hierechical stages.

Stage configuration:
    1) N -> N/2
    2) N/2 -> N/4
    3) N/4 -> N/8
    4) N/8 -> N/16

Each stage follow has 3 modules:
    - Farthest point sampling: pick subset of N points and devide it in two. 
    - Ball query: find the k-NN of each kept point in a radius R
    - Sparse query attention: novel part of CMFFN paper. Instead of running attention with k query vectors, it only uses 2. This reduces computation cost.
Methods for these modules are in utils file
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.pointcloud_utils import fps, index_points, ball_query, sample_and_group


class SparseQueryAttention(nn.Module):
    """
    Addapted multi head attention mechanism according to CMFFN paper.
    Query (Q) is replaced by 2 learned query vectors in order to reduce compuational cost.
    
    For each centerpoint in the group, 2 queries are defined:
        - q_global: learned global token that is shared across all points in the batch; ~ global context, based on neighbours
        - q_geo: initialized for each centroid; ~local geometric context using features
    These attend over all K neighbours and V features.
    """

    def __init__(self, in_dim, num_heads=4, dropout=0.1):
        super().__init__()

        self.in_dim = in_dim
        self.num_heads = num_heads
        self.head_dim = in_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_global = nn.Parameter(torch.randn(1, 1, in_dim) * 0.02)

        # initialize layers
        self.proj_q_geo = nn.Linear(in_dim, in_dim)
        self.proj_k = nn.Linear(in_dim, in_dim)
        self.proj_v = nn.Linear(in_dim, in_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_out = nn.Linear(2 * in_dim, 2 * in_dim)

    def forward(self, center_feat, neighbor_feat):
        """
        Forward pass. Takes input 
        and outputs (B*S, 2*in_dim), which is concatenation of both query maps.
        Args:
            center_feat:   (B*S, in_dim) — feature of each centroid
            neighbor_feat: (B*S, K, in_dim) — features of K neighbors
        """
        BS, K, D = neighbor_feat.shape
        H = self.num_heads
        Dh = self.head_dim

        # create K and V matrices for MH attention using linear maps
        K_proj = self.proj_k(neighbor_feat).view(BS, K, H, Dh).transpose(1, 2)
        V_proj = self.proj_v(neighbor_feat).view(BS, K, H, Dh).transpose(1, 2)

        # map query 1: global token (broadcast over batch)
        q_glob = self.q_global.expand(BS, 1, D)
        q_glob = q_glob.view(BS, 1, H, Dh).transpose(1, 2)

        attn_glob = (q_glob @ K_proj.transpose(-2, -1)) * self.scale
        attn_glob = self.attn_drop(attn_glob.softmax(dim=-1))
        out_glob = (attn_glob @ V_proj).transpose(1, 2).reshape(BS, D)

        # map query 2: from center point
        q_geo = self.proj_q_geo(center_feat).view(BS, 1, H, Dh).transpose(1, 2)
        attn_geo = (q_geo @ K_proj.transpose(-2, -1)) * self.scale      # (BS,H,1,K)
        attn_geo = self.attn_drop(attn_geo.softmax(dim=-1))
        out_geo = (attn_geo @ V_proj).transpose(1, 2).reshape(BS, D)    # (BS,D)

        # Concatenate both maps
        out = torch.cat([out_glob, out_geo], dim=-1)                     # (BS, 2D)
        return self.proj_out(out)

class PointBlock(nn.Module):
    """
    Feature extraction block for point cloud corresponding to one stage.

    Pipeline for each center point:
      1. Sample centroids via FPS
      2. Group K neighbors via ball query
      3. Run SQA over the neighborhood → 2C features
      4. Two residual linear layers for feature mapping
    """

    def __init__(self, in_channels, out_channels, n_centroids, radius, 
                 k= 32, n_blocks= 1, num_heads= 4, is_first_stage = False):
        super().__init__()

        self.n_centroids = n_centroids
        self.radius = radius
        self.k = k
        self.is_first_stage = is_first_stage

        # Neighbor features always include relative xyz offsets.
        neighbor_in_channels = in_channels if is_first_stage else in_channels + 3
        self.input_proj = nn.Sequential(
            nn.Linear(neighbor_in_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.GELU(),
        )
        n_input_channels = out_channels

        center_in_channels = 3 if is_first_stage else in_channels
        self.center_proj = nn.Sequential(
            nn.Linear(center_in_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.GELU(),
        )

        # initialize attention blocks
        self.attention_blocks = nn.ModuleList()
        self.post_projection = nn.ModuleList()

        for i in range(n_blocks):
            block_in = n_input_channels if i == 0 else out_channels
            self.attention_blocks.append(SparseQueryAttention(block_in, num_heads=num_heads))
            self.post_projection.append(nn.Sequential(nn.Linear(2 * block_in, out_channels), nn.LayerNorm(out_channels)))

        center_in_channels = out_channels
        if center_in_channels != out_channels:
            self.res_proj = nn.Linear(center_in_channels, out_channels)
        else:
            self.res_proj = nn.Identity()

        self.norm = nn.LayerNorm(out_channels)
    
    def forward(self, point, features=None):
        """
        Forward pass through one stage

        point: (B, N, 3) all points in pointcloud
        features: (B, N, C) features corresponding to all points
        new_point: (B, S, 3) new/downsampled point cloud. Lower resolution
        new_feature: (B, S, out_channels) new features corresponidng to downsampled pointcloud
        """
        B, N, _ = point.shape

        # fps
        fps_idx = fps(point, self.n_centroids)
        new_point = index_points(point, fps_idx)
        # ball query
        NN_idx = ball_query(self.radius, self.k, point, new_point)
        NN_point = index_points(point, NN_idx)
        NN_point -= new_point.unsqueeze(2)

        if features is not None:
            NN_feat = index_points(features, NN_idx)
            NN_input = torch.cat([NN_point, NN_feat], dim=-1)
            # centre point features
            center_feat = index_points(features, fps_idx)  # (B, S, C)
            if self.is_first_stage:
                center_feat = NN_point.mean(dim=2)
        else:
            NN_input = NN_point
            # centre point features
            center_feat = NN_point.mean(dim=2)
        
        S = new_point.shape[1]
        K_size = NN_input.shape[2]
        C_in = NN_input.shape[3]
        NN_flat = NN_input.view(B * S, K_size, C_in)

        NN_flat = self.input_proj(NN_flat)
        if self.is_first_stage:
            center_feat_flat = NN_flat.mean(dim=1)
        else:
            center_feat_flat = self.center_proj(center_feat.view(B * S, -1))

        #SQA blocks with residual
        cur_feat = center_feat_flat
        cur_NN = NN_flat

        for sqa, post_proj in zip(self.attention_blocks, self.post_projection):
            attended = sqa(cur_feat, cur_NN)              # (B*S, 2*D)
            mapped = post_proj(attended)                   # (B*S, out_channels)
            res = self.res_proj(cur_feat)                  # (B*S, out_channels)
            cur_feat = self.norm(mapped + res)
            # For subsequent blocks the neighborhood features are not re-grouped;
            # we broadcast current point features as neighbor features
            cur_NN = cur_feat.unsqueeze(1).expand(-1, K_size, -1)

        new_feat = cur_feat.view(B, S, -1)  # (B, S, out_channels)
        return new_point, new_feat

        
class PointCloudBackbone(nn.Module):
    """
    Implements the full 4 stage structure of the pointcloud feature exctraction module.
    """
    # TODO: has to be tuned on KITTI-360 dataset, this is what I found online
    _DEFAULT_RADII = [0.5, 1.0, 2.0, 4.0]

    def __init__(self,
                 in_channels: int = 3,
                 embed_dims: list = None,
                 n_points: int = 16384,
                 downsample_factor: int = 2,
                 radii: list = None,
                 n_neighbors: int = 32,
                 n_blocks: list = None,
                 num_heads: int = 4):
        super().__init__()

        if embed_dims is None:
            embed_dims = [64, 128, 320, 512]

        if radii is None:
            radii = self._DEFAULT_RADII

        if n_blocks is None:
            n_blocks = [1, 1, 1, 1]

        assert len(embed_dims) == 4
        assert len(radii) == 4
        assert len(n_blocks) == 4

        self.embed_dims = embed_dims

        # Compute point counts at each stage
        n_pts = [n_points // (downsample_factor ** (i + 1)) for i in range(4)]

        in_ch = in_channels
        self.stages = nn.ModuleList()

        for i, (out_ch, n_pts_i, r, nb) in enumerate(
                zip(embed_dims, n_pts, radii, n_blocks)):
            self.stages.append(PointBlock(
                in_channels=in_ch,
                out_channels=out_ch,
                n_centroids=n_pts_i,
                radius=r,
                k=n_neighbors,
                n_blocks=nb,
                num_heads=num_heads,
                is_first_stage=(i == 0),
            ))
            in_ch = out_ch

        # Store point counts for reference
        self.n_pts_per_stage = n_pts

    @property
    def out_channels(self):
        return self.embed_dims
    
    def forward(self, point, features = None):
        """
        Args:
            xyz:      (B, N, 3) — raw point positions (after FOV filtering)
            features: (B, N, C) or None — extra per-point attributes

        Returns:
            xyz_list:  list of 4 (B, Si, 3) tensors — centroid positions
            feat_list: list of 4 (B, Si, Ci) tensors — f_L1..f_L4
        """
        point_list = []
        feat_list = []

        cur_point = point
        cur_feat = features

        for stage in self.stages:
            cur_point, cur_feat = stage(cur_point, cur_feat)
            point_list.append(cur_point)
            feat_list.append(cur_feat)

        return point_list, feat_list
    
