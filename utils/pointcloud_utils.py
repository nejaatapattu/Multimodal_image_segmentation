import torch

def fps(points, n_samples):
    """
    Pure PyTorch farthest point sampling.

    points: (B,N,3) input point positions
    n_samples: number of centroids to sample
    return: (B, n_samples) indices of sampled points in points
    """
    B, N, _ = points.shape
    n_samples = min(n_samples, N)

    centroids = torch.zeros(B, n_samples, dtype=torch.long, device=points.device)
    min_distances = torch.full((B, N), float("inf"), device=points.device)
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=points.device)
    batch_indices = torch.arange(B, dtype=torch.long, device=points.device)

    for i in range(n_samples):
        centroids[:, i] = farthest
        centroid = points[batch_indices, farthest].unsqueeze(1)
        dist = ((points - centroid) ** 2).sum(dim=-1)
        min_distances = torch.minimum(min_distances, dist)
        farthest = min_distances.max(dim=1).indices

    return centroids

def index_points(points, idx):
    """
    Gather features of points at specific indices.

    points: (B, N, C)
    idx: (B,S) indices of point to consider
    return: (B, S, C) subset of points
    """
    B = points.shape[0]
    device = points.device
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) -1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1

    batch_idx = (torch.arange(B, dtype=torch.long, device=device)
                 .view(view_shape)
                 .repeat(repeat_shape))
    return points[batch_idx, idx, :]

def ball_query(radius, k, point, q_point):
    """
    Pure PyTorch radius-based neighbor query.

    radius: radius of neighbourhoud (ball type)
    k: max number of NN to find within ball
    point: (B, N, 3) all points from pointcloud to choose from
    q_point: (B, S, 3) query to consider. Centroid points
    return: (B, S, K) indices of points. If number of neighbours found within ball is less than k
    then return is padded with closest neighbour.
    """
    B, N, _ = point.shape
    _, S, _ = q_point.shape
    k = min(k, N)

    distances = torch.cdist(q_point, point)
    within_radius = distances <= radius

    masked_distances = distances.masked_fill(~within_radius, float("inf"))
    nn_idx = masked_distances.topk(k, dim=-1, largest=False).indices

    has_neighbor = within_radius.any(dim=-1)
    nearest_idx = distances.argmin(dim=-1, keepdim=True).expand(-1, -1, k)
    all_invalid = ~within_radius.gather(-1, nn_idx)
    nn_idx = torch.where(all_invalid, nearest_idx, nn_idx)

    if not has_neighbor.all():
        nn_idx = torch.where(has_neighbor.unsqueeze(-1), nn_idx, nearest_idx)

    return nn_idx.long()

def sample_and_group(n_centroids, radius, k, point, features= None, return_fps_idx= False):
    """
    Downsample the pointcloud using the farthest point sampling method.
    Then find K-NN around each centroid.

    n_centroids: number of centroids to keep (=S)
    radius: radius of neighbourhoud (ball type)
    k: max number of NN to find within ball
    point: (B, N, 3) all points in pointcloud
    features: (B, N, C), default i s None
    return_fps_idx: True if fps idx has to be returned as well, default is False.
    
    return:
    new_point: (B, S, 3) centroid positions
    grouped_features: (B, S, K, 3+C) point position and features for every neighbour of the centroids
    fps_idx: (B, S) index of centroids in original point cloud
    """
    # feature extration pipeline
    fps_idx = fps(point, n_centroids)
    new_point = index_points(point, fps_idx)
    idx = ball_query(radius, k, point, new_point)

    # points in relative coordinates
    grouped_point = index_points(point, idx)
    grouped_point -= new_point.unsqueeze(2)

    if features is not None:
        grouped_feat = index_points(features, idx)
        grouped_feat = torch.cat([grouped_point, grouped_feat], dim=-1) #C+3
    else:
        grouped_feat = grouped_point
    
    if return_fps_idx:
        return new_point, grouped_feat, fps_idx
    return new_point, grouped_feat

def three_nn_interpolate(point1, point2, feat2):
    """
    Propagate features from point2 to point1. This is done using inverse-distance weighted interpolation
    from the 3 nearest neighbours.

    point1:  (B, N1, 3) points to receive features
    point2:  (B, N2, 3) points that have features
    feat2: (B, N2, C) features at point2
    return: (B, N1, C) features at point1
    """
    B, N1, _ = point1.shape
    _, N2, C = point2.shape
    device = point1.device

    # distance between 2 vectors (batched) -> (B, N1, N2) (https://docs.pytorch.org/docs/stable/generated/torch.cdist.html)
    dists = torch.cdist(point1, point2)

    # 3 NN (https://docs.pytorch.org/docs/stable/generated/torch.topk.html)
    distsNN, idxNN = torch.topk(dists, 3, dim=-1, largest=False)

    # inverse distance normalized weights
    inv = 1.0 / (distsNN + 1e-8)
    norm = inv.sum(dim=-1, keepdims=True)
    weights = inv/norm

    # gather features from 3 NN
    idx_exp = idxNN.unsqueeze(-1).expand(-1, -1, -1, C)
    feat2_exp = feat2.unsqueeze(1).expand(-1, N1, -1, -1)
    gathered = feat2_exp.gather(2, idx_exp)

    # compute feature of point1 using weighted sum (interpollation)
    feat1 = (weights.unsqueeze(-1) * gathered).sum(dim=2)
    return feat1
