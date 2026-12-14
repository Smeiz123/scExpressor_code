"""Spatial cell-cell GCN for protein-token embeddings before the ADT decoder.

kNN is built on **all cells** of a split. Mini-batches are expanded with
global neighbors so GCN aggregation uses true spatial neighbors, not
batch-local nearest neighbors.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class SpatialGCNLayer(nn.Module):
    """One cell-cell GCN layer shared across all protein tokens.

    For each protein p, node features are x[:, p, :] over cells in the
    (possibly neighbor-expanded) batch. The same adjacency is applied to
    every protein.
    """

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, P, dim] protein-token embeddings after cross-attn
            adj: [B, B] symmetrically normalized cell adjacency
        Returns:
            [B, P, dim] residual-updated embeddings
        """
        b, p, dim = x.shape
        x_flat = x.reshape(b, p * dim)
        x_neighbors = torch.matmul(adj, x_flat).view(b, p, dim)
        x_out = self.linear(x_neighbors)
        x_out = self.norm(x_out)
        x_out = self.dropout(x_out)
        return x_out + x


class SpatialGCN(nn.Module):
    """Stack of SpatialGCNLayer modules."""

    def __init__(self, dim: int, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.layers = nn.ModuleList(
            [SpatialGCNLayer(dim=dim, dropout=dropout) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, adj)
        return x


def _sym_normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    degree = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
    deg_inv_sqrt = degree.pow(-0.5)
    return deg_inv_sqrt * adj * deg_inv_sqrt.t()


def build_global_knn_index(coords: torch.Tensor, k: int = 6) -> torch.Tensor:
    """Build kNN index over **all** cells from spatial coordinates.

    Args:
        coords: [N, D] float tensor (CPU preferred)
        k: number of neighbors excluding self

    Returns:
        knn_idx: LongTensor [N, k] of global neighbor indices
    """
    if coords is None:
        raise ValueError("coords is required")
    if torch.is_tensor(coords):
        coords_np = coords.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        coords_np = np.asarray(coords, dtype=np.float32)

    n = coords_np.shape[0]
    if n == 0:
        return torch.zeros(0, 0, dtype=torch.long)
    if n == 1 or k <= 0:
        return torch.zeros(n, 0, dtype=torch.long)

    if not np.isfinite(coords_np).all():
        # Replace non-finite rows with a far-away sentinel so sklearn can fit;
        # those cells get arbitrary neighbors and should be rare after alignment.
        bad = ~np.isfinite(coords_np).all(axis=1)
        fill = np.nanmax(np.where(np.isfinite(coords_np), coords_np, np.nan), axis=0)
        if not np.isfinite(fill).all():
            fill = np.zeros(coords_np.shape[1], dtype=np.float32)
        coords_np = coords_np.copy()
        coords_np[bad] = fill + 1e6

    knn = min(int(k), n - 1)
    try:
        from sklearn.neighbors import NearestNeighbors

        nn_model = NearestNeighbors(n_neighbors=knn + 1, algorithm="auto")
        nn_model.fit(coords_np)
        _, indices = nn_model.kneighbors(coords_np)
        # column 0 is self
        knn_idx = indices[:, 1:]
    except Exception:
        # Fallback: chunked torch cdist (OK for a few thousand cells)
        coords_t = torch.from_numpy(coords_np)
        knn_idx = torch.empty(n, knn, dtype=torch.long)
        chunk = max(1, min(1024, n))
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            dist = torch.cdist(coords_t[start:end], coords_t)
            dist[:, start:end].diagonal().fill_(float("inf"))
            # also mark exact self for other rows
            for i, gi in enumerate(range(start, end)):
                dist[i, gi] = float("inf")
            _, idx = torch.topk(dist, knn, largest=False, dim=1)
            knn_idx[start:end] = idx
        return knn_idx

    return torch.from_numpy(np.ascontiguousarray(knn_idx, dtype=np.int64))


def expand_indices_with_neighbors(
    seed_idx: torch.Tensor,
    knn_idx: torch.Tensor,
    num_hops: int = 1,
) -> torch.Tensor:
    """Expand seed cell indices with ``num_hops`` of global kNN neighbors."""
    seed_idx = seed_idx.detach().to(dtype=torch.long, device="cpu").view(-1)
    if knn_idx is None or knn_idx.numel() == 0 or num_hops <= 0:
        return torch.unique(seed_idx, sorted=True)

    knn_idx = knn_idx.detach().to(dtype=torch.long, device="cpu")
    nodes = seed_idx
    frontier = seed_idx
    for _ in range(int(num_hops)):
        if frontier.numel() == 0 or knn_idx.shape[1] == 0:
            break
        neigh = knn_idx[frontier].reshape(-1)
        nodes = torch.unique(torch.cat([nodes, neigh], dim=0), sorted=True)
        frontier = nodes
    return nodes


def build_subgraph_adj_from_knn(
    node_ids: torch.Tensor,
    knn_idx: torch.Tensor,
    self_loop: bool = True,
) -> torch.Tensor:
    """Build normalized adjacency on a subgraph using global kNN edges.

    An edge (i, j) exists if j is among i's global kNN (or vice versa).
    With 1-hop neighbor expansion, every seed node has all its k neighbors
    present in ``node_ids``.
    """
    node_ids = node_ids.detach().to(dtype=torch.long, device="cpu").view(-1)
    knn_idx = knn_idx.detach().to(dtype=torch.long, device="cpu")
    m = node_ids.shape[0]
    if m == 0:
        return torch.zeros(0, 0, dtype=torch.float32)
    if m == 1 or knn_idx.numel() == 0:
        return torch.ones(m, m, dtype=torch.float32)

    n_global = knn_idx.shape[0]
    inv = torch.full((n_global,), -1, dtype=torch.long)
    inv[node_ids] = torch.arange(m, dtype=torch.long)

    adj = torch.zeros(m, m, dtype=torch.float32)
    neighbors = knn_idx[node_ids]  # [M, k]
    if neighbors.numel() > 0:
        local_nbr = inv[neighbors]  # [M, k], -1 if neighbor not in subgraph
        rows = torch.arange(m).unsqueeze(1).expand_as(local_nbr)
        valid = local_nbr >= 0
        adj[rows[valid], local_nbr[valid]] = 1.0
        # undirected
        adj = torch.maximum(adj, adj.t())

    if self_loop:
        adj = adj + torch.eye(m, dtype=torch.float32)
    return _sym_normalize_adj(adj)


def seed_positions_in_expanded(seed_idx: torch.Tensor, expanded_idx: torch.Tensor) -> torch.Tensor:
    """Map original batch global ids to rows in the expanded subgraph."""
    seed_idx = seed_idx.detach().to(dtype=torch.long, device="cpu").view(-1)
    expanded_idx = expanded_idx.detach().to(dtype=torch.long, device="cpu").view(-1)
    n_global = int(max(int(expanded_idx.max()), int(seed_idx.max()))) + 1
    inv = torch.full((n_global,), -1, dtype=torch.long)
    inv[expanded_idx] = torch.arange(expanded_idx.shape[0], dtype=torch.long)
    pos = inv[seed_idx]
    if (pos < 0).any():
        missing = seed_idx[pos < 0][:5].tolist()
        raise RuntimeError(f"seed cells missing from expanded subgraph, e.g. {missing}")
    return pos


def build_batch_spatial_adj(
    coords: torch.Tensor,
    k: int = 6,
    self_loop: bool = True,
) -> torch.Tensor:
    """Legacy: kNN within one batch. Prefer global kNN + subgraph helpers."""
    if coords.ndim != 2:
        raise ValueError(f"coords must be 2D [B, D], got shape {tuple(coords.shape)}")

    b = coords.shape[0]
    device = coords.device
    dtype = coords.dtype

    if b == 0:
        return torch.zeros(0, 0, device=device, dtype=dtype)
    if torch.isnan(coords).any() or torch.isinf(coords).any() or b == 1 or k <= 0:
        return torch.eye(b, device=device, dtype=dtype)

    dist = torch.cdist(coords.float(), coords.float())
    dist = dist + torch.eye(b, device=device, dtype=dist.dtype) * 1e6
    knn = min(int(k), b - 1)
    _, nn_idx = torch.topk(dist, knn, largest=False, dim=1)

    adj = torch.zeros(b, b, device=device, dtype=dtype)
    rows = torch.arange(b, device=device).unsqueeze(1).expand(-1, knn)
    adj[rows, nn_idx] = 1.0
    adj = torch.maximum(adj, adj.t())
    if self_loop:
        adj = adj + torch.eye(b, device=device, dtype=dtype)
    return _sym_normalize_adj(adj)


def extract_spatial_coords(adata, spatial_adata=None, logger=None):
    """Extract spatial coordinates aligned to ``adata.obs_names``.

    Preference order:
      1. ``spatial_adata.obsm['spatial']`` (raw/unprocessed spatial h5ad), reindexed
      2. ``adata.obsm['spatial']``
    """
    obs_names = adata.obs_names

    def _as_coords(source, names):
        if "spatial" not in source.obsm:
            return None
        coords = np.asarray(source.obsm["spatial"], dtype=np.float32)
        if coords.ndim != 2 or coords.shape[0] != source.n_obs:
            raise ValueError(
                f"obsm['spatial'] shape {coords.shape} incompatible with n_obs={source.n_obs}"
            )
        if source is not adata:
            name_to_i = {n: i for i, n in enumerate(source.obs_names)}
            out = np.full((len(names), coords.shape[1]), np.nan, dtype=np.float32)
            missing = 0
            for i, name in enumerate(names):
                j = name_to_i.get(name)
                if j is None:
                    missing += 1
                    continue
                out[i] = coords[j]
            if logger is not None and missing > 0:
                logger.warning(
                    f"Spatial alignment: {missing}/{len(names)} cells missing in spatial file; "
                    "those rows are NaN and will get degraded neighbors."
                )
            return out
        return coords

    if spatial_adata is not None:
        coords = _as_coords(spatial_adata, obs_names)
        if coords is None:
            raise ValueError("spatial file does not contain obsm['spatial']")
        return torch.from_numpy(coords)

    coords = _as_coords(adata, obs_names)
    if coords is not None:
        return torch.from_numpy(coords)

    return None


def _as_numpy_1d(x) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _neighbor_pairs(knn_idx: torch.Tensor):
    """Return undirected edge lists (src, dst) from knn_idx [N, k], excluding self."""
    knn_idx = knn_idx.detach().to(dtype=torch.long, device="cpu")
    n, k = knn_idx.shape
    if n == 0 or k == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    src = np.repeat(np.arange(n, dtype=np.int64), k)
    dst = knn_idx.reshape(-1).numpy().astype(np.int64, copy=False)
    # drop invalid / self
    valid = (dst >= 0) & (dst < n) & (dst != src)
    src, dst = src[valid], dst[valid]
    # unique undirected edges
    a = np.minimum(src, dst)
    b = np.maximum(src, dst)
    ab = np.stack([a, b], axis=1)
    ab = np.unique(ab, axis=0)
    return ab[:, 0], ab[:, 1]


def neighbor_sse(values, knn_idx: torch.Tensor) -> float:
    """Mean squared difference between spatially neighboring cells."""
    x = _as_numpy_1d(values)
    src, dst = _neighbor_pairs(knn_idx)
    if src.size == 0:
        return float("nan")
    return float(np.mean((x[src] - x[dst]) ** 2))


def morans_i(values, knn_idx: torch.Tensor) -> float:
    """Moran's I under a binary undirected kNN spatial weights matrix."""
    x = _as_numpy_1d(values)
    n = x.shape[0]
    if n < 3:
        return float("nan")
    src, dst = _neighbor_pairs(knn_idx)
    if src.size == 0:
        return float("nan")
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom <= 1e-12:
        return float("nan")
    # each undirected edge contributes twice in standard Moran formula with symmetric W
    num = float(np.sum(xc[src] * xc[dst]) * 2.0)
    w_sum = float(2 * src.size)
    return (n / w_sum) * (num / denom)


def compute_spatial_smoothness_metrics(
    pred,
    true,
    knn_idx: torch.Tensor,
    protein_indices=None,
):
    """Monitor-only spatial smoothness metrics (not used in the training loss).

    Args:
        pred/true: [N, P] arrays/tensors
        knn_idx: [N, k] global knn
        protein_indices: optional iterable of column indices to evaluate

    Returns:
        dict with mean neighbor-SSE ratio, mean |Moran_pred-Moran_true|, mean std ratio, etc.
    """
    if knn_idx is None:
        return {
            "mean_sse_ratio": float("nan"),
            "mean_abs_moran_diff": float("nan"),
            "mean_std_ratio": float("nan"),
            "mean_moran_pred": float("nan"),
            "mean_moran_true": float("nan"),
            "mean_sse_pred": float("nan"),
            "mean_sse_true": float("nan"),
            "n_proteins": 0,
        }

    if torch.is_tensor(pred):
        pred = pred.detach().cpu().numpy()
    if torch.is_tensor(true):
        true = true.detach().cpu().numpy()
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if pred.ndim != 2 or true.ndim != 2:
        raise ValueError("pred/true must be [N, P]")

    if protein_indices is None:
        protein_indices = list(range(pred.shape[1]))
    else:
        protein_indices = list(protein_indices)

    sse_ratios, abs_moran_diffs, std_ratios = [], [], []
    moran_preds, moran_trues, sse_preds, sse_trues = [], [], [], []

    for j in protein_indices:
        p = pred[:, j]
        t = true[:, j]
        sse_p = neighbor_sse(p, knn_idx)
        sse_t = neighbor_sse(t, knn_idx)
        mi_p = morans_i(p, knn_idx)
        mi_t = morans_i(t, knn_idx)
        std_p = float(np.std(p))
        std_t = float(np.std(t))

        if np.isfinite(sse_p):
            sse_preds.append(sse_p)
        if np.isfinite(sse_t):
            sse_trues.append(sse_t)
        if np.isfinite(sse_p) and np.isfinite(sse_t) and sse_t > 1e-12:
            sse_ratios.append(sse_p / sse_t)
        if np.isfinite(mi_p):
            moran_preds.append(mi_p)
        if np.isfinite(mi_t):
            moran_trues.append(mi_t)
        if np.isfinite(mi_p) and np.isfinite(mi_t):
            abs_moran_diffs.append(abs(mi_p - mi_t))
        if std_t > 1e-12:
            std_ratios.append(std_p / std_t)

    def _nanmean(xs):
        return float(np.nanmean(xs)) if xs else float("nan")

    return {
        "mean_sse_ratio": _nanmean(sse_ratios),
        "mean_abs_moran_diff": _nanmean(abs_moran_diffs),
        "mean_std_ratio": _nanmean(std_ratios),
        "mean_moran_pred": _nanmean(moran_preds),
        "mean_moran_true": _nanmean(moran_trues),
        "mean_sse_pred": _nanmean(sse_preds),
        "mean_sse_true": _nanmean(sse_trues),
        "n_proteins": len(protein_indices),
    }
