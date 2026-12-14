"""ADT decoder with protein interaction and RNA cross-attention."""

import torch
from torch import Tensor, nn

from .flash_layers import FlashMHCA, FlashMHA


class ProteinGNNLayer(nn.Module):
    """
    GNN layer for protein-protein interaction network.
    Since PPI edges are pre-processed, all nodes are guaranteed to be in the protein set.
    """
    def __init__(self, dim, protein_name_to_idx, ppi_edges_file, use_self_loops=True, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.protein_name_to_idx = protein_name_to_idx
        self.use_self_loops = use_self_loops

        self.register_buffer('adj_matrix', self._build_adjacency_matrix(ppi_edges_file))

        self.linear = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def _build_adjacency_matrix(self, ppi_edges_file):
        """
        Build sparse adjacency matrix from pre-processed PPI edges file.
        All nodes in edges are guaranteed to be in protein_name_to_idx.
        Returns: torch.Tensor of shape [num_proteins, num_proteins]
        """
        num_proteins = len(self.protein_name_to_idx)
        adj = torch.zeros(num_proteins, num_proteins, dtype=torch.float32)

        with open(ppi_edges_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) >= 2:
                    protein1, protein2 = parts[0], parts[1]
                    idx1 = self.protein_name_to_idx[protein1]
                    idx2 = self.protein_name_to_idx[protein2]
                    adj[idx1, idx2] = 1.0
                    adj[idx2, idx1] = 1.0

        if self.use_self_loops:
            adj += torch.eye(num_proteins, dtype=torch.float32)

        # D^(-1/2) * A * D^(-1/2)
        degree = adj.sum(dim=1, keepdim=True)
        degree = torch.clamp(degree, min=1.0)  # Avoid division by zero
        degree_inv_sqrt = torch.pow(degree, -0.5)
        adj_normalized = degree_inv_sqrt * adj * degree_inv_sqrt

        return adj_normalized

    def forward(self, x):
        """
        Args:
            x: Tensor of shape [batch_size, num_proteins, dim]
        Returns:
            Tensor of same shape [batch_size, num_proteins, dim]
        """
        batch_size, num_proteins, dim = x.shape

        x_neighbors = torch.matmul(self.adj_matrix.unsqueeze(0), x)  # [batch_size, num_proteins, dim]

        x_out = self.linear(x_neighbors)
        x_out = self.norm(x_out)
        x_out = self.dropout(x_out)

        x_out = x_out + x

        return x_out
class MultiheadAttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout, attention_type ="self"):
        super().__init__()

        if attention_type == "self":
            self.attn = FlashMHA(embed_dim=dim, num_heads=heads, attention_dropout=dropout, batch_first=True)
        elif attention_type == "cross":
            self.attn = FlashMHCA(embed_dim=dim, num_heads=heads, attention_dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context, key_padding_mask):

        residual = x
        if context is None:
            attn_output, attn_weights = self.attn(
                pcpt_total_embs=x,
                pcpt_key_padding_mask=None,
            )
        else:
            key_padding_mask_ = None if key_padding_mask is None else ~key_padding_mask
            attn_output = self.attn(
                gene_total_embs=context,
                adt_total_embs=x,
                gene_padding_mask=key_padding_mask_,
                adt_padding_mask=None,
            )
        x = self.norm(residual + self.dropout(attn_output))
        return x

class FeedForward(nn.Module):
    def __init__(self, dim, ff_mult=4, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        residual = x
        x = self.net(x)
        return self.norm(residual + x)



class ContinuousValueEncoder(nn.Module):
    """
    Encode real number values to a vector using neural nets projection.
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_value: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(1, d_model)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.max_value = max_value

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len]
        """
        x = x.unsqueeze(-1)
        x = torch.clamp(x, max=self.max_value)
        x = self.activation(self.linear1(x))
        x = self.linear2(x)
        x = self.norm(x)
        return self.dropout(x)

class ProteinTransformer(nn.Module):
    def __init__(
        self,
        *,
        num_tokens,
        max_seq_len,
        dim,
        depth,
        heads,

        ff_mult=4,

        emb_dropout=0.2,
        ff_dropout=0.1,
        attn_dropout=0.1,

        tie_embed=False,

        use_gnn=False,
        protein_name_to_idx=None,
        ppi_edges_file=None,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_emb = nn.Embedding(num_tokens, dim)
        self.pos_emb = torch.zeros_like
        self.dim = dim
        self.heads = heads

        self.self_attn_layers = nn.ModuleList()
        for _ in range(depth):
            self.self_attn_layers.append(nn.ModuleList([
                MultiheadAttentionBlock(dim=dim, heads=heads, dropout=attn_dropout, attention_type="self"),
                FeedForward(dim, ff_mult, ff_dropout)
            ]))

        self.cross_attn_layers = nn.ModuleList()
        for _ in range(depth):
            self.cross_attn_layers.append(nn.ModuleList([
                MultiheadAttentionBlock(dim=dim, heads=heads, dropout=attn_dropout, attention_type="cross"),
                FeedForward(dim, ff_mult, ff_dropout)
            ]))
        self.dropout = nn.Dropout(emb_dropout)
        self.norm = nn.LayerNorm(dim)
        self.to_out1 = nn.Sequential(
            nn.Linear(dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        ) if not tie_embed else None
        self.to_out2 = nn.Sequential(
            nn.Linear(dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        ) if not tie_embed else None

        self.value_encoder = ContinuousValueEncoder(dim, dropout = emb_dropout, max_value = 512)

        self.use_gnn = use_gnn
        if use_gnn and protein_name_to_idx is not None and ppi_edges_file is not None:
            self.gnn_layer = ProteinGNNLayer(
                dim=dim,
                protein_name_to_idx=protein_name_to_idx,
                ppi_edges_file=ppi_edges_file,
                use_self_loops=True,
                dropout=emb_dropout
            )
        else:
            self.gnn_layer = None

    def forward(self, x, value, other_embedding=None, self_attn_mask=None, cross_attn_mask=None, output_attentions=False, **kwargs):
        b, n, device = *x.shape, x.device
        assert n <= self.max_seq_len, f'sequence length {n} must be less than the max sequence length {self.max_seq_len}'
        x = self.token_emb(x)

        if self.gnn_layer is not None:
            x = self.gnn_layer(x)

        value = self.value_encoder(value)

        if output_attentions:
            x.requires_grad_()

        x += self.pos_emb(x)
        x += value
        x = self.dropout(x)

        all_attentions = []
        for self_attn_block, ff_block in self.self_attn_layers:
            x = self_attn_block(
                x,
                context=None,
                key_padding_mask=None,
            )
            x = ff_block(x)

        for cross_attn_block, ff_block in self.cross_attn_layers:
            x = cross_attn_block(
                x,
                context=other_embedding,
                key_padding_mask=cross_attn_mask,
            )
            x = ff_block(x)

        x = self.norm(x)
        if output_attentions:
            return x, self.to_out1(x), self.to_out2(x), all_attentions
        else:
            return x, self.to_out1(x), self.to_out2(x), None

class ADTDecoder(nn.Module):
    """Predict protein abundance from RNA and masked ADT inputs."""

    def __init__(self,

                 num_tokens2=1,

                 adt_max_seq_len=1,

                 embed_dim=512,
                 depth=3,
                 use_gnn=True,
                 protein_name_to_idx=None,
                 ppi_edges_file=None,
                 ):
        super().__init__()
        self.adt_model = ProteinTransformer(
            num_tokens=num_tokens2,
            dim=embed_dim,
            depth=depth,
            max_seq_len=adt_max_seq_len,
            heads=8,
            use_gnn=use_gnn,
            protein_name_to_idx=protein_name_to_idx,
            ppi_edges_file=ppi_edges_file,
        )

    def forward(self, protein_ids, protein_values, rna_embedding, rna_padding_mask):
        embeddings, predictions, _, _ = self.adt_model(
            protein_ids,
            protein_values,
            other_embedding=rna_embedding,
            self_attn_mask=None,
            cross_attn_mask=rna_padding_mask,
            output_attentions=False,
        )
        return embeddings, predictions.squeeze(-1)
