import torch
from torch import nn
import torch
import torch.nn.functional as F
from torch import tensor, abs as torch_abs, logical_not
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from typing import Dict, Mapping, Optional, Tuple, Any, Union
from torch import Tensor
try: 
    from .flash_layers import FlashMHCA,FlashMHA
    
    flash_attn_available = True
except ImportError:
    import warnings

    warnings.warn("flash_attn is not installed")
    flash_attn_available = False

from .spatial_gcn import SpatialGCN

def masked_adt_loss(
    input: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """
    Compute the masked MSE loss between input and target.
    """
    mask = mask.float()
    loss = torch.abs(target-input) * mask
    return loss.sum() / mask.sum()


def masked_mse_loss(
    input: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """
    Compute the masked MSE loss between input and target.
    """
    mask = mask.float()
    loss = F.mse_loss(input * mask, target * mask, reduction="sum")
    return loss / mask.sum()


def quantile_loss(
    pred: torch.Tensor, truth: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    mask=mask.float()
    q = tensor([0.05,0.15,0.25,0.35,0.45,0.55,0.65,0.75,0.85,0.95], device = pred.device)
    bias = pred - truth[:, :, None]
    
    I_over = bias.detach() > 0.
    q_weight = I_over * (1 - q) + logical_not(I_over) * q
    
    q_loss = torch_abs(bias) * q_weight
    q_loss = q_loss.sum(axis = 2) * mask
    return q_loss.sum()/ mask.sum()

        


def criterion_neg_log_bernoulli(
    input: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """
    Compute the negative log-likelihood of Bernoulli distribution
    """
    mask = mask.float()
    bernoulli = torch.distributions.Bernoulli(probs=input)
    masked_log_probs = bernoulli.log_prob((target > 0).float()) * mask
    return -masked_log_probs.sum() / mask.sum()


def masked_relative_error(
    input: torch.Tensor, target: torch.Tensor, mask: torch.LongTensor
) -> torch.Tensor:
    """
    Compute the masked relative error between input and target.
    """
    assert mask.any()
    loss = torch.abs(input[mask] - target[mask]) / (target[mask] + 1e-6)
    return loss.mean()

def reverse_key_padding_mask(src_key_padding_mask):
        """
        Reverse the true false values of the key padding mask. This is because
        we follow pytorch rule that the mask is True for padded tokens, but
        in the inner flash MHA, it assumes the mask is False for padded tokens.
        """
        if src_key_padding_mask is None:
            return None

        # if not src_key_padding_mask.any().item():
        #     # no padding tokens in src
        #     return None
        return ~src_key_padding_mask

class ProteinGNNLayer(nn.Module):
    """
    GNN layer for protein-protein interaction network.
    Since PPI edges are pre-processed, all nodes are guaranteed to be in the protein set.
    """
    def __init__(self, dim, protein_name_to_idx, ppi_edges_file, use_self_loops=True, dropout=0.1, num_proteins=None):
        super().__init__()
        self.dim = dim
        self.protein_name_to_idx = protein_name_to_idx
        self.use_self_loops = use_self_loops
        self.num_proteins = num_proteins or len(protein_name_to_idx)
        
        # Build adjacency matrix from PPI edges
        self.register_buffer('adj_matrix', self._build_adjacency_matrix(ppi_edges_file))
        
        # GNN layers
        self.linear = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        
    def _build_adjacency_matrix(self, ppi_edges_file):
        """
        Build sparse adjacency matrix from pre-processed PPI edges file.
        All nodes in edges are guaranteed to be in protein_name_to_idx.
        Returns: torch.Tensor of shape [num_proteins, num_proteins]
        """
        num_proteins = self.num_proteins
        adj = torch.zeros(num_proteins, num_proteins, dtype=torch.float32)
        
        # Read PPI edges and build adjacency matrix
        with open(ppi_edges_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) >= 2:
                    protein1, protein2 = parts[0], parts[1]
                    if protein1 not in self.protein_name_to_idx or protein2 not in self.protein_name_to_idx:
                        continue
                    idx1 = self.protein_name_to_idx[protein1]
                    idx2 = self.protein_name_to_idx[protein2]
                    if idx1 >= num_proteins or idx2 >= num_proteins:
                        continue
                    # Make it undirected (symmetric)
                    adj[idx1, idx2] = 1.0
                    adj[idx2, idx1] = 1.0
        
        # Add self-loops if needed
        if self.use_self_loops:
            adj += torch.eye(num_proteins, dtype=torch.float32)
        
        # Normalize adjacency matrix (symmetric normalization)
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
        
        # Apply normalized adjacency matrix: [batch_size, num_proteins, dim]
        # x: [batch_size, num_proteins, dim]
        # adj_matrix: [num_proteins, num_proteins]
        x_neighbors = torch.matmul(self.adj_matrix.unsqueeze(0), x)  # [batch_size, num_proteins, dim]
        
        # Apply linear transformation
        x_out = self.linear(x_neighbors)
        x_out = self.norm(x_out)
        x_out = self.dropout(x_out)
        
        # Residual connection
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

    def forward(self, x, context, key_padding_mask, query_padding_mask=None):
        
        residual = x 
        #print(f"MultiheadAttentionBlock - key_padding_mask dtype: {key_padding_mask.dtype}")
        #print(f"MultiheadAttentionBlock - x dtype: {x.dtype}")
        #print(f"MultiheadAttentionBlock - self.attn.Wqkv.weight dtype: {self.attn.Wqkv.weight.dtype}")
        if context is None:  
            attn_output, attn_weights = self.attn(
                pcpt_total_embs=x,
                pcpt_key_padding_mask=query_padding_mask,
            )
        else:
            key_padding_mask_ = reverse_key_padding_mask(key_padding_mask)
            attn_output = self.attn(
                gene_total_embs=context,
                adt_total_embs=x,
                gene_padding_mask=key_padding_mask_,
                adt_padding_mask=query_padding_mask,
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
        # TODO: test using actual embedding layer if input is categorical
        # expand last dimension
        x = x.unsqueeze(-1)
        # clip x to [-inf, max_value]
        x = torch.clamp(x, max=self.max_value)
        x = self.activation(self.linear1(x))
        x = self.linear2(x)
        x = self.norm(x)
        return self.dropout(x)

class PerformerLM_ADT(nn.Module):
    def __init__(
        self,
        *,
        num_tokens,                         
        max_seq_len,                        
        dim,                                
        depth,                              
        heads,                              
        dim_head=64,                        
        local_attn_heads=0,
        local_window_size=256,
        causal=False,
        ff_mult=4,
        nb_features=None,
        feature_redraw_interval=1000,
        reversible=False,
        ff_chunks=1,
        ff_glu=False,
        emb_dropout=0.2,
        ff_dropout=0.1,
        attn_dropout=0.1,
        generalized_attention=False,
        kernel_fn=nn.ReLU(),
        use_scalenorm=False,
        use_rezero=False,
        cross_attend=False,
        no_projection=False,
        tie_embed=False,                  
        g2v_position_emb=True,            
        auto_check_redraw=True,
        qkv_bias=False,
        # New parameters for GNN
        use_gnn=False,
        protein_name_to_idx=None,
        ppi_edges_file=None,
        saprot_full=None,
        has_saprot=None,
        saprot_dim=1280,
        # Spatial cell-cell GCN (after cross-attn, before decoder)
        use_spatial_gcn=False,
        spatial_gcn_layers=1,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_emb = nn.Embedding(num_tokens, dim)
        self.pos_emb = torch.zeros_like
        self.dim = dim
        self.heads = heads
        self.saprot_projector = nn.Linear(saprot_dim, dim)
        if saprot_full is None:
            saprot_full = torch.zeros(num_tokens, saprot_dim, dtype=torch.float32)
        if has_saprot is None:
            has_saprot = torch.zeros(num_tokens, dtype=torch.bool)
        if saprot_full.shape[0] != num_tokens:
            raise ValueError(f"saprot_full first dim {saprot_full.shape[0]} must match num_tokens {num_tokens}")
        if has_saprot.shape[0] != num_tokens:
            raise ValueError(f"has_saprot first dim {has_saprot.shape[0]} must match num_tokens {num_tokens}")
        self.register_buffer("saprot_full", saprot_full.float())
        self.register_buffer("has_saprot", has_saprot.bool())
        
        # Self-attention blocks: depth个(self-attn -> ff)块
        self.self_attn_layers = nn.ModuleList()
        for _ in range(depth):
            self.self_attn_layers.append(nn.ModuleList([
                MultiheadAttentionBlock(dim=dim, heads=heads, dropout=attn_dropout, attention_type="self"),
                FeedForward(dim, ff_mult, ff_dropout)
            ]))
        
        # Cross-attention blocks: depth个(cross-attn -> ff)块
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
        
        # Add GNN layer if enabled
        self.use_gnn = use_gnn
        if use_gnn and protein_name_to_idx is not None and ppi_edges_file is not None:
            self.gnn_layer = ProteinGNNLayer(
                dim=dim,
                protein_name_to_idx=protein_name_to_idx,
                ppi_edges_file=ppi_edges_file,
                use_self_loops=True,
                dropout=emb_dropout,
                num_proteins=num_tokens,
            )
        else:
            self.gnn_layer = None

        self.use_spatial_gcn = use_spatial_gcn
        if use_spatial_gcn:
            self.spatial_gcn = SpatialGCN(
                dim=dim,
                num_layers=spatial_gcn_layers,
                dropout=emb_dropout,
            )
        else:
            self.spatial_gcn = None

    def forward(
        self,
        x,
        value,
        other_embedding=None,
        self_attn_mask=None,
        cross_attn_mask=None,
        output_attentions=False,
        spatial_adj=None,
        **kwargs,
    ):
        b, n, device = *x.shape, x.device
        assert n <= self.max_seq_len, f'sequence length {n} must be less than the max sequence length {self.max_seq_len}'
        protein_valid_mask = self_attn_mask
        if protein_valid_mask is not None:
            protein_valid_mask = protein_valid_mask.bool()

        # Step 1: Token embedding / SaProt-projected embedding.
        token_x = self.token_emb(x)
        saprot_x = self.saprot_projector(self.saprot_full[x])
        use_saprot = self.has_saprot[x].unsqueeze(-1)
        x = torch.where(use_saprot, saprot_x, token_x)
        if protein_valid_mask is not None:
            x = x.masked_fill(~protein_valid_mask.unsqueeze(-1), 0.0)
        
        # Step 2: Apply GNN layer using token embedding as initial node features
        if self.gnn_layer is not None:
            x = self.gnn_layer(x)
            if protein_valid_mask is not None:
                x = x.masked_fill(~protein_valid_mask.unsqueeze(-1), 0.0)
        
        # Step 3: Encode values
        value = self.value_encoder(value)

        if output_attentions:
            x.requires_grad_()
        
        # Step 4: Add position and value embeddings
        x += self.pos_emb(x)
        x += value
        x = self.dropout(x)
        if protein_valid_mask is not None:
            x = x.masked_fill(~protein_valid_mask.unsqueeze(-1), 0.0)
        
        all_attentions = []
        # 先处理所有self-attention块
        for self_attn_block, ff_block in self.self_attn_layers:
            x = self_attn_block(
                x,
                context=None,
                key_padding_mask=None,
                query_padding_mask=protein_valid_mask,
            )
            x = ff_block(x)
            if protein_valid_mask is not None:
                x = x.masked_fill(~protein_valid_mask.unsqueeze(-1), 0.0)
        
        # 然后处理所有cross-attention块
        for cross_attn_block, ff_block in self.cross_attn_layers:
            x = cross_attn_block(
                x,
                context=other_embedding,
                key_padding_mask=cross_attn_mask,
                query_padding_mask=protein_valid_mask,
            )
            x = ff_block(x)
            if protein_valid_mask is not None:
                x = x.masked_fill(~protein_valid_mask.unsqueeze(-1), 0.0)

        x = self.norm(x)
        if protein_valid_mask is not None:
            x = x.masked_fill(~protein_valid_mask.unsqueeze(-1), 0.0)

        # Step 5: Spatial cell-cell GCN on protein-token embeddings before decoder
        if self.spatial_gcn is not None and spatial_adj is not None:
            if spatial_adj.shape[0] != x.shape[0] or spatial_adj.shape[1] != x.shape[0]:
                raise ValueError(
                    f"spatial_adj shape {tuple(spatial_adj.shape)} must be [B, B] with B={x.shape[0]}"
                )
            x = self.spatial_gcn(x, spatial_adj.to(dtype=x.dtype, device=x.device))
            if protein_valid_mask is not None:
                x = x.masked_fill(~protein_valid_mask.unsqueeze(-1), 0.0)

        if output_attentions:
            return x, self.to_out1(x), self.to_out2(x), all_attentions
        else:
            return x, self.to_out1(x), self.to_out2(x), None

class BLIP_Pretrain(nn.Module):
    def __init__(self,                 
                 num_tokens=1,
                 num_tokens2=1,
                 rna_max_seq_len=1,
                 adt_max_seq_len=1,
                 g2v_position_emb=True,
                 embed_dim=512,
                 depth=3,
                 # GNN parameters
                 use_gnn=True,
                 protein_name_to_idx=None,
                 ppi_edges_file=None,
                 saprot_full=None,
                 has_saprot=None,
                 saprot_dim=1280,
                 use_spatial_gcn=False,
                 spatial_gcn_layers=1,
                 ):
        super().__init__()
        self.adt_model = PerformerLM_ADT(
            num_tokens=num_tokens2,
            dim=embed_dim,
            depth=depth,
            max_seq_len=adt_max_seq_len,
            heads=8,
            local_attn_heads=0,
            g2v_position_emb=g2v_position_emb,
            causal=False,
            cross_attend=True,
            # Pass GNN parameters
            use_gnn=use_gnn,
            protein_name_to_idx=protein_name_to_idx,
            ppi_edges_file=ppi_edges_file,
            saprot_full=saprot_full,
            has_saprot=has_saprot,
            saprot_dim=saprot_dim,
            use_spatial_gcn=use_spatial_gcn,
            spatial_gcn_layers=spatial_gcn_layers,
        )

    def forward(
        self,
        input_protein_id,
        input_protein_values,
        target_protein_values,
        rna_embedding,
        protein_mask,
        rna_mask,
        output_atten=False,
        spatial_adj=None,
    ):
        adt_mask = (target_protein_values != -1)
        adt_embeddings, adt_to_out, adt_to_out_quantiles, adt_gene_atten = self.adt_model(
            input_protein_id,
            input_protein_values,
            other_embedding=rna_embedding,
            self_attn_mask=protein_mask,
            cross_attn_mask=rna_mask,
            output_attentions=output_atten,
            spatial_adj=spatial_adj,
        )
        return adt_embeddings, adt_to_out, adt_to_out_quantiles, adt_gene_atten, target_protein_values, adt_mask
