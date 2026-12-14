"""RNA transformer for the scExpressor zero-shot checkpoint."""

import torch
from torch import Tensor, nn

from .flash_layers import FlashLayer, FlashscGPTGenerator


class SpeciesEmbedding(nn.Module):
    """Frozen gene priors restored from the checkpoint."""

    def __init__(self, weight: Tensor):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(weight)

    def forward(self, gene_ids: Tensor) -> Tensor:
        return self.emb(gene_ids)


class RNAEncoder(nn.Module):
    """Encode human RNA while preserving the published checkpoint layout."""

    def __init__(
        self, ntoken, *, vocab, d_model, nhead, d_hid, nlayers, nlayers_cls,
        dropout, pad_token, human_embedding_weight, mouse_embedding_weight,
    ):
        super().__init__()
        self.encoder = GeneEncoder(ntoken, d_model, padding_idx=vocab[pad_token])
        self.value_encoder = ContinuousValueEncoder(d_model, dropout)
        encoder_layer = FlashLayer(
            d_model, nhead, d_hid, dropout, batch_first=True, norm_scheme="post"
        )
        self.transformer_encoder = FlashscGPTGenerator(encoder_layer, nlayers)

        # The full checkpoint includes these training heads and species weights.
        self.decoder = ExpressionHead(d_model)
        self.cls_decoder = ClassificationHead(d_model, nlayers_cls)
        self.human_species_embedding = SpeciesEmbedding(human_embedding_weight)
        self.mouse_species_embedding = SpeciesEmbedding(mouse_embedding_weight)
        self.perturb_embedding = nn.Embedding(2, d_model)
        self.encoder.embedding.weight.data.uniform_(-0.1, 0.1)

    def forward(self, gene_ids: Tensor, values: Tensor, padding_mask: Tensor) -> Tensor:
        species = self.human_species_embedding(gene_ids)
        token_embeddings = self.encoder(gene_ids)
        value_embeddings = self.value_encoder(values)
        embeddings = token_embeddings + value_embeddings + species.to(torch.float32)
        return self.transformer_encoder(embeddings, src_key_padding_mask=padding_mask)


class ExpressionHead(nn.Module):
    """Decode masked RNA values during fine-tuning."""

    def __init__(self, d_model):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LeakyReLU(),
            nn.Linear(d_model, d_model),
            nn.LeakyReLU(),
            nn.Linear(d_model, 1),
        )


    def forward(self, encoded: Tensor) -> Tensor:
        return self.fc(encoded).squeeze(-1)

class ClassificationHead(nn.Module):
    """Register the classification head weights stored in the checkpoint."""

    def __init__(self, d_model, depth):
        super().__init__()
        self._decoder = nn.ModuleList()
        for _ in range(depth - 1):
            self._decoder.extend([nn.Linear(d_model, d_model), nn.ReLU(), nn.LayerNorm(d_model)])
        self.out_layer = nn.Linear(d_model, 1)


class GeneEncoder(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )
        self.enc_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.embedding(x)  # (batch, seq_len, embsize)
        x = self.enc_norm(x)
        return x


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
