import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from flash_attn.bert_padding import unpad_input, pad_input
from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func, flash_attn_varlen_kvpacked_func
from einops import rearrange
from functools import lru_cache
from typing import Optional, Tuple
import warnings




class FlashAttentionV2(nn.Module):
    """Implement the scaled dot product attention with softmax in flash_attn 2.
    Arguments
    ---------
        softmax_scale: The temperature to use for the softmax attention.
                      (default: 1/sqrt(d_keys) where d_keys is computed at
                      runtime)
        attention_dropout: The dropout rate to apply to the attention
                           (default: 0.0)
    """
    def __init__(self, softmax_scale=None, attention_dropout=0.0):
        super().__init__()
        self.softmax_scale = softmax_scale
        self.dropout_p = attention_dropout

    def forward(self, qkv, key_padding_mask=None, causal=False, cu_seqlens=None,
                max_s=None, need_weights=False):
        """Implements the multihead softmax attention.
        Arguments
        ---------
            qkv: The tensor containing the query, key, and value. (B, S, 3, H, D) if key_padding_mask is None
                if unpadded: (nnz, 3, h, d)
            key_padding_mask: a bool tensor of shape (B, S)
        """
        assert not need_weights
        assert qkv.dtype in [torch.float16, torch.bfloat16]
        assert qkv.is_cuda

        if cu_seqlens is None:
            batch_size = qkv.shape[0]
            seqlen = qkv.shape[1]
            if key_padding_mask is None:
                qkv = rearrange(qkv, 'b s ... -> (b s) ...')
                max_s = seqlen
                cu_seqlens = torch.arange(0, (batch_size + 1) * seqlen, step=seqlen, dtype=torch.int32, device=qkv.device)
                output = flash_attn_varlen_qkvpacked_func(
                    qkv, cu_seqlens, max_s, self.dropout_p if self.training else 0.0,
                    softmax_scale=self.softmax_scale, causal=causal
                )
                output = rearrange(output, '(b s) ... -> b s ...', b=batch_size)
            else:
                nheads = qkv.shape[-2]
                x = rearrange(qkv, 'b s three h d -> b s (three h d)')
                x_unpad, indices, cu_seqlens, max_s, _ = unpad_input(x, key_padding_mask)
                x_unpad = rearrange(x_unpad, 'nnz (three h d) -> nnz three h d', three=3, h=nheads)
                output_unpad = flash_attn_varlen_qkvpacked_func(
                    x_unpad, cu_seqlens, max_s, self.dropout_p if self.training else 0.0,
                    softmax_scale=self.softmax_scale, causal=causal
                )
                output = rearrange(pad_input(rearrange(output_unpad, 'nnz h d -> nnz (h d)'),
                                            indices, batch_size, seqlen),
                                'b s (h d) -> b s h d', h=nheads)
        else:
            assert max_s is not None
            output = flash_attn_varlen_qkvpacked_func(
                qkv, cu_seqlens, max_s, self.dropout_p if self.training else 0.0,
                softmax_scale=self.softmax_scale, causal=causal
            )

        return output, None
    

class FlashCrossAttentionV2(nn.Module):
    """Implement the scaled dot product attention with softmax.
    Arguments
    ---------
        softmax_scale: The temperature to use for the softmax attention.
                      (default: 1/sqrt(d_keys) where d_keys is computed at
                      runtime)
        attention_dropout: The dropout rate to apply to the attention
                           (default: 0.0)
    """
    def __init__(self, causal=False, softmax_scale=None, attention_dropout=0.0):
        super().__init__()

        assert flash_attn_varlen_kvpacked_func is not None, 'FlashAttention is not installed'
            
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.dropout_p = attention_dropout

    def forward(self, q, kv, causal=None, cu_seqlens=None, max_seqlen=None,
                cu_seqlens_k=None, max_seqlen_k=None, return_attn_probs=False):
        """Implements the multihead softmax attention.
        Arguments
        ---------
            q: The tensor containing the query. (B, Sq, H, D)
            kv: The tensor containing the key and value. (B, Sk, 2, H, D)
            causal: if passed, will override self.causal
            cu_seqlens: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
                of the sequences in the batch, used to index into q.
            max_seqlen: int. Maximum sequence length in the batch of q.
            cu_seqlens_k: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
                of the sequences in the batch, used to index into kv.
            max_seqlen_k: int. Maximum sequence length in the batch of k and v.
            return_attn_probs: if True, will return the attention weights as well
        """
        assert q.dtype in [torch.float16, torch.bfloat16]
        assert q.is_cuda and kv.is_cuda
        causal = self.causal if causal is None else causal
        unpadded = cu_seqlens is not None
        if unpadded:
            assert cu_seqlens.dtype == torch.int32
            assert max_seqlen is not None
            assert isinstance(max_seqlen, int)
            assert cu_seqlens_k is not None
            assert cu_seqlens_k.dtype == torch.int32
            assert max_seqlen_k is not None
            assert isinstance(max_seqlen, int)
            return flash_attn_varlen_kvpacked_func(
                q, kv, cu_seqlens, cu_seqlens_k, max_seqlen, max_seqlen_k,
                self.dropout_p if self.training else 0.0,
                softmax_scale=self.softmax_scale, causal=causal,
                return_attn_probs=return_attn_probs,
            )
        else:
            batch_size, seqlen_q = q.shape[0], q.shape[1]
            seqlen_k = kv.shape[1]
            assert kv.shape[0] == batch_size and kv.shape[3] == q.shape[2] and kv.shape[4] == q.shape[3]
            
            q = rearrange(q, 'b s ... -> (b s) ...')
            kv = rearrange(kv, 'b s ... -> (b s) ...')
            cu_seqlens_q = torch.arange(0, (batch_size + 1) * seqlen_q, step=seqlen_q,
                                        dtype=torch.int32, device=q.device)
            cu_seqlens_k = torch.arange(0, (batch_size + 1) * seqlen_k, step=seqlen_k,
                                        dtype=torch.int32, device=kv.device)
            if not return_attn_probs:
                output = flash_attn_varlen_kvpacked_func(
                    q, kv, cu_seqlens_q, cu_seqlens_k, seqlen_q, seqlen_k,
                    self.dropout_p if self.training else 0.0,
                    softmax_scale=self.softmax_scale, causal=causal,
                )
                output = rearrange(output, '(b s) ... -> b s ...', b=batch_size)
                return output
            else:
                output, softmax_lse, S_dmask = flash_attn_varlen_kvpacked_func(
                    q, kv, cu_seqlens_q, cu_seqlens_k, seqlen_q, seqlen_k,
                    self.dropout_p if self.training else 0.0,
                    softmax_scale=self.softmax_scale, causal=causal,
                    return_attn_probs=return_attn_probs,
                )
                output = rearrange(output, '(b s) ... -> b s ...', b=batch_size)
                return output, softmax_lse, S_dmask
     
        
class FlashMHA(nn.Module):
    """
    MHA self-attention layer for single modality.
    """

    def __init__(
        self,
        embed_dim,
        num_heads,
        bias=True,
        batch_first=True,
        attention_dropout=0.0,
        causal=False,
        device=None,
        dtype=None
    ) -> None:
        
        assert batch_first
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.embed_dim = embed_dim
        self.causal = causal
        self.batch_first = batch_first

        self.num_heads = num_heads
        assert (
            self.embed_dim % num_heads == 0
        ), "self.kdim must be divisible by num_heads"
        self.head_dim = self.embed_dim // num_heads
        assert (
            self.head_dim % 8 == 0 and self.head_dim <= 128
        ), "Only support head_dim <= 128 and divisible by 8"

        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim, bias=bias, **factory_kwargs)
        self.self_attn = FlashAttentionV2(attention_dropout=attention_dropout)
        
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias, **factory_kwargs)

    def forward(
        self,
        pcpt_total_embs: Tensor,
        pcpt_key_padding_mask: Optional[Tensor] = None,
        need_weights=False,
    ):
        """
        pcpt_total_embs: (batch, pcpt_len, hidden_dim) (where hidden_dim = num heads * head dim)
        pcpt_key_padding_mask: bool tensor of shape (batch, pcpt_len), 1 means valid and 0 means not valid.
        """
        pcpt_qkv = self.Wqkv(pcpt_total_embs)

        pcpt_qkv = rearrange(pcpt_qkv, "b s (three h d) -> b s three h d", three=3, h=self.num_heads)

        # full self attention on pcpt genes
        pcpt_context, pcpt_attn_weights = self.self_attn(
            pcpt_qkv,
            key_padding_mask=pcpt_key_padding_mask,
            need_weights=need_weights,
            causal=self.causal,
        )
        pcpt_context = self.out_proj(rearrange(pcpt_context, "b s h d -> b s (h d)"))
        
        
        
        
        return pcpt_context, pcpt_attn_weights
    

    
    
class FlashLayer(nn.Module):
    r"""TransformerEncoderLayer is made up of self-attn, cross-attn and feedforward network.

    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or gelu (default=relu).
        layer_norm_eps: the eps value in layer normalization components (default=1e-5).
        batch_first: If ``True``, then the input and output tensors are provided
            as (batch, seq, feature). Default: ``True`.
    """

    __constants__ = ["batch_first"]

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        layer_norm_eps=1e-5,
        batch_first=True,
        device=None,
        dtype=None,
        norm_scheme="post"  # "pre" or "post"
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.self_attn = FlashMHA(
            embed_dim=d_model,
            num_heads=nhead,
            batch_first=batch_first,
            attention_dropout=dropout,
            **factory_kwargs,
        )
        
        
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, **factory_kwargs)

        # 1: self-attn; 2: cross-attn; 3: feedforward
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        

        self.activation = self._get_activation_fn(activation)
        self.norm_scheme = norm_scheme
        if norm_scheme not in ["pre", "post"]:
            raise ValueError("norm_scheme must be either pre or post")

    @staticmethod
    def _get_activation_fn(activation):
        if activation == "relu":
            return F.relu
        elif activation == "gelu":
            return F.gelu

        raise RuntimeError("activation should be relu/gelu, not {}".format(activation))

    def __setstate__(self, state):
        if "activation" not in state:
            state["activation"] = F.relu
        super().__setstate__(state)

    def _reverse_key_padding_mask(self, src_key_padding_mask):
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

    def forward(
        self,
        src: Tensor,  
        src_key_padding_mask: Optional[Tensor] = None,  
        **kwargs  # 接受其他可能的参数
    ) -> Tensor:
        r"""Pass the input through the encoder layer.

    Args:
        src: the sequence to the encoder layer (required).
        src_key_padding_mask: the key padding mask for sequence (optional).

    Shape:
        src: :math:`(N, S, E)`.
    """
        
        #print(f"FlashLayer.forward called - src_key_padding_mask dtype: {src_key_padding_mask.dtype}")
        pcpt_key_padding_mask_ = self._reverse_key_padding_mask(src_key_padding_mask)
        #print(f"FlashLayer.forward called - src dtype: {src.dtype}")

        if self.norm_scheme == "pre":
            # self attention
            src = self.norm1(src)
            src_ = self.self_attn(
                src,
                pcpt_key_padding_mask=pcpt_key_padding_mask_,
            )[0]
            src = src + self.dropout1(src_)
        
            # feed forward
            src = self.norm2(src)
            src_ = self.linear2(
                self.dropout(self.activation(self.linear1(src)))
        )
            src = src + self.dropout2(src_)

        else:
            # self attention
            src_ = self.self_attn(
                src,
                pcpt_key_padding_mask=pcpt_key_padding_mask_,
            )[0]
            # add & norm
            src = src + self.dropout1(src_)
            src = self.norm1(src)
        
            # feed forward
            src_ = self.linear2(
                self.dropout(self.activation(self.linear1(src)))
            )
            # add & norm
            src = src + self.dropout2(src_)
            src = self.norm2(src)
        return src
    
    
class FlashMHCA(nn.Module):
    """
    Multi-head cross-attention layer for scGPT.
    """

    def __init__(
        self,
        embed_dim,
        num_heads,
        bias=True,
        batch_first=True,
        attention_dropout=0.0,
        causal=False,
        device=None,
        dtype=None,
    ) -> None:
        assert batch_first
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.embed_dim = embed_dim
        self.causal = causal

        self.num_heads = num_heads
        assert (
            self.embed_dim % num_heads == 0
        ), "self.kdim must be divisible by num_heads"
        self.head_dim = self.embed_dim // num_heads
        assert (
            self.head_dim % 8 == 0 and self.head_dim <= 128
        ), "Only support head_dim <= 128 and divisible by 8"

        self.Wq = nn.Linear(embed_dim, embed_dim, bias=bias, **factory_kwargs)
        self.Wkv = nn.Linear(embed_dim, 2 * embed_dim, bias=bias, **factory_kwargs)
        self.cross_attn = FlashCrossAttentionV2(attention_dropout=attention_dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias, **factory_kwargs)

    def forward(
        self,
        gene_total_embs: Tensor,
        adt_total_embs: Tensor,
        gene_padding_mask: Optional[Tensor] = None,
        adt_padding_mask: Optional[Tensor] = None,
    ):
        """
        gene_total_embs: (batch, gen_len, hidden_dim) (where hidden_dim = num heads * head dim)
        adt_total_embs: (batch, adt_len, hidden_dim)
        gene_key_padding_mask: bool tensor of shape (batch, gen_len), 1 means valid and 0 means not valid.
        adt_key_padding_mask: bool tensor of shape (batch, adt_len), 1 means valid and 0 means not valid.
        """
        #print(gene_total_embs.shape, adt_total_embs.shape)
        batch_size, adt_seq_len = adt_total_embs.shape[0], adt_total_embs.shape[1]
        batch_size, rna_seq_len = gene_total_embs.shape[0], gene_total_embs.shape[1]
        adt_q = self.Wq(adt_total_embs)
        #adt_q = rearrange(adt_q, "b s (h d) -> b s h d", h=self.num_heads)
        

        gene_kv = self.Wkv(gene_total_embs)
        # [batch, rna_seq_len, 2*embed_dim] -> [batch, rna_seq_len, 2, num_heads, head_dim]
        gene_kv = rearrange(gene_kv, "b s (two h d) -> b s two h d", two=2, h=self.num_heads)

         #处理 adt_padding_mask 为 None 的情况
        if adt_padding_mask is None:
            adt_padding_mask = torch.ones(batch_size, adt_seq_len, dtype=torch.bool, device=adt_total_embs.device)
        
        # 处理 gene_padding_mask 为 None 的情况
        if gene_padding_mask is None:
            gene_seq_len = gene_total_embs.shape[1]
            gene_padding_mask = torch.ones(batch_size, gene_seq_len, dtype=torch.bool, device=gene_total_embs.device)
        
        adt_q_unpad, indices_q, cu_seqlens_q, max_seqlen_q, _ = unpad_input(adt_q, adt_padding_mask)
        # 对 gene_kv 进行正确的 unpad 处理：先展平，再 unpad，再重排
        gene_kv_flat = rearrange(gene_kv, 'b s two h d -> b s (two h d)')
        gene_kv_unpad, indices_kv, cu_seqlens_kv, max_seqlen_kv, _ = unpad_input(gene_kv_flat, gene_padding_mask)
        gene_kv_unpad = rearrange(gene_kv_unpad, 'nnz (two h d) -> nnz two h d', two=2, h=self.num_heads)
    
        # 在 unpad 之后再 rearrange 到多头格式
        adt_q_unpad = rearrange(adt_q_unpad, "nnz (h d) -> nnz h d", h=self.num_heads)
        
        
        
        
        # cross attention on adt and genes
        output_unpad = self.cross_attn(
            adt_q_unpad,
            gene_kv_unpad,
            cu_seqlens=cu_seqlens_q,
            max_seqlen=max_seqlen_q,
            cu_seqlens_k=cu_seqlens_kv,
            max_seqlen_k=max_seqlen_kv)
        output = pad_input(rearrange(output_unpad, 'nnz h d -> nnz (h d)'), indices_q, batch=batch_size, seqlen=adt_seq_len)
        output = self.out_proj(output)

        return output

from torch.nn.modules.transformer import _get_clones
class FlashscGPTGenerator(nn.Module):
    # takes in the set of different inputs in an mapping
    r"""A stack of N encoder layers.

    Args:
        encoder_layer: an instance of the FlashscGPTLayer() class (required).
        num_layers: the number of sub-encoder-layers in the encoder (required).
        norm: the layer normalization component (optional).
    """

    __constants__ = ["norm"]

    def __init__(
        self,
        encoder_layer,
        num_layers,
        norm=None,
        mask_check=True,
    ):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.mask_check = mask_check

    def forward(
        self,
        src: Tensor,
        src_key_padding_mask: Optional[Tensor] = None,  
        
    ) -> Tensor:
        r"""Pass the input through the encoder layers in turn.
        """
        
        if src_key_padding_mask is not None:
            _skpm_dtype = src_key_padding_mask.dtype
            if _skpm_dtype != torch.bool and not torch.is_floating_point(
                src_key_padding_mask
            ):
                raise AssertionError(
                    "only bool and floating types of key_padding_mask are supported"
                )

        for mod in self.layers:
            pcpt_total_embs = mod(
                src,
                src_key_padding_mask=src_key_padding_mask,
            )

        if self.norm is not None:
            pcpt_total_embs = self.norm(pcpt_total_embs)
            

        return pcpt_total_embs
