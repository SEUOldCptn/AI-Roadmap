import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt_core.modules.rope import RotaryEmbedding
from minigpt_core.modules.kv_cache import StaticKVCache


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """将每个 K 或 V 头扩展到对应的查询头。"""
    if n_rep == 1:
        return x
    B, H_kv, S, D = x.shape
    return (
        x[:, :, None, :, :]
        .expand(B, H_kv, n_rep, S, D)
        .reshape(B, H_kv * n_rep, S, D)
    )


class ModernGroupedQueryAttention(nn.Module):
    """支持 RoPE、静态 KV 缓存和 SDPA 的分组查询注意力。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        assert (
            n_heads % n_kv_heads == 0
        ), "n_heads 必须能被 n_kv_heads 整除 (GQA 分组要求)"

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.num_queries_per_kv = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        self.rope = RotaryEmbedding(
            head_dim=self.head_dim, max_seq_len=max_seq_len, base=rope_base
        )
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(max_seq_len, max_seq_len)).view(
                1, 1, max_seq_len, max_seq_len
            ),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        kv_cache: StaticKVCache = None,
        use_sdpa: bool = True,
        position_ids: torch.Tensor = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        q = (
            self.q_proj(x)
            .view(B, T, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(B, T, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(B, T, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        # 缓存旋转后的 K，后续解码可直接复用。
        q, k = self.rope(q, k, start_pos=start_pos, position_ids=position_ids)
        if kv_cache is not None:
            k, v = kv_cache.update(k, v, start_pos)

        total_seq_len = k.size(2)
        k_expanded = repeat_kv(k, n_rep=self.num_queries_per_kv)
        v_expanded = repeat_kv(v, n_rep=self.num_queries_per_kv)

        if use_sdpa and kv_cache is None and start_pos == 0 and T > 1:
            out = F.scaled_dot_product_attention(
                q, k_expanded, v_expanded, is_causal=True
            )
        else:
            mask = self.causal_mask[
                :, :, start_pos : start_pos + T, :total_seq_len
            ]
            if use_sdpa:
                out = F.scaled_dot_product_attention(
                    q, k_expanded, v_expanded, attn_mask=mask.bool()
                )
            else:
                scores = (q @ k_expanded.transpose(-2, -1)) / (self.head_dim**0.5)
                scores = scores.masked_fill(mask == 0, float("-inf"))
                out = F.softmax(scores, dim=-1) @ v_expanded

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)
