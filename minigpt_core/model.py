import torch
import torch.nn as nn

from minigpt_core.modules.norm import RMSNorm
from minigpt_core.modules.ffn import SwiGLUFFN
from minigpt_core.modules.attention import ModernGroupedQueryAttention
from minigpt_core.modules.kv_cache import StaticKVCache


class ModernTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 2048,
        hidden_dim: int = None,
        norm_eps: float = 1e-6,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(d_model, eps=norm_eps)
        self.attn = ModernGroupedQueryAttention(
            d_model, n_heads, n_kv_heads, max_seq_len, rope_base=rope_base
        )
        self.ffn_norm = RMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLUFFN(d_model, hidden_dim=hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        kv_cache: StaticKVCache = None,
        use_sdpa: bool = True,
        position_ids: torch.Tensor = None,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.attn_norm(x),
            start_pos=start_pos,
            kv_cache=kv_cache,
            use_sdpa=use_sdpa,
            position_ids=position_ids,
        )
        x = x + self.ffn(self.ffn_norm(x))
        return x


class ModernMiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        n_layers: int,
        max_seq_len: int = 2048,
        tie_weights: bool = False,
        hidden_dim: int = None,
        norm_eps: float = 1e-6,
        rope_base: float = 10000.0,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.tie_weights = tie_weights
        self.gradient_checkpointing = gradient_checkpointing

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                ModernTransformerBlock(
                    d_model,
                    n_heads,
                    n_kv_heads,
                    max_seq_len,
                    hidden_dim=hidden_dim,
                    norm_eps=norm_eps,
                    rope_base=rope_base,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model, eps=norm_eps)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            self.lm_head.weight = self.token_emb.weight

    def count_actual_parameters(self) -> int:
        """统计可训练参数的元素个数，并显示参数明细。"""
        total = 0
        for name, param in self.named_parameters():
            total += param.numel() if param.requires_grad else 0
            print(
                f"  [参数明细] {name:<35} |"
                f" shape={str(list(param.shape)):<15} |"
                f" numel={param.numel()}"
            )
        return total

    def init_static_caches(
        self, batch_size: int, max_seq_len: int, device, dtype=torch.float32
    ) -> list[StaticKVCache]:
        return [
            StaticKVCache(
                max_batch_size=batch_size,
                n_kv_heads=block.attn.n_kv_heads,
                max_seq_len=max_seq_len,
                head_dim=block.attn.head_dim,
                dtype=dtype,
                device=device,
            )
            for block in self.blocks
        ]

    def forward(
        self,
        idx: torch.Tensor,
        start_pos: int = 0,
        kv_caches: list[StaticKVCache] = None,
        use_sdpa: bool = True,
        position_ids: torch.Tensor = None,
    ) -> torch.Tensor:
        x = self.token_emb(idx)
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    block,
                    x,
                    start_pos=start_pos,
                    kv_cache=cache,
                    use_sdpa=use_sdpa,
                    position_ids=position_ids,
                    use_reentrant=False,
                )
            else:

                x = block(
                    x,
                    start_pos=start_pos,
                    kv_cache=cache,
                    use_sdpa=use_sdpa,
                    position_ids=position_ids,
                )
        x = self.norm_f(x)
        return self.lm_head(x)
