import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """沿最后一维切分 x，拼接 [-x2, x1]。"""
    half_dim = x.shape[-1] // 2
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    return torch.cat([-x2, x1], dim=-1)


class RotaryEmbedding(nn.Module):
    """从预计算的频率表中按位置索引生成旋转位置编码。"""

    def __init__(
        self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0
    ):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE 要求 head_dim 必须是偶数"
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)

        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        start_pos: int = 0,
        position_ids: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """旋转 q 和 k。position_ids 支持 (B, T) 或可广播的 (1, T)。"""
        if position_ids is None:
            position_ids = torch.arange(
                start_pos, start_pos + q.size(2), device=q.device
            ).unsqueeze(0)

        cos = self.cos_cached[position_ids].unsqueeze(1).to(q.dtype)
        sin = self.sin_cached[position_ids].unsqueeze(1).to(q.dtype)
        q_rot = q * cos + rotate_half(q) * sin
        k_rot = k * cos + rotate_half(k) * sin
        return q_rot, k_rot
