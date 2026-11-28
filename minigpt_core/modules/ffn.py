import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUFFN(nn.Module):
    """使用可配置中间维度的门控前馈网络。"""

    def __init__(
        self, d_model: int, hidden_dim: int = None, multiple_of: int = 64
    ):
        super().__init__()
        if hidden_dim is None:
            # 使用 8/3 缩放，并向上对齐到 multiple_of 的整数倍。
            hidden_dim = int(2 * (4 * d_model) / 3)
            hidden_dim = multiple_of * (
                (hidden_dim + multiple_of - 1) // multiple_of
            )
        self.hidden_dim = hidden_dim

        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
