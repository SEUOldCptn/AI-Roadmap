import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """使用 FP32 计算均方根的层归一化。"""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_fp32 * torch.rsqrt(var + self.eps)
        return self.weight * x_norm.to(orig_dtype)
