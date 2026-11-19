import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 模块 1：手写 RMSNorm（带 FP32 混合精度保护）
# =====================================================================
class RMSNorm(nn.Module):
    """
    均方根层归一化 (Root Mean Square Layer Normalization)
    公式: y = (x / sqrt(mean(x^2) + eps)) * weight
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # TODO 1.1: 使用 nn.Parameter 注册可训练的缩放向量 self.weight，形状为 (d_model,)，初始化为全 1
        self.weight = nn.Parameter(torch.ones(d_model,) )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        # TODO 1.2:
        # 1. 将 x 转为 torch.float32 防止平方时溢出
        # 2. 沿着最后一个维度 (dim=-1, keepdim=True) 计算平方均值 variance = mean(x^2)
        # 3. 使用 torch.rsqrt(variance + self.eps) 归一化 x
        # 4. 将结果转回 orig_dtype，并乘以 self.weight 返回
        x_fp32 = x.to(torch.float32)
        # `.mean(dim=1)`：沿着第 1 维求平均 `keepdim=True`：求平均之后保留这一维，不会把它挤掉
        var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_fp32*torch.rsqrt(var + self.eps)
        return self.weight*x_norm.to(orig_dtype)


# =====================================================================
# 模块 2：手写 SwiGLU 前馈网络（带 8/3 维度缩放与硬件对齐）
# =====================================================================
class SwiGLUFFN(nn.Module):
    """
    现代大模型标准 SwiGLU 前馈网络
    公式: down_proj( F.silu(gate_proj(x)) * up_proj(x) )
    """

    def __init__(
        self, d_model: int, hidden_dim: int = None, multiple_of: int = 64
    ):
        super().__init__()
        if hidden_dim is None:
            # 标准 8/3 d_model 缩放并向上取整到 multiple_of 的整数倍
            hidden_dim = int(2 * (4 * d_model) / 3)
            hidden_dim = multiple_of * (
                (hidden_dim + multiple_of - 1) // multiple_of
            )
        self.hidden_dim = hidden_dim

        # TODO 2.1: 定义三个【无偏置 (bias=False)】的线性层:
        #   - self.gate_proj: d_model -> hidden_dim
        #   - self.up_proj:   d_model -> hidden_dim
        #   - self.down_proj: hidden_dim -> d_model
        self.gate_proj = nn.Linear(d_model, hidden_dim,bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim,bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model,bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO 2.2: 实现 SwiGLU 前向计算: down_proj( F.silu(gate_proj(x)) * up_proj(x) )

        return self.down_proj(F.silu(self.gate_proj(x)*self.up_proj(x)))


# =====================================================================
# 模块 3：手写 RoPE（旋转位置编码，支持 start_pos 偏移与 KV Cache）
# =====================================================================
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    将最后一个维度 D 切分为前半部分 x1 和后半部分 x2，返回拼接后的 [-x2, x1]
    例如 x 形状为 (B, H, T, D):
        x1 = x[..., : D // 2]
        x2 = x[..., D // 2 :]
    """
    D = x.shape[-1]
    # TODO 3.1: 切分前半部分与后半部分，并使用 torch.cat 沿着 dim=-1 拼接 (-x2, x1)
    x1 = x[...,:D//2]           # ...是魔法，省略前面的维度
    x2 = x[...,D//2:]
    # 或者用torch.chunk也行
    return torch.cat([-x2,x1],dim=-1)


class RotaryEmbedding(nn.Module):
    """
    预计算并缓存 cos 和 sin 频率表的旋转位置编码模块
    """

    def __init__(
        self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0
    ):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE 要求 head_dim 必须是偶数"
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        # 1. 计算逆频率 inv_freq: 1.0 / (base ** (arange(0, D, 2) / D)), shape: (D // 2,)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )

        # 2. 生成位置索引 t: [0, 1, ..., max_seq_len - 1], shape: (max_seq_len,)
        t = torch.arange(max_seq_len, dtype=torch.float32)

        # 3. 外积计算每个位置、每个频率的角度 freqs = t[:, None] * inv_freq[None, :], shape: (max_seq_len, D // 2)
        freqs = torch.outer(t, inv_freq)

        # 4. 将频率拼接一份使其与 head_dim 维度一致: shape (max_seq_len, D)
        #    并扩维成 (1, 1, max_seq_len, D) 以便与 (B, H, T, D) 广播
        emb = torch.cat([freqs, freqs], dim=-1).view(1, 1, max_seq_len, head_dim)

        # 使用我们上节课刚学的 register_buffer(..., persistent=False) 注册 cos_cached 和 sin_cached！
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        对输入的 q 和 k 施加旋转位置编码
        参数:
            q, k: shape 为 (B, H, T, D)
            start_pos: 当前序列在全局上下文中的起始位置（配合 KV Cache 使用）
        返回:
            q_rot, k_rot: 旋转后的 q 和 k，dtype 与输入保持一致
        """
        T = q.size(2)
        orig_dtype = q.dtype

        # 截取当前位置区间 [start_pos : start_pos + T] 对应的 cos 和 sin: shape (1, 1, T, D)
        cos = self.cos_cached[:, :, start_pos : start_pos + T, :].to(orig_dtype)
        sin = self.sin_cached[:, :, start_pos : start_pos + T, :].to(orig_dtype)

        # TODO 3.2: 利用公式 x_rot = x * cos + rotate_half(x) * sin 分别计算 q_rot 和 k_rot
        q_rot = q*cos + rotate_half(q)*sin
        k_rot = k*cos + rotate_half(k)*sin
        return q_rot, k_rot


# =====================================================================
# 模块 4：自动化单元测试与数学性质验证（请勿修改，用于验收你的实现）
# =====================================================================
def test_rmsnorm_against_pytorch():
    """测试 1：验证手写 RMSNorm 与 PyTorch 官方 nn.RMSNorm 数值与梯度完全一致"""
    torch.manual_seed(42)
    B, T, C = 2, 16, 128
    x1 = torch.randn(B, T, C, dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    my_norm = RMSNorm(C, eps=1e-6).to(torch.bfloat16)
    ref_norm = nn.RMSNorm(C, eps=1e-6).to(torch.bfloat16)

    y1 = my_norm(x1)
    y2 = ref_norm(x2)
    assert torch.allclose(y1, y2, atol=1e-3), "RMSNorm 前向输出与官方实现不一致"

    y1.sum().backward()
    y2.sum().backward()
    assert torch.allclose(
        x1.grad, x2.grad, atol=1e-3
    ), "RMSNorm 反向梯度与官方实现不一致"


def test_swiglu_dimension_and_forward():
    """测试 2：验证 SwiGLU 的 8/3 维度对齐与无偏置设计"""
    d_model = 256
    ffn = SwiGLUFFN(d_model=d_model, multiple_of=64)
    # 2 * (4 * 256) / 3 = 682.6 -> 向上取整到 64 的倍数应为 704
    assert (
        ffn.hidden_dim == 704
    ), f"期望 hidden_dim=704，实际得到 {ffn.hidden_dim}"
    assert ffn.gate_proj.bias is None, "SwiGLU 线性层应当设置 bias=False"

    x = torch.randn(2, 10, d_model)
    out = ffn(x)
    assert out.shape == (2, 10, d_model)


def test_rope_relative_position_invariance():
    """
    测试 3（核心数学性质验证！）：
    验证 RoPE 的相对位置不变性：
    位置 m=3 的 Query 与 位置 n=1 的 Key 的内积，
    必须严格等于整体平移 50 个位置后（即 m=53 的 Query 与 n=51 的 Key）的内积！
    """
    torch.manual_seed(42)
    D = 64
    rope = RotaryEmbedding(head_dim=D, max_seq_len=256)

    # 构造两个固定向量 q_vec 和 k_vec: shape (1, 1, 1, D)
    q_vec = torch.randn(1, 1, 1, D)
    k_vec = torch.randn(1, 1, 1, D)

    # 情况 A: q 在位置 m=3，k 在位置 n=1（相对距离 m - n = 2）
    q_m3, _ = rope(q_vec, q_vec, start_pos=3)
    _, k_n1 = rope(k_vec, k_vec, start_pos=1)
    score_A = (q_m3 @ k_n1.transpose(-2, -1)).item()

    # 情况 B: 整体向后平移 50 个位置 -> q 在位置 m=53，k 在位置 n=51（相对距离依然是 53 - 51 = 2！）
    q_m53, _ = rope(q_vec, q_vec, start_pos=53)
    _, k_n51 = rope(k_vec, k_vec, start_pos=51)
    score_B = (q_m53 @ k_n51.transpose(-2, -1)).item()

    assert abs(score_A - score_B) < 1e-5, (
        f"RoPE 相对位置不变性测试失败: score_A={score_A:.6f} !="
        f" score_B={score_B:.6f}"
    )


if __name__ == "__main__":
    print("============================================================")
    print("🧪 正在运行阶段 A（上）：RMSNorm / SwiGLU / RoPE 验收测试...")
    print("============================================================")
    test_rmsnorm_against_pytorch()
    print("✅ [PASS] 1. RMSNorm 前向与反向梯度对账通过 (BF16 精度保护生效)！")

    test_swiglu_dimension_and_forward()
    print(
        "✅ [PASS] 2. SwiGLU 门控网络与 8/3 硬件对齐维度 (256 -> 704) 验证通过！"
    )

    test_rope_relative_position_invariance()
    print(
        "✅ [PASS] 3. RoPE 旋转位置编码【相对距离内积不变性 (m=3,n=1 vs"
        " m=53,n=51)】数学验证通过！"
    )