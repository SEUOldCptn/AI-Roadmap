import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from minigpt_core.modules.attention import repeat_kv
from minigpt_core.modules.ffn import SwiGLUFFN
from minigpt_core.modules.kv_cache import StaticKVCache
from minigpt_core.modules.norm import RMSNorm
from minigpt_core.modules.rope import RotaryEmbedding


# =====================================================================
# 任务 1：带 QK-Norm 开关的现代 GQA 注意力层（对应大纲 A6）
# =====================================================================
class QKNormGroupedQueryAttention(nn.Module):
    """
    需求描述：
    在 ModernGroupedQueryAttention 的基础上增加 QK-Norm 机制（Gemma 2/3、Qwen 3 标配）。

    关键设计约束：
    1. 初始化参数：
       - 与 ModernGroupedQueryAttention 保持一致，新增 `qk_norm: bool = False` 和 `norm_eps: float = 1e-6`。
       - 当 `qk_norm=True` 时，创建两个 `RMSNorm(self.head_dim, eps=norm_eps)`：
         `self.q_norm` 和 `self.k_norm`（注意：是 head 维度归一化，所有头共享同一组 head_dim 权重；
         如果改用 per-head 独立权重，参数量会变大，本练习统一按 Qwen 3 / Gemma 风格使用 head_dim 共享权重）。
       - 当 `qk_norm=False` 时，`self.q_norm` 和 `self.k_norm` 设为 `None`。
    2. 前向传播顺序（非常重要！）：
       a. q_proj / k_proj / v_proj -> reshape 为 [B, H, T, head_dim]
       b. 若启用 qk_norm：对 q、k 分别做 RMSNorm（在 **RoPE 之前** 执行！）
       c. 对 q、k 执行 RoPE（支持 start_pos 与 position_ids）
       d. 若传入 kv_cache：更新并取出完整 k, v
       e. repeat_kv 扩展到 n_heads
       f. 按 use_sdpa / causal_mask 计算注意力输出 -> reshape -> out_proj
    3. 当 `qk_norm=False` 时，数学行为必须与 `ModernGroupedQueryAttention` 完全等价。
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
        qk_norm: bool = False,
        norm_eps: float = 1e-6,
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
        self.use_qk_norm = qk_norm

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        # TODO 1.1: 根据 qk_norm 开关初始化 self.q_norm 与 self.k_norm（使用 RMSNorm）
        self.q_norm = None if qk_norm == False else RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = None if qk_norm == False else RMSNorm(self.head_dim, eps=norm_eps)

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
        # TODO 1.2: 实现带 QK-Norm 开关的前向传播（注意 QK-Norm 必须在 RoPE 之前）
        B, T, D = x.shape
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
            self
             .v_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
             .transpose(1, 2)
        )
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q,k = self.rope(q, k, start_pos=start_pos, position_ids=position_ids)

        if kv_cache is not None:
            k, v = kv_cache.update(k,v,start_pos=start_pos)
        n_rep = self.n_heads // self.n_kv_heads
        k_expended = repeat_kv(k, n_rep)
        v_expended = repeat_kv(v, n_rep)
        total_seq_len = k.size(2)
        attn_mask = self.causal_mask[:, :, start_pos:start_pos + T, :total_seq_len ].bool()
        if use_sdpa:
            out = F.scaled_dot_product_attention(
                q, k_expended, v_expended, is_causal=True
            )
        else:
            scores = q @ k_expended.transpose(-2, -1) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~attn_mask, -float("inf"))
            attn_weights = F.softmax(scores, dim=-1)
            out = attn_weights @ v_expended
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.out_proj(out)





# =====================================================================
# 任务 2：Top-k Router 与稀疏 MoE FFN（对应大纲 A6）
# =====================================================================
class TopKMoEFFN(nn.Module):
    """
    需求描述：
    实现一个极简、数学正确的稀疏 Top-k Mixture-of-Experts 前馈网络（默认 Top-2）。
    每个专家（Expert）复用你已实现的 `SwiGLUFFN`。

    数据结构与路由规则（公式规范）：
    1. 参数定义：
       - 路由器线性映射：W_g ∈ R^{E × d}（无偏置，d = d_model, E = num_experts）
       - E 个独立专家：E_e(x) 为参数互不共享的 SwiGLUFFN（e ∈ {0, ..., E-1}）
       - 约束：1 ≤ k ≤ E（k = top_k）
    2. 前向传播，给定输入张量 X ∈ R^{B × T × d}：
       a. 展平 token 维度：X_flat ∈ R^{N × d}，其中 N = B · T。
       b. 路由器打分：z_t = W_g x_t ∈ R^{E}，汇总为 Z ∈ R^{N × E}。
       c. 全专家路由概率（低精度输入建议在 FP32 下计算 Softmax 与辅助损失）：
          p_{t,e} = exp(z_{t,e}) / Σ_{j=0}^{E-1} exp(z_{t,j})，P_router ∈ R^{N × E}，且 Σ_e p_{t,e} = 1。
       d. Top-k 稀疏选择：对每个 token 选取概率最高的 k 个专家下标集合 S_t ⊂ {0, ..., E-1}，|S_t| = k。
       e. 选中权重重归一化（恢复与 x 相同 dtype，分母做数值下界保护防除零）：
          w_{t,e} = p_{t,e} / Σ_{j ∈ S_t} p_{t,j} （当 e ∈ S_t），满足 Σ_{e ∈ S_t} w_{t,e} = 1。
       f. 稀疏分发与加权汇总（仅对命中的 token 调用对应专家，避免无效计算；
          需保证梯度能同时回传至被命中的专家参数与路由器 W_g）：
          - 对每个专家 e，仅取满足 e ∈ S_t 的 token 集合 {t | e ∈ S_t}；若该集合为空则跳过。
          - 计算 y_t = Σ_{e ∈ S_t} w_{t,e} · E_e(x_t) ∈ R^{d}，汇总为 Y_flat ∈ R^{N × d}。
       g. Switch Transformer 负载均衡辅助损失：
          L_aux = E · Σ_{e=0}^{E-1} (f_e · P_e)
          其中：
          - f_e = (1 / (N · k)) · Σ_{t=1}^{N} I[e ∈ S_t]   （离散分派占比，Σ_e f_e = 1，不参与求导）
          - P_e = (1 / N) · Σ_{t=1}^{N} p_{t,e}            （平均软路由概率，保留梯度）
       h. 统计字典 stats（全部脱离计算图，不挂梯度）：
          - "expert_counts": shape [E] 的 long 张量，c_e = Σ_t I[e ∈ S_t]（满足 Σ_e c_e = N · k）
          - "router_prob_mean": shape [E] 的 float 张量，即 P_e
          - "load_imbalance_ratio": float 标量，max_e(c_e) / (N · k / E)（完全均衡时为 1.0）
       i. 将 Y_flat 还原为 [B, T, d]，返回 (out, aux_loss, stats)。
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int = 4,
        top_k: int = 2,
        expert_hidden_dim: int = None,
    ):
        super().__init__()
        assert 1 <= top_k <= num_experts, "必须满足 1 <= top_k <= num_experts"
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k

        # TODO 2.1: 初始化 router gate 与 experts ModuleList
        self.gate = nn.Linear(d_model, num_experts, bias = False)
        self.experts = nn.ModuleList([
            SwiGLUFFN(d_model, hidden_dim=expert_hidden_dim)
            for _ in range(num_experts)
        ])


    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        # TODO 2.2: 实现 Top-k 路由、权重重归一化、稀疏分发、aux_loss 与 stats 统计
        B, T, D = x.size()
        device = x.device
        x_flat = x.reshape(-1, self.d_model)
        N = x_flat.size(0)
        router_logits = self.gate(x_flat)
        ori_dtype = router_logits.dtype
        if router_logits.dtype in (torch.bfloat16, torch.float16) :
            router_logits = router_logits.to(torch.float32)
        router_probs = F.softmax(router_logits,dim=-1)          # P_{t,e}
        router_probs = router_probs
        topk_prob, topk_indices = torch.topk(router_probs, k=self.top_k, dim=-1)
        sum_topk = topk_prob.sum(dim=-1, keepdim=True)
        weight = topk_prob / (sum_topk.clamp_min(1e-9))

        y_flat = torch.zeros([N, self.d_model], dtype=x_flat.dtype, device=device)
        Fe = torch.zeros([self.num_experts,], dtype=x_flat.dtype, device=device)
        expert_counts = torch.zeros([self.num_experts,], dtype=torch.long, device=device)
        for e, expert in enumerate(self.experts):
            cond = (topk_indices==e)
            token_idx, weight_idx = torch.where(cond)
            expert_counts[e,] = token_idx.numel()

            if token_idx.numel() == 0:
                continue
            else:
                input_e = x_flat[token_idx, :]
                weight_e = weight[token_idx, weight_idx]
                out = weight_e.unsqueeze(-1) * expert(input_e).to(x.dtype)
                y_flat.index_add_(0, token_idx, out.to(y_flat.dtype))
        Fe = expert_counts.to(torch.float32) / (N * self.top_k)
        y_flat = y_flat.reshape(B, T, D).contiguous()
        Pe = 1/N*router_probs.sum(dim=-2)
        loss_aux = (self.num_experts * Fe * Pe).sum()

        expert_counts = expert_counts.detach()
        prob_mean = Pe.detach()
        imbalance_ratio = expert_counts.max()*self.num_experts / (N*self.top_k)
        stats = {
            "expert_counts": expert_counts,
            "router_prob_mean":prob_mean,
            "load_imbalance_ratio":imbalance_ratio.item(),
        }
        return (y_flat, loss_aux, stats)


# =====================================================================
# 模块 3：自动化验收测试套件（请勿修改，用于检验你的 A6 实现）
# =====================================================================
def test_qk_norm_disabled_matches_baseline_and_enabled_bounds_scale():
    from minigpt_core.modules.attention import ModernGroupedQueryAttention

    torch.manual_seed(42)
    B, T, D, H_q, H_kv = 2, 16, 64, 8, 2
    x = torch.randn(B, T, D) * 5.0  # 故意放大输入幅值

    base = ModernGroupedQueryAttention(D, H_q, H_kv, max_seq_len=64)
    attn_off = QKNormGroupedQueryAttention(D, H_q, H_kv, max_seq_len=64, qk_norm=False)
    attn_off.load_state_dict(base.state_dict())

    out_base = base(x, use_sdpa=True)
    out_off = attn_off(x, use_sdpa=True)
    assert torch.allclose(out_base, out_off, atol=1e-5, rtol=1e-5), "qk_norm=False 时必须与原 GQA 完全等价"

    attn_on = QKNormGroupedQueryAttention(D, H_q, H_kv, max_seq_len=64, qk_norm=True)
    attn_on.q_proj.weight.data.copy_(base.q_proj.weight.data)
    attn_on.k_proj.weight.data.copy_(base.k_proj.weight.data)
    attn_on.v_proj.weight.data.copy_(base.v_proj.weight.data)
    attn_on.out_proj.weight.data.copy_(base.out_proj.weight.data)

    # 开启 QK-Norm 后，Q/K 经 RMSNorm 再做 RoPE，幅值不应随输入线性爆炸
    out_on_1x = attn_on(x, use_sdpa=True)
    out_on_10x = attn_on(x * 10.0, use_sdpa=True)
    assert out_on_1x.shape == (B, T, D)
    assert attn_on.q_norm.weight.shape == (D // H_q,)
    assert attn_on.k_norm.weight.shape == (D // H_q,)

    # 检查 V 同样会缩放，因此把输出范数与输入缩放比对比：无 QK-Norm 下 logit 饱和会显著不同，
    # 更直接地验证 QK-Norm 对 QK 缩放不敏感（检查 q_norm/k_norm 梯度可达）。
    loss = out_on_1x.pow(2).mean()
    loss.backward()
    assert attn_on.q_norm.weight.grad is not None and attn_on.q_norm.weight.grad.abs().sum() > 0
    assert attn_on.k_norm.weight.grad is not None and attn_on.k_norm.weight.grad.abs().sum() > 0
    assert torch.isfinite(out_on_10x).all()


def test_qk_norm_kv_cache_and_position_ids():
    torch.manual_seed(7)
    B, T, D, H_q, H_kv = 2, 12, 64, 4, 2
    attn = QKNormGroupedQueryAttention(D, H_q, H_kv, max_seq_len=32, qk_norm=True)
    attn.eval()

    x = torch.randn(B, T, D)
    with torch.no_grad():
        full_out = attn(x, use_sdpa=False)

        cache = StaticKVCache(B, max_seq_len=32, n_kv_heads=H_kv, head_dim=D // H_q, device=x.device, dtype=x.dtype)
        prefill_out = attn(x[:, :7], start_pos=0, kv_cache=cache, use_sdpa=False)
        decode_outs = [prefill_out]
        for t in range(7, T):
            step_out = attn(x[:, t : t + 1], start_pos=t, kv_cache=cache, use_sdpa=False)
            decode_outs.append(step_out)
        cached_out = torch.cat(decode_outs, dim=1)

    assert torch.allclose(full_out, cached_out, atol=1e-5, rtol=1e-5), "开启 QK-Norm 后与 KV Cache 逐步 decode 必须一致"


def test_topk_moe_routing_conservation_and_stats():
    torch.manual_seed(123)
    B, T, D, E, K = 3, 10, 32, 4, 2
    moe = TopKMoEFFN(d_model=D, num_experts=E, top_k=K, expert_hidden_dim=64)
    x = torch.randn(B, T, D)

    out, aux_loss, stats = moe(x)
    assert out.shape == (B, T, D)
    assert aux_loss.ndim == 0 and torch.isfinite(aux_loss)
    assert aux_loss.item() > 0

    counts = stats["expert_counts"]
    p_mean = stats["router_prob_mean"]
    imbalance = stats["load_imbalance_ratio"]

    assert counts.shape == (E,)
    assert counts.sum().item() == B * T * K, "所有专家命中的总槽位数必须等于 N * top_k"
    assert torch.allclose(p_mean.sum(), torch.tensor(1.0), atol=1e-5), "各专家平均路由概率之和必须为 1"
    expected_imbalance = counts.max().item() / (B * T * K / E)
    assert abs(imbalance - expected_imbalance) < 1e-5


def test_topk_moe_gradients_and_sparse_dispatch():
    torch.manual_seed(99)
    B, T, D, E, K = 2, 8, 32, 4, 2
    moe = TopKMoEFFN(d_model=D, num_experts=E, top_k=K, expert_hidden_dim=64)

    # 通过 hook 统计每个专家实际处理的 token 数量，验证真的是稀疏分发
    seen_tokens = [0] * E

    def make_hook(idx):
        def _hook(_mod, inputs, _out):
            seen_tokens[idx] += inputs[0].shape[0]
        return _hook

    handles = [exp.register_forward_hook(make_hook(i)) for i, exp in enumerate(moe.experts)]
    x = torch.randn(B, T, D, requires_grad=True)
    out, aux_loss, stats = moe(x)
    for h in handles:
        h.remove()

    assert sum(seen_tokens) == B * T * K, f"稀疏分发总 token 计算量应为 N*top_k={B*T*K}，实际为 {sum(seen_tokens)}"
    assert seen_tokens == stats["expert_counts"].tolist()

    total_loss = out.pow(2).mean() + 0.01 * aux_loss
    total_loss.backward()

    assert x.grad is not None and x.grad.abs().sum() > 0
    assert moe.gate.weight.grad is not None and moe.gate.weight.grad.abs().sum() > 0
    for i, exp in enumerate(moe.experts):
        if seen_tokens[i] > 0:
            assert exp.gate_proj.weight.grad is not None and exp.gate_proj.weight.grad.abs().sum() > 0
