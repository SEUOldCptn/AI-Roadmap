import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

# 导入你在 01_rmsnorm_swiglu_rope.py 中实现的三大组件
# （如果文件名以数字开头不便直接 import，可通过 importlib 导入或将那三个类复制到本文件顶部）
import importlib

mod_01 = importlib.import_module("01_rmsnorm_swiglu_rope")
RMSNorm = mod_01.RMSNorm
SwiGLUFFN = mod_01.SwiGLUFFN
RotaryEmbedding = mod_01.RotaryEmbedding


# =====================================================================
# 模块 1：静态 KV Cache（直接适配 GQA 的 n_kv_heads）
# =====================================================================
class StaticKVCache:

    def __init__(
        self,
        max_batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype=torch.float32,
        device="cpu",
    ):
        self.max_seq_len = max_seq_len
        self.cache_k = torch.zeros(
            max_batch_size,
            n_kv_heads,
            max_seq_len,
            head_dim,
            dtype=dtype,
            device=device,
        )
        self.cache_v = torch.zeros(
            max_batch_size,
            n_kv_heads,
            max_seq_len,
            head_dim,
            dtype=dtype,
            device=device,
        )

    def update(self, k_val: torch.Tensor, v_val: torch.Tensor, start_pos: int):
        B, H_kv, T, D = k_val.shape
        assert start_pos + T <= self.max_seq_len
        self.cache_k[:B, :, start_pos : start_pos + T, :] = k_val
        self.cache_v[:B, :, start_pos : start_pos + T, :] = v_val
        return (
            self.cache_k[:B, :, : start_pos + T, :],
            self.cache_v[:B, :, : start_pos + T, :],
        )

    def memory_bytes(self) -> int:
        return 2 * self.cache_k.numel() * self.cache_k.element_size()


# =====================================================================
# 模块 2：实现 repeat_kv 与支持 RoPE + GQA + FlashAttention(SDPA) 的现代注意力层
# =====================================================================
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    将形状为 (B, H_kv, S, D) 的 K 或 V 张量，沿头维度复制扩展为 (B, H_kv * n_rep, S, D)
    如果 n_rep == 1 (即标准 MHA)，则直接原样返回 x
    """
    if n_rep == 1:
        return x
    B, H_kv, S, D = x.shape
    # TODO 1.1: 使用 x[:, :, None, :, :].expand(B, H_kv, n_rep, S, D).reshape(B, H_kv * n_rep, S, D) 完成扩展
    # `.expand(B, H_kv, n_rep, S, D)` 广播复制
    return x[:, :, None, :, :].expand(B, H_kv, n_rep, S, D).reshape(B, H_kv * n_rep, S, D)





class ModernGroupedQueryAttention(nn.Module):
    """
    现代大模型注意力层：集成 GQA + RoPE + StaticKVCache + SDPA (FlashAttention)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 2048,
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

        # TODO 1.2: 定义四个无偏置 (bias=False) 线性投影层:
        #   - q_proj:   d_model -> n_heads * head_dim
        #   - k_proj:   d_model -> n_kv_heads * head_dim  (注意这里是 n_kv_heads!)
        #   - v_proj:   d_model -> n_kv_heads * head_dim  (注意这里是 n_kv_heads!)
        #   - out_proj: n_heads * head_dim -> d_model
        self.q_proj = nn.Linear(d_model, n_heads*self.head_dim,bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads*self.head_dim,bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads*self.head_dim,bias=False)
        self.out_proj = nn.Linear(n_heads*self.head_dim, d_model,bias=False)

        self.rope = RotaryEmbedding(
            head_dim=self.head_dim, max_seq_len=max_seq_len
        )

        # 注册下三角掩码（用于手写路径对比）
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
    ):
        B, T, C = x.shape

        # 1. 投影并变形: q 为 (B, H_q, T, D)，而 k, v 为 (B, H_kv, T, D)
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

        # TODO 1.3: 【关键顺序！】在写入 KV Cache 之前，先调用 self.rope 对 q 和 k 施加旋转位置编码（传入 start_pos）
        q, k = self.rope(q,k,start_pos)

        # TODO 1.4: 如果 kv_cache 不为 None，调用 kv_cache.update(k, v, start_pos) 更新并获取完整历史 k, v
        if kv_cache is not None:
            k, v = kv_cache.update(k,v,start_pos)

        total_seq_len = k.size(2)

        # TODO 1.5: 调用 repeat_kv 将 k 和 v 的头数从 n_kv_heads 扩展对齐到 n_heads
        n_rep = self.n_heads // self.n_kv_heads
        k_expanded = repeat_kv(k, n_rep=n_rep)
        v_expanded = repeat_kv(v, n_rep=n_rep)

        # 2. 计算 Attention（对比 PyTorch 原生 SDPA / FlashAttention 与手写矩阵乘法）
        if use_sdpa:
            # 当 T > 1 且无缓存时直接用 is_causal=True；当带缓存或 Decode 时传入显式布尔掩码
            attn_mask = self.causal_mask[
                :, :, start_pos : start_pos + T, :total_seq_len
            ].bool()
            out = F.scaled_dot_product_attention(
                q, k_expanded, v_expanded, attn_mask=attn_mask
            )
        else:
            scores = (q @ k_expanded.transpose(-2, -1)) / (self.head_dim**0.5)
            mask = self.causal_mask[
                :, :, start_pos : start_pos + T, :total_seq_len
            ]
            scores = scores.masked_fill(mask == 0, float("-inf"))
            attn_weights = F.softmax(scores, dim=-1)
            out = attn_weights @ v_expanded

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


# =====================================================================
# 模块 3：组装完整的 ModernMiniGPT（Llama 3 / Qwen 3 架构！）
# =====================================================================
class ModernTransformerBlock(nn.Module):

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        # TODO 2.1: 使用 RMSNorm、ModernGroupedQueryAttention 和 SwiGLUFFN 组装现代 Block
        self.attn_norm = RMSNorm(d_model)
        self.attn = ModernGroupedQueryAttention(d_model, n_heads, n_kv_heads,max_seq_len)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        kv_cache=None,
        use_sdpa: bool = True,
    ):
        x = x + self.attn(
            self.attn_norm(x),
            start_pos=start_pos,
            kv_cache=kv_cache,
            use_sdpa=use_sdpa,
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
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_emb = nn.Embedding(vocab_size, d_model)
        # 注意：这里彻底没有 self.pos_emb 了！位置信息由每层 Attention 内部的 RoPE 处理！
        self.blocks = nn.ModuleList([
            ModernTransformerBlock(d_model, n_heads, n_kv_heads, max_seq_len)
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def init_static_caches(
        self, batch_size: int, max_seq_len: int, device, dtype=torch.float32
    ):
        return [
            StaticKVCache(
                max_batch_size=batch_size,
                n_kv_heads=block.attn.n_kv_heads,  # 缓存头数是瘦身后的 n_kv_heads！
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
        kv_caches: list = None,
        use_sdpa: bool = True,
    ):
        x = self.token_emb(idx)
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            x = block(x, start_pos=start_pos, kv_cache=cache, use_sdpa=use_sdpa)
        x = self.norm_f(x)
        return self.lm_head(x)


# =====================================================================
# 模块 4：自动化验收测试（验证 GQA 显存缩减比例、SDPA 等价性与 RoPE+GQA KV Cache）
# =====================================================================
def test_gqa_kv_cache_memory_reduction():
    """测试 1：验证当 n_kv_heads 从 8 降为 2 时，KV Cache 显存精确缩减为 1/4"""
    model_mha = ModernMiniGPT(
        vocab_size=500, d_model=128, n_heads=8, n_kv_heads=8, n_layers=4
    )
    model_gqa = ModernMiniGPT(
        vocab_size=500, d_model=128, n_heads=8, n_kv_heads=2, n_layers=4
    )

    caches_mha = model_mha.init_static_caches(
        batch_size=2, max_seq_len=256, device="cpu"
    )
    caches_gqa = model_gqa.init_static_caches(
        batch_size=2, max_seq_len=256, device="cpu"
    )

    mem_mha = sum(c.memory_bytes() for c in caches_mha)
    mem_gqa = sum(c.memory_bytes() for c in caches_gqa)

    assert (
        mem_mha == 4 * mem_gqa
    ), f"期望 MHA 缓存是 GQA 的 4 倍，实际: {mem_mha} vs {mem_gqa}"


@torch.no_grad()
def test_modern_gpt_sdpa_and_kv_cache_equivalence():
    """测试 2：验证 ModernMiniGPT 在 (手写 Attention vs SDPA) 以及 (No-Cache vs RoPE+GQA Static-Cache) 下数值严格一致"""
    torch.manual_seed(42)
    model = ModernMiniGPT(
        vocab_size=300,
        d_model=128,
        n_heads=8,
        n_kv_heads=2,
        n_layers=3,
        max_seq_len=128,
    )
    model.eval()

    prompt = torch.randint(0, 300, (2, 12))
    gen_len = 10

    # 1. 验证 SDPA 与手写 Attention 前向输出一致
    out_sdpa = model(prompt, use_sdpa=True)
    out_manual = model(prompt, use_sdpa=False)
    assert torch.allclose(
        out_sdpa, out_manual, atol=1e-5
    ), "SDPA 与手写 Attention 输出不一致！"

    # 2. 验证 RoPE + GQA + StaticKVCache 逐词 Decode 与全序列重算 (No Cache) 严格一致
    caches = model.init_static_caches(
        batch_size=2, max_seq_len=32, device="cpu"
    )
    logits_cache = model(prompt, start_pos=0, kv_caches=caches)[:, -1, :]

    full_seq = prompt.clone()
    for step in range(gen_len):
        logits_no_cache = model(full_seq, start_pos=0, kv_caches=None)[:, -1, :]
        assert torch.allclose(
            logits_no_cache, logits_cache, atol=1e-5
        ), f"Step {step} 缓存与非缓存不一致！"

        next_tok = torch.argmax(logits_cache, dim=-1, keepdim=True)
        cur_pos = full_seq.size(1)
        full_seq = torch.cat([full_seq, next_tok], dim=1)

        if step < gen_len - 1:
            logits_cache = model(next_tok, start_pos=cur_pos, kv_caches=caches)[
                :, -1, :
            ]


if __name__ == "__main__":
    print("============================================================")
    print("🚀 正在运行阶段 A（下）：GQA 与 ModernMiniGPT 完整架构验收...")
    print("============================================================")
    test_gqa_kv_cache_memory_reduction()
    print("✅ [PASS] 1. GQA (n_heads=8, n_kv_heads=2) 缓存显存缩减 75% (1/4) 验证通过！")

    test_modern_gpt_sdpa_and_kv_cache_equivalence()
    print(
        "✅ [PASS] 2. ModernMiniGPT (RMSNorm + SwiGLU + RoPE + GQA + SDPA) 缓存与全序列数值对账通过！"
    )