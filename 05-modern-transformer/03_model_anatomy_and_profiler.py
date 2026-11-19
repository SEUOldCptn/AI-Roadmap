import importlib
import pytest
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function

# 导入前两节课你已经写好的组件
mod_01 = importlib.import_module("01_rmsnorm_swiglu_rope")
mod_02 = importlib.import_module("02_gqa_and_modern_gpt")
RMSNorm = mod_01.RMSNorm
SwiGLUFFN = mod_01.SwiGLUFFN
ModernTransformerBlock = mod_02.ModernTransformerBlock
StaticKVCache = mod_02.StaticKVCache


# =====================================================================
# 模块 1：支持 Weight Tying 的完整版 ModernMiniGPT 与参数统计器
# =====================================================================
class ModernMiniGPTWithTying(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        n_layers: int,
        max_seq_len: int = 2048,
        tie_weights: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.tie_weights = tie_weights

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            ModernTransformerBlock(d_model, n_heads, n_kv_heads, max_seq_len)
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # TODO 1.1: 如果 tie_weights 为 True，将 self.lm_head.weight 绑定为 self.token_emb.weight
        if tie_weights:
            self.lm_head.weight = self.token_emb.weight

    def count_actual_parameters(self) -> int:
        """使用 PyTorch 的 model.parameters() 统计模型实际可训练参数总数"""
        # TODO 1.2: 累加 self.parameters() 中所有 requires_grad 的参数元素个数 p.numel()
        total = 0
        for name, param in self.named_parameters():
            total += param.numel()  if param.requires_grad else 0
            print(
                f"  [参数明细] {name:<35} |"
                f" shape={str(list(param.shape)):<15} |"
                f" numel={param.numel()}"
            )
        return total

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


def calculate_theoretical_params(
    vocab_size: int,
    d_model: int,
    n_heads: int,
    n_kv_heads: int,
    n_layers: int,
    multiple_of: int = 64,
    tie_weights: bool = False,
) -> dict:
    """
    纯数学公式计算 ModernMiniGPT 的各部分参数量（不实例化模型，直接用公式算！）
    要求计算出的 total 与 model.count_actual_parameters() 误差为 0！
    """
    head_dim = d_model // n_heads

    # 计算 SwiGLU 的对齐后 hidden_dim
    hidden_dim = int(2 * (4 * d_model) / 3)
    hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

    # TODO 2.1: 根据我们在原理第 1 节推导的公式，分别计算以下各项的参数量（整数）：
    #   1. emb_params:       词嵌入层 token_emb 参数量
    #   2. norm_per_layer:   单层 Block 内两个 RMSNorm 的参数量之和
    #   3. attn_per_layer:   单层 Block 内 GQA (q_proj + k_proj + v_proj + out_proj) 的参数量之和
    #   4. ffn_per_layer:    单层 Block 内 SwiGLU (gate + up + down) 的参数量之和
    #   5. final_norm_params: 最终 norm_f 的参数量
    #   6. lm_head_params:   如果 tie_weights 为 True 则为 0，否则为 vocab_size * d_model
    emb_params = vocab_size*d_model
    norm_per_layer = 2*d_model
    attn_per_layer = d_model**2 + 2*d_model*n_kv_heads*head_dim + d_model**2
    ffn_per_layer = 3*d_model*hidden_dim
    final_norm_params = d_model
    lm_head_params = 0 if tie_weights else vocab_size*d_model

    block_params = norm_per_layer + attn_per_layer + ffn_per_layer
    total_params = (
        emb_params + n_layers * block_params + final_norm_params + lm_head_params
    )

    return {
        "embedding": emb_params,
        "per_layer_attn": attn_per_layer,
        "per_layer_ffn": ffn_per_layer,
        "per_layer_norm": norm_per_layer,
        "all_blocks": n_layers * block_params,
        "final_norm": final_norm_params,
        "lm_head": lm_head_params,
        "total": total_params,
    }


# =====================================================================
# 模块 2：使用 PyTorch Profiler 剖析手写 Attention vs SDPA
# =====================================================================
@torch.no_grad()
def profile_attention_modes(model, input_ids: torch.Tensor, use_sdpa: bool):
    """
    使用 torch.profiler 收集模型前向传播的算子耗时与内存分配报表
    """
    model.eval()
    # 先预热 1 次，排除初始化干扰
    _ = model(input_ids, use_sdpa=use_sdpa)

    activities = [ProfilerActivity.CPU]
    if input_ids.is_cuda:
        activities.append(ProfilerActivity.CUDA)

    mode_name = "SDPA_FlashAttention" if use_sdpa else "Manual_MatMul_Attention"
    with profile(
        activities=activities, record_shapes=True, profile_memory=True
    ) as prof:
        # prof 是`torch.profiler.profile()` 返回的**剖析器对象（Profiler 对象）
        # 用来收集包裹范围内的算子统计信息
        with record_function(mode_name):
            # TODO 3.1: 调用 model 执行一次前向传播（传入 input_ids 和 use_sdpa=use_sdpa）
            _ = model(input_ids, use_sdpa=use_sdpa)

    return prof


# =====================================================================
# 模块 3：自动化单元测试与解剖报告打印
# =====================================================================
@pytest.mark.parametrize("tie_weights", [False, True])
def test_exact_parameter_accounting(tie_weights):
    """测试 1：验证理论公式算出的参数量与 PyTorch 实际创建的参数量 100% 严丝合缝（0 误差）"""
    cfg = dict(
        vocab_size=2000,
        d_model=256,
        n_heads=8,
        n_kv_heads=2,
        n_layers=4,
        tie_weights=tie_weights,
    )
    model = ModernMiniGPTWithTying(**cfg)

    actual = model.count_actual_parameters()
    theo = calculate_theoretical_params(**cfg)["total"]

    assert actual == theo, (
        f"参数量对账失败 (tie_weights={tie_weights}): 实际 {actual} != 理论公式"
        f" {theo}"
    )

    if tie_weights:
        # 验证内存地址完全相同
        assert (
            model.lm_head.weight.data_ptr() == model.token_emb.weight.data_ptr()
        )


def test_profiler_runs_cleanly():
    """测试 2：验证 PyTorch Profiler 能够正常捕获两种 Attention 模式的算子轨迹"""
    model = ModernMiniGPTWithTying(
        vocab_size=500,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        max_seq_len=256,
    )
    x = torch.randint(0, 500, (2, 64))
    prof_sdpa = profile_attention_modes(model, x, use_sdpa=True)
    prof_manual = profile_attention_modes(model, x, use_sdpa=False)
    assert len(prof_sdpa.key_averages()) > 0
    assert len(prof_manual.key_averages()) > 0


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("============================================================")
    print(f"🔬 阶段 A 收官：ModernMiniGPT 结构解剖与 Profiler 算子剖析 ({device.upper()})")
    print("============================================================\n")

    cfg = dict(
        vocab_size=32000,
        d_model=512,
        n_heads=8,
        n_kv_heads=2,
        n_layers=6,
        max_seq_len=1024,
    )
    theo_untied = calculate_theoretical_params(**cfg, tie_weights=False)
    theo_tied = calculate_theoretical_params(**cfg, tie_weights=True)

    model_untied = ModernMiniGPTWithTying(**cfg, tie_weights=False)
    model_tied = ModernMiniGPTWithTying(**cfg, tie_weights=True)

    print("📐 [1] 模型参数量精确对账单 (0 误差验证):")
    print(
        f"  - Embedding 层        : {theo_untied['embedding']:12,d}"
        f" ({theo_untied['embedding']/1e6:.2f} M)"
    )
    print(f"  - 单层 GQA Attention   : {theo_untied['per_layer_attn']:12,d}")
    print(f"  - 单层 SwiGLU FFN      : {theo_untied['per_layer_ffn']:12,d}")
    print(f"  - 单层 RMSNorm (x2)    : {theo_untied['per_layer_norm']:12,d}")
    print(
        f"  - 6 层 Blocks 合计     : {theo_untied['all_blocks']:12,d}"
        f" ({theo_untied['all_blocks']/1e6:.2f} M)"
    )
    print(
        f"  - 未绑定总参数 (Untied): 理论 {theo_untied['total']:,d} == 实测"
        f" {model_untied.count_actual_parameters():,d}"
    )
    print(
        f"  - 权重绑定总参数 (Tied): 理论 {theo_tied['total']:,d} == 实测"
        f" {model_tied.count_actual_parameters():,d} (立省"
        f" {(theo_untied['total']-theo_tied['total'])/1e6:.2f} M 参数!)\n"
    )

    print("⚡ [2] 正在运行 PyTorch Profiler 对比 (Batch=2, SeqLen=512)...")
    model_tied = model_tied.to(device)
    sample_idx = torch.randint(0, 32000, (2, 512), device=device)

    prof_manual = profile_attention_modes(model_tied, sample_idx, use_sdpa=False)
    prof_sdpa = profile_attention_modes(model_tied, sample_idx, use_sdpa=True)

    sort_key = (
        "cuda_time_total" if device == "cuda" else "self_cpu_memory_usage"
    )
    print("\n--- 🐢 模式 A: 手写显式 Attention (use_sdpa=False) Top 8 算子 ---")
    print(prof_manual.key_averages().table(sort_by="cpu_time_total", row_limit=8))

    print("\n--- 🚀 模式 B: PyTorch SDPA 融合算子 (use_sdpa=True) Top 8 算子 ---")
    print(prof_sdpa.key_averages().table(sort_by="cpu_time_total", row_limit=8))