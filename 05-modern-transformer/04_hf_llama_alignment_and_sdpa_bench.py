import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from minigpt_core.model import ModernMiniGPT
from minigpt_core.modules.attention import ModernGroupedQueryAttention
from minigpt_core.modules.rope import RotaryEmbedding
from minigpt_core.utils.timing import benchmark_fn
from types import SimpleNamespace


# =====================================================================
# 任务 1：Hugging Face 官方 Llama 权重映射加载器（工业级引擎核心技能！）
# =====================================================================
@torch.no_grad()
def load_hf_llama_weights_into_modern_gpt(
    my_model: ModernMiniGPT,
    hf_model: LlamaForCausalLM,
) -> None:
    """
    需求描述：
    将 Hugging Face 官方 LlamaForCausalLM 模型的所有权重张量，按照层与模块对应关系，
    精确原位拷贝（copy_）到你自己手写的 ModernMiniGPT 实例 my_model 中。

    权重映射校验与拷贝流程：
    1. 获取官方模型的参数状态字典（state_dict）。
    2. 基础结构一致性断言：确保 my_model 的层数与 hf_model.config.num_hidden_layers 相等。
    3. 按以下严格对应关系，逐一将官方权重原位拷贝到 my_model 的对应权重张量中（注意拷贝前检查形状一致）：
       - 词嵌入层：官方的 "model.embed_tokens.weight" -> 拷贝到 my_model 的词嵌入权重。
       - 逐层遍历每一层 Transformer Block（索引 i 从 0 到 n_layers - 1）：
         * 注意力前归一化："model.layers.{i}.input_layernorm.weight" -> 第 i 层的 attn_norm 权重；
         * Q/K/V 投影矩阵："model.layers.{i}.self_attn.{q,k,v}_proj.weight" -> 第 i 层 attn 对应的三个投影权重；
         * 注意力输出投影："model.layers.{i}.self_attn.o_proj.weight" -> 第 i 层 attn 的 out_proj 权重；
         * 前馈前归一化："model.layers.{i}.post_attention_layernorm.weight" -> 第 i 层的 ffn_norm 权重；
         * SwiGLU 三矩阵："model.layers.{i}.mlp.{gate,up,down}_proj.weight" -> 第 i 层 ffn 对应的三个投影权重。
       - 最终归一化层：官方的 "model.norm.weight" -> 拷贝到 my_model 的最终 norm_f 权重。
       - 输出词表投影头：如果 my_model 未开启权重绑定（tie_weights 为 False），
         将官方的 "lm_head.weight" 拷贝到 my_model 的 lm_head 权重（若已绑定则无需重复拷贝）。
    """
    # TODO 1: 请根据上方文字映射规范，独立编写官方 Llama 权重加载器
    assert len(my_model.blocks) == hf_model.config.num_hidden_layers, "Number of layers inequal!"
    assert hf_model.model.embed_tokens.weight.size() == my_model.token_emb.weight.size(), "Token Embedding Invalid"
    my_model.token_emb.weight.copy_(hf_model.model.embed_tokens.weight)
    for my_block, hf_layer in zip(my_model.blocks, hf_model.model.layers):
        assert my_block.attn_norm.weight.size() == hf_layer.input_layernorm.weight.size()
        my_block.attn_norm.weight.copy_(hf_layer.input_layernorm.weight)
        my_block.attn_norm.eps = hf_layer.input_layernorm.variance_epsilon

        # q,k,v, out
        for proj in ("q_proj", "k_proj", "v_proj"):
            assert getattr(my_block.attn, proj).weight.size() == getattr(hf_layer.self_attn, proj).weight.size()
            getattr(my_block.attn, proj).weight.copy_(getattr(hf_layer.self_attn, proj).weight)
        my_block.attn.out_proj.weight.copy_(hf_layer.self_attn.o_proj.weight)

        # ffnnorm, ffn
        my_block.ffn_norm.weight.copy_(hf_layer.post_attention_layernorm.weight)
        my_block.ffn_norm.eps = hf_layer.post_attention_layernorm.variance_epsilon
        for proj in ("gate_proj", "up_proj", "down_proj"):
            getattr(my_block.ffn, proj).weight.copy_(getattr(hf_layer.mlp, proj).weight)
    assert  my_model.norm_f.weight.size() == hf_model.model.norm.weight.size()
    my_model.norm_f.weight.copy_(hf_model.model.norm.weight)
    my_model.norm_f.eps = hf_model.model.norm.variance_epsilon

    my_model.lm_head.weight.copy_(hf_model.lm_head.weight)

    return



# =====================================================================
# 任务 2：真实开源大模型 config.json 静态解剖分析器（对应大纲阶段 A 验收要求）
# =====================================================================
def analyze_open_source_llm_config(
    cfg: dict,
    batch_size: int = 4,
    seq_len: int = 4096,
    dtype_bytes: int = 2,
) -> dict:
    """
    需求描述：
    输入任意标准 Hugging Face 格式的 Decoder-only 模型配置字典 cfg，在不实例化模型的情况下，
    精确推算出该模型的总参数量、权重显存占用、以及指定批量和上下文长度下的 KV Cache 显存占用。

    输入 cfg 字典包含的键（均为 Hugging Face config.json 官方标准字段名）：
    - "vocab_size"           : 词表大小 V
    - "hidden_size"          : 隐藏维度 d_model
    - "intermediate_size"    : SwiGLU 中间层维度 d_ffn
    - "num_hidden_layers"    : 层数 L
    - "num_attention_heads"  : Query 头数 H_q
    - "num_key_value_heads"  : KV 头数 H_kv
    - "tie_word_embeddings"  : 布尔值，是否开启词嵌入与输出头权重绑定

    计算规则：
    1. 精确计算总参数量 total_params（整数，假设全部线性层无 bias，采用 RMSNorm + SwiGLU + GQA 架构）。
    2. 计算权重静态显存 weights_gb（单位 GB，按 1024^3 换算）：等于 total_params * dtype_bytes / (1024^3)。
    3. 计算在给定 batch_size、seq_len 与 dtype_bytes 下的全层总 KV Cache 显存 kv_cache_gb（单位 GB，按 1024^3 换算）：
       注意 GQA 的头数为 num_key_value_heads，单头维度 head_dim = hidden_size // num_attention_heads，
       同时包含 Key 和 Value 两份缓存以及所有 num_hidden_layers 层。
    4. 计算 GQA 相对标准 MHA 节省的 KV Cache 显存比例 kv_savings_ratio（范围 0.0 到 1.0，例如 32头压成8头节省 0.75）。

    返回值约定：
    返回包含以下 4 个固定键名的字典：
    "total_params", "weights_gb", "kv_cache_gb", "kv_savings_ratio"
    """
    # TODO 2: 请根据上方标准 Hugging Face 字段规范，独立编写静态模型解剖分析器
    config = SimpleNamespace(**cfg)
    head_dim = config.hidden_size // config.num_attention_heads

    total_params = 0
    # emb_token
    total_params += config.vocab_size * config.hidden_size
    # Transformer Block
    total_params += (config.hidden_size
                        + config.num_attention_heads *  head_dim * config.hidden_size *2 # q_proj out_proj
                        + config.num_key_value_heads *  head_dim * config.hidden_size *2 # k, v
                        + config.intermediate_size * config.hidden_size *3 # ffn
                        + config.hidden_size    # norm
                        )*config.num_hidden_layers
    # Norm + lm_head
    total_params += (config.hidden_size

                        )
    if config.tie_word_embeddings == False: # lm_head 与token_emb不共享权重，则额外多加一层
        total_params += config.vocab_size * config.hidden_size
    weights_gb = total_params * dtype_bytes / (1024 ** 3)
    kv_cache_gb = (batch_size * seq_len
                   * config.num_key_value_heads * head_dim *2
                   ) * config.num_hidden_layers * dtype_bytes / (1024 ** 3)
    kv_saving_ratio = 1 - (
        kv_cache_gb
        / ((batch_size * seq_len
                   * config.num_attention_heads * head_dim * 2
                   ) * config.num_hidden_layers *  dtype_bytes / (1024 ** 3))
    )
    return {
        "total_params": total_params,
        "weights_gb": weights_gb,
        "kv_cache_gb": kv_cache_gb,
        "kv_savings_ratio": kv_saving_ratio
    }



# =====================================================================
# 任务 3：长序列下 Naive Attention vs FlashAttention (SDPA) 耗时与显存实测对比
# =====================================================================
@torch.no_grad()
def benchmark_attention_scaling(
    d_model: int = 512,
    n_heads: int = 8,
    n_kv_heads: int = 2,
    seq_lens: list[int] = None,
    batch_size: int = 2,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> list[dict]:
    """
    需求描述：
    在给定的一组递增序列长度 seq_lens 上，分别测试手写显式 Attention (use_sdpa=False) 与
    PyTorch 原生 SDPA / FlashAttention (use_sdpa=True) 的真实前向耗时与峰值显存差异。

    执行流程规范：
    1. 如果 seq_lens 为 None，默认设为 [256, 512, 1024]（在 CUDA 上主程序会传入到 4096）。
    2. 实例化一个 ModernGroupedQueryAttention 模块（max_seq_len 取 seq_lens 中的最大值），
       将其移动到目标 device 并转换为目标 dtype，设为 eval 模式。
    3. 初始化一个空列表 results，依次遍历 seq_lens 中的每一个序列长度 T：
       a. 在目标 device 和 dtype 下生成形状为 (batch_size, T, d_model) 的随机输入张量 x。
       b. 分别对 use_sdpa=False（Naive）和 use_sdpa=True（SDPA）两种模式进行测量：
          - 使用你编写的 benchmark_fn 测量单次前向调用的中位数耗时（warmup=3, rep=10）；
          - 如果设备为 CUDA：在正式执行前重置 CUDA 峰值显存统计，执行一次前向并同步后，
            用 (峰值已分配显存 - 执行前基线已分配显存) 换算为 MB，记录该模式净增的峰值激活显存；
            如果设备为 CPU，净增显存记录为 0.0。
       c. 将当前长度的对比结果整理为字典追加到 results 中，必须包含以下 6 个固定键名：
          "seq_len", "naive_ms", "sdpa_ms", "speedup", "naive_peak_mb", "sdpa_peak_mb"
          （其中 speedup = naive_ms / sdpa_ms）。
    4. 返回 results 列表。
    """
    # TODO 3: 请根据上方流程规范，独立编写长序列 Attention 耗时与显存实测对比函数
    if seq_lens is None:
        seq_lens =  [256, 512, 1024]
    device = torch.device(device)
    model = ModernGroupedQueryAttention(d_model, n_heads, n_kv_heads, max_seq_len=max(seq_lens))
    model = model.to(device=device, dtype=dtype).eval()
    results = []
    for T in seq_lens:
        x = torch.rand(batch_size, T, d_model, device=device, dtype=dtype)
        time_Naive = benchmark_fn(lambda: model(x,use_sdpa=False), warmup=3, rep=10, device=device)
        time_SDPA = benchmark_fn(lambda: model(x,use_sdpa=True), warmup=3, rep=10, device=device)
        if device.type == "cuda":
            # Naive 显存统计
            baseline = torch.cuda.memory_allocated()    # 统计当前已分配显存
            torch.cuda.reset_peak_memory_stats()        # 重置峰值显存统计
            output = model(x,use_sdpa=False)
            torch.cuda.synchronize()
            peak_Naive = torch.cuda.max_memory_allocated(device=device)
            increase_Naive = (peak_Naive - baseline) // 1024**2
            del output

            # SDPA 显存统计
            baseline = torch.cuda.memory_allocated()  # 统计当前已分配显存
            torch.cuda.reset_peak_memory_stats()  # 重置峰值显存统计
            output = model(x, use_sdpa=True)
            torch.cuda.synchronize()
            peak_Naive = torch.cuda.max_memory_allocated(device=device)
            increase_SDPA = (peak_Naive - baseline) // 1024**2
            del output
        else:
            increase_Naive = 0
            increase_SDPA = 0
        res = {
            "seq_len": T,
            "naive_ms": time_Naive["median_ms"],
            "sdpa_ms": time_SDPA["median_ms"],
            "speedup": time_Naive["median_ms"]/time_SDPA["median_ms"],
            "naive_peak_mb":increase_Naive,
            "sdpa_peak_mb":increase_SDPA,
        }
        results.append(res)
    return results





# =====================================================================
# 模块 4：自动化验收测试套件（硬核检验动态 RoPE、官方 Llama 对齐与开源模型解剖）
# =====================================================================
def test_rope_dynamic_position_ids_for_packing_and_batched_decode():
    """测试 1：验证升级后的 RoPE 能同时精准处理二维 Packing 重置位置与多请求并发位置"""
    torch.manual_seed(42)
    rope = RotaryEmbedding(head_dim=32, max_seq_len=128)
    q = torch.randn(2, 4, 5, 32)
    k = torch.randn(2, 2, 5, 32)

    # 1. 验证默认 start_pos=3 与显式传入 position_ids=[[3,4,5,6,7]] 完全等价
    q1, k1 = rope(q, k, start_pos=3)
    pos_contiguous = torch.tensor([[3, 4, 5, 6, 7], [3, 4, 5, 6, 7]], dtype=torch.long)
    q2, k2 = rope(q, k, position_ids=pos_contiguous)
    assert torch.allclose(q1, q2, atol=1e-6) and torch.allclose(k1, k2, atol=1e-6)

    # 2. 验证 Sequence Packing 重置位置: 样本 0 的第 3 个 token (pos=0) 与第 0 个 token (pos=0) 施加相同的 0 度旋转！
    same_vec = torch.randn(1, 2, 1, 32).repeat(1, 1, 5, 1)
    pos_packed = torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.long)
    q_p, _ = rope(same_vec, same_vec, position_ids=pos_packed)
    assert torch.allclose(q_p[:, :, 0, :], q_p[:, :, 3, :], atol=1e-6), "Packing 位置归零重置失效！"
    assert torch.allclose(q_p[:, :, 1, :], q_p[:, :, 4, :], atol=1e-6), "Packing 位置归零重置失效！"


@torch.no_grad()
@pytest.mark.parametrize("tie_weights", [False, True])
def test_hf_llama_official_weights_numerical_equivalence(tie_weights):
    """
    测试 2（终极架构检验！）：
    实例化 Hugging Face 官方 LlamaForCausalLM，将其全部权重加载进你手写的 ModernMiniGPT，
    验证两者在相同输入和相同 position_ids 下的输出 Logits 逐位对齐（误差 < 1e-4）！
    """
    torch.manual_seed(2026)
    hf_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=tie_weights,
    )
    hf_model = LlamaForCausalLM(hf_cfg).eval()

    rope_params = getattr(hf_cfg, "rope_parameters", None) or {}
    rope_base = rope_params.get(
        "rope_theta", getattr(hf_cfg, "rope_theta", 10000.0)
    )

    my_model = ModernMiniGPT(
        vocab_size=hf_cfg.vocab_size,
        d_model=hf_cfg.hidden_size,
        n_heads=hf_cfg.num_attention_heads,
        n_kv_heads=hf_cfg.num_key_value_heads,
        n_layers=hf_cfg.num_hidden_layers,
        max_seq_len=hf_cfg.max_position_embeddings,
        hidden_dim=hf_cfg.intermediate_size,
        tie_weights=tie_weights,
        norm_eps=hf_cfg.rms_norm_eps,
        rope_base=rope_base,  # <-- 改这里！
    ).eval()

    # 将官方权重导入你的手写模型
    load_hf_llama_weights_into_modern_gpt(my_model, hf_model)

    input_ids = torch.randint(0, hf_cfg.vocab_size, (2, 16))
    hf_logits = hf_model(input_ids=input_ids).logits
    my_logits = my_model(input_ids, use_sdpa=True)

    max_diff = (hf_logits - my_logits).abs().max().item()
    assert torch.allclose(hf_logits, my_logits, atol=1e-4), (
        f"与 Hugging Face 官方 LlamaForCausalLM 对齐失败 (tie={tie_weights})！最大误差: {max_diff:.6e}"
    )


def test_open_source_config_analysis_llama3_8b():
    """测试 3：使用真实 Meta Llama-3.1-8B 的官方 config.json 参数检验解剖计算器"""
    llama3_8b_cfg = {
        "vocab_size": 128256,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "tie_word_embeddings": False,
    }
    res = analyze_open_source_llm_config(llama3_8b_cfg, batch_size=4, seq_len=4096, dtype_bytes=2)

    # Meta Llama-3.1-8B 的精确官方参数量恒等于 8,030,261,248 (~8.03B)！
    assert res["total_params"] == 8_030_261_248, f"Llama-3.1-8B 参数量应为 8,030,261,248，实际算出 {res['total_params']:,d}"
    # 32层 * 2(KV) * 4(B) * 8(H_kv) * 4096(S) * 128(D) * 2(BF16) = 2,147,483,648 Bytes = 精确 2.00 GB！
    assert abs(res["kv_cache_gb"] - 2.0) < 1e-6, f"KV Cache 应精确为 2.00 GB，实际算出 {res['kv_cache_gb']}"
    assert abs(res["kv_savings_ratio"] - 0.75) < 1e-6


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print("============================================================")
    print(f"🔬 校准课 2：开源模型解剖 & 长序列 FlashAttention 剖析 ({device.upper()})")
    print("============================================================\n")

    # 1. 打印真实开源大模型对比解剖表
    models_to_analyze = {
        "Llama-3.1-8B": dict(vocab_size=128256, hidden_size=4096, intermediate_size=14336, num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8, tie_word_embeddings=False),
        "Qwen2.5-7B":   dict(vocab_size=152064, hidden_size=3584, intermediate_size=18944, num_hidden_layers=28, num_attention_heads=28, num_key_value_heads=4, tie_word_embeddings=False),
        "SmolLM2-135M": dict(vocab_size=49152,  hidden_size=576,  intermediate_size=1536,  num_hidden_layers=30, num_attention_heads=9,  num_key_value_heads=3, tie_word_embeddings=True),
    }
    print("📊 [1] 真实开源 LLM 精确解剖表 (BF16 推理, Batch=4, SeqLen=4096):")
    for name, cfg in models_to_analyze.items():
        r = analyze_open_source_llm_config(cfg, batch_size=4, seq_len=4096, dtype_bytes=2)
        print(f"  - {name:<14s} | 精确参数: {r['total_params']/1e9:5.2f} B | BF16权重: {r['weights_gb']:5.2f} GB | KV Cache: {r['kv_cache_gb']:5.2f} GB | GQA节省: {r['kv_savings_ratio']*100:.1f}%")

    # 2. 长序列 Naive Attention vs FlashAttention (SDPA) 实测对比
    test_lens = [512, 1024, 2048, 4096] if device == "cuda" else [128, 256, 512]
    print(f"\n⚡ [2] 长序列 Naive Attention vs FlashAttention(SDPA) 实测 (d=512, Hq=8, Hkv=2, B=2, {dtype}):")
    rows = benchmark_attention_scaling(
        d_model=512, n_heads=8, n_kv_heads=2, seq_lens=test_lens, batch_size=2, device=device, dtype=dtype
    )
    print(f"  {'SeqLen':>6s} | {'Naive(ms)':>10s} | {'SDPA(ms)':>10s} | {'Speedup':>8s} | {'Naive显存(MB)':>14s} | {'SDPA显存(MB)':>13s}")
    print("  " + "-" * 74)
    for row in rows:
        print(
            f"  {row['seq_len']:6d} | {row['naive_ms']:10.3f} | {row['sdpa_ms']:10.3f} | "
            f"{row['speedup']:7.2f}x | {row['naive_peak_mb']:14.2f} | {row['sdpa_peak_mb']:13.2f}"
        )

