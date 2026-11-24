import importlib
import math
import os
import sys
import tempfile
import pytest
import torch
import torch.nn as nn

# 导入已有的现代模型与第一讲的工具函数
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../05-modern-transformer")
    )
)
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

mod_model = importlib.import_module("03_model_anatomy_and_profiler")
mod_train = importlib.import_module("01_training_pipeline_and_optim")

ModernMiniGPTWithTying = mod_model.ModernMiniGPTWithTying
compute_lm_loss = mod_train.compute_lm_loss
configure_adamw_optimizer = mod_train.configure_adamw_optimizer


# =====================================================================
# 任务 1：训练显存四大金刚精确建模器 (VRAM Anatomy Calculator)
# =====================================================================
def estimate_training_vram_bytes(
    num_params: int,
    batch_size: int,
    seq_len: int,
    n_layers: int,
    d_model: int,
    precision: str = "fp32",
    activation_checkpointing: bool = False,
) -> dict:
    """
    需求描述：
    根据给定的可训练参数总数 num_params 和训练配置，定量计算训练时的四大显存占用（单位均为字节 Bytes，整数）。

    计算规则说明：
    1. 参数精度模式 precision 只会取 "fp32" 或 "bf16_mixed" 两种字符串之一：
       - 当为 "fp32" 时：
           * 模型参数字节数 (params_bytes)：每个参数占 4 字节。
           * 梯度字节数 (grads_bytes)：每个参数占 4 字节。
           * AdamW 优化器状态字节数 (optim_bytes)：包含 FP32 的一阶动量 m 和二阶动量 v，每个参数共占 8 字节。
       - 当为 "bf16_mixed" 时：
           * 模型参数字节数 (params_bytes)：前向使用 BF16 权重，每个参数占 2 字节。
           * 梯度字节数 (grads_bytes)：反向使用 BF16 梯度，每个参数占 2 字节。
           * AdamW 优化器状态字节数 (optim_bytes)：包含 FP32 主权重备份 (4字节) + 一阶动量 m (4字节) + 二阶动量 v (4字节)，每个参数共占 12 字节。
    2. 模型状态总字节数 (model_states_bytes)：
       等于模型参数字节数、梯度字节数与优化器状态字节数三者之和。
    3. 前向激活值字节数估算 (activations_bytes)：
       - 设单个激活元素的字节数 elem_bytes：在 "fp32" 下为 4，在 "bf16_mixed" 下为 2。
       - 若未开启激活重计算 (activation_checkpointing 为 False)：
         假设每层 Transformer Block 需要保存的中间激活总元素量为 16 * batch_size * seq_len * d_model，
         则所有 n_layers 层的总激活字节数为：n_layers * 16 * batch_size * seq_len * d_model * elem_bytes。
       - 若开启激活重计算 (activation_checkpointing 为 True)：
         每层只保留 Block 入口处的 1 份输入激活（即系数从 16 降为 2），
         总激活字节数降为：n_layers * 2 * batch_size * seq_len * d_model * elem_bytes。
    4. 训练总显存字节数 (total_bytes)：
       等于模型状态总字节数与前向激活值字节数之和。

    返回值约定：
    必须返回一个字典，包含以下 6 个固定键名：
    "params_bytes", "grads_bytes", "optim_bytes", "model_states_bytes", "activations_bytes", "total_bytes"
    """
    # TODO 1: 请根据上方文字规则独立编写函数实现
    if precision == "fp32":
        params_bytes = num_params * 4
        grads_bytes = num_params * 4
        optim_bytes = num_params * 8
    else:
        params_bytes = num_params * 2
        grads_bytes = num_params * 2
        optim_bytes = num_params * 12
    model_states_bytes = params_bytes + grads_bytes + optim_bytes
    if precision == "fp32":
        elem_bytes = 4
    else:
        elem_bytes = 2
    if activation_checkpointing == False:
        activations_bytes = n_layers * 16 * batch_size * seq_len * d_model * elem_bytes
    else:
        activations_bytes = n_layers * 2 * batch_size * seq_len * d_model * elem_bytes
    total_bytes = activations_bytes + model_states_bytes
    return {
        "params_bytes": params_bytes,
        "grads_bytes": grads_bytes,
        "optim_bytes": optim_bytes,
        "model_states_bytes": model_states_bytes,
        "activations_bytes": activations_bytes,
        "total_bytes": total_bytes,
    }



# =====================================================================
# 任务 2：数学严格等价的梯度累积训练步 (Gradient Accumulation Step)
# =====================================================================
def train_step_with_grad_accumulation(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    micro_batches: list[tuple[torch.Tensor, torch.Tensor]],
    max_grad_norm: float = 1.0,
) -> dict:
    """
    需求描述：
    接收一个包含 K 个微批次的列表 micro_batches（每个元素是一对输入和目标张量 (x_micro, y_micro)，
    且所有微批次的样本数相同），通过梯度累积完成一次等效的大批次参数更新。

    执行流程说明：
    1. 将模型切换至训练模式，并在累积循环开始前彻底清空优化器中的历史梯度。
    2. 获取微批次的总个数 K（即累积步数），并初始化一个浮点变量用于累加真实的全局平均损失。
    3. 依次遍历列表中的每一个微批次 (x_micro, y_micro)：
       a. 将 x_micro 送入模型做前向传播得到词表预测分布，并调用 compute_lm_loss 计算出当前微批次的原始交叉熵损失。
       b. 【核心要求】为了使 K 次反向传播累加出来的梯度等于整个大批次的平均梯度（而非求和），
          必须将当前微批次的损失除以累积步数 K，然后再对缩放后的损失执行反向传播。
       c. 将缩放后的损失数值（item）累加到全局平均损失统计变量中。
    4. 当所有 K 个微批次的反向传播全部执行完毕后（注意：绝不能在微批次循环内部做裁剪或更新！）：
       a. 对模型的所有参数执行全局梯度 L2 范数裁剪（上限设为 max_grad_norm），并记录裁剪前的梯度总范数数值。
       b. 调用优化器执行一次参数更新步。
    5. 返回一个包含两个键的字典：
       - "loss": 整个大批次的真实平均损失（float）
       - "grad_norm": 裁剪前的全局梯度范数（float）
    """
    # TODO 2: 请根据上方文字流程独立编写梯度累积训练步
    model.train()
    optimizer.zero_grad()
    K = len(micro_batches)
    total_loss = 0.0
    for x_micro, y_micro in micro_batches:
        logits = model(x_micro)
        loss = compute_lm_loss(logits, y_micro)
        (loss/ K).backward()        # 先除以K，再反向传播
        total_loss += loss.item()/ K
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    optimizer.step()
    return {"loss": total_loss, "grad_norm": grad_norm}


# =====================================================================
# 任务 3：训练诊断、最优 Checkpoint 管理与 Early Stopping 状态机
# =====================================================================
class CheckpointAndEarlyStoppingMonitor:
    """
    需求描述：
    实现一个用于监控验证集损失、自动持久化保存历史最优模型检查点（Checkpoint），
    并在模型出现持续过拟合（验证集指标不再改善）时触发早停（Early Stopping）的状态机类。
    """

    def __init__(
        self, save_path: str, patience: int = 3, min_delta: float = 1e-4
    ):
        """
        初始化要求：
        1. 保存检查点文件的磁盘路径 save_path、早停容忍次数上限 patience、以及最小改善阈值 min_delta。
        2. 初始化历史最优验证损失 best_val_loss 为正无穷大 (float("inf"))。
        3. 初始化最优模型对应的训练步数 best_step 为 -1。
        4. 初始化连续未改善计数器 wait_count 为 0。
        5. 初始化早停触发标志 should_stop 为 False。
        """
        # TODO 3.1: 编写初始化方法
        self.save_path = save_path
        self.patience = patience
        self.min_delta = min_delta
        self.best_val_loss = float("inf")
        self.best_step = -1
        self.wait_count = 0
        self.should_stop = False

    def step(
        self,
        val_loss: float,
        step_num: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> tuple[bool, bool]:
        """
        每次完成验证集评估后调用的状态更新方法。

        状态流转规则：
        1. 判断当前验证损失 val_loss 是否实现了显著改善：
           改善的严格判定条件为：val_loss 小于 (当前 best_val_loss 减去 min_delta)。
        2. 如果实现了显著改善：
           - 更新 best_val_loss 为当前的 val_loss；
           - 更新 best_step 为当前的 step_num；
           - 将连续未改善计数器 wait_count 重置归零；
           - 标记本次为历史最佳 (is_best = True)；
           - 构造一个字典并调用 torch.save 保存到 self.save_path 文件中。
             该字典必须包含以下 4 个键：
               * "model_state_dict": 模型的状态字典
               * "optimizer_state_dict": 优化器的状态字典
               * "step": 当前步数 step_num
               * "best_val_loss": 更新后的 best_val_loss
        3. 如果未实现显著改善：
           - 标记本次非历史最佳 (is_best = False)；
           - 将连续未改善计数器 wait_count 加 1；
           - 检查 wait_count 是否已经大于或等于容忍上限 patience：若是，则将 self.should_stop 设为 True。
        4. 返回一个二元组 (is_best, self.should_stop)。
        """
        # TODO 3.2: 编写状态更新与最优检查点保存逻辑
        if val_loss < self.best_val_loss - self.min_delta:
            self.best_val_loss = val_loss
            self.best_step = step_num
            self.wait_count = 0
            is_best = True
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "step": step_num,
                    "best_val_loss": self.best_val_loss,
                },
                self.save_path
            )
            self.should_stop = False
        else:
            is_best = False
            self.wait_count += 1
            if self.wait_count >= self.patience:
                self.should_stop = True
        return (is_best, self.should_stop)

    def load_best_checkpoint(
        self, model: nn.Module, optimizer: torch.optim.Optimizer = None
    ) -> dict:
        """
        从磁盘 self.save_path 加载之前保存的历史最优检查点并恢复状态。

        恢复规则：
        1. 使用 torch.load 从 self.save_path 读取保存的检查点字典（建议设置 weights_only=False 或兼容加载）。
        2. 将检查点中的 "model_state_dict" 加载回传入的 model 中。
        3. 如果传入的 optimizer 不为 None，则将检查点中的 "optimizer_state_dict" 加载回 optimizer 中。
        4. 返回读取到的完整检查点字典。
        """
        # TODO 3.3: 编写最优检查点恢复逻辑
        t = torch.load(self.save_path, weights_only=False)
        model.load_state_dict(t["model_state_dict"])
        if optimizer is not None:
            optimizer.load_state_dict(t["optimizer_state_dict"])
        return t




# =====================================================================
# 任务 4：训练吞吐率 (Tokens/sec) 与模型算力利用率 (MFU) 计算器
# =====================================================================
def calculate_training_mfu(
    non_emb_params: int,
    n_layers: int,
    d_model: int,
    seq_len: int,
    total_tokens_processed: int,
    elapsed_time_sec: float,
    hardware_peak_tflops: float = 154.8,
) -> dict:
    """
    需求描述：
    定量计算一次训练运行的 Token 吞吐率、单 Token 理论浮点运算量、实测达到的算力 (TFLOPS) 以及硬件 MFU 比例。

    数学计算步骤：
    1. 计算每秒处理的 Token 吞吐率 (tokens_per_sec)：
       等于处理的总 Token 数 total_tokens_processed 除以耗时 elapsed_time_sec。
    2. 计算单个 Token 的前向浮点运算量 (fwd_flops_per_token)：
       等于 (2 * non_emb_params) 加上注意力机制动态项 (4 * n_layers * d_model * seq_len)。
    3. 计算单个 Token 的前向加反向训练总浮点运算量 (train_flops_per_token)：
       因为反向传播计算量是前向传播的 2 倍，所以训练总计算量等于单 Token 前向浮点运算量的 3 倍。
    4. 计算实测达到的有效算力 (achieved_tflops，单位为 TFLOPS 即 10^12 FLOPs/s)：
       等于 (tokens_per_sec 乘以 train_flops_per_token) 再除以 1e12。
    5. 计算模型算力利用率 (mfu，范围在 0.0 到 1.0 之间的浮点数)：
       等于 achieved_tflops 除以硬件峰值算力 hardware_peak_tflops。

    返回值约定：
    返回一个包含以下 4 个固定键名的字典：
    "tokens_per_sec", "train_flops_per_token", "achieved_tflops", "mfu"
    """
    # TODO 4: 请根据上方数学步骤独立编写 MFU 计算函数
    tokens_per_sec = total_tokens_processed / elapsed_time_sec
    fwd_flops_per_token = 2 * non_emb_params + 4 * n_layers * d_model * seq_len
    train_flops_per_token = 3*fwd_flops_per_token
    achieved_tflops = float(tokens_per_sec * train_flops_per_token / 1e12)
    mfu = achieved_tflops / hardware_peak_tflops
    return {
        "tokens_per_sec": tokens_per_sec,
        "train_flops_per_token": train_flops_per_token,
        "achieved_tflops": achieved_tflops,
        "mfu": mfu
    }


# =====================================================================
# 模块 5：自动化验收测试套件（请勿修改，用于严格验收你的独立代码实现）
# =====================================================================
def test_vram_anatomy_accounting():
    """测试 1：验证 FP32 与 BF16 混合精度下的 16Ψ 模型状态定律，以及激活重计算的显存削减比例"""
    psi = 100_000_000  # 1 亿参数 (100M)
    fp32_res = estimate_training_vram_bytes(
        psi,
        batch_size=4,
        seq_len=512,
        n_layers=12,
        d_model=768,
        precision="fp32",
        activation_checkpointing=False,
    )
    bf16_res = estimate_training_vram_bytes(
        psi,
        batch_size=4,
        seq_len=512,
        n_layers=12,
        d_model=768,
        precision="bf16_mixed",
        activation_checkpointing=False,
    )
    bf16_ckpt_res = estimate_training_vram_bytes(
        psi,
        batch_size=4,
        seq_len=512,
        n_layers=12,
        d_model=768,
        precision="bf16_mixed",
        activation_checkpointing=True,
    )

    # 验证 16Ψ 定律：无论 fp32 (4+4+8) 还是 bf16_mixed (2+2+12)，模型状态显存均严格等于 16 * Ψ
    assert fp32_res["model_states_bytes"] == 16 * psi
    assert bf16_res["model_states_bytes"] == 16 * psi
    assert (
        bf16_res["params_bytes"] == 2 * psi
        and bf16_res["optim_bytes"] == 12 * psi
    )

    # 验证 BF16 激活显存是 FP32 的一半，且开启 Checkpointing 后激活显存进一步降为 1/8 (系数从 16 降到 2)
    assert bf16_res["activations_bytes"] == fp32_res["activations_bytes"] // 2
    assert (
        bf16_ckpt_res["activations_bytes"] == bf16_res["activations_bytes"] // 8
    )


def test_gradient_accumulation_mathematical_equivalence():
    """
    测试 2（核心测试！）：
    验证将 1 个 BatchSize=8 的大批次拆成 4 个 MicroBatchSize=2 的微批次做梯度累积后，
    每个参数的梯度、裁剪前梯度范数以及更新后的模型权重，与单次大批次训练 100% 严格相等！
    """
    torch.manual_seed(123)
    V = 80
    model_single = ModernMiniGPTWithTying(
        vocab_size=V,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        tie_weights=True,
    )
    # 克隆出一个初始权重一模一样的模型用于测试梯度累积
    model_accum = ModernMiniGPTWithTying(
        vocab_size=V,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        tie_weights=True,
    )
    model_accum.load_state_dict(model_single.state_dict())

    opt_single = configure_adamw_optimizer(
        model_single, lr=1e-3, weight_decay=0.05
    )
    opt_accum = configure_adamw_optimizer(
        model_accum, lr=1e-3, weight_decay=0.05
    )

    # 构造 Global Batch Size = 8 的输入与标签
    x_global = torch.randint(0, V, (8, 16))
    y_global = torch.randint(0, V, (8, 16))

    # 路径 A：单次 Global Batch (K=1)
    res_single = train_step_with_grad_accumulation(
        model_single, opt_single, [(x_global, y_global)], max_grad_norm=1.0
    )

    # 路径 B：切分为 4 个 Micro-batches (K=4, 每个 batch_size=2)
    micro_batches = list(zip(x_global.chunk(4, dim=0), y_global.chunk(4, dim=0)))
    res_accum = train_step_with_grad_accumulation(
        model_accum, opt_accum, micro_batches, max_grad_norm=1.0
    )

    # 验证 Loss、Grad Norm 以及更新后的所有模型权重严格一致！
    assert (
        abs(res_single["loss"] - res_accum["loss"]) < 1e-5
    ), f"梯度累积 Loss 不一致: {res_single['loss']} vs {res_accum['loss']}"
    assert (
        abs(res_single["grad_norm"] - res_accum["grad_norm"]) < 1e-4
    ), "梯度范数不一致（请检查是否忘了把 micro_loss 除以累积步数 K！）"

    for (name, p1), (_, p2) in zip(
        model_single.named_parameters(), model_accum.named_parameters()
    ):
        assert torch.allclose(
            p1, p2, atol=1e-5
        ), f"参数 {name} 在梯度累积更新后与单次大批次不一致！"


def test_checkpoint_and_early_stopping_state_machine():
    """测试 3：验证过拟合时 Early Stopping 在第 patience 次准确触发，且能成功回滚到历史最优权重"""
    model = ModernMiniGPTWithTying(
        vocab_size=50, d_model=32, n_heads=4, n_kv_heads=2, n_layers=1
    )
    opt = configure_adamw_optimizer(model, lr=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "best_model.pt")
        monitor = CheckpointAndEarlyStoppingMonitor(
            save_path=ckpt_path, patience=2, min_delta=1e-3
        )

        # 模拟第 10 步：Val Loss = 3.0 (创出新低，应保存)
        with torch.no_grad():
            model.norm_f.weight.fill_(10.0)
        is_best, stop = monitor.step(
            val_loss=3.0, step_num=10, model=model, optimizer=opt
        )
        assert is_best is True and stop is False

        # 模拟第 20 步：Val Loss = 2.5 (再次创出新低，此时特征权重为 20.0，应覆盖保存)
        with torch.no_grad():
            model.norm_f.weight.fill_(20.0)
        is_best, stop = monitor.step(
            val_loss=2.5, step_num=20, model=model, optimizer=opt
        )
        assert is_best is True and stop is False

        # 模拟第 30 步：Val Loss 反弹到 2.6 (过拟合开始，wait_count=1，尚未达到 patience=2)
        with torch.no_grad():
            model.norm_f.weight.fill_(30.0)
        is_best, stop = monitor.step(
            val_loss=2.6, step_num=30, model=model, optimizer=opt
        )
        assert is_best is False and stop is False

        # 模拟第 40 步：Val Loss 继续恶化到 2.8 (wait_count=2 == patience，必须触发早停 stop=True!)
        with torch.no_grad():
            model.norm_f.weight.fill_(40.0)
        is_best, stop = monitor.step(
            val_loss=2.8, step_num=40, model=model, optimizer=opt
        )
        assert is_best is False and stop is True

        # 验证回滚恢复：加载最优 Checkpoint 后，模型权重应当精准回到第 20 步时的 20.0！
        ckpt_info = monitor.load_best_checkpoint(model, opt)
        assert ckpt_info["step"] == 20 and abs(ckpt_info["best_val_loss"] - 2.5) < 1e-6
        assert torch.all(model.norm_f.weight == 20.0), "未能成功恢复到第 20 步的历史最优模型权重！"


def test_mfu_calculation():
    """测试 4：验证在 RTX A6000 (154.8 TFLOPS) 参数下的 MFU 计算准确性"""
    # 假设非词表参数 N = 1e9 (1B), L=24, d=2048, T=1024
    # 1 秒内处理了 10,000 个 tokens
    res = calculate_training_mfu(
        non_emb_params=1_000_000_000,
        n_layers=24,
        d_model=2048,
        seq_len=1024,
        total_tokens_processed=10_000,
        elapsed_time_sec=1.0,
        hardware_peak_tflops=154.8,
    )
    expected_flops_per_tok = 6 * 1_000_000_000 + 12 * 24 * 2048 * 1024
    expected_tflops = (10_000 * expected_flops_per_tok) / 1e12
    assert res["train_flops_per_token"] == expected_flops_per_tok
    assert abs(res["achieved_tflops"] - expected_tflops) < 1e-5
    assert abs(res["mfu"] - (expected_tflops / 154.8)) < 1e-5


if __name__ == "__main__":
    print("============================================================")
    print("🚀 阶段 B（下）：训练显存对账、梯度累积等价性与 MFU 验收")
    print("============================================================\n")

    test_vram_anatomy_accounting()
    print("✅ [PASS] 1. 训练显存四大金刚 (16Ψ 模型状态定律 & Activation Checkpointing) 建模验证通过！")

    test_gradient_accumulation_mathematical_equivalence()
    print("✅ [PASS] 2. 梯度累积 (4x Micro-batch vs 1x Global-batch) 梯度与权重 100% 数值等价验证通过！")

    test_checkpoint_and_early_stopping_state_machine()
    print("✅ [PASS] 3. 过拟合早停状态机 (Early Stopping) 与最优 Checkpoint 状态回滚验证通过！")

    test_mfu_calculation()
    print("✅ [PASS] 4. RTX A6000 (154.8 TFLOPS) 训练算力利用率 (MFU) 数学建模验证通过！")