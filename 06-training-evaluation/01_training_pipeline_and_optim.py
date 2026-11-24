import math
import os
import sys
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

# 将 05-modern-transformer 加入路径，直接复用你上一阶段手写的 ModernMiniGPTWithTying！
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../05-modern-transformer")
    )
)
import importlib

mod_03 = importlib.import_module("03_model_anatomy_and_profiler")
ModernMiniGPTWithTying = mod_03.ModernMiniGPTWithTying


# =====================================================================
# 任务 1：实现零泄漏的连续划分数据集与 Next-Token 错位采样器
# =====================================================================
class ContiguousTokenDataset:
    """
    防泄漏的连续块隔离数据集管理器
    """

    def __init__(
        self,
        raw_tokens: torch.Tensor,
        seq_len: int,
        train_ratio: float = 0.9,
    ):
        """
        伪代码图纸 (Blueprint):
        1. 确保 raw_tokens 是 1D 的 torch.long 张量 (一维完整语料 token 流，长度为 N)。
        2. 保存 self.seq_len = seq_len。
        3. 计算分割点 split_idx = int(len(raw_tokens) * train_ratio)。
        4. 【关键防泄漏】先一刀切分出连续的两段:
           - self.train_data = raw_tokens[:split_idx]
           - self.val_data   = raw_tokens[split_idx:]
        5. 使用 assert 确保 len(self.train_data) > seq_len 且 len(self.val_data) > seq_len，
           否则无法切出长度为 seq_len + 1 的样本。
        """
        # TODO 1.1: 请根据上方伪代码图纸，完整编写 __init__ 的实现（约 6~8 行代码）
        assert raw_tokens.dtype is torch.long, "input token type invalid"
        self.seq_len = seq_len
        data_len = raw_tokens.size(dim=-1)
        split_idx = int(data_len*train_ratio)
        self.train_data = raw_tokens[:split_idx]
        self.val_data = raw_tokens[split_idx:]
        assert self.train_data.size(-1) > seq_len and self.val_data.size(-1) > seq_len, "data length not enough"


    def get_batch(
        self, split: str, batch_size: int, device="cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        从指定数据集 ("train" 或 "val") 中随机采样一个 Batch 的 (x, y)
        返回:
            x: shape (batch_size, seq_len), dtype=torch.long
            y: shape (batch_size, seq_len), dtype=torch.long (每个位置是 x 对应位置的下一个 token)

        伪代码图纸 (Blueprint):
        1. 根据 split ("train" 或 "val") 选择数据源 data = self.train_data 或 self.val_data。
        2. 使用 torch.randint(0, len(data) - self.seq_len, (batch_size,)) 随机生成 batch_size 个起始索引 ix。
        3. 对于 ix 中的每个起始位置 i:
           - 输入序列为 data[i : i + self.seq_len]
           - 目标序列为 data[i + 1 : i + 1 + self.seq_len]  (向右错开 1 位!)
        4. 使用 torch.stack 将它们堆叠成 (batch_size, seq_len) 的张量 x 和 y。
        5. 将 x 和 y 移动到目标 device 上并返回 (x, y)。
        """
        # TODO 1.2: 请根据上方伪代码图纸，完整编写 get_batch 的实现（约 8~10 行代码）
        data = self.train_data if split == "train" else self.val_data
        start_idx = torch.randint(0, data.size(-1)-self.seq_len-1, (batch_size,))
        x = torch.stack([data[i:i+self.seq_len] for i in start_idx]).to(device)
        y = torch.stack([data[i+1:i+self.seq_len+1] for i in start_idx]).to(device)
        return x, y



# =====================================================================
# 任务 2：实现语言模型交叉熵 Loss 与多 Batch 精确 Perplexity 评估器
# =====================================================================
def compute_lm_loss(
    logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    """
    计算三维 logits (B, T, V) 与二维 targets (B, T) 的交叉熵损失

    伪代码图纸 (Blueprint):
    1. 获取词表大小 V = logits.size(-1)。
    2. 将 logits 通过 .view(-1, V) 展平为二维 (B * T, V)。
    3. 将 targets 通过 .view(-1) 展平为一维 (B * T,)。
    4. 调用 F.cross_entropy(..., ignore_index=ignore_index) 并返回 loss。
    """
    # TODO 2.1: 编写 compute_lm_loss 函数体（约 3~4 行代码）
    vocab_size = logits.size(-1)
    loss = F.cross_entropy(
        logits.view(-1, vocab_size),
        targets.view(-1),
        ignore_index=ignore_index
    )
    return loss


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    ignore_index: int = -100,
) -> tuple[float, float]:
    """
    在给定的多个验证集 batches [(x1, y1), (x2, y2), ...] 上精确计算全局平均 Loss 与 Perplexity (PPL)
    返回: (avg_loss, ppl)

    伪代码图纸 (Blueprint):
    1. 将模型设为评估模式 model.eval()。
    2. 初始化累计总损失 total_nll = 0.0 (float) 和累计有效 token 数 total_tokens = 0 (int)。
    3. 遍历 batches 中的每一个 (x, y):
       a. 前向传播获取 logits = model(x)。
       b. 统计当前 batch 中不等于 ignore_index 的有效 token 数量:
          valid_tokens = (y != ignore_index).sum().item()
       c. 如果 valid_tokens == 0 则跳过；否则计算当前 batch 的平均交叉熵 loss = compute_lm_loss(logits, y, ignore_index)。
       d. 将当前 batch 的【总损失】累加到 total_nll 中: total_nll += loss.item() * valid_tokens
       e. 累加有效 token 数: total_tokens += valid_tokens
    4. 计算全局每个有效 token 的平均损失: avg_loss = total_nll / total_tokens
    5. 计算困惑度: ppl = math.exp(avg_loss)
    6. 返回 (avg_loss, ppl)。
    """
    # TODO 2.2: 请根据上方伪代码图纸，完整编写 evaluate_perplexity（约 12~15 行代码）
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for x,y in batches:
        logits = model(x)
        valid_tokens = (y!=ignore_index).sum().item()
        if valid_tokens == 0:
            break
        else:
            loss = compute_lm_loss(logits,y)
        total_nll += loss.item()*valid_tokens
        total_tokens += valid_tokens
    avg_loss = total_nll/total_tokens
    ppl = math.exp(avg_loss)
    return (avg_loss, ppl)






# =====================================================================
# 任务 3：实现 AdamW 参数分组（区分 2D 矩阵衰减与 1D 归一化不衰减）
# =====================================================================
def configure_adamw_optimizer(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
) -> torch.optim.AdamW:
    """
    为现代 LLM 配置带参数分组的 AdamW 优化器

    伪代码图纸 (Blueprint):
    1. 创建两个空列表: decay_params = [] 和 nodecay_params = []。
    2. 遍历 model.named_parameters():
       - 如果 not param.requires_grad，直接跳过 (continue)。
       - 如果 param.dim() >= 2 (例如 Linear 权重和 Embedding 表): 加入 decay_params。
       - 否则 (param.dim() < 2，例如 RMSNorm 的 1D weight 和各种 bias): 加入 nodecay_params。
    3. 构造 optim_groups 列表，包含两个字典:
       [
           {"params": decay_params, "weight_decay": weight_decay},
           {"params": nodecay_params, "weight_decay": 0.0},
       ]
    4. 实例化并返回 torch.optim.AdamW(optim_groups, lr=lr, betas=betas)。
    """
    # TODO 3.1: 请根据上方伪代码图纸，完整编写 configure_adamw_optimizer（约 12~15 行代码）
    decay_params = []
    nodecay_params = []
    for name,param in model.named_parameters():
        if not param.requires_grad:     # 跳过冻结参数，不浪费内存
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)
    optim_groups = [
           {"params": decay_params, "weight_decay": weight_decay},
           {"params": nodecay_params, "weight_decay": 0.0},
       ]
    optimizer = torch.optim.AdamW(optim_groups, lr=lr, betas=betas)
    return optimizer




# =====================================================================
# 任务 4：实现 Linear Warmup + Cosine 学习率调度器与单步训练闭环
# =====================================================================
def get_cosine_lr(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """
    计算第 step 步（从 0 开始计数）的学习率:
      - 阶段 1 (step < warmup_steps): 线性预热 max_lr * (step + 1) / warmup_steps
      - 阶段 2 (step > max_steps): 保持返回 min_lr
      - 阶段 3 (warmup_steps <= step <= max_steps):
          progress = (step - warmup_steps) / (max_steps - warmup_steps)
          coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
          返回 min_lr + coeff * (max_lr - min_lr)
    """
    # TODO 4.1: 请根据上方三段式公式，完整编写 get_cosine_lr（约 8~10 行代码）
    if step < warmup_steps:
        lr = max_lr * (step + 1) / warmup_steps
    elif step > max_steps:
        lr = min_lr
    else:
        progress = (step - warmup_steps) / (max_steps - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = min_lr + coeff * (max_lr - min_lr)
    return lr


def train_one_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
    max_grad_norm: float = 1.0,
) -> dict:
    """
    执行一次完整的现代 LLM 标准训练 Step，并返回监控指标字典

    伪代码图纸 (Blueprint):
    1. 将模型设为训练模式 model.train()。
    2. 调用 get_cosine_lr 计算当前 step 的学习率 cur_lr，并更新 optimizer 中所有 param_group 的 "lr":
       for param_group in optimizer.param_groups:
           param_group["lr"] = cur_lr
    3. 清空历史梯度: optimizer.zero_grad(set_to_none=True)。
    4. 前向传播算出 logits = model(x)，并调用 compute_lm_loss(logits, y) 算出 loss。
    5. 反向传播: loss.backward()。
    6. 梯度裁剪并获取裁剪前的真实梯度总范数:
       grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    7. 执行参数更新: optimizer.step()。
    8. 返回字典: {"loss": loss.item(), "ppl": math.exp(loss.item()), "lr": cur_lr, "grad_norm": grad_norm.item()}
    """
    # TODO 4.2: 请根据上方伪代码图纸，完整编写 train_one_step（约 14~18 行代码）
    model.train()
    cur_lr = get_cosine_lr(step, max_lr, min_lr, warmup_steps, max_steps)
    for param_group in optimizer.param_groups:
        param_group["lr"] = cur_lr
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = compute_lm_loss(logits, y)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    optimizer.step()
    return {"loss": loss.item(), "ppl": math.exp(loss.item()), "lr": cur_lr, "grad_norm": grad_norm.item()}



# =====================================================================
# 模块 5：自动化验收测试套件（请勿修改，用于严格检验你的 6 个 TODO 实现）
# =====================================================================
def test_dataset_shift_and_no_leakage():
    """测试 1：验证数据集的连续切分无重叠泄漏，且 y 严格等于 x 向右错位 1 格"""
    raw = torch.arange(1000, dtype=torch.long)
    ds = ContiguousTokenDataset(raw, seq_len=16, train_ratio=0.8)

    # 验证训练集全部 < 800，验证集全部 >= 800（零交集！）
    x_tr, y_tr = ds.get_batch("train", batch_size=32)
    x_va, y_va = ds.get_batch("val", batch_size=32)
    assert x_tr.shape == (32, 16) and y_tr.shape == (32, 16)
    assert x_tr.max().item() < 800 and y_tr.max().item() < 800
    assert x_va.min().item() >= 800

    # 验证因 raw 是 0..999 连续递增，故 y 必须处处等于 x + 1！
    assert torch.all(y_tr == x_tr + 1), "Next-Token 错位错误：y 必须等于 x 向右平移 1 位！"


def test_perplexity_and_ignore_index():
    """测试 2：验证均匀分布下的理论 PPL == vocab_size，以及跨 Batch 加权 PPL 的精确性"""
    V = 100
    model = ModernMiniGPTWithTying(
        vocab_size=V,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        tie_weights=True,
    )
    # 若将 lm_head 权重置 0，则所有词输出 logits 全为 0（均匀分布），此时理论 Loss = ln(V)，理论 PPL = V！
    with torch.no_grad():
        model.lm_head.weight.zero_()

    x1 = torch.randint(0, V, (2, 10))
    y1 = torch.randint(0, V, (2, 10))
    # 造一个含有大量 -100 (padding) 的第二个 batch
    x2 = torch.randint(0, V, (2, 10))
    y2 = torch.full((2, 10), -100, dtype=torch.long)
    y2[0, :3] = torch.randint(0, V, (3,))  # 只有 3 个有效 token

    avg_loss, ppl = evaluate_perplexity(model, [(x1, y1), (x2, y2)])
    assert abs(avg_loss - math.log(V)) < 1e-4
    assert abs(ppl - V) < 1e-2, f"均匀分布下 PPL 应当严格等于词表大小 {V}，实际得到 {ppl}"


def test_adamw_param_grouping_and_lr_schedule():
    """测试 3：验证 RMSNorm 权重被正确分入 weight_decay=0.0 组，且余弦学习率边界准确"""
    model = ModernMiniGPTWithTying(
        vocab_size=200,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        tie_weights=True,
    )
    opt = configure_adamw_optimizer(model, lr=1e-3, weight_decay=0.1)

    assert len(opt.param_groups) == 2
    decay_group = [g for g in opt.param_groups if g["weight_decay"] > 0][0]
    nodecay_group = [g for g in opt.param_groups if g["weight_decay"] == 0.0][0]

    # 2 层 Block 每层 2 个 RMSNorm + 最终 1 个 norm_f = 5 个 1D 参数张量
    assert (
        len(nodecay_group["params"]) == 5
    ), f"期望 5 个 RMSNorm 1D 参数不衰减，实际有 {len(nodecay_group['params'])} 个"
    assert all(p.dim() >= 2 for p in decay_group["params"])

    # 验证学习率关键节点: step=9 (第 10 步结束 warmup) 应达到 max_lr; step=100 应降到 min_lr
    assert abs(get_cosine_lr(9, 1e-3, 1e-4, warmup_steps=10, max_steps=100) - 1e-3) < 1e-7
    assert abs(get_cosine_lr(100, 1e-3, 1e-4, warmup_steps=10, max_steps=100) - 1e-4) < 1e-7


def test_train_loop_convergence():
    """测试 4：验证完整单步训练闭环能在 30 步内让小模型在一个规律序列上 Loss 显著下降"""
    torch.manual_seed(42)
    model = ModernMiniGPTWithTying(
        vocab_size=50,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        tie_weights=True,
    )
    opt = configure_adamw_optimizer(model, lr=3e-3, weight_decay=0.01)

    # 构造周期规律语料: [0, 1, 2, ..., 19, 0, 1, 2, ...]
    raw = torch.arange(20, dtype=torch.long).repeat(100)
    ds = ContiguousTokenDataset(raw, seq_len=16, train_ratio=0.8)

    first_loss = None
    last_metrics = None
    for step in range(40):
        x, y = ds.get_batch("train", batch_size=16)
        metrics = train_one_step(
            model,
            opt,
            x,
            y,
            step=step,
            max_lr=3e-3,
            min_lr=3e-4,
            warmup_steps=5,
            max_steps=40,
        )
        if step == 0:
            first_loss = metrics["loss"]
        last_metrics = metrics

    assert (
        last_metrics["loss"] < first_loss * 0.3
    ), f"训练未收敛: 初始 Loss={first_loss:.4f}, 最终 Loss={last_metrics['loss']:.4f}"


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("============================================================")
    print(f"🔥 阶段 B（上）：现代 LLM 训练与评估管线实战 ({device.upper()})")
    print("============================================================\n")

    torch.manual_seed(42)
    V = 100
    model = ModernMiniGPTWithTying(
        vocab_size=V,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        n_layers=3,
        tie_weights=True,
    ).to(device)
    optimizer = configure_adamw_optimizer(model, lr=2e-3, weight_decay=0.05)

    # 构造合成规律数据集
    pattern = torch.tensor([1, 5, 10, 20, 40, 80, 15, 30], dtype=torch.long)
    corpus = pattern.repeat(500)
    dataset = ContiguousTokenDataset(corpus, seq_len=16, train_ratio=0.85)
    val_batches = [dataset.get_batch("val", batch_size=16, device=device) for _ in range(4)]

    init_val_loss, init_val_ppl = evaluate_perplexity(model, val_batches)
    print(f"📉 [训练前基线] Val Loss: {init_val_loss:.4f} | Val PPL: {init_val_ppl:.2f} (词表大小 V={V})\n")

    max_steps = 50
    for step in range(max_steps):
        x, y = dataset.get_batch("train", batch_size=16, device=device)
        m = train_one_step(
            model,
            optimizer,
            x,
            y,
            step=step,
            max_lr=2e-3,
            min_lr=2e-4,
            warmup_steps=10,
            max_steps=max_steps,
        )
        if step % 10 == 0 or step == max_steps - 1:
            val_loss, val_ppl = evaluate_perplexity(model, val_batches)
            print(
                f"Step {step:3d}/{max_steps} | LR: {m['lr']:.6f} | "
                f"Train Loss: {m['loss']:.4f} | Grad Norm: {m['grad_norm']:6.2f} | "
                f"Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:6.2f}"
            )