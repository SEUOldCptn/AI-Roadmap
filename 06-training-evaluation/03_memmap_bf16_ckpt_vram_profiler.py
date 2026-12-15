import math
import os
import time
from math import sqrt
from os import mkdir

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from pathlib import Path

from minigpt_core.model import ModernMiniGPT


# =====================================================================
# 模块 1：离线二进制语料打包与零内存泄漏 memmap DataLoader（大纲 B1）
# =====================================================================
def prepare_binary_corpus(
    texts: list[str],
    encode_fn,
    eot_token_id: int,
    out_dir: str,
    train_ratio: float = 0.9,
    dtype=np.uint16,
) -> dict:
    """
    需求描述：
    将原始文本列表离线编码为物理隔离的训练集和测试集扁平二进制文件（train.bin / val.bin），
    并精确统计两部分的原始 UTF-8 字节数与 Token 数（为后续计算 BPB 做准备）。

    业务与防泄漏规则：
    1. 按文档粒度严格划分（绝不在拼接后再切分）：
       根据 train_ratio 计算分割索引（至少保证训练集和验证集各有至少 1 篇文档），
       将 texts 拆分为 train_texts 与 val_texts 两个独立列表。
    2. 确保输出目录 out_dir 存在（不存在则自动创建）。
    3. 分别对 train_texts 和 val_texts 执行以下编码与落盘流程（写入 out_dir 下的 "train.bin" 和 "val.bin"）：
       - 初始化一个空列表收集 Token ID，并初始化一个整型累加器统计该集合原始字符串的 UTF-8 编码总字节数。
       - 遍历该集合中的每一篇文本字符串：
         a. 累加该篇文本转换为 UTF-8 字节后的长度（注意不要把 EOT 算进原始文本字节数）；
         b. 调用 encode_fn(text) 得到整数 Token ID 列表；
         c. 在该篇文本的 Token 末尾追加文档结束标记 eot_token_id，再拼入总 Token 列表中。
       - 将收集到的完整 Token 列表转为目标 NumPy 无符号整型数组（参数 dtype，如 np.uint16 或 np.uint32），
         以纯二进制格式直接写入磁盘文件（提示：使用数组的 tofile 方法）。
    4. 返回一个统计字典，必须包含以下 6 个固定键名：
       - "train_bin_path" : train.bin 的完整路径字符串
       - "val_bin_path"   : val.bin 的完整路径字符串
       - "train_tokens"   : 训练集总 Token 数（int）
       - "val_tokens"     : 验证集总 Token 数（int）
       - "train_bytes"    : 训练集原始文本 UTF-8 总字节数（int）
       - "val_bytes"      : 验证集原始文本 UTF-8 总字节数（int）
    """
    # TODO 1.1: 请根据上方文字规范独立编写二进制语料离线预处理函数
    num_text = len(texts)
    perm = torch.randperm(num_text)
    train_texts = [
        texts[i] for i in perm[:int(train_ratio * num_text)].tolist()
    ]
    val_texts = [
        texts[i] for i in perm[int(train_ratio * num_text):].tolist()
    ]
    if val_texts == [] or train_texts == []:
        raise ValueError("Number of texts insufficient.")
    output_path = Path(out_dir)
    output_path.mkdir(parents=True,exist_ok=True)


    def gen_bin(
        texts,
        np_dtype=np.uint16,
        encode_fn=encode_fn,
        eot_token_id: int = eot_token_id,
    ):
        token_id_total = []
        bytes_totalnum = int(0)
        token_totalnum = int(0)
        for text in texts:
            utf8_bytes = text.replace('\x04','').encode("utf-8")
            byte_length = len(utf8_bytes)
            bytes_totalnum += byte_length
            token_id = encode_fn(text)
            token_id.append(eot_token_id)
            token_totalnum += len(token_id)
            token_id_total.extend(token_id)
        np_token_total = np.array(token_id_total, dtype=np_dtype)
        return np_token_total, bytes_totalnum, token_totalnum

    token_id_train, bytes_totalnum_train, token_totalnum_train = gen_bin(
        train_texts,
        np_dtype=np.uint16,
        encode_fn=encode_fn,
        eot_token_id=eot_token_id,
    )
    filepath_train = output_path / "train.bin"
    token_id_train.tofile(filepath_train)
    token_id_val, bytes_totalnum_val, token_totalnum_val = gen_bin(
        val_texts,
        np_dtype=np.uint16,
        encode_fn=encode_fn,
        eot_token_id=eot_token_id,
    )
    filepath_val = output_path / "val.bin"
    token_id_val.tofile(filepath_val)
    return {
        "train_bin_path":filepath_train,
        "val_bin_path":filepath_val,
        "train_tokens":token_totalnum_train,
        "val_tokens":token_totalnum_val,
        "train_bytes":bytes_totalnum_train,
        "val_bytes":bytes_totalnum_val,
    }



class MemmapTokenDataset(Dataset):
    """
    需求描述：
    基于 numpy.memmap 的零内存爆炸语言模型流式数据集（兼容 Windows 多进程 DataLoader）。

    设计与内存安全要求：
    1. 初始化方法 __init__(self, bin_path: str, seq_len: int, np_dtype=np.uint16)：
       - 只保存文件路径、窗口长度 seq_len 和 NumPy 数据类型，不要在 __init__ 中长期持有打开的文件句柄；
       - 通过读取磁盘文件的物理字节大小（os.path.getsize）除以单个元素字节数（np.dtype(np_dtype).itemsize），
         计算出该二进制文件包含的总 Token 数量；
       - 计算可切分的有效样本总数：为了支持不重叠或按步长 1 滑动切分长度为 (seq_len + 1) 的窗口，
         若采用步长 stride=1，有效起始位置数量为 (总 Token 数 - seq_len)（断言该值必须大于 0）。
    2. __len__(self) -> int：
       返回有效样本总数。
    3. __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]：
       - 以只读模式（mode="r"）创建或懒加载指向 self.bin_path 的 np.memmap 视图；
       - 从中切出长度为 seq_len + 1 的切片（即从 idx 到 idx + seq_len + 1）；
       - 【关键】将切出的无符号整型数组显式转换为 int64 副本（避免 PyTorch 不支持 uint16 且避免共享 memmap 内存），
         并转化为 PyTorch 张量；
       - 执行 Next-Token 错位切片：输入 x 为前 seq_len 个元素，目标 y 为后 seq_len 个元素，返回二元组 (x, y)。
    """

    def __init__(self, bin_path: str, seq_len: int, np_dtype=np.uint16):
        # TODO 1.2: 编写初始化逻辑
        self.bin_path = Path(bin_path)
        self.seq_len = seq_len
        self.dtype = np_dtype
        self.token_total_num = self.bin_path.stat().st_size // np.dtype(self.dtype).itemsize
        self.valid_sample_num = self.token_total_num - self.seq_len


    def __len__(self) -> int:
        # TODO 1.3: 返回数据集长度
        return int(self.valid_sample_num)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # TODO 1.4: 编写基于 memmap 的按需切片读取逻辑
        texts = np.memmap(self.bin_path, dtype=self.dtype, mode="r")
        text = texts[idx:idx + self.seq_len +1].copy().astype(dtype=np.int64)
        text = torch.from_numpy(text)
        x = text[:-1]
        y = text[1:]
        return (x, y)


def build_memmap_dataloader(
    bin_path: str,
    seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    use_cuda: bool = False,
    num_workers: int = 0,
    np_dtype=np.uint16,
) -> DataLoader:
    """
    需求描述：
    构造用于预训练或验证的 PyTorch DataLoader，在 GPU 训练时自动开启锁页内存优化。

    配置要求：
    1. 实例化 MemmapTokenDataset。
    2. 创建并返回 PyTorch DataLoader：
       - 传入 batch_size 和 shuffle；
       - 开启 drop_last=True（保证每个训练批次维度齐整，避免编译或显存统计波动）；
       - 仅当 use_cuda 为 True 时开启 pin_memory=True（锁页内存加速 DMA 传输）；
       - 传入 num_workers。
    """
    # TODO 1.5: 编写 DataLoader 构造器
    dataset = MemmapTokenDataset(bin_path, seq_len, np_dtype=np_dtype)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
        pin_memory=True if use_cuda else False,
        num_workers=num_workers,
    )
    return dataloader



# =====================================================================
# 模块 2：跨分词器公平评估指标 BPB (Bits-per-Byte)（大纲 B2）
# =====================================================================
def compute_bpb(
    avg_token_loss_nats: float,
    total_eval_tokens: int,
    total_raw_bytes: int,
) -> float:
    """
    需求描述：
    根据平均每个 Token 的交叉熵损失（单位 nats）、评估集总 Token 数以及原始文本总字节数，
    计算与分词器词表大小无关的公平压缩指标 Bits-per-byte (BPB)。

    数学定义：
    - 评估集总负对数似然（nats）= avg_token_loss_nats * total_eval_tokens
    - 将自然对数单位（nats）换算为二进制比特（bits）需除以 ln(2)
    - BPB = 总比特数 / total_raw_bytes
    - 校验：total_raw_bytes 必须大于 0。
    """
    # TODO 2: 独立编写 compute_bpb 函数
    nats = avg_token_loss_nats * total_eval_tokens
    bits = nats/math.log(2)
    bpb = bits/total_raw_bytes
    assert total_raw_bytes >0, "Bytes should large than 0"
    return bpb



# =====================================================================
# 模块 3：现代预训练新标准 —— WSD (Warmup-Stable-Decay) 调度器（大纲 B3）
# =====================================================================
def get_wsd_lr(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    decay_type: str = "1-sqrt",
) -> float:
    """
    需求描述：
    实现现代大模型（如 MiniCPM / DeepSeek）通用的三段式 Warmup-Stable-Decay 学习率调度器。

    三段式规则（step 从 0 开始计数）：
    1. 预热期 (step < warmup_steps)：
       学习率从 0 线性上升至 max_lr：即 max_lr * (step + 1) / warmup_steps。
    2. 平台期 (warmup_steps <= step < warmup_steps + stable_steps)：
       学习率恒定保持在 max_lr，以便支持任意检查点无限续训。
    3. 退火期 (warmup_steps + stable_steps <= step <= warmup_steps + stable_steps + decay_steps)：
       令退火起点步数为 decay_start = warmup_steps + stable_steps，
       计算归一化退火进度 progress = (step - decay_start) / decay_steps（范围 [0.0, 1.0]，注意处理 decay_steps=0）。
       根据 decay_type 支持两种退火曲线（其他非法类型抛出 ValueError）：
       - 若为 "linear"：从 max_lr 线性下降至 min_lr。
       - 若为 "1-sqrt"：系数 coeff = 1.0 - sqrt(progress)，学习率等于 min_lr + coeff * (max_lr - min_lr)。
    4. 超过总步数后 (step > warmup_steps + stable_steps + decay_steps)：
       保持返回 min_lr。
    """
    if step < warmup_steps:
        lr = max_lr * (step + 1) / warmup_steps
    elif warmup_steps <= step < warmup_steps + stable_steps:
        lr = max_lr
    elif warmup_steps + stable_steps <= step < warmup_steps + stable_steps + decay_steps:
        decay_start = warmup_steps + stable_steps
        progress = (step - decay_start) / decay_steps
        if decay_type == "linear":
            lr = max_lr - (max_lr - min_lr) * progress
        elif decay_type == "1-sqrt":
            coeff = 1.0 - sqrt(progress)
            lr = min_lr + coeff * (max_lr - min_lr)
        else:
            raise ValueError(f"decay_type {decay_type} not supported")
    else:
        lr = min_lr
    return lr




# =====================================================================
# 模块 4：GPU 真实显存生命周期追踪与理论对账引擎 (VRAM Profiler)（大纲 B4 & B5）
# =====================================================================
def profile_real_training_step_vram(
    model_cfg: dict,
    batch_size: int,
    seq_len: int,
    use_bf16: bool = False,
    use_ckpt: bool = False,
    use_compile: bool = False,
    device: str = "cpu",
) -> dict:
    """
    需求描述：
    真实创建一个 ModernMiniGPT 模型，跑通包含前向、BF16 混合精度、激活重计算与 AdamW 更新的完整训练流，
    按显存生命周期（T0 权重加载 -> T1 第1步更新后模型状态 -> T2 第2步稳态峰值）实测显存与吞吐率，
    并与理论显存公式进行精确对账！

    必须严格遵循的测量流程（防止触发懒初始化陷阱！）：
    1. 环境与开关校验：
       - 判断当前是否为 CUDA 设备；若为 CPU 则所有字节统计项记为 0，仅执行真实前向反向测算耗时与吞吐。
       - 若为 CUDA：先清理缓存并重置峰值显存统计；若开启 TF32 加速，可在全局允许 matmul TF32。
       - 平台兼容性护栏（use_compile）：如果开启 use_compile，先尝试使用 torch.compile 包裹模型；
         但在原生 Windows（os.name == "nt"）上若不支持 Triton 后端而抛出异常，请捕获异常打印提示并安全降级回原模型继续执行，不要让程序崩溃。
    2. 【T0 阶段：模型权重与缓冲区显存测量】
       - 使用传入的 model_cfg（含 vocab_size, d_model, n_heads, n_kv_heads, n_layers, max_seq_len, tie_weights）
         和 gradient_checkpointing=use_ckpt 实例化 ModernMiniGPT，并移动到目标 device。
       - 计算模型可训练参数总数 num_params，以及常驻缓冲区的总字节数 buffers_bytes（遍历 model.buffers() 累加）。
       - 理论模型状态字节数（Model States，含 FP32 参数 4Ψ + FP32 梯度 4Ψ + AdamW 状态 m,v 8Ψ）：
         theoretical_model_states_bytes = 16 * num_params + buffers_bytes。
       - 若为 CUDA：同步后记录当前已分配显存 actual_t0_weights_bytes（此时应约等于 4 * num_params + buffers_bytes）。
    3. 构造 AdamW 优化器，并在目标 device 上准备随机整数输入 x 和目标 y（形状均为 (batch_size, seq_len)）。
       （提示：若使用 CUDA，先将输入放在锁页内存或直接生成，并演示通过 non_blocking=True 异步搬运到 GPU）。
    4. 【T1 阶段：跑完第 1 步，强制激活 AdamW 惰性状态并测量真实模型状态显存】
       - 在 Step 1 中，先将梯度清零；
       - 当 use_bf16 为 True 且设备为 CUDA 时，使用 torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) 包裹前向传播与 Loss 计算；否则正常 FP32 前向；
       - 退出 autocast 上下文后，执行反向传播 loss.backward()，再执行 optimizer.step()；
       - 【关键！】为了不把临时计算图张量混入常驻模型状态统计中，手动释放局部引用 logits 和 loss，
         并且【暂不清空梯度】！在 CUDA 上同步后，记录此刻的已分配显存 actual_t1_model_states_bytes！
         此时显存里驻留的恰恰就是“权重 + 梯度 + AdamW(m, v) + 缓冲区”。
       - 计算理论模型状态与实测 T1 显存的相对误差百分比：
         state_error_pct = abs(actual_t1_model_states_bytes - theoretical_model_states_bytes) / theoretical_model_states_bytes * 100.0。
    5. 【T2 阶段：测量第 2 步及稳态迭代的真实峰值显存与吞吐率 (Tokens/sec)】
       - 在 CUDA 上先执行 torch.cuda.reset_peak_memory_stats() 清零历史峰值；
       - 连续执行 3 次完整训练步（Step 2, 3, 4：每步包含 zero_grad(set_to_none=True) -> 前向 -> 反向 -> optimizer.step()），
         使用高精度计时器（在 CUDA 上必须前后 torch.cuda.synchronize()）测出这 3 步的总耗时 elapsed_sec；
       - 在 CUDA 上读取最大已分配峰值显存 actual_t2_peak_bytes = torch.cuda.max_memory_allocated()；
       - 计算由前向激活值引起的净增峰值显存：
         actual_activation_peak_bytes = max(0, actual_t2_peak_bytes - actual_t1_model_states_bytes)；
       - 计算训练吞吐率 tokens_per_sec = (3 * batch_size * seq_len) / elapsed_sec。
    6. 返回一个字典，必须包含以下 8 个固定键名：
       - "num_params"                     : int
       - "theoretical_model_states_mb"    : float (字节除以 1024^2)
       - "actual_t0_weights_mb"           : float
       - "actual_t1_model_states_mb"      : float
       - "state_reconcile_error_pct"      : float
       - "actual_t2_peak_mb"              : float
       - "actual_activation_peak_mb"      : float
       - "tokens_per_sec"                 : float
    """
    # TODO 4: 请根据上方详尽的生命周期测量规范，独立编写 vram_profiler 核心函数


    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    """ T0 """
    model = ModernMiniGPT(**model_cfg, gradient_checkpointing=use_ckpt).to(device)
    model.train()
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buffer_bytes = sum(p.numel() * p.element_size() for p in model.buffers())
    theoretical_model_states_bytes = 16 * num_params + buffer_bytes
    if device.type == "cuda":
        text = torch.randint(0, model_cfg["vocab_size"], [batch_size, seq_len + 1], pin_memory=True)
        x = text[:, :seq_len].pin_memory()
        y = text[:, 1:].pin_memory()
        x = x.to(device, non_blocking=True)  # 非阻塞搬运，cpu发起传输指令后继续做下一步的事情，而无需线程被挂起
        y = y.to(device, non_blocking=True)
    else:
        text = torch.randint(0, model_cfg["vocab_size"], [batch_size, seq_len + 1])
        x = text[:, :seq_len]
        y = text[:, 1:]
        x = x.to(device)
        y = y.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-08,
        weight_decay=0.01,
        amsgrad=False,
        maximize=False,
        capturable=False,
    )

    if device.type == "cuda":

        raw_model_param = model.state_dict()
        if use_compile:
            try:
                compile_model = torch.compile(model)
                with torch.no_grad():
                    _ = compile_model(x)
                    model = compile_model
            except Exception as e:
                e_str = str(e).lower()
                keywords = {"triton","inductor","backend" ,"compiler"}
                if os.name == "nt" or any(keyword in e_str for keyword in keywords):
                    print("no triton")
                else:
                    raise

        actual_t0_weights_bytes = torch.cuda.memory_allocated(device)



        """ T1 """
        optimizer.zero_grad()
        if use_bf16:
            # 前向计算用bf16
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1,logits.size(-1)), y.view(-1))
        else:
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1,logits.size(-1)), y.view(-1))
        loss.backward()
        optimizer.step()
        del loss, logits
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.synchronize()
        actual_t1_model_states_bytes = torch.cuda.memory_allocated(device)
        state_error_pct = abs(actual_t1_model_states_bytes - theoretical_model_states_bytes) / theoretical_model_states_bytes * 100.0


        """ T2 """
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()

        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            if use_bf16:
                # 前向计算用bf16
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            optimizer.step()
        end.record()
        torch.cuda.synchronize()
        elapsed_sec = start.elapsed_time(end)/1000
        actual_t2_peak_bytes = torch.cuda.max_memory_allocated(device) # 从开始统计（或上一次重置）到现在，**曾经达到过的峰值**
        actual_activation_peak_bytes = max(0, actual_t2_peak_bytes - actual_t1_model_states_bytes)
        tokens_per_sec = (3 * batch_size * seq_len) / elapsed_sec
    else:
        start_time = time.perf_counter()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            if use_bf16:
                # 前向计算用bf16
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            optimizer.step()
        end_time = time.perf_counter()
        elapsed_sec = (end_time - start_time)
        tokens_per_sec = (3 * batch_size * seq_len) / elapsed_sec
        return {
            "num_params": num_params,
            "theoretical_model_states_mb": 0,
            "actual_t0_weights_mb": 0 ,
            "actual_t1_model_states_mb": 0 ,
            "state_reconcile_error_pct": 0,
            "actual_t2_peak_mb": 0,
            "actual_activation_peak_mb": 0,
            "tokens_per_sec": tokens_per_sec,

        }





    return {
        "num_params": num_params,
        "theoretical_model_states_mb": theoretical_model_states_bytes/ 1024**2 ,
        "actual_t0_weights_mb": actual_t0_weights_bytes/ 1024**2 ,
        "actual_t1_model_states_mb": actual_t1_model_states_bytes/ 1024**2 ,
        "state_reconcile_error_pct": state_error_pct,
        "actual_t2_peak_mb": actual_t2_peak_bytes/ 1024**2 ,
        "actual_activation_peak_mb": actual_activation_peak_bytes/ 1024**2 ,
        "tokens_per_sec": tokens_per_sec
    }







# =====================================================================
# 模块 5：自动化验收测试套件（全覆盖 memmap/BPB/WSD/Checkpoint/VRAM 对账）
# =====================================================================
def test_memmap_pipeline_and_bpb(tmp_path):
    """测试 1：验证离线按文档切分防泄漏、memmap 懒加载输出维度与 BPB 数学公式"""
    texts = [
        "hello world this is document zero.",
        "another short story for training.",
        "third document in the corpus.",
        "fourth training paragraph with more words.",
        "fifth document reserved for validation!",
    ]
    # 使用最简单的 UTF-8 单字节编码作为确定性测试分词器 (0..255, EOT=256)
    encode_fn = lambda s: list(s.encode("utf-8"))
    meta = prepare_binary_corpus(
        texts, encode_fn=encode_fn, eot_token_id=256, out_dir=str(tmp_path), train_ratio=0.8
    )

    assert meta["train_tokens"] == meta["train_bytes"] + 4  # 4 篇训练文档各加 1 个 EOT
    assert meta["val_tokens"] == meta["val_bytes"] + 1      # 1 篇验证文档加 1 个 EOT

    loader = build_memmap_dataloader(
        meta["train_bin_path"], seq_len=8, batch_size=4, shuffle=False, use_cuda=False
    )
    x, y = next(iter(loader))
    assert x.shape == (4, 8) and y.shape == (4, 8) and x.dtype == torch.long
    # 验证错位关系：y 的前 7 列必须严格等于 x 的后 7 列
    assert torch.equal(y[:, :-1], x[:, 1:])

    # 验证 BPB 公式：若每个 token 占 2 字节且 loss=ln(2)，则 BPB 应当精确等于 0.5 bits/byte
    bpb = compute_bpb(avg_token_loss_nats=math.log(2), total_eval_tokens=100, total_raw_bytes=200)
    assert abs(bpb - 0.5) < 1e-6


def test_wsd_scheduler_phases():
    """测试 2：验证 WSD 三段式曲线（预热、平台恒定、1-sqrt 骤降退火）"""
    # warmup=10, stable=20, decay=20 -> 平台期 [10..29], 退火期 [30..50]
    lr_w0 = get_wsd_lr(0, 1e-3, 1e-4, warmup_steps=10, stable_steps=20, decay_steps=20)
    lr_s15 = get_wsd_lr(15, 1e-3, 1e-4, warmup_steps=10, stable_steps=20, decay_steps=20)
    lr_d_mid = get_wsd_lr(35, 1e-3, 1e-4, warmup_steps=10, stable_steps=20, decay_steps=20, decay_type="1-sqrt")
    lr_end = get_wsd_lr(50, 1e-3, 1e-4, warmup_steps=10, stable_steps=20, decay_steps=20)

    assert abs(lr_w0 - 1e-4) < 1e-8
    assert abs(lr_s15 - 1e-3) < 1e-8, "WSD 平台期必须恒定保持在 max_lr"
    # step=35 对应 progress = (35 - 30)/20 = 0.25 -> 1 - sqrt(0.25) = 0.5
    assert abs(lr_d_mid - (1e-4 + 0.5 * (1e-3 - 1e-4))) < 1e-8
    assert abs(lr_end - 1e-4) < 1e-8


def test_activation_checkpointing_gradient_equivalence():
    """测试 3：验证 ModernMiniGPT 开启激活重计算后，前向输出与反向梯度与普通模式 100% 一致"""
    torch.manual_seed(42)
    cfg = dict(vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, n_layers=3, max_seq_len=32, tie_weights=True)
    m_normal = ModernMiniGPT(**cfg, gradient_checkpointing=False)
    m_ckpt = ModernMiniGPT(**cfg, gradient_checkpointing=True)
    m_ckpt.load_state_dict(m_normal.state_dict())

    m_normal.train()
    m_ckpt.train()
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))

    l1 = F.cross_entropy(m_normal(x).view(-1, 128), y.view(-1))
    l2 = F.cross_entropy(m_ckpt(x).view(-1, 128), y.view(-1))
    assert torch.allclose(l1, l2, atol=1e-6), "激活重计算前向 Loss 不一致！"

    l1.backward()
    l2.backward()
    for (name, p1), (_, p2) in zip(m_normal.named_parameters(), m_ckpt.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"开启 Checkpointing 后参数 {name} 梯度不一致！"


def test_vram_profiler_reconciliation():
    """测试 4：验证 VRAM Profiler 对账误差 < 5%，且开启 BF16 + Checkpointing 显存显著下降"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(vocab_size=2048, d_model=256, n_heads=8, n_kv_heads=2, n_layers=6, max_seq_len=256, tie_weights=True)

    res_fp32 = profile_real_training_step_vram(cfg, batch_size=4, seq_len=128, use_bf16=False, use_ckpt=False, device=device)
    assert res_fp32["tokens_per_sec"] > 0

    if device == "cuda":
        # 核心大纲验收指标：理论 16Ψ 模型状态显存与实测 T1 显存误差必须 < 5%！
        assert res_fp32["state_reconcile_error_pct"] < 5.0, (
            f"模型状态显存对账误差过大: {res_fp32['state_reconcile_error_pct']:.2f}% "
            f"(理论 {res_fp32['theoretical_model_states_mb']:.2f} MB vs 实测 {res_fp32['actual_t1_model_states_mb']:.2f} MB)"
        )
        res_opt = profile_real_training_step_vram(cfg, batch_size=4, seq_len=128, use_bf16=True, use_ckpt=True, device=device)
        assert res_opt["actual_activation_peak_mb"] < res_fp32["actual_activation_peak_mb"], (
            "开启 BF16 + Activation Checkpointing 后，实测激活峰值显存必须低于纯 FP32 模式！"
        )


# =====================================================================
# 模块 6：真实语料可控过拟合对比实验 + GPU 显存/吞吐阶梯优化报告
# =====================================================================
def run_controlled_overfitting_demo(device: str):
    """在真实英文段落上对比 [极小样本+无正则] 过拟合 vs [扩增数据+WeightDecay] 泛化改善"""
    import tempfile

    # 内置一段富有结构的经典英文技术/故事语料（零网络依赖，用 UTF-8 byte-level 分词 vocab=257）
    base_paragraphs = [
        "In a quiet laboratory overlooking the city, engineers tuned the attention layers carefully. "
        "Every residual stream carried signals across thirty-two blocks without losing position awareness. ",
        "Memory bandwidth determines how fast a language model generates tokens during autoregressive decoding. "
        "When batch size grows large, arithmetic intensity rises above the roofline ridge point. ",
        "Warmup stabilizes early gradients while constant learning rate keeps optimization flexible for continual training. "
        "Finally, a swift square-root decay drives the validation loss sharply down to convergence. ",
    ]
    # 构造 10 篇小语料（共约 3000 字节）和 80 篇大语料作为对照，末尾留出固定验证集
    val_paragraphs = [
        "Engineers measured peak memory allocation after the first optimizer step because AdamW allocates momentum lazily. "
        "Recomputing block activations during backpropagation trades extra compute for dramatic memory savings. "
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        encode_fn = lambda s: list(s.encode("utf-8"))
        # 为保证验证集完全一致，直接分别写入 train_small, train_large 和 val
        small_meta = prepare_binary_corpus(base_paragraphs * 2 + val_paragraphs, encode_fn, 256, f"{tmpdir}/small", train_ratio=0.75)
        large_meta = prepare_binary_corpus(base_paragraphs * 15 + val_paragraphs, encode_fn, 256, f"{tmpdir}/large", train_ratio=0.95)

        def train_and_eval(train_bin, val_bin, val_bytes, weight_decay, steps=80):
            torch.manual_seed(42)
            m = ModernMiniGPT(vocab_size=257, d_model=128, n_heads=4, n_kv_heads=2, n_layers=3, max_seq_len=64, tie_weights=True).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=weight_decay)
            tr_loader = build_memmap_dataloader(train_bin, seq_len=32, batch_size=8, shuffle=True, use_cuda=(device == "cuda"))
            va_loader = build_memmap_dataloader(val_bin, seq_len=32, batch_size=8, shuffle=False, use_cuda=(device == "cuda"))
            tr_iter = iter(tr_loader)

            for s in range(steps):
                try:
                    x, y = next(tr_iter)
                except StopIteration:
                    tr_iter = iter(tr_loader)
                    x, y = next(tr_iter)
                x, y = x.to(device), y.to(device)
                lr = get_wsd_lr(s, 5e-3, 5e-4, warmup_steps=10, stable_steps=50, decay_steps=20)
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m(x).view(-1, 257), y.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()

            m.eval()
            with torch.no_grad():
                tr_losses = [F.cross_entropy(m(bx.to(device)).view(-1, 257), by.to(device).view(-1)).item() for bx, by in list(tr_loader)[:4]]
                va_losses = [F.cross_entropy(m(bx.to(device)).view(-1, 257), by.to(device).view(-1)).item() for bx, by in list(va_loader)[:4]]
            tr_l, va_l = sum(tr_losses) / len(tr_losses), sum(va_losses) / len(va_losses)
            return tr_l, va_l, math.exp(va_l)

        tr_s, va_s, ppl_s = train_and_eval(small_meta["train_bin_path"], small_meta["val_bin_path"], small_meta["val_bytes"], weight_decay=0.0)
        tr_l, va_l, ppl_l = train_and_eval(large_meta["train_bin_path"], large_meta["val_bin_path"], large_meta["val_bytes"], weight_decay=0.1)
        print("📉 [1] 可控过拟合对比实验 (真实 UTF-8 语料, memmap DataLoader, WSD 调度):")
        print(f"  - 实验 A (极小语料 + WD=0.0): Train Loss = {tr_s:.4f} (背诵!) | Val Loss = {va_s:.4f} (Val PPL={ppl_s:7.2f}) | 泛化鸿沟 = {va_s - tr_s:+.4f}")
        print(f"  - 实验 B (扩容语料 + WD=0.1): Train Loss = {tr_l:.4f}         | Val Loss = {va_l:.4f} (Val PPL={ppl_l:7.2f}) | 泛化鸿沟 = {va_l - tr_l:+.4f}\n")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("============================================================")
    print(f"🔥 校准课 3：阶段 B 完整收官实测 ({device.upper()})")
    print("============================================================\n")

    run_controlled_overfitting_demo(device)

    # 在 GPU 上测一个真实中型模型 (~38M 参数) 展示明显的 BF16 + Checkpointing 显存与吞吐收益；CPU 自动降级尺寸
    if device == "cuda":
        cfg = dict(vocab_size=32000, d_model=512, n_heads=8, n_kv_heads=2, n_layers=8, max_seq_len=512, tie_weights=True)
        bs, seq = 8, 256
    else:
        cfg = dict(vocab_size=2048, d_model=128, n_heads=4, n_kv_heads=2, n_layers=3, max_seq_len=256, tie_weights=True)
        bs, seq = 2, 64

    configs = [
        ("1. Baseline FP32", False, False, False),
        ("2. BF16 Autocast", True, False, False),
        ("3. BF16 + ActCheckpointing", True, True, False),
    ]
    print(f"📊 [2] VRAM 精确对账单与训练优化阶梯对比 (Batch={bs}, SeqLen={seq}):")
    print(f"  {'配置模式':<28s} | {'理论状态(MB)':>12s} | {'T1实测(MB)':>11s} | {'误差%':>6s} | {'T2峰值(MB)':>11s} | {'激活峰值(MB)':>12s} | {'吞吐(tok/s)':>12s}")
    print("  " + "-" * 108)
    for name, bf16, ckpt, comp in configs:
        r = profile_real_training_step_vram(cfg, batch_size=bs, seq_len=seq, use_bf16=bf16, use_ckpt=ckpt, use_compile=comp, device=device)
        print(
            f"  {name:<28s} | {r['theoretical_model_states_mb']:12.2f} | {r['actual_t1_model_states_mb']:11.2f} | "
            f"{r['state_reconcile_error_pct']:5.2f}% | {r['actual_t2_peak_mb']:11.2f} | {r['actual_activation_peak_mb']:12.2f} | {r['tokens_per_sec']:12.1f}"
        )