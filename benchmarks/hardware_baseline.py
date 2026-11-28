import os
import platform
from datetime import datetime
import pytest
import torch
from pathlib import Path

# 验证你的 pip install -e . 包化成果：直接干净导入，告别 sys.path.append！
from minigpt_core.utils.timing import benchmark_fn


# =====================================================================
# 模块 1：采集符合大纲 7.2 节可复现性规范的硬件与软件环境签名
# =====================================================================
def collect_environment_signature(device: str = "cpu") -> dict:
    """
    需求描述：
    采集当前运行环境的软硬件基线信息字典，用于写入实验报告头部。

    返回字典必须包含以下固定键名：
    - "timestamp"       : 当前日期时间字符串（例如年-月-日 时:分:秒）
    - "os"              : 操作系统名称与版本信息字符串
    - "python_version"  : Python 版本字符串
    - "pytorch_version" : PyTorch 版本字符串
    - "device"          : 实际使用的设备标识字符串 ("cuda" 或 "cpu")
    - "gpu_name"        : 若使用 CUDA 则为显卡型号名称，否则为 "CPU Only"
    - "vram_gb"         : 若使用 CUDA 则为显存总容量（单位 GB，按 1024^3 换算并保留 2 位小数），否则为 0.0
    - "compute_cap"     : 若使用 CUDA 则为计算能力字符串（如 "8.6"），否则为 "N/A"
    - "cuda_version"    : 若使用 CUDA 则为 PyTorch 编译关联的 CUDA 版本字符串，否则为 "N/A"
    """
    # TODO 2.1: 请根据上方字段要求，独立编写环境签名采集函数
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    os_info = {
        "system":platform.system(),
        "version":platform.version()
    }
    python_version = platform.python_version()
    pytorch_version = torch.__version__
    dev= torch.device(device)
    if torch.cuda.is_available() and dev.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        gpuname = prop.name
        vram_gb = round(prop.total_memory/1024**3,2)
        compute_cap = (f"{prop.major}.{prop.minor}")
        cuda_version = torch.version.cuda
    else:
        gpuname = "CPU Only"
        vram_gb = 0.0
        compute_cap = "N/A"
        cuda_version = "N/A"
    return {
        "timestamp"       : timestamp,
        "os"              : os_info,
        "python_version"  : python_version,
        "pytorch_version" : pytorch_version,
        "device"          : dev.type,
        "gpu_name"        : gpuname,
        "vram_gb"         : vram_gb,
        "compute_cap"     : compute_cap,
        "cuda_version"    : cuda_version

    }




# =====================================================================
# 模块 2：GEMM 矩阵乘法多精度算力实测（FP32 / TF32 / BF16）
# =====================================================================
def measure_gemm_tflops(
    n: int = 8192,
    precision: str = "fp32",
    device: str = "cpu",
    warmup: int = 5,
    rep: int = 20,
) -> dict:
    """
    需求描述：
    在指定设备与精度模式下，测量两个形状为 (n, n) 的随机方阵相乘的真实耗时与实测算力 (TFLOPS)。

    执行规则说明：
    1. 精度模式 precision 只会取 "fp32"、"tf32"、"bf16" 三种之一（非法值应抛出 ValueError）：
       - 先保存调用前的全局 TF32 开关状态（即 torch.backends.cuda.matmul.allow_tf32），
         确保函数结束前（可使用 try...finally）将其恢复原状，避免污染外部环境！
       - 若为 "fp32"：张量数据类型设为 float32，且如果设备为 CUDA，显式将 allow_tf32 设为 False。
       - 若为 "tf32"：张量数据类型设为 float32，且如果设备为 CUDA，显式将 allow_tf32 设为 True。
       - 若为 "bf16"：张量数据类型设为 bfloat16。
    2. 在目标 device 和目标 dtype 下生成两个形状均为 (n, n) 的随机矩阵 A 和 B。
    3. 使用禁用梯度上下文，调用 benchmark_fn 测量单次矩阵乘法（A 与 B 相乘）的耗时统计。
    4. 基于中位数耗时 median_ms（转换为秒），根据公式 FLOPs = 2 * n^3 计算实测达到的算力 TFLOPS
       （即 FLOPs 除以 耗时秒数 再除以 1e12）。
    5. 返回包含以下 4 个固定键名的字典：
       - "precision"  : 传入的 precision 字符串
       - "matrix_n"   : 矩阵边长 n
       - "median_ms"  : 中位数耗时（ms）
       - "tflops"     : 基于中位数耗时算出的实测算力（float）
    """
    # TODO 2.2: 请根据上方文字规范独立编写 GEMM 多精度算力实测函数
    if precision not in ("fp32", "tf32", "bf16"):
        raise ValueError("precision invalid")
    TF32_ori_status = torch.backends.cuda.matmul.allow_tf32
    try:
        # allowtf32:Nvda tf32 硬件加速，8bit指数+10bit尾数=19bit，balance精度和速度
        match precision:
            case "fp32":
                dtype = torch.float32
                torch.backends.cuda.matmul.allow_tf32 = False
            case "tf32":
                dtype = torch.float32
                torch.backends.cuda.matmul.allow_tf32 = True
            case "bf16":
                dtype = torch.bfloat16
        A = torch.rand(n, n, dtype=dtype, device=device)
        B = torch.rand(n, n, dtype=dtype, device=device)
        with torch.no_grad(): # with torch.inference_mode()
            result = benchmark_fn(lambda: torch.matmul(A,B), warmup=warmup, rep=rep, device=device)
        compute = 2*n**3/ (result["median_ms"]/1000) /1e12
        return {
            "precision":precision,
            "matrix_n": n,
            "median_ms":result["median_ms"],
            "tflops":compute
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = TF32_ori_status


        # =====================================================================
# 模块 3：GDDR6 / HBM 真实有效显存带宽实测（GB/s）
# =====================================================================
def measure_memory_bandwidth_gbs(
    size_mb: int = 512,
    device: str = "cpu",
    warmup: int = 5,
    rep: int = 30,
) -> dict:
    """
    需求描述：
    通过原位拷贝一个体积远超片上缓存的大张量，测量主存/显存的真实有效带宽（单位 GB/s）。

    执行规则说明：
    1. 计算目标单张量字节数：target_bytes = size_mb * 1024 * 1024。
    2. 计算需要分配的 float32（每个元素 4 字节）一维元素个数 num_elems = target_bytes // 4。
    3. 在目标 device 上分配两个形状均为 (num_elems,)、类型为 float32 的张量 src（随机初始化）和 dst（全零初始化）。
    4. 使用禁用梯度上下文，调用 benchmark_fn 测量原位拷贝操作（将 src 拷贝进 dst）的耗时统计。
    5. 【核心计费规则】原位拷贝包含一次完整读取和一次完整写入，总访存字节数 = 2 * (src 的实际占用字节数)。
       使用中位数耗时 median_ms（转换为秒），按十进制 1e9 换算为有效带宽 GB/s。
    6. 返回包含以下 4 个固定键名的字典：
       - "size_mb"       : 单个张量的大小（MB）
       - "total_rw_gb"   : 单次拷贝的读写总流量（GB，按 1e9 换算）
       - "median_ms"     : 中位数耗时（ms）
       - "bandwidth_gbs" : 实测有效显存带宽（GB/s，float）
    """
    # TODO 2.3: 请根据上方文字规范独立编写显存带宽实测函数
    target_bytes = size_mb * 1024 * 1024
    num_elems = target_bytes // 4
    src = torch.rand((num_elems,), dtype=torch.float32, device=device)
    dst = torch.zeros((num_elems,), dtype=torch.float32, device=device)
    with torch.no_grad():
        result = benchmark_fn(lambda:dst.copy_(src), warmup=warmup, rep=rep, device=device)
    access_Bytes = 2*src.numel()*src.element_size()  # total elements * number of Bytes per element
    eff_Bandwidth = access_Bytes/ (result["median_ms"]/1000) / 1e9      # GB/s
    return {
        "size_mb":size_mb,
        "total_rw_gb":access_Bytes/1e9,
        "median_ms":result["median_ms"],
        "bandwidth_gbs":eff_Bandwidth
    }
    


# =====================================================================
# 模块 4：计算实测 Roofline 拐点并自动生成 docs/hardware_baseline.md 报告
# =====================================================================
def compute_ridge_point_and_write_report(
    env_info: dict,
    gemm_results: list[dict],
    bw_result: dict,
    output_path: str,
) -> float:
    """
    需求描述：
    根据实测的多精度 GEMM 算力结果与显存带宽结果，计算本机实测 Roofline 拐点（FLOPs/Byte），
    并将完整的硬件基线 Markdown 报告写入 output_path 路径。

    计算与写盘规范：
    1. 优先从 gemm_results 中找出 precision 为 "bf16" 的实测算力作为峰值代表；
       若列表中没有 "bf16"，则取所有精度中的最高实测 tflops。
    2. 计算实测 Roofline 拐点 ridge_point（单位 FLOPs/Byte）：
       等于 (峰值算力 tflops * 1000.0) 除以 实测带宽 bandwidth_gbs。
    3. 自动确保 output_path 所在的父目录存在（如果 docs/ 目录不存在则自动创建）。
    4. 以 UTF-8 编码写入一份结构清晰的 Markdown 报告，内容必须包含：
       - 报告标题与第 7.2 节要求的所有环境签名信息（GPU 型号、显存、CUDA/PyTorch 版本、时间）；
       - 多精度 GEMM 算力实测对比表（FP32 / TF32 / BF16 的中位数耗时与 TFLOPS）；
       - 显存拷贝带宽实测数据（张量大小、中位数耗时、实测 GB/s）；
       - 本机实测 Roofline 拐点数值（FLOPs/Byte）及与 RTX A6000 理论拐点 (201.5 FLOPs/Byte) 的对比说明。
    5. 返回计算出的实测 ridge_point（float）。
    """
    # TODO 2.4: 请根据上方规范编写 Roofline 拐点计算与 Markdown 报告生成函数
    tflops = 0.0
    for res in gemm_results:
        if res["precision"] == "bf16":
            tflops = res["tflops"]
            break
        else:
            if res["tflops"] > tflops:
                tflops = res["tflops"]
    ridge_point = tflops / bw_result["bandwidth_gbs"] * 1e3
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = "# Hardware Benchmark Report\n\n"
    report += "## 1. Environment Signature\n\n"
    for key, value in env_info.items():
        report += f"- **{key}**: **{value}\n"
    report += "## 2. GEMM Results\n\n"
    for res in gemm_results:
        for key, value in res.items():
            report += f"- **{key}**: {value}\n"
    report += "## 3. Bandwidth Results\n\n"
    for key, value in bw_result.items():
        report += f"- **{key}**: {value}\n"
    report += "## 4. Roofline Results\n\n"
    report += "### 4.1 Theoretical Results\n\n"
    report += f"201.5 FLOPs/Byte\n\n"
    report += "### 4.2 Testing Results\n\n"
    report += f"{ridge_point} FLOPs/Byte"
    output_path.write_text(report, encoding="utf-8")
    return ridge_point






# =====================================================================
# 模块 5：自动化验收测试套件（同时支持 CPU 快速单测与 CUDA 真机测试）
# =====================================================================
def test_benchmark_fn_statistics_consistency():
    """测试 1：验证 timing.py 中 benchmark_fn 的统计量关系与合法性"""
    x = torch.randn(64, 64)
    stats = benchmark_fn(lambda: x @ x, warmup=2, rep=10, device="cpu")
    for k in ("mean_ms", "median_ms", "min_ms", "max_ms"):
        assert k in stats and stats[k] >= 0.0
    assert stats["min_ms"] <= stats["median_ms"] <= stats["max_ms"]


def test_hardware_baseline_pipeline_end_to_end(tmp_path):
    """测试 2：使用轻量级规模在当前设备验证完整摸底管线与 Markdown 报告生成"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = collect_environment_signature(device=device)
    assert env["device"] == device and "pytorch_version" in env

    # 用小矩阵 (512x512) 和小张量 (16MB) 快速验证全流程逻辑不报错
    gemm_fp32 = measure_gemm_tflops(n=512, precision="fp32", device=device, warmup=1, rep=3)
    gemm_bf16 = measure_gemm_tflops(n=512, precision="bf16", device=device, warmup=1, rep=3)
    bw = measure_memory_bandwidth_gbs(size_mb=16, device=device, warmup=1, rep=3)

    assert gemm_fp32["tflops"] > 0 and gemm_bf16["tflops"] > 0
    assert bw["bandwidth_gbs"] > 0

    report_file = tmp_path / "test_baseline.md"
    ridge = compute_ridge_point_and_write_report(
        env, [gemm_fp32, gemm_bf16], bw, output_path=str(report_file)
    )
    expected_ridge = (gemm_bf16["tflops"] * 1000.0) / bw["bandwidth_gbs"]
    assert abs(ridge - expected_ridge) < 1e-5
    assert report_file.exists() and len(report_file.read_text(encoding="utf-8")) > 100


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("============================================================")
    print(f"🔧 正在执行硬件基线摸底测试 (当前设备: {device.upper()})")
    print("============================================================")

    env = collect_environment_signature(device=device)
    print(f"环境信息: {env['gpu_name']} | VRAM: {env['vram_gb']} GB | PyTorch: {env['pytorch_version']}")

    # GPU 上跑大纲标准的 8192x8192 与 512MB；CPU 上自动降级为 1024x1024 与 64MB 防止等待过久
    matrix_n = 8192 if device == "cuda" else 1024
    bw_mb = 512 if device == "cuda" else 64
    precisions = ["fp32", "tf32", "bf16"] if device == "cuda" else ["fp32", "bf16"]

    gemm_results = []
    for p in precisions:
        res = measure_gemm_tflops(n=matrix_n, precision=p, device=device, warmup=5, rep=20)
        gemm_results.append(res)
        print(f"  [GEMM {p.upper():4s} | {matrix_n}x{matrix_n}] 中位数耗时: {res['median_ms']:8.3f} ms | 实测算力: {res['tflops']:7.2f} TFLOPS")

    bw_res = measure_memory_bandwidth_gbs(size_mb=bw_mb, device=device, warmup=5, rep=30)
    print(f"  [MEM  COPY | {bw_mb} MB] 中位数耗时: {bw_res['median_ms']:8.3f} ms | 实测带宽: {bw_res['bandwidth_gbs']:7.2f} GB/s")

    out_md = os.path.join(os.path.dirname(__file__), "../docs/hardware_baseline.md")
    ridge = compute_ridge_point_and_write_report(env, gemm_results, bw_res, output_path=out_md)
    print(f"\n📐 本机实测 Roofline 拐点: {ridge:.2f} FLOPs/Byte")
    print(f"📄 硬件基线报告已生成至: {os.path.abspath(out_md)}")