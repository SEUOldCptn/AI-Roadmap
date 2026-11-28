import statistics
import time
import torch


def benchmark_fn(
    fn,
    warmup: int = 10,
    rep: int = 50,
    device: str = "cpu",
) -> dict[str, float]:
    """
    需求描述：
    对传入的无参可调用函数 fn 执行带预热的多次重复测量，分别兼容 CPU 与 CUDA 设备，
    返回每次迭代耗时的统计摘要（单位均为毫秒 ms）。

    执行流程规范：
    1. 参数合法性检查：确保 warmup 大于等于 0，且 rep 大于等于 1。
    2. 识别设备类型：判断传入的 device（可能是字符串如 "cuda"/"cuda:0"/"cpu"，也可能是 torch.device 对象）
       是否为 CUDA 设备。
    3. 预热阶段（Warmup）：
       - 连续调用 fn() 共 warmup 次，不记录耗时；
       - 如果是 CUDA 设备，预热结束后必须执行一次显式的设备同步，确保所有预热核函数全部彻底执行完毕。
    4. 正式逐次测量阶段（收集 rep 个独立的单次毫秒耗时放入列表 latencies_ms）：
       - 若为 CUDA 设备：
         * 在每一次迭代中，使用一对启用了计时功能的 CUDA Event（起点事件与终点事件）；
         * 在执行 fn() 前后分别打点记录，并对终点事件（或全局设备）执行同步等待；
         * 计算起点到终点的耗时（毫秒），追加到 latencies_ms 列表中。
       - 若为 CPU 设备：
         * 在每一次迭代中，使用高精度单调时钟 perf_counter 记录执行 fn() 前后的时间差，
           换算为毫秒后追加到 latencies_ms 列表中。
    5. 统计汇总并返回包含以下 4 个固定键名（值均为 float，单位毫秒 ms）的字典：
       - "mean_ms"   : 所有 rep 次测量的算术平均值
       - "median_ms" : 所有 rep 次测量的中位数（抗异常毛刺能力最强，推荐作为基准报告核心指标！）
       - "min_ms"    : 最快一次耗时
       - "max_ms"    : 最慢一次耗时
    """
    # TODO 1: 请根据上方纯文字需求规范，独立编写 benchmark_fn 完整实现
    assert warmup >=0 and rep>=1, "input parameter invalid!"
    dev = torch.device(device)
    # Warm Up
    for _ in range(warmup):
        fn()
        if dev == "cuda":
            torch.cuda.synchronize()
    latencies_ms = []
    if dev.type == "cuda":
        for _ in range(rep):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            latencies_ms.append(start.elapsed_time(end))
    else:
        for _ in range(rep):
            start = time.perf_counter()
            fn()
            end = time.perf_counter()
            latencies_ms.append((end-start)*1000)
    return {
        "mean_ms":statistics.mean(latencies_ms),
        "median_ms":statistics.median(latencies_ms),
        "min_ms":min(latencies_ms),
        "max_ms":max(latencies_ms)
    }


