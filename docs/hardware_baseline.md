# Hardware Benchmark Report

## 1. Environment Signature

- **timestamp**: **2026-11-26T01:03:42+08:00
- **os**: **{'system': 'Windows', 'version': '10.0.22631'}
- **python_version**: **3.12.16
- **pytorch_version**: **2.14.1+cu126
- **device**: **cuda
- **gpu_name**: **NVIDIA GeForce RTX 4070 SUPER
- **vram_gb**: **11.99
- **compute_cap**: **8.9
- **cuda_version**: **12.6
## 2. GEMM Results

- **precision**: fp32
- **matrix_n**: 8192
- **median_ms**: 75.65771102905273
- **tflops**: 14.532710715419146
- **precision**: tf32
- **matrix_n**: 8192
- **median_ms**: 33.913856506347656
- **tflops**: 32.42071946521931
- **precision**: bf16
- **matrix_n**: 8192
- **median_ms**: 16.928607940673828
- **tflops**: 64.94991387533042
## 3. Bandwidth Results

- **size_mb**: 512
- **total_rw_gb**: 1.073741824
- **median_ms**: 2.6090400218963623
- **bandwidth_gbs**: 411.54670491392403
## 4. Roofline Results

### 4.1 Theoretical Results

201.5 FLOPs/Byte

### 4.2 Testing Results

157.81905941614778 FLOPs/Byte