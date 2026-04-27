# MLX 后端 API

<cite>
**本文引用的文件**
- [vllm_metal/mlx_backend/gdn_cache.py](file://vllm_metal/mlx_backend/gdn_cache.py)
- [vllm_metal/mlx_backend/mla_cache.py](file://vllm_metal/mlx_backend/mla_cache.py)
- [vllm_metal/metal_kernel_backend/cache.py](file://vllm_metal/metal_kernel_backend/cache.py)
- [vllm_metal/metal_kernel_backend/turboquant.py](file://vllm_metal/metal_kernel_backend/turboquant.py)
- [vllm_metal/pytorch_backend/tensor_bridge.py](file://vllm_metal/pytorch_backend/tensor_bridge.py)
- [vllm_metal/config.py](file://vllm_metal/config.py)
- [vllm_metal/envs.py](file://vllm_metal/envs.py)
- [vllm_metal/platform.py](file://vllm_metal/platform.py)
- [vllm_metal/compat.py](file://vllm_metal/compat.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考虑](#性能考虑)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件为 vLLM Metal 插件中的 MLX 后端 API 文档，聚焦以下目标：
- 记录 MLX 张量操作、缓存管理接口与 GDN/MLA 缓存实现的函数签名、参数类型与返回值
- 说明 MLX 后端与 PyTorch 后端的 API 差异与统一接口设计
- 提供 MLX 特有的优化选项与性能调优指南
- 给出使用示例与错误处理方法

MLX 后端通过 MLX 张量与内核在 Apple Silicon 上实现高效的注意力与 KV 缓存管理，并通过 PyTorch 互操作桥接实现与 vLLM 的无缝集成。

## 项目结构
与 MLX 后端直接相关的模块与职责：
- 缓存与量化
  - GDN 线性注意力状态缓存：GDNPagedStateCache
  - MLA 分页注意力潜变量缓存：MLAPagedLatentCache
  - 传统 Metal 分页 KV 缓存：MetalPagedKVCache（支持 TurboQuant 压缩）
  - TurboQuant 量化与打包工具：turboquant.py
- 张量互操作
  - MLX ↔ PyTorch 桥接：tensor_bridge.py（设备选择、零拷贝转换、同步）
- 配置与环境
  - Metal 配置：config.py（内存、块大小、TurboQuant、多模态模式等）
  - 环境变量：envs.py（统一读取与校验）
- 平台与兼容
  - Metal 平台适配：platform.py（设备管理、调度策略、后端选择）
  - 兼容性补丁：compat.py（版本差异与 FP8 权重处理）

```mermaid
graph TB
subgraph "MLX 后端"
GDN["GDNPagedStateCache<br/>GDN 线性注意力状态缓存"]
MLA["MLAPagedLatentCache<br/>MLA 潜变量缓存"]
KV["MetalPagedKVCache<br/>Metal 分页 KV 缓存"]
TQ["TurboQuant 工具集<br/>量化/打包/解包"]
end
subgraph "互操作"
BR["tensor_bridge.py<br/>MLX↔PyTorch 桥接"]
end
subgraph "配置与平台"
CFG["config.py<br/>MetalConfig"]
ENV["envs.py<br/>环境变量"]
PLAT["platform.py<br/>Metal 平台适配"]
COMP["compat.py<br/>兼容性补丁"]
end
GDN --> KV
MLA --> KV
KV --> TQ
BR --> KV
BR --> GDN
BR --> MLA
CFG --> PLAT
ENV --> CFG
PLAT --> KV
PLAT --> GDN
PLAT --> MLA
COMP --> PLAT
```

**图表来源**
- [vllm_metal/mlx_backend/gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [vllm_metal/mlx_backend/mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [vllm_metal/pytorch_backend/tensor_bridge.py:1-185](file://vllm_metal/pytorch_backend/tensor_bridge.py#L1-L185)
- [vllm_metal/config.py:37-164](file://vllm_metal/config.py#L37-L164)
- [vllm_metal/envs.py:33-84](file://vllm_metal/envs.py#L33-L84)
- [vllm_metal/platform.py:22-566](file://vllm_metal/platform.py#L22-L566)
- [vllm_metal/compat.py:21-292](file://vllm_metal/compat.py#L21-L292)

**章节来源**
- [vllm_metal/mlx_backend/gdn_cache.py:1-59](file://vllm_metal/mlx_backend/gdn_cache.py#L1-L59)
- [vllm_metal/mlx_backend/mla_cache.py:1-42](file://vllm_metal/mlx_backend/mla_cache.py#L1-L42)
- [vllm_metal/metal_kernel_backend/cache.py:1-250](file://vllm_metal/metal_kernel_backend/cache.py#L1-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [vllm_metal/pytorch_backend/tensor_bridge.py:1-185](file://vllm_metal/pytorch_backend/tensor_bridge.py#L1-L185)
- [vllm_metal/config.py:1-164](file://vllm_metal/config.py#L1-L164)
- [vllm_metal/envs.py:1-84](file://vllm_metal/envs.py#L1-L84)
- [vllm_metal/platform.py:1-566](file://vllm_metal/platform.py#L1-L566)
- [vllm_metal/compat.py:1-292](file://vllm_metal/compat.py#L1-L292)

## 核心组件
本节对 MLX 后端的关键类与函数进行 API 级别说明，包括参数、返回值与行为约束。

- GDNPagedStateCache（GDN 线性注意力状态缓存）
  - 作用：为每层 GDN 线性注意力维护固定大小的请求级状态，包括卷积缓冲区与隐状态矩阵
  - 关键参数
    - num_layers: int — 层数
    - max_seqs: int — 最大并发请求
    - conv_kernel_dim: int — 卷积核维度
    - conv_dim: int — 卷积通道数
    - num_v_heads: int — V 向量头数
    - value_head_dim: int — V 向量头维度
    - key_head_dim: int — K 头维度
    - dtype: mx.Dtype ∈ {float16, bfloat16, float32} — 数据类型（默认 float16）
  - 关键属性
    - conv_states: list[mx.array] — 每层卷积缓冲区，形状 [max_seqs, conv_kernel_dim-1, conv_dim]
    - recurrent_states: list[mx.array] — 每层隐状态矩阵，形状 [max_seqs, num_v_heads, value_head_dim, key_head_dim]，dtype=float32
  - 行为
    - 构造时按层分配张量并调用 mx.eval 预分配
    - dtype 校验，不支持的类型抛出异常

- MLAPagedLatentCache（MLA 分页注意力潜变量缓存）
  - 作用：为每层 MLA 注意力维护分页的潜变量缓存，每个 token 的缓存条目为 [kv_norm || k_pe]
  - 关键参数
    - num_layers: int
    - latent_dim: int — 潜变量维度
    - num_blocks: int — 块数
    - block_size: int — 每块 token 数
    - dtype: mx.Dtype ∈ {float16, bfloat16, float32}
  - 关键属性
    - latent_caches: list[mx.array] — 每层缓存，形状 [num_blocks, block_size, latent_dim]
  - 行为
    - 构造时按层分配并 mx.eval 预分配

- MetalPagedKVCache（Metal 分页 KV 缓存）
  - 作用：为每层注意力维护分页的 K/V 缓存，支持异构层形状与 TurboQuant 压缩
  - 关键参数
    - num_layers: int
    - num_kv_heads: int
    - head_dim: int
    - num_blocks: int
    - block_size: int
    - dtype: mx.Dtype ∈ {float16, bfloat16, float32}
    - turboquant: bool — 是否启用 TurboQuant
    - k_quant: str | None — 键量化类型（当 turboquant=True 时必选）
    - v_quant: str | None — 值量化类型（当 turboquant=True 时默认 q3_0）
    - kv_heads_per_layer: list[int] | None — 每层 K 头数（可异构）
    - head_dim_per_layer: list[int] | None — 每层头维度（可异构）
    - sliding_window_per_layer: list[int] | None — 每层滑动窗口（可异构）
  - 关键属性
    - key_caches, value_caches: list[mx.array] — 每层 K/V 缓存
    - key_scale_caches, value_scale_caches, key_zero_caches: list[mx.array] — 量化相关缩放与零点（TurboQuant）
  - 行为
    - 校验 dtype 与 TurboQuant 参数（位宽、head_dim 对齐、FWHT 支持维度）
    - 异构层形状校验
    - 非 TurboQuant：直接分配 K/V；TurboQuant：分配打包后的 K/V 与缩放/零点，并记录压缩比与内存占用

- TurboQuant 工具集（turboquant.py）
  - 量化与打包
    - quantize(x, output_type) → (indices, scale, zero_point)
    - dequantize(indices, scale, zero_point, block_size) → x
    - pack_bits(values, bits) → packed
    - unpack_bits(packed, bits, orig_dim) → values
  - 值量化（FWHT + Lloyd-Max）
    - fwht(x, encode) → x
    - lm_quant(x, bits) → (indices, scale)
    - lm_de_quant(indices, scale, bits, block_size) → x
    - turbo_quant_encode_key / turbo_quant_encode_value / turbo_quant_decode_key / turbo_quant_decode_value
    - turbo_quant_encode / turbo_quant_decode
  - 常量与约束
    - BLOCK_SIZE=32
    - FWHT_SUPPORTED_HEAD_DIMS=(64,128,256,512)
    - QUANT_PARAMS / V_QUANT_PARAMS（键/值量化类型与位宽、有无符号、dtype、block_size）

- 张量桥接（tensor_bridge.py）
  - 设备与同步
    - get_torch_device() → torch.device
    - sync_mlx() / sync_torch()
  - 转换
    - torch_to_mlx(tensor) → mx.array
    - mlx_to_torch(array, device=None, already_contiguous=False) → torch.Tensor
  - MPS 安全阈值
    - _MPS_SAFE_SIZE_BYTES = 1GB
    - _is_safe_for_mps(array) → bool
  - dtype 映射
    - MLX_TO_TORCH_DTYPE / TORCH_TO_MLX_DTYPE

- 配置与环境（config.py / envs.py）
  - 环境变量（envs.py）
    - VLLM_METAL_MEMORY_FRACTION, VLLM_METAL_USE_MLX, VLLM_MLX_DEVICE, VLLM_METAL_BLOCK_SIZE, VLLM_METAL_DEBUG, VLLM_METAL_USE_PAGED_ATTENTION, VLLM_METAL_MULTIMODAL_MODE, VLLM_METAL_PREFIX_CACHE, VLLM_METAL_PREFIX_CACHE_FRACTION, VLLM_METAL_MODELSCOPE_CACHE
  - 配置对象（config.py）
    - MetalConfig：memory_fraction, use_mlx, mlx_device, block_size, debug, use_paged_attention, multimodal_mode, turboquant, k_quant, v_quant
    - from_env() / get_config() / reset_config()

- 平台适配（platform.py）
  - 设备管理：set_device / current_device / synchronize
  - 配置更新：check_and_update_config（应用 TurboQuant、禁用不支持特性、块大小对齐）
  - 后端选择：get_attn_backend_cls（MLA 由插件处理，稀疏注意力不支持）
  - 兼容性：verify_quantization（透传）、is_pin_memory_available（禁用）

- 兼容性补丁（compat.py）
  - Qwen3.5/Qwen3.6 FP8 权重反量化与 sanitize 补丁
  - RoPE 验证兼容（transformers 版本差异）

**章节来源**
- [vllm_metal/mlx_backend/gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)
- [vllm_metal/mlx_backend/mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:58-82](file://vllm_metal/metal_kernel_backend/turboquant.py#L58-L82)
- [vllm_metal/pytorch_backend/tensor_bridge.py:40-185](file://vllm_metal/pytorch_backend/tensor_bridge.py#L40-L185)
- [vllm_metal/config.py:37-164](file://vllm_metal/config.py#L37-L164)
- [vllm_metal/envs.py:33-84](file://vllm_metal/envs.py#L33-L84)
- [vllm_metal/platform.py:22-566](file://vllm_metal/platform.py#L22-L566)
- [vllm_metal/compat.py:21-292](file://vllm_metal/compat.py#L21-L292)

## 架构总览
MLX 后端在 vLLM Metal 插件中的位置与交互如下：

```mermaid
sequenceDiagram
participant VLLM as "vLLM 核心"
participant PLAT as "MetalPlatform"
participant CFG as "MetalConfig"
participant KV as "MetalPagedKVCache"
participant GDN as "GDNPagedStateCache"
participant MLA as "MLAPagedLatentCache"
participant BR as "tensor_bridge"
participant MX as "MLX 张量"
participant PT as "PyTorch 张量"
VLLM->>PLAT : 初始化并检查/更新配置
PLAT->>CFG : 读取环境变量并校验
PLAT->>KV : 构建分页 KV 缓存可选 TurboQuant
PLAT->>GDN : 构建 GDN 状态缓存
PLAT->>MLA : 构建 MLA 潜变量缓存
VLLM->>BR : 需要与 PyTorch 互操作时
BR->>MX : mlx_to_torch / torch_to_mlx
BR->>PT : 设备选择与同步
KV-->>VLLM : 返回缓存视图/张量
GDN-->>VLLM : 返回状态张量
MLA-->>VLLM : 返回潜变量缓存
```

**图表来源**
- [vllm_metal/platform.py:201-324](file://vllm_metal/platform.py#L201-L324)
- [vllm_metal/config.py:112-164](file://vllm_metal/config.py#L112-L164)
- [vllm_metal/metal_kernel_backend/cache.py:43-250](file://vllm_metal/metal_kernel_backend/cache.py#L43-L250)
- [vllm_metal/mlx_backend/gdn_cache.py:24-59](file://vllm_metal/mlx_backend/gdn_cache.py#L24-L59)
- [vllm_metal/mlx_backend/mla_cache.py:19-42](file://vllm_metal/mlx_backend/mla_cache.py#L19-L42)
- [vllm_metal/pytorch_backend/tensor_bridge.py:78-185](file://vllm_metal/pytorch_backend/tensor_bridge.py#L78-L185)

## 详细组件分析

### GDNPagedStateCache（GDN 线性注意力状态缓存）
- 类型与用途
  - 类：GDNPagedStateCache
  - 用途：为每层 GDN 线性注意力维护 per-request 的固定大小状态，包括卷积缓冲区与隐状态矩阵
- 关键方法与属性
  - 构造函数：接收 num_layers、max_seqs、conv_kernel_dim、conv_dim、num_v_heads、value_head_dim、key_head_dim、dtype
  - 属性：conv_states（每层 [max_seqs, conv_kernel_dim-1, conv_dim]）、recurrent_states（每层 [max_seqs, num_v_heads, value_head_dim, key_head_dim]，dtype=float32）
- 错误处理
  - dtype 校验：仅允许 float16、bfloat16、float32
- 性能与内存
  - recurrent_states 使用 float32 以避免累积溢出
  - 构造时调用 mx.eval 预分配，避免首次使用时的延迟

```mermaid
classDiagram
class GDNPagedStateCache {
+int num_layers
+int max_seqs
+int conv_kernel_dim
+int conv_dim
+int num_v_heads
+int value_head_dim
+int key_head_dim
+Dtype dtype
+mx.array[] conv_states
+mx.array[] recurrent_states
}
```

**图表来源**
- [vllm_metal/mlx_backend/gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

**章节来源**
- [vllm_metal/mlx_backend/gdn_cache.py:21-59](file://vllm_metal/mlx_backend/gdn_cache.py#L21-L59)

### MLAPagedLatentCache（MLA 潜变量缓存）
- 类型与用途
  - 类：MLAPagedLatentCache
  - 用途：为每层 MLA 注意力维护分页的潜变量缓存，每个 token 的条目为 [kv_norm || k_pe]
- 关键方法与属性
  - 构造函数：接收 num_layers、latent_dim、num_blocks、block_size、dtype
  - 属性：latent_caches（每层 [num_blocks, block_size, latent_dim]）
- 错误处理
  - dtype 校验：仅允许 float16、bfloat16、float32
- 性能与内存
  - 构造时调用 mx.eval 预分配

```mermaid
classDiagram
class MLAPagedLatentCache {
+int num_layers
+int latent_dim
+int num_blocks
+int block_size
+Dtype dtype
+mx.array[] latent_caches
}
```

**图表来源**
- [vllm_metal/mlx_backend/mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)

**章节来源**
- [vllm_metal/mlx_backend/mla_cache.py:7-42](file://vllm_metal/mlx_backend/mla_cache.py#L7-L42)

### MetalPagedKVCache（Metal 分页 KV 缓存）
- 类型与用途
  - 类：MetalPagedKVCache
  - 用途：为每层注意力维护分页的 K/V 缓存，支持异构层形状与 TurboQuant 压缩
- 关键方法与属性
  - 构造函数：接收 num_layers、num_kv_heads、head_dim、num_blocks、block_size、dtype、turboquant、k_quant、v_quant、kv_heads_per_layer、head_dim_per_layer、sliding_window_per_layer
  - 属性：key_caches、value_caches、key_scale_caches、value_scale_caches、key_zero_caches（TurboQuant）
- 错误处理
  - dtype 校验
  - TurboQuant 参数校验：k_quant/v_quant 可用集合、head_dim 可整除 32、FWHT 支持维度
  - 异构层形状长度校验
- 性能与内存
  - 非 TurboQuant：直接分配 K/V，记录总内存占用
  - TurboQuant：分配打包后的 K/V 与缩放/零点，记录压缩比与内存占用

```mermaid
classDiagram
class MetalPagedKVCache {
+int num_layers
+int num_kv_heads
+int head_dim
+int num_blocks
+int block_size
+Dtype dtype
+bool turboquant
+str k_quant
+str v_quant
+int[] kv_heads_per_layer
+int[] head_dim_per_layer
+int[] sliding_window_per_layer
+mx.array[] key_caches
+mx.array[] value_caches
+mx.array[] key_scale_caches
+mx.array[] value_scale_caches
+mx.array[] key_zero_caches
}
```

**图表来源**
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)

**章节来源**
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)

### TurboQuant 量化与打包
- 功能概览
  - 键量化：quantize/dequantize（支持对称/非对称、位宽、打包）
  - 值量化：fwht + Lloyd-Max（支持 3bit 快速查找表与动态迭代）
  - 位打包/解包：pack_bits/unpack_bits（2/3/4/5bit）
  - 编码/解码：turbo_quant_encode / turbo_quant_decode（组合键/值）
- 关键参数与约束
  - BLOCK_SIZE=32
  - FWHT 支持维度：(64,128,256,512)
  - head_dim 必须可被 32 整除（TurboQuant）
- 性能与内存
  - 通过打包与低位宽显著降低 KV 缓存内存占用

```mermaid
flowchart TD
Start(["开始"]) --> CheckKV["校验 k_quant/v_quant 与 head_dim 对齐"]
CheckKV --> TurboQuant{"启用 TurboQuant?"}
TurboQuant --> |是| EncodeKV["键量化: quantize<br/>值量化: fwht + lm_quant"]
TurboQuant --> |否| DirectKV["直接 K/V 存储"]
EncodeKV --> Pack["子 8-bit 打包 pack_bits"]
Pack --> Store["分配打包后的 K/V 与缩放/零点"]
DirectKV --> Store
Store --> End(["结束"])
```

**图表来源**
- [vllm_metal/metal_kernel_backend/turboquant.py:58-82](file://vllm_metal/metal_kernel_backend/turboquant.py#L58-L82)
- [vllm_metal/metal_kernel_backend/turboquant.py:368-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L368-L558)
- [vllm_metal/metal_kernel_backend/cache.py:69-98](file://vllm_metal/metal_kernel_backend/cache.py#L69-L98)

**章节来源**
- [vllm_metal/metal_kernel_backend/turboquant.py:58-82](file://vllm_metal/metal_kernel_backend/turboquant.py#L58-L82)
- [vllm_metal/metal_kernel_backend/turboquant.py:368-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L368-L558)
- [vllm_metal/metal_kernel_backend/cache.py:69-98](file://vllm_metal/metal_kernel_backend/cache.py#L69-L98)

### 张量桥接（MLX ↔ PyTorch）
- 设备与同步
  - get_torch_device()：自动选择 MPS 或 CPU
  - sync_mlx() / sync_torch()：确保 GPU 操作完成，避免数据竞争
- 转换
  - torch_to_mlx(tensor)：零拷贝（通过 numpy 中转，bfloat16 特殊处理）
  - mlx_to_torch(array, device=None, already_contiguous=False)：零拷贝（memoryview），大张量自动降级到 CPU 避免 MPS 4GB 限制
- MPS 安全阈值
  - _MPS_SAFE_SIZE_BYTES = 1GB
  - _is_safe_for_mps(array)：判断是否可安全传入 MPS

```mermaid
sequenceDiagram
participant PT as "PyTorch 张量"
participant BR as "tensor_bridge"
participant MX as "MLX 张量"
participant MPS as "MPS 设备"
PT->>BR : torch_to_mlx(tensor)
BR->>BR : CPU 移动/detach
BR->>MX : 创建 MLX 数组bfloat16 特殊路径
MX-->>BR : 返回 MLX 数组
BR->>BR : mlx_to_torch(array, device)
BR->>BR : 判断 dtype 映射
BR->>BR : 已连续? 否则 mx.contiguous
BR->>BR : mx.eval 同步
BR->>MPS : 若设备为 mps 且安全则转移
BR-->>PT : 返回 PyTorch 张量
```

**图表来源**
- [vllm_metal/pytorch_backend/tensor_bridge.py:78-185](file://vllm_metal/pytorch_backend/tensor_bridge.py#L78-L185)

**章节来源**
- [vllm_metal/pytorch_backend/tensor_bridge.py:40-185](file://vllm_metal/pytorch_backend/tensor_bridge.py#L40-L185)

### 配置与平台适配
- 配置（MetalConfig）
  - 支持内存分数、块大小、TurboQuant、多模态模式、设备选择等
  - 校验：块大小正数、内存分数范围、TurboQuant 依赖关系
- 环境变量（envs）
  - 统一读取与延迟求值，避免值陈旧
- 平台（MetalPlatform）
  - 设备管理：设置/同步/当前设备
  - 配置更新：应用 TurboQuant、禁用不支持特性、块大小对齐
  - 后端选择：MLA 由插件处理，稀疏注意力不支持

```mermaid
flowchart TD
A["读取环境变量"] --> B["构造 MetalConfig"]
B --> C{"TurboQuant 启用?"}
C --> |是| D["校验 k_quant/v_quant 与 head_dim 对齐"]
C --> |否| E["跳过量化校验"]
D --> F["check_and_update_config()"]
E --> F
F --> G["设置 worker/executor/禁用特性"]
G --> H["更新块大小/对齐策略"]
```

**图表来源**
- [vllm_metal/envs.py:33-84](file://vllm_metal/envs.py#L33-L84)
- [vllm_metal/config.py:112-164](file://vllm_metal/config.py#L112-L164)
- [vllm_metal/platform.py:201-324](file://vllm_metal/platform.py#L201-L324)

**章节来源**
- [vllm_metal/config.py:37-164](file://vllm_metal/config.py#L37-L164)
- [vllm_metal/envs.py:33-84](file://vllm_metal/envs.py#L33-L84)
- [vllm_metal/platform.py:201-324](file://vllm_metal/platform.py#L201-L324)

## 依赖分析
- 组件耦合
  - MetalPagedKVCache 依赖 turboquant.py 的量化与打包工具
  - tensor_bridge.py 依赖 mlx.core 与 torch，用于零拷贝转换与同步
  - platform.py 依赖 config.py 与 envs.py，统一平台行为
  - compat.py 为特定模型（Qwen3.5/Qwen3.6）提供权重反量化与 sanitize 补丁
- 外部依赖
  - mlx.core：张量与设备管理
  - torch（可选）：MPS 设备与同步
  - psutil：内存信息

```mermaid
graph TB
KV["MetalPagedKVCache"] --> TQ["turboquant.py"]
KV --> MX["mlx.core"]
GDN["GDNPagedStateCache"] --> MX
MLA["MLAPagedLatentCache"] --> MX
BR["tensor_bridge.py"] --> MX
BR --> PT["torch"]
PLAT["platform.py"] --> CFG["config.py"]
PLAT --> ENV["envs.py"]
COMP["compat.py"] --> PLAT
```

**图表来源**
- [vllm_metal/metal_kernel_backend/cache.py:19-28](file://vllm_metal/metal_kernel_backend/cache.py#L19-L28)
- [vllm_metal/pytorch_backend/tensor_bridge.py:10-11](file://vllm_metal/pytorch_backend/tensor_bridge.py#L10-L11)
- [vllm_metal/platform.py:13-17](file://vllm_metal/platform.py#L13-L17)
- [vllm_metal/compat.py:229-236](file://vllm_metal/compat.py#L229-L236)

**章节来源**
- [vllm_metal/metal_kernel_backend/cache.py:19-28](file://vllm_metal/metal_kernel_backend/cache.py#L19-L28)
- [vllm_metal/pytorch_backend/tensor_bridge.py:10-11](file://vllm_metal/pytorch_backend/tensor_bridge.py#L10-L11)
- [vllm_metal/platform.py:13-17](file://vllm_metal/platform.py#L13-L17)
- [vllm_metal/compat.py:229-236](file://vllm_metal/compat.py#L229-L236)

## 性能考虑
- 设备与内存
  - 使用 MLX 默认设备（GPU/CPU）以获得最佳统一内存性能
  - 合理设置 VLLM_METAL_MEMORY_FRACTION，避免内存不足导致的调度失败
- TurboQuant
  - 启用时显著降低 KV 缓存内存占用，但需满足 head_dim 可整除 32 与 FWHT 支持维度
  - 值量化使用 Lloyd-Max（3bit 快速表，其他位宽动态迭代）
- 块大小与对齐
  - 块大小必须为 8/16/32（Metal 内核支持）；平台会自动对齐以满足 vLLM 验证要求
- MPS 安全阈值
  - 大张量避免传入 MPS，防止 4GB 限制崩溃；桥接会自动降级到 CPU
- 同步与零拷贝
  - 转换前调用 sync_mlx() 确保 GPU 操作完成
  - 优先使用 memoryview 实现零拷贝，减少 CPU-GPU 数据搬运

[本节为通用性能建议，不直接分析具体文件]

## 故障排查指南
- dtype 不支持
  - 现象：转换或缓存构造时报错
  - 排查：确认 dtype 在允许集合内（float16/bfloat16/float32）
  - 参考
    - [vllm_metal/mlx_backend/gdn_cache.py:36-37](file://vllm_metal/mlx_backend/gdn_cache.py#L36-L37)
    - [vllm_metal/mlx_backend/mla_cache.py:27-28](file://vllm_metal/mlx_backend/mla_cache.py#L27-L28)
    - [vllm_metal/metal_kernel_backend/cache.py:135-136](file://vllm_metal/metal_kernel_backend/cache.py#L135-L136)
- TurboQuant 参数错误
  - 现象：报错提示 k_quant/v_quant 不可用或 head_dim 不满足要求
  - 排查：检查 QUANT_PARAMS/V_QUANT_PARAMS 与 head_dim 对齐
  - 参考
    - [vllm_metal/metal_kernel_backend/cache.py:69-98](file://vllm_metal/metal_kernel_backend/cache.py#L69-L98)
    - [vllm_metal/metal_kernel_backend/turboquant.py:58-82](file://vllm_metal/metal_kernel_backend/turboquant.py#L58-L82)
- MPS 4GB 限制
  - 现象：大张量转换到 MPS 失败或崩溃
  - 排查：确认张量大小小于 1GB，或改为 CPU 设备
  - 参考
    - [vllm_metal/pytorch_backend/tensor_bridge.py:15-19](file://vllm_metal/pytorch_backend/tensor_bridge.py#L15-L19)
    - [vllm_metal/pytorch_backend/tensor_bridge.py:146-159](file://vllm_metal/pytorch_backend/tensor_bridge.py#L146-L159)
- 设备设置错误
  - 现象：设置设备失败或设备不匹配
  - 排查：确认 MLX 设备类型（gpu/cpu）与环境变量一致
  - 参考
    - [vllm_metal/platform.py:149-156](file://vllm_metal/platform.py#L149-L156)
    - [vllm_metal/envs.py:42-43](file://vllm_metal/envs.py#L42-L43)
- 模型兼容性
  - 现象：特定模型（如 Qwen3.5/Qwen3.6）加载失败
  - 排查：应用 compat 补丁，确保 FP8 权重正确反量化
  - 参考
    - [vllm_metal/compat.py:212-292](file://vllm_metal/compat.py#L212-L292)

**章节来源**
- [vllm_metal/mlx_backend/gdn_cache.py:36-37](file://vllm_metal/mlx_backend/gdn_cache.py#L36-L37)
- [vllm_metal/mlx_backend/mla_cache.py:27-28](file://vllm_metal/mlx_backend/mla_cache.py#L27-L28)
- [vllm_metal/metal_kernel_backend/cache.py:69-98](file://vllm_metal/metal_kernel_backend/cache.py#L69-L98)
- [vllm_metal/metal_kernel_backend/turboquant.py:58-82](file://vllm_metal/metal_kernel_backend/turboquant.py#L58-L82)
- [vllm_metal/pytorch_backend/tensor_bridge.py:15-19](file://vllm_metal/pytorch_backend/tensor_bridge.py#L15-L19)
- [vllm_metal/pytorch_backend/tensor_bridge.py:146-159](file://vllm_metal/pytorch_backend/tensor_bridge.py#L146-L159)
- [vllm_metal/platform.py:149-156](file://vllm_metal/platform.py#L149-L156)
- [vllm_metal/envs.py:42-43](file://vllm_metal/envs.py#L42-L43)
- [vllm_metal/compat.py:212-292](file://vllm_metal/compat.py#L212-L292)

## 结论
MLX 后端通过专用缓存类与 TurboQuant 量化工具，在 Apple Silicon 上实现了高效的注意力与 KV 缓存管理，并通过张量桥接与平台适配，与 vLLM 保持一致的接口与行为。合理配置内存、块大小与 TurboQuant 参数，可显著提升性能与内存效率；同时注意 dtype 与 MPS 安全阈值等限制，确保稳定性。

[本节为总结性内容，不直接分析具体文件]

## 附录
- 使用示例（步骤说明）
  - 启用 MLX 后端与 TurboQuant
    - 设置环境变量：VLLM_METAL_USE_MLX=1、VLLM_MLX_DEVICE=gpu、VLLM_METAL_USE_PAGED_ATTENTION=1
    - 在模型配置中启用 additional_config：{"turboquant": true, "k_quant": "q4_0", "v_quant": "q3_0"}
    - 参考
      - [vllm_metal/envs.py:40-52](file://vllm_metal/envs.py#L40-L52)
      - [vllm_metal/platform.py:212-223](file://vllm_metal/platform.py#L212-L223)
  - 构建缓存
    - 创建 MetalPagedKVCache（可选 turboquant）与 GDNPagedStateCache/MLAPagedLatentCache
    - 参考
      - [vllm_metal/metal_kernel_backend/cache.py:43-134](file://vllm_metal/metal_kernel_backend/cache.py#L43-L134)
      - [vllm_metal/mlx_backend/gdn_cache.py:24-59](file://vllm_metal/mlx_backend/gdn_cache.py#L24-L59)
      - [vllm_metal/mlx_backend/mla_cache.py:19-42](file://vllm_metal/mlx_backend/mla_cache.py#L19-L42)
  - 张量互操作
    - 使用 torch_to_mlx/mlx_to_torch 进行转换，必要时调用 sync_mlx/sync_torch
    - 参考
      - [vllm_metal/pytorch_backend/tensor_bridge.py:78-185](file://vllm_metal/pytorch_backend/tensor_bridge.py#L78-L185)
- 错误处理清单
  - dtype 不支持：检查 float16/bfloat16/float32
  - TurboQuant 参数：检查 k_quant/v_quant 与 head_dim 对齐
  - MPS 限制：大张量自动降级到 CPU
  - 设备设置：确认 MLX 设备类型与环境变量一致
  - 模型兼容：应用 compat 补丁处理 FP8 权重

[本节为补充说明，不直接分析具体文件]