# Metal 内核 API

<cite>
**本文引用的文件**
- [metal/README.md](file://vllm_metal/metal/README.md)
- [metal/kernels_v2/pagedattention.metal](file://vllm_metal/metal/kernels_v2/pagedattention.metal)
- [metal/kernels_v2/gdn_linear_attention.metal](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal)
- [metal/kernels_v2/turboquant.metal](file://vllm_metal/metal/kernels_v2/turboquant.metal)
- [metal/kernels_v2/utils.metal](file://vllm_metal/metal/kernels_v2/utils.metal)
- [metal/paged_ops.cpp](file://vllm_metal/metal/paged_ops.cpp)
- [metal/__init__.py](file://vllm_metal/metal/__init__.py)
- [metal_kernel_backend/attention_sdpa.py](file://vllm_metal/metal_kernel_backend/attention_sdpa.py)
- [metal_kernel_backend/attention_linear.py](file://vllm_metal/metal_kernel_backend/attention_linear.py)
- [metal_kernel_backend/turboquant.py](file://vllm_metal/metal_kernel_backend/turboquant.py)
- [metal_kernel_backend/paged_attention.py](file://vllm_metal/metal_kernel_backend/paged_attention.py)
- [metal_kernel_backend/cache.py](file://vllm_metal/metal_kernel_backend/cache.py)
- [metal_kernel_backend/packed_prefill_compat.py](file://vllm_metal/metal_kernel_backend/packed_prefill_compat.py)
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
本文件为 vLLM Metal 内核后端的详细 API 文档，聚焦注意力计算内核接口，包括：
- 线性注意力（Gated DeltaNet，GDN）
- 标准缩放点积注意力（SDPA，MHA/GQA/MQA）
- 分页注意力（Paged Attention，v1/v2）
- TurboQuant 压缩（K/V 量化与解压）

文档覆盖函数签名、参数说明、输入输出格式、内存布局、性能特性、调用示例与最佳实践，并解释编译选项、优化参数与调试方法。

## 项目结构
Metal 内核与后端由以下层次组成：
- Metal 内核源码：kernels_v1 与 kernels_v2，包含 pagedattention、gdn_linear_attention、turboquant、utils、float8 等
- C++ nanobind 桥接：paged_ops.cpp，封装 Metal 调用、库初始化与参数绑定
- Python 后端：attention_sdpa.py、attention_linear.py、turboquant.py、cache.py、paged_attention.py 等，提供高层 API 与调度
- Metal 初始化与统一接口：metal/__init__.py，负责 JIT 编译与模块加载

```mermaid
graph TB
subgraph "Python 后端"
A["attention_sdpa.py"]
B["attention_linear.py"]
C["turboquant.py"]
D["cache.py"]
E["paged_attention.py"]
F["packed_prefill_compat.py"]
end
subgraph "C++ 桥接"
G["paged_ops.cpp"]
end
subgraph "Metal 内核"
H["pagedattention.metal"]
I["gdn_linear_attention.metal"]
J["turboquant.metal"]
K["utils.metal"]
L["float8.metal"]
end
A --> G
B --> G
C --> G
D --> G
E --> A
E --> B
G --> H
G --> I
G --> J
H --> K
H --> L
J --> K
```

**图表来源**
- [metal/paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [metal/kernels_v2/pagedattention.metal:752-800](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L752-L800)
- [metal/kernels_v2/gdn_linear_attention.metal:1-125](file://vllm_metal/metal/kernels_v2/gdn_linear_attention.metal#L1-L125)
- [metal/kernels_v2/turboquant.metal:1-366](file://vllm_metal/metal/kernels_v2/turboquant.metal#L1-L366)
- [metal/kernels_v2/utils.metal:1-260](file://vllm_metal/metal/kernels_v2/utils.metal#L1-L260)

**章节来源**
- [metal/README.md:1-26](file://vllm_metal/metal/README.md#L1-L26)

## 核心组件
- 分页注意力内核（v2 在线 softmax）：支持变长序列、滑动窗口、软截断、TurboQuant
- 线性注意力内核（GDN）：批内并行的递归更新，使用页式状态池
- TurboQuant：K（有符号/无符号）与 V（Lloyd-Max+FHT）压缩，配套 Python 编解码
- C++ 桥接：初始化库、参数绑定、线程组调度、生命周期管理
- Python 后端：SDPA/GDN 调度、RoPE、块表转换、缓存写入与读取

**章节来源**
- [metal/paged_ops.cpp:321-461](file://vllm_metal/metal/paged_ops.cpp#L321-L461)
- [metal_kernel_backend/attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)
- [metal_kernel_backend/attention_linear.py:25-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L25-L223)
- [metal_kernel_backend/turboquant.py:368-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L368-L558)

## 架构总览
Metal 内核通过 MLX 命令编码器直接调度，Python 后端负责张量准备、缓存管理与内核选择；C++ 桥接负责 Metal 库初始化、内核编译与参数绑定；内核实现注意力计算与 KV 缓存读写。

```mermaid
sequenceDiagram
participant Py as "Python 后端"
participant Bridge as "C++ 桥接(paged_ops.cpp)"
participant MLX as "MLX 命令编码器"
participant Metal as "Metal 内核"
Py->>Py : 准备 Q/K/V、块表、cu_seqlens
Py->>Bridge : 调用 paged_attention_primitive(...)
Bridge->>MLX : get_library/get_kernel
MLX-->>Bridge : 返回内核句柄
Bridge->>MLX : set_input/output + set_bytes
MLX->>Metal : dispatch_threadgroups(...)
Metal-->>MLX : 写入输出张量
MLX-->>Bridge : 命令完成
Bridge-->>Py : 返回结果
```

**图表来源**
- [metal/paged_ops.cpp:666-728](file://vllm_metal/metal/paged_ops.cpp#L666-L728)
- [metal/__init__.py:189-232](file://vllm_metal/metal/__init__.py#L189-L232)

## 详细组件分析

### 分页注意力（Paged Attention，v2 在线 softmax）
- 功能：统一前推与解码的变长注意力，支持滑动窗口、软截断、TurboQuant
- 内核入口：paged_attention_v2_online / paged_attention_primitive
- 关键参数
  - 输入张量：query、key_cache、value_cache、block_tables、seq_lens、cu_seqlens_q
  - 标量：num_kv_heads、scale、softcap、block_size、max_seq_len、sliding_window
  - TurboQuant 可选：key_scale_cache、value_scale_cache、key_zero_cache、v_centroids、use_turboquant、k_bits、v_bits
- 内存布局
  - cache 布局：[num_blocks, block_size, num_kv_heads, head_size]
  - query 布局：[total_q_tokens, num_q_heads, head_size]
  - 输出布局：[total_q_tokens, num_q_heads, head_size]
- 性能特性
  - 线程组大小：NUM_THREADS=256，NUM_SIMD_LANES=32
  - 分区大小：VLLM_METAL_PARTITION_SIZE（由常量控制）
  - TurboQuant 增加每 warp 的 FWHT 缓冲
- 调用示例（Python）
  - 通过 sdpa_forward 或直接调用 ops.paged_attention_primitive 完成
- 最佳实践
  - 使用 MLX lazy 模式，避免不必要的同步
  - TurboQuant 时确保 head_dim 可被 32 整除，且 head_dim 在支持集合内

```mermaid
sequenceDiagram
participant Py as "Python : sdpa_forward"
participant Cache as "MetalPagedKVCache"
participant Bridge as "ops.paged_attention_primitive"
participant Kernel as "paged_attention_v2_online"
Py->>Py : 准备 Q/K/V，pad 到 cache head_dim
Py->>Cache : 写入/更新 KV 缓存可选 TurboQuant
Py->>Bridge : 传入 query, caches, block_tables, seq_lens, cu_seqlens_q
Bridge->>Kernel : 绑定参数并调度
Kernel-->>Bridge : 输出注意力结果
Bridge-->>Py : 返回输出并裁剪 padding
```

**图表来源**
- [metal_kernel_backend/attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)
- [metal/paged_ops.cpp:321-461](file://vllm_metal/metal/paged_ops.cpp#L321-L461)

**章节来源**
- [metal/paged_ops.cpp:321-461](file://vllm_metal/metal/paged_ops.cpp#L321-L461)
- [metal_kernel_backend/attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)
- [metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)

### 线性注意力（Gated DeltaNet，GDN）
- 功能：批内并行的递归更新，使用页式状态池
- 内核入口：gdn_linear_attention
- 关键参数
  - 输入：q、k、v、g、beta、state_pool、cu_seqlens、slot_mapping、y
  - 形状：q/k/v/y 分别为 [total_tokens, Hk/Dk]、[total_tokens, Hk/Dk]、[total_tokens, Hv/Dv]、[total_tokens, Hv/Dv]
  - 标量：Hk、Hv、Dk、Dv
- 内存布局
  - state_pool：[max_seqs, Hv, Dv, Dk]，按 slot_mapping 映射到请求
- 性能特性
  - 每请求递归，但批内并行；Dk 支持 up to 256（内部使用 state[8] 与 32 线程）
- 调用示例（Python）
  - 通过 GDNPagedAttentionWrapper 调用，内部准备 Q/K/V、g、beta，并调用 ops.gdn_linear_attention
- 最佳实践
  - 使用 float32 进行递归状态累积，避免 float16 溢出
  - 稳定的 slot_mapping 保证状态池访问一致性

```mermaid
sequenceDiagram
participant Py as "Python : GDNPagedAttentionWrapper"
participant State as "GDNPagedStateCache"
participant Bridge as "ops.gdn_linear_attention"
participant Kernel as "gdn_linear_attention"
Py->>Py : 计算 in_proj_qkvz/ba，Conv1d，RMSNorm
Py->>State : 读取/更新 conv_states 与 recurrent_pool
Py->>Bridge : 传入 q_flat, k_flat, v_flat, g, beta, cu_seqlens, slot_mapping
Bridge->>Kernel : 绑定参数并调度
Kernel-->>Bridge : 写入 y_flat 与更新 state_pool
Bridge-->>Py : 返回输出并归一化
```

**图表来源**
- [metal_kernel_backend/attention_linear.py:61-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L61-L223)
- [metal/paged_ops.cpp:848-915](file://vllm_metal/metal/paged_ops.cpp#L848-L915)

**章节来源**
- [metal_kernel_backend/attention_linear.py:25-223](file://vllm_metal/metal_kernel_backend/attention_linear.py#L25-L223)
- [metal/paged_ops.cpp:848-915](file://vllm_metal/metal/paged_ops.cpp#L848-L915)

### TurboQuant 压缩（K/V 量化与解压）
- 功能：K 使用非对称均匀量化（有符号/无符号），V 使用 Lloyd-Max 量化 + FWHT 旋转
- Python 编解码
  - turbo_quant_encode：返回 (packed_k, k_scale, k_zero), (packed_v, v_scale)
  - turbo_quant_decode：从压缩格式重建 K/V
  - get_v_centroids：获取 V 的质心表（3-bit 使用预计算表，其他位宽动态计算）
- 内核解压
  - K：tq_dequant_k，支持 char/uchar 与 sub-8-bit 原始值
  - V：tq_dequant_v_centroid + FWHT 逆变换
- 内存布局
  - K/V 缓存：[num_blocks, block_size, num_kv_heads, packed_dim(head_dim, bits)]
  - scale/zero：[num_blocks, block_size, num_kv_heads, head_dim // 32]
- 调用示例（Python）
  - sdpa_forward 中根据 kv_cache.turboquant 决定是否量化并写入 scale/zero 缓存
- 最佳实践
  - head_dim 必须可被 32 整除，且 V head_dim 在支持集合内
  - sub-8-bit K 使用 uint8 存储并按位打包

```mermaid
flowchart TD
Start(["开始"]) --> CheckTQ{"启用 TurboQuant?"}
CheckTQ --> |否| FP16Path["使用 fp16 缓存"]
CheckTQ --> |是| EncodeK["K: 量化(有符号/无符号)"]
EncodeK --> EncodeV["V: FWHT + Lloyd-Max 量化"]
EncodeV --> Pack["按位打包 K/V"]
Pack --> WriteCache["写入压缩缓存与 scale/zero"]
FP16Path --> End(["结束"])
WriteCache --> End
```

**图表来源**
- [metal_kernel_backend/turboquant.py:368-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L368-L558)
- [metal/kernels_v2/turboquant.metal:143-366](file://vllm_metal/metal/kernels_v2/turboquant.metal#L143-L366)

**章节来源**
- [metal_kernel_backend/turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [metal/kernels_v2/turboquant.metal:1-366](file://vllm_metal/metal/kernels_v2/turboquant.metal#L1-L366)

### SDPA 注意力（MHA/GQA/MQA）
- 功能：通过 Metal 内核实现 SDPA，支持 Gemma4 YOCO、K-eq-V、v_norm 等变体
- 关键流程
  - prepare_sdpa_qkv：投影、RoPE、可选 YOCO/K-eq-V/v_norm
  - pad_qkv_to_cache_head_dim：将 Q/K/V 对齐到缓存 head_dim
  - 写入 KV 缓存（可选 TurboQuant）
  - 调用 paged_attention_primitive 完成注意力计算
- 调用示例（Python）
  - sdpa_forward 内部完成上述流程并返回输出
- 最佳实践
  - 对于变长 head_dim（如 Gemma4），先 pad 再计算，再在输出阶段裁剪

**章节来源**
- [metal_kernel_backend/attention_sdpa.py:127-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L127-L545)
- [metal_kernel_backend/packed_prefill_compat.py:36-86](file://vllm_metal/metal_kernel_backend/packed_prefill_compat.py#L36-L86)

### 分页注意力（v1，已弃用）
- 功能：零拷贝分页注意力（v1），不支持在线 softmax 分区
- 内核入口：paged_attention_v1_impl
- 适用场景：仅在兼容路径中使用，新项目建议使用 v2

**章节来源**
- [metal/paged_ops.cpp:209-315](file://vllm_metal/metal/paged_ops.cpp#L209-L315)

## 依赖分析
- Python 后端依赖 MLX 张量与设备管理
- C++ 桥接依赖 nanobind、MLX Metal 设备与命令编码器
- 内核依赖 utils.metal、turboquant.metal、float8.metal 提供向量类型、量化与 dequant 工具
- TurboQuant 依赖固定 head_dim 支持集与 32 元素 scale 分组

```mermaid
graph LR
Py["Python 后端"] --> NB["nanobind 桥接"]
NB --> MLX["MLX Metal 设备"]
MLX --> Kernels["Metal 内核"]
Kernels --> Utils["utils.metal / turboquant.metal / float8.metal"]
```

**图表来源**
- [metal/paged_ops.cpp:1-100](file://vllm_metal/metal/paged_ops.cpp#L1-L100)
- [metal/kernels_v2/utils.metal:1-260](file://vllm_metal/metal/kernels_v2/utils.metal#L1-L260)
- [metal/kernels_v2/turboquant.metal:1-366](file://vllm_metal/metal/kernels_v2/turboquant.metal#L1-L366)

**章节来源**
- [metal/paged_ops.cpp:1-100](file://vllm_metal/metal/paged_ops.cpp#L1-L100)
- [metal/kernels_v2/utils.metal:1-260](file://vllm_metal/metal/kernels_v2/utils.metal#L1-L260)

## 性能考虑
- 线程组与 SIMD：NUM_THREADS=256，NUM_SIMD_LANES=32，最大化吞吐
- 分区 softmax：当满足分区条件时启用分区 softmax，减少共享内存压力
- TurboQuant：显著降低 KV 缓存带宽与存储占用，但增加一次性的编解码开销
- 内存对齐：head_dim 必须可被 32 整除，scale/zero 缓存按 32 元素分组
- dtype 选择：fp16/bf16 提升吞吐，但注意数值范围；GDN 使用 float32 避免递归溢出

[本节为通用指导，无需特定文件分析]

## 故障排查指南
- 分块大小不匹配
  - 现象：报错提示 cache_block_size 不可被内核支持的块大小整除
  - 处理：调整 VLLM_METAL_BLOCK_SIZE 或混合页对齐
  - 参考：_pick_kernel_block_size 与 _build_block_tables
- head_dim 不满足 TurboQuant 要求
  - 现象：报错 head_dim 必须可被 32 整除或不在支持集合
  - 处理：确保 head_dim ∈ {64, 128, 256, 512} 且可被 32 整除
- GDN Dk 超限
  - 现象：Dk > 256 报错
  - 处理：限制 Dk ≤ 256 或调整模型配置
- dtype 不支持
  - 现象：paged_attention_v1_impl 报错不支持的 dtype
  - 处理：使用 float16/bfloat16/float32/int8/uint8

**章节来源**
- [metal_kernel_backend/attention_sdpa.py:73-122](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L73-L122)
- [metal/paged_ops.cpp:116-128](file://vllm_metal/metal/paged_ops.cpp#L116-L128)
- [metal/paged_ops.cpp:868-872](file://vllm_metal/metal/paged_ops.cpp#L868-L872)
- [metal_kernel_backend/cache.py:86-97](file://vllm_metal/metal_kernel_backend/cache.py#L86-L97)

## 结论
本 Metal 内核后端提供高性能的注意力计算路径，覆盖 SDPA、线性注意力与分页注意力，并通过 TurboQuant 进一步降低 KV 缓存占用。通过清晰的 Python/C++/Metal 分层与严格的内存布局约束，可在 Apple Silicon 上实现高吞吐、低延迟的注意力计算。

[本节为总结，无需特定文件分析]

## 附录

### API 参考（函数签名与参数）

- 分页注意力（v2 在线 softmax）
  - Python：ops.paged_attention_primitive(...)
  - 参数
    - query: [total_q_tokens, num_q_heads, head_size]
    - key_cache: [num_blocks, block_size, num_kv_heads, head_size]
    - value_cache: [num_blocks, block_size, num_kv_heads, head_size]
    - block_tables: [num_seqs, max_blocks_per_seq], int32
    - seq_lens: [num_seqs], int32
    - cu_seqlens_q: [num_seqs + 1], int32
    - num_kv_heads, scale, softcap, block_size, max_seq_len, sliding_window
    - 可选：key_scale_cache, value_scale_cache, key_zero_cache, v_centroids, use_turboquant, quant_type, v_bits
  - 返回：注意力输出张量
  - 参考：[metal/paged_ops.cpp:730-758](file://vllm_metal/metal/paged_ops.cpp#L730-L758)

- 线性注意力（GDN）
  - Python：ops.gdn_linear_attention(...)
  - 参数
    - q, k, v, g, beta：[total_tokens, H/D]
    - state_pool：[max_seqs, Hv, Dv, Dk]
    - cu_seqlens：[num_seqs + 1], int32
    - slot_mapping：[num_seqs], int32
    - Hk, Hv, Dk, Dv
  - 返回：y
  - 参考：[metal/paged_ops.cpp:848-915](file://vllm_metal/metal/paged_ops.cpp#L848-L915)

- TurboQuant 编解码（Python）
  - turbo_quant_encode(key, value, key_quant, value_bits)
    - 返回：(k_quant, v_quant)
  - turbo_quant_decode(k_quant, v_quant, output_dtype, block_size, key_quant_type, value_bits)
    - 返回：(k, v)
  - 参考：[metal_kernel_backend/turboquant.py:507-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L507-L558)

- SDPA 前向（Python）
  - sdpa_forward(inner, x, ctx, kv_cache, layer_idx, shared_kv=None)
    - 返回：(output, kv_pair)
  - 参考：[metal_kernel_backend/attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)

### 编译选项与优化参数
- 编译选项
  - VLLM_METAL_PARTITION_SIZE：控制分区 softmax 的分区大小
  - 内核函数常量：use_partitioning、use_alibi、use_fp8、use_sinks、use_turboquant、k_bits、v_bits
- 优化参数
  - NUM_THREADS=256，NUM_SIMD_LANES=32
  - TurboQuant：k_bits、v_bits、head_dim（必须可被 32 整除且在支持集合）
  - 分区 softmax：max_seqlen_k 达到阈值且满足块大小整除条件时启用

**章节来源**
- [metal/__init__.py:58-75](file://vllm_metal/metal/__init__.py#L58-L75)
- [metal/paged_ops.cpp:355-380](file://vllm_metal/metal/paged_ops.cpp#L355-L380)
- [metal_kernel_backend/cache.py:86-97](file://vllm_metal/metal_kernel_backend/cache.py#L86-L97)

### 调试方法
- 启用日志：KV 缓存初始化时会输出内存占用与压缩比
- 检查 dtype 与 head_dim：确保 dtype 支持且 head_dim 合法
- 验证块表与 cu_seqlens：确保与实际序列长度一致
- TurboQuant 调试：确认 k_quant/v_quant 在支持集合内，且 head_dim 可被 32 整除

**章节来源**
- [metal_kernel_backend/cache.py:210-230](file://vllm_metal/metal_kernel_backend/cache.py#L210-L230)
- [metal_kernel_backend/turboquant.py:58-82](file://vllm_metal/metal_kernel_backend/turboquant.py#L58-L82)