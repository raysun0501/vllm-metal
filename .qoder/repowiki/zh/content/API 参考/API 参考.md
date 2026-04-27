# API 参考

<cite>
**本文档引用的文件**
- [vllm_metal/__init__.py](file://vllm_metal/__init__.py)
- [vllm_metal/config.py](file://vllm_metal/config.py)
- [vllm_metal/platform.py](file://vllm_metal/platform.py)
- [vllm_metal/envs.py](file://vllm_metal/envs.py)
- [vllm_metal/metal/__init__.py](file://vllm_metal/metal/__init__.py)
- [vllm_metal/metal/constants.py](file://vllm_metal/metal/constants.py)
- [vllm_metal/metal/paged_ops.cpp](file://vllm_metal/metal/paged_ops.cpp)
- [vllm_metal/metal_kernel_backend/paged_attention.py](file://vllm_metal/metal_kernel_backend/paged_attention.py)
- [vllm_metal/metal_kernel_backend/attention_sdpa.py](file://vllm_metal/metal_kernel_backend/attention_sdpa.py)
- [vllm_metal/metal_kernel_backend/cache.py](file://vllm_metal/metal_kernel_backend/cache.py)
- [vllm_metal/metal_kernel_backend/turboquant.py](file://vllm_metal/metal_kernel_backend/turboquant.py)
- [vllm_metal/v1/model_adapter.py](file://vllm_metal/v1/model_adapter.py)
- [src/lib.rs](file://src/lib.rs)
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
本文件为 vLLM Metal 插件的全面 API 参考，覆盖公共接口、配置 API、内核接口与工具函数，解释各后端 API 差异与统一接口设计，提供集成模式、错误处理与调试信息，并说明版本兼容性与迁移策略。vLLM Metal 通过 MLX 作为主要计算后端，结合原生 Metal 内核实现高性能分页注意力与 KV 缓存管理，支持 TurboQuant 压缩与多种注意力变体（如 SDPA、GDN 线性注意力）。

## 项目结构
- Python 包 vllm_metal 提供平台注册、配置、后端适配与内核桥接。
- metal 子模块负责 Metal 内核加载与 C++ nanobind 桥接。
- metal_kernel_backend 子模块提供 MLX 端到端注意力封装与 TurboQuant 工具。
- v1 子模块提供模型适配器与运行时集成。
- src/lib.rs 为 Rust 扩展入口（当前为空壳，预留未来高性能扩展）。

```mermaid
graph TB
A["vllm_metal/__init__.py<br/>注册入口与导出"] --> B["vllm_metal/platform.py<br/>Metal 平台实现"]
A --> C["vllm_metal/config.py<br/>配置对象与环境变量解析"]
A --> D["vllm_metal/envs.py<br/>环境变量定义"]
B --> E["vllm_metal/metal/__init__.py<br/>内核加载与统一注意力入口"]
E --> F["vllm_metal/metal/paged_ops.cpp<br/>C++ nanobind 桥接与内核分发"]
E --> G["vllm_metal/metal/constants.py<br/>分块与分区常量"]
B --> H["vllm_metal/metal_kernel_backend/paged_attention.py<br/>MLX 端注意力包装器"]
H --> I["vllm_metal/metal_kernel_backend/attention_sdpa.py<br/>SDPA 前向与分块表转换"]
H --> J["vllm_metal/metal_kernel_backend/cache.py<br/>MLX 分页 KV 缓存"]
H --> K["vllm_metal/metal_kernel_backend/turboquant.py<br/>TurboQuant 量化/反量化"]
B --> L["vllm_metal/v1/model_adapter.py<br/>模型适配器"]
M["src/lib.rs<br/>Rust 扩展入口"] --> A
```

**图表来源**
- [vllm_metal/__init__.py:1-120](file://vllm_metal/__init__.py#L1-L120)
- [vllm_metal/platform.py:1-566](file://vllm_metal/platform.py#L1-L566)
- [vllm_metal/metal/__init__.py:1-232](file://vllm_metal/metal/__init__.py#L1-L232)
- [vllm_metal/metal/paged_ops.cpp:1-1039](file://vllm_metal/metal/paged_ops.cpp#L1-L1039)
- [vllm_metal/metal_kernel_backend/paged_attention.py:1-179](file://vllm_metal/metal_kernel_backend/paged_attention.py#L1-L179)
- [vllm_metal/metal_kernel_backend/attention_sdpa.py:1-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L1-L545)
- [vllm_metal/metal_kernel_backend/cache.py:1-250](file://vllm_metal/metal_kernel_backend/cache.py#L1-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [vllm_metal/v1/model_adapter.py:1-339](file://vllm_metal/v1/model_adapter.py#L1-L339)
- [src/lib.rs:1-13](file://src/lib.rs#L1-L13)

**章节来源**
- [vllm_metal/__init__.py:1-120](file://vllm_metal/__init__.py#L1-L120)
- [vllm_metal/platform.py:1-566](file://vllm_metal/platform.py#L1-L566)
- [vllm_metal/metal/__init__.py:1-232](file://vllm_metal/metal/__init__.py#L1-L232)
- [src/lib.rs:1-13](file://src/lib.rs#L1-L13)

## 核心组件
- 平台注册与导出
  - 入口函数：register()，用于将 Metal 平台注册到 vLLM。
  - 导出对象：MetalConfig、MetalPlatform、get_config、reset_config、register。
- 配置系统
  - MetalConfig：内存比例、是否使用 MLX、设备类型、块大小、调试开关、分页注意力开关、多模态模式、TurboQuant 开关与量化类型等。
  - 环境变量：通过 vllm_metal.envs 暴露所有 VLLM_METAL_* 与 VLLM_MLX_* 变量。
- 平台实现
  - MetalPlatform：提供设备能力、内存、设备设置、同步、后端选择、STT 策略等。
- 内核桥接
  - get_ops()：JIT 编译并初始化 Metal 内核库，返回 _paged_ops 模块，提供 reshape_and_cache、paged_attention_v1/v2 等。
- MLX 后端
  - MetalKernelPagedAttentionWrapper：将 mlx_lm 的注意力模块替换为 MLX 原生分页注意力。
  - SDPA 前向：支持 MHA/GQA/MQA、RoPE、YOCO/K-eq-V/可变 head_dim、TurboQuant。
  - MetalPagedKVCache：每层 MLX 数组 KV 缓存，支持 TurboQuant 压缩。
  - TurboQuant：对 K/V 进行量化/反量化与位打包/解包，支持 Lloyd-Max 量化与 FWHT 旋转。

**章节来源**
- [vllm_metal/__init__.py:59-120](file://vllm_metal/__init__.py#L59-L120)
- [vllm_metal/config.py:37-164](file://vllm_metal/config.py#L37-L164)
- [vllm_metal/envs.py:33-84](file://vllm_metal/envs.py#L33-L84)
- [vllm_metal/platform.py:22-566](file://vllm_metal/platform.py#L22-L566)
- [vllm_metal/metal/__init__.py:189-232](file://vllm_metal/metal/__init__.py#L189-L232)
- [vllm_metal/metal_kernel_backend/paged_attention.py:39-179](file://vllm_metal/metal_kernel_backend/paged_attention.py#L39-L179)
- [vllm_metal/metal_kernel_backend/attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:368-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L368-L558)

## 架构总览
vLLM Metal 通过平台注册接入 vLLM，MetalPlatform 在运行时校验环境并调整配置；MLX 后端将注意力模块替换为 MLX 原生实现，使用 get_ops() 获取的内核执行分页注意力与 KV 写入；TurboQuant 在写入时进行量化压缩，在内核中进行在线解码。

```mermaid
sequenceDiagram
participant VLLM as "vLLM 引擎"
participant Reg as "vllm_metal.register()"
participant Plat as "MetalPlatform"
participant Cfg as "MetalConfig"
participant Ops as "get_ops()/_paged_ops"
participant MLX as "MLX 数组/注意力"
participant GPU as "Metal GPU"
VLLM->>Reg : 调用注册入口
Reg->>Plat : is_available() 检查
Plat-->>Reg : 返回平台可用性
Reg->>Plat : check_and_update_config()
Plat->>Cfg : 读取/应用配置
Reg->>Ops : get_ops() 初始化内核库
Ops->>GPU : JIT 编译并加载内核
MLX->>Ops : 调用 paged_attention_primitive
Ops->>GPU : 执行在线 softmax 分页注意力
GPU-->>Ops : 返回注意力输出
Ops-->>MLX : 返回结果
```

**图表来源**
- [vllm_metal/__init__.py:92-120](file://vllm_metal/__init__.py#L92-L120)
- [vllm_metal/platform.py:201-324](file://vllm_metal/platform.py#L201-L324)
- [vllm_metal/metal/__init__.py:189-232](file://vllm_metal/metal/__init__.py#L189-L232)
- [vllm_metal/metal/paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)

## 详细组件分析

### 平台与注册 API
- register()
  - 功能：将 Metal 平台注册到 vLLM，设置日志与 macOS 多进程策略，合并环境变量，应用兼容补丁，检测平台可用性。
  - 返回：平台类全限定名或 None。
  - 使用示例：在 vLLM 启动时调用 register()。
- MetalPlatform
  - is_available()：检查 arm64 + Darwin + MLX Metal 可用。
  - get_device_total_memory()/get_device_available_memory()：返回内存（支持 auto 模式）。
  - set_device()/current_device()/synchronize()：设备管理与同步。
  - check_and_update_config()：调整 worker、分布式后端、分块预填充、块大小、禁用特性、STT 策略等。
  - get_attn_backend_cls()：返回注意力后端路径（Metal 上强制 CPU_ATTN）。
  - support_hybrid_kv_cache()/update_block_size_for_backend()：混合模型块大小转换。
- MetalConfig
  - 字段：memory_fraction、use_mlx、mlx_device、block_size、debug、use_paged_attention、multimodal_mode、turboquant、k_quant、v_quant。
  - 校验：块大小、内存比例、分页注意力与 TurboQuant 的互斥关系、多模态模式合法性。
  - from_env()/get_config()/reset_config()：从环境变量加载、全局实例与重置。

**章节来源**
- [vllm_metal/__init__.py:92-120](file://vllm_metal/__init__.py#L92-L120)
- [vllm_metal/platform.py:90-566](file://vllm_metal/platform.py#L90-L566)
- [vllm_metal/config.py:37-164](file://vllm_metal/config.py#L37-L164)
- [vllm_metal/envs.py:33-84](file://vllm_metal/envs.py#L33-L84)

### 内核接口与工具函数
- get_ops()
  - 功能：构建并导入 _paged_ops 扩展，初始化 reshape_and_cache、paged_attention_v1、paged_attention_v2、GDN 线性注意力库。
  - 返回：_paged_ops 模块（包含 init_libraries、init_v2_library、init_gdn_library、reshape_and_cache、paged_attention_v1、paged_attention_v2_online、paged_attention_v2_online_partitioned、paged_attention_primitive、gdn_linear_attention）。
  - 使用示例：ops = get_ops()；ops.paged_attention_primitive(...)。
- C++ nanobind 暴露的函数
  - init_libraries(reshape_src, paged_attn_src)：JIT 编译内核库。
  - init_v2_library(v2_src)：JIT 编译 v2 在线 softmax 内核库。
  - init_gdn_library(gdn_src)：JIT 编译 GDN 线性注意力库。
  - reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)：将投影后的 K/V 写入分页缓存。
  - paged_attention_v1(out, query, key_cache, value_cache, num_kv_heads, scale, block_tables, seq_lens, block_size, max_seq_len)：分页注意力 v1（无分区）。
  - paged_attention_v2_online(...)：分页注意力 v2（在线 softmax，统一 prefill+decode）。
  - paged_attention_v2_online_partitioned(...)：分页注意力 v2（分区路径，提供中间缓冲）。
  - paged_attention_primitive(...)：只读原语（MLX lazy 求值），内核读取 KV 缓存，上游 scatter 写入。
  - gdn_linear_attention(q, k, v, g, beta, state_pool, cu_seqlens, slot_mapping, y, Hk, Hv, Dk, Dv)：GDN 线性注意力。
- 常量
  - PARTITION_SIZE、PARTITION_THRESHOLD：分块与分区阈值。

```mermaid
classDiagram
class PagedOps {
+init_libraries(reshape_src, paged_attn_src)
+init_v2_library(v2_src)
+init_gdn_library(gdn_src)
+reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)
+paged_attention_v1(out, query, key_cache, value_cache, num_kv_heads, scale, block_tables, seq_lens, block_size, max_seq_len)
+paged_attention_v2_online(...)
+paged_attention_v2_online_partitioned(...)
+paged_attention_primitive(...)
+gdn_linear_attention(q, k, v, g, beta, state_pool, cu_seqlens, slot_mapping, y, Hk, Hv, Dk, Dv)
}
```

**图表来源**
- [vllm_metal/metal/__init__.py:189-232](file://vllm_metal/metal/__init__.py#L189-L232)
- [vllm_metal/metal/paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [vllm_metal/metal/constants.py:4-6](file://vllm_metal/metal/constants.py#L4-L6)

**章节来源**
- [vllm_metal/metal/__init__.py:189-232](file://vllm_metal/metal/__init__.py#L189-L232)
- [vllm_metal/metal/paged_ops.cpp:921-1039](file://vllm_metal/metal/paged_ops.cpp#L921-L1039)
- [vllm_metal/metal/constants.py:4-6](file://vllm_metal/metal/constants.py#L4-L6)

### MLX 后端与注意力封装
- MetalKernelPagedAttentionWrapper
  - 功能：将内层注意力模块包装为 MLX 原生分页注意力，支持 YOCO KV 共享与返回约定。
  - 参数：inner（内层模块）、layer_idx、kv_cache、block_size、cache_idx。
  - 返回：标准输出或 (output, kv_pair, offset)。
- patch_model_attention_metal_kernel()
  - 功能：遍历模型层，将注意力模块替换为包装器，支持混合模型的 cache_idx 映射与仅修补指定层。
- SDPA 前向（sdpa_forward）
  - 步骤：投影/归一化/RoPE → KV 写入（TurboQuant 或直接写）→ 分块表转换 → paged_attention_primitive → 输出后处理（去填充/门控）。
  - 支持：MHA/GQA/MQA、RoPE、YOCO/K-eq-V、可变 head_dim、TurboQuant。
- MetalPagedKVCache
  - 字段：key/value 缓存、可选 scale/zero 缓存（TurboQuant）、每层 kv_heads/head_dim/sliding_window。
  - 校验：dtype 支持、head_dim 对齐、量化参数合法性。
- TurboQuant
  - 编码：key（对称/非对称）、value（FWHT + Lloyd-Max）→ indices/scale/zero（可位打包）。
  - 解码：indices/scale/zero → 反量化；FWHT 反变换。
  - 工具：pack/unpack、Lloyd-Max 重心、FWHT、位打包/解包。

```mermaid
flowchart TD
Start(["进入 sdpa_forward"]) --> Proj["投影/归一化/RoPE"]
Proj --> KVHeads["解析每层 kv_heads/head_dim"]
KVHeads --> Pad["按缓存 head_dim 填充 Q/K/V"]
Pad --> BlockTables["构建/转换块表支持混合模型"]
BlockTables --> WriteKV{"是否 TurboQuant?"}
WriteKV --> |是| Quant["量化 K/V 并 scatter 写入"]
WriteKV --> |否| Scatter["scatter 写入 K/V"]
Quant --> Kernel["paged_attention_primitive 调用"]
Scatter --> Kernel
Kernel --> Out["输出后处理去填充/门控"]
Out --> End(["返回 (output, kv_pair)"])
```

**图表来源**
- [vllm_metal/metal_kernel_backend/attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)
- [vllm_metal/metal_kernel_backend/paged_attention.py:39-179](file://vllm_metal/metal_kernel_backend/paged_attention.py#L39-L179)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:368-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L368-L558)

**章节来源**
- [vllm_metal/metal_kernel_backend/paged_attention.py:39-179](file://vllm_metal/metal_kernel_backend/paged_attention.py#L39-L179)
- [vllm_metal/metal_kernel_backend/attention_sdpa.py:330-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L330-L545)
- [vllm_metal/metal_kernel_backend/cache.py:33-250](file://vllm_metal/metal_kernel_backend/cache.py#L33-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:368-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L368-L558)

### 模型适配器与统一接口
- ModelAdapter 协议
  - should_force_text_backbone()：根据多模态模式与模型类型决定是否强制文本骨干。
  - normalize_model_config()：清理多模态配置以避免不必要的初始化。
  - resolve_max_head_dim()/require_uniform_kv_heads()：处理可变 head_dim 与 KV 头数不一致。
  - text_model()：返回文本子模型。
  - build_yoco_cache_mapping()/build_per_layer_kv_shapes()/build_sliding_window_per_layer()：构建 YOCO 映射、每层 KV 形状与滑动窗口。
- DefaultModelAdapter
  - 实现上述协议，针对 Gemma4、Qwen3.5/Qwen3.6 等模型提供适配逻辑。

**章节来源**
- [vllm_metal/v1/model_adapter.py:16-339](file://vllm_metal/v1/model_adapter.py#L16-L339)

### 后端差异与统一接口设计
- 后端差异
  - MLX 路径：end-to-end MLX 数组，无 PyTorch MPS 桥，支持 paged_attention_primitive（MLX lazy）。
  - PyTorch 路径：通过 MPS 桥接，MetalPlatform 仍提供设备与内存信息。
- 统一接口
  - 平台层：MetalPlatform 统一设备能力、内存、后端选择与兼容性调整。
  - 注意力层：MetalKernelPagedAttentionWrapper 与 sdpa_forward 提供统一的注意力接口，屏蔽后端差异。
  - 内核层：get_ops() 返回统一的 _paged_ops 模块，屏蔽 C++/Metal 细节。

**章节来源**
- [vllm_metal/platform.py:517-534](file://vllm_metal/platform.py#L517-L534)
- [vllm_metal/metal/__init__.py:189-232](file://vllm_metal/metal/__init__.py#L189-L232)
- [vllm_metal/metal_kernel_backend/paged_attention.py:39-179](file://vllm_metal/metal_kernel_backend/paged_attention.py#L39-L179)

### 版本兼容性、废弃策略与迁移指南
- 版本兼容性
  - MLX 版本兼容：nanobind 代码中包含对 MLX 0.31.2 的兼容处理，确保在不同 MLX 版本下编译与运行。
  - 内核常量：VLLM_METAL_PARTITION_SIZE 通过宏定义注入，保证 C++ 与 Python 侧一致。
- 废弃策略
  - 非分页注意力路径：当 use_paged_attention=False 且 memory_fraction 非 auto 时会报错，建议使用分页注意力。
  - 非支持注意力类型：Sparse Attention 在 Metal 上不支持，将抛出 NotImplementedError。
- 迁移指南
  - 从 PyTorch MPS 迁移到 MLX：移除 MPS 相关桥接，使用 MLX 原生数组与 paged_attention_primitive。
  - 混合模型迁移：使用 update_block_size_for_backend() 与块大小转换，确保 vLLM 验证通过。
  - TurboQuant 迁移：启用 turboquant 并设置 k_quant/v_quant，注意 head_dim 对齐与 FWHT 支持。

**章节来源**
- [vllm_metal/metal/paged_ops.cpp:38-74](file://vllm_metal/metal/paged_ops.cpp#L38-L74)
- [vllm_metal/platform.py:531-533](file://vllm_metal/platform.py#L531-L533)
- [vllm_metal/config.py:61-83](file://vllm_metal/config.py#L61-L83)
- [vllm_metal/platform.py:330-515](file://vllm_metal/platform.py#L330-L515)

## 依赖分析
- 模块耦合
  - vllm_metal/__init__.py 依赖 platform、config、envs、compat。
  - platform 依赖 config、vllm 平台接口、vllm.v1.attention 后端注册。
  - metal/__init__.py 依赖 metal/paged_ops.cpp 暴露的 nanobind 接口。
  - metal_kernel_backend 依赖 metal/__init__.py 与 paged_ops。
  - model_adapter 依赖 vllm.config 与 vllm_metal.v1.cache_policy。
- 外部依赖
  - MLX、nanobind、psutil、torch.mps、mlx.core/metal。

```mermaid
graph TB
Init["vllm_metal/__init__.py"] --> Plat["vllm_metal/platform.py"]
Init --> Cfg["vllm_metal/config.py"]
Init --> Envs["vllm_metal/envs.py"]
Plat --> Ops["vllm_metal/metal/__init__.py"]
Ops --> Cpp["vllm_metal/metal/paged_ops.cpp"]
MKA["vllm_metal/metal_kernel_backend/paged_attention.py"] --> Ops
MKA --> SDPA["vllm_metal/metal_kernel_backend/attention_sdpa.py"]
MKA --> Cache["vllm_metal/metal_kernel_backend/cache.py"]
MKA --> TQ["vllm_metal/metal_kernel_backend/turboquant.py"]
Plat --> MA["vllm_metal/v1/model_adapter.py"]
```

**图表来源**
- [vllm_metal/__init__.py:1-120](file://vllm_metal/__init__.py#L1-L120)
- [vllm_metal/platform.py:1-566](file://vllm_metal/platform.py#L1-L566)
- [vllm_metal/metal/__init__.py:1-232](file://vllm_metal/metal/__init__.py#L1-L232)
- [vllm_metal/metal/paged_ops.cpp:1-1039](file://vllm_metal/metal/paged_ops.cpp#L1-L1039)
- [vllm_metal/metal_kernel_backend/paged_attention.py:1-179](file://vllm_metal/metal_kernel_backend/paged_attention.py#L1-L179)
- [vllm_metal/metal_kernel_backend/attention_sdpa.py:1-545](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L1-L545)
- [vllm_metal/metal_kernel_backend/cache.py:1-250](file://vllm_metal/metal_kernel_backend/cache.py#L1-L250)
- [vllm_metal/metal_kernel_backend/turboquant.py:1-558](file://vllm_metal/metal_kernel_backend/turboquant.py#L1-L558)
- [vllm_metal/v1/model_adapter.py:1-339](file://vllm_metal/v1/model_adapter.py#L1-L339)

**章节来源**
- [vllm_metal/__init__.py:1-120](file://vllm_metal/__init__.py#L1-L120)
- [vllm_metal/platform.py:1-566](file://vllm_metal/platform.py#L1-L566)
- [vllm_metal/metal/__init__.py:1-232](file://vllm_metal/metal/__init__.py#L1-L232)

## 性能考虑
- 分块与分区
  - PARTITION_SIZE 与 PARTITION_THRESHOLD 控制在线 softmax 分区，减少内存占用与提升吞吐。
- 内核块大小
  - 内核仅支持 8/16/32 的块大小，混合模型通过块表扩展与缓存重排实现逻辑转换。
- TurboQuant
  - 通过位打包与 Lloyd-Max 量化显著降低 KV 缓存占用，注意 head_dim 与 FWHT 支持限制。
- 设备同步
  - 使用 MLX 同步或 MPS 同步，避免跨命令缓冲区 fence 同步问题。

[本节为通用性能建议，不直接分析具体文件]

## 故障排查指南
- 常见错误与处理
  - 块大小不合法：当 cache_block_size 无法被内核支持块大小整除时，抛出错误，需调整 VLLM_METAL_BLOCK_SIZE 或混合模型对齐。
  - TurboQuant 参数非法：k_quant/v_quant 不在支持集合或 head_dim 不满足对齐要求，需修正量化类型与 head_dim。
  - 非分页注意力与内存比例冲突：use_paged_attention=False 且 memory_fraction 非 auto 会报错，需启用分页注意力或使用 auto。
  - Sparse Attention 不支持：在 Metal 上抛出 NotImplementedError。
- 调试信息
  - 启用 VLLM_METAL_DEBUG 查看配置与内存信息。
  - macOS 多进程：自动设置 VLLM_WORKER_MULTIPROC_METHOD=spawn，避免 fork 安全问题。
  - 日志：平台与内核加载、TurboQuant 压缩比、块大小转换等信息。

**章节来源**
- [vllm_metal/metal_kernel_backend/attention_sdpa.py:73-83](file://vllm_metal/metal_kernel_backend/attention_sdpa.py#L73-L83)
- [vllm_metal/metal_kernel_backend/turboquant.py:67-98](file://vllm_metal/metal_kernel_backend/turboquant.py#L67-L98)
- [vllm_metal/config.py:61-83](file://vllm_metal/config.py#L61-L83)
- [vllm_metal/platform.py:531-533](file://vllm_metal/platform.py#L531-L533)
- [vllm_metal/__init__.py:17-57](file://vllm_metal/__init__.py#L17-L57)

## 结论
vLLM Metal 通过平台注册、统一配置与 MLX 原生注意力封装，实现了高性能、可扩展的 Apple Silicon 推理路径。内核桥接与 TurboQuant 进一步优化内存与计算效率。遵循本文档的 API 使用与迁移指南，可平滑集成并获得稳定性能。

[本节为总结性内容，不直接分析具体文件]

## 附录
- Rust 扩展入口
  - 当前为空壳，预留未来高性能扩展。
- 环境变量一览
  - VLLM_METAL_MEMORY_FRACTION、VLLM_METAL_USE_MLX、VLLM_MLX_DEVICE、VLLM_METAL_BLOCK_SIZE、VLLM_METAL_DEBUG、VLLM_METAL_USE_PAGED_ATTENTION、VLLM_METAL_MULTIMODAL_MODE、VLLM_METAL_PREFIX_CACHE、VLLM_METAL_PREFIX_CACHE_FRACTION、VLLM_METAL_MODELSCOPE_CACHE。

**章节来源**
- [src/lib.rs:1-13](file://src/lib.rs#L1-L13)
- [vllm_metal/envs.py:33-84](file://vllm_metal/envs.py#L33-L84)