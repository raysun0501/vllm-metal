# Metal 内核架构

<cite>
**本文档引用的文件**
- [vllm_metal/metal/README.md](file://vllm_metal/metal/README.md)
- [vllm_metal/metal/build.py](file://vllm_metal/metal/build.py)
- [vllm_metal/metal/constants.py](file://vllm_metal/metal/constants.py)
- [vllm_metal/metal/paged_ops.cpp](file://vllm_metal/metal/paged_ops.cpp)
- [vllm_metal/metal/kernels_v1/reshape_and_cache.metal](file://vllm_metal/metal/kernels_v1/reshape_and_cache.metal)
- [vllm_metal/metal/kernels_v2/reshape_and_cache.metal](file://vllm_metal/metal/kernels_v2/reshape_and_cache.metal)
- [vllm_metal/metal/kernels_v1/pagedattention.metal](file://vllm_metal/metal/kernels_v1/pagedattention.metal)
- [vllm_metal/metal/kernels_v2/pagedattention.metal](file://vllm_metal/metal/kernels_v2/pagedattention.metal)
- [vllm_metal/metal/kernels_v2/utils.metal](file://vllm_metal/metal/kernels_v2/utils.metal)
- [vllm_metal/metal/kernels_v2/float8.metal](file://vllm_metal/metal/kernels_v2/float8.metal)
- [vllm_metal/metal/kernels_v2/turboquant.metal](file://vllm_metal/metal/kernels_v2/turboquant.metal)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考虑](#性能考虑)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件面向 Metal 内核架构的使用者与开发者，系统性阐述 vLLM Metal 后端的内核组织结构、版本管理（v1/v2）、JIT 编译机制、内核预处理与源码拼接策略，并通过 reshape_and_cache 与 paged_attention 内核的构建流程，展示如何从源码到运行时的完整链路。文档同时提供初学者可理解的概念说明与资深开发者所需的实现细节与调优建议。

## 项目结构
Metal 内核位于 vllm_metal/metal 目录，核心组织如下：
- 内核源码
  - kernels_v1：传统 paged attention v1 内核族，包含 reshape_and_cache、pagedattention、utils、float8 等
  - kernels_v2：在线 softmax（online-softmax）与分块分区（partitioning）的 v2 内核族，包含 reshape_and_cache、pagedattention、utils、float8、turboquant 等
- 构建与桥接
  - build.py：JIT 构建 C++/Metal 扩展，注入常量并生成共享库
  - paged_ops.cpp：C++ nanobind 桥接层，负责将 Python/MLX 数组与 Metal 内核绑定，动态加载/缓存库与内核
  - constants.py：内核分区常量（如 PARTITION_SIZE）
- 文档与说明
  - README.md：内核用途与弃用计划说明

```mermaid
graph TB
subgraph "内核源码"
V1["kernels_v1/*"]
V2["kernels_v2/*"]
end
subgraph "构建与桥接"
Build["build.py"]
Bridge["paged_ops.cpp"]
Const["constants.py"]
end
subgraph "运行时"
MLX["MLX 张量/流"]
Metal["Metal 命令编码器"]
end
V1 --> Bridge
V2 --> Bridge
Const --> Build
Build --> Bridge
Bridge --> MLX
MLX --> Metal
```

**图表来源**
- [vllm_metal/metal/README.md:1-26](file://vllm_metal/metal/README.md#L1-L26)
- [vllm_metal/metal/build.py:1-126](file://vllm_metal/metal/build.py#L1-L126)
- [vllm_metal/metal/paged_ops.cpp:1-1039](file://vllm_metal/metal/paged_ops.cpp#L1-L1039)
- [vllm_metal/metal/constants.py:1-6](file://vllm_metal/metal/constants.py#L1-L6)

**章节来源**
- [vllm_metal/metal/README.md:1-26](file://vllm_metal/metal/README.md#L1-L26)
- [vllm_metal/metal/build.py:1-126](file://vllm_metal/metal/build.py#L1-L126)
- [vllm_metal/metal/paged_ops.cpp:1-1039](file://vllm_metal/metal/paged_ops.cpp#L1-L1039)
- [vllm_metal/metal/constants.py:1-6](file://vllm_metal/metal/constants.py#L1-L6)

## 核心组件
- 内核库与版本管理
  - v1：传统 paged attention，无在线 softmax 分区，适合固定上下文长度场景
  - v2：引入在线 softmax 与分区（partitioning），支持长上下文与变长序列，具备 reduce 阶段
- JIT 构建与常量注入
  - build.py 通过编译器命令行注入 VLLM_METAL_PARTITION_SIZE，将常量编译进 C++ 层
  - paged_ops.cpp 通过 MLX 的 device.get_library/get_kernel 动态加载/缓存内核库与内核
- 内核预处理与拼接
  - kernels_v2/pagedattention.metal 通过条件编译与宏展开，拼接 utils/float8/turboquant 等辅助文件
  - 内核名称包含 dtype、cache 类型、head_size、block_size、线程配置与分区大小等函数常量，确保 MLX 缓存键唯一
- 关键内核
  - reshape_and_cache：将投影后的 K/V 写入分页缓存（支持 FP8 缩放与 TurboQuant）
  - paged_attention：按 head/token 并行，支持 ALiBi、滑动窗口、sink、在线 softmax 与 V 累加

**章节来源**
- [vllm_metal/metal/README.md:5-26](file://vllm_metal/metal/README.md#L5-L26)
- [vllm_metal/metal/build.py:103-126](file://vllm_metal/metal/build.py#L103-L126)
- [vllm_metal/metal/paged_ops.cpp:76-97](file://vllm_metal/metal/paged_ops.cpp#L76-L97)
- [vllm_metal/metal/paged_ops.cpp:134-193](file://vllm_metal/metal/paged_ops.cpp#L134-L193)
- [vllm_metal/metal/paged_ops.cpp:209-315](file://vllm_metal/metal/paged_ops.cpp#L209-L315)
- [vllm_metal/metal/paged_ops.cpp:321-461](file://vllm_metal/metal/paged_ops.cpp#L321-L461)
- [vllm_metal/metal/paged_ops.cpp:466-656](file://vllm_metal/metal/paged_ops.cpp#L466-L656)

## 架构总览
Metal 内核架构由“源码—构建—桥接—运行时”四层组成，关键流程如下：
- 源码层：kernels_v1 与 kernels_v2 提供内核族，包含 reshape_and_cache 与 pagedattention
- 构建层：build.py 编译 C++/Metal 扩展，注入分区常量，生成共享库
- 桥接层：paged_ops.cpp 通过 nanobind 暴露 Python API，动态加载内核库与内核
- 运行时：MLX 流与 Metal 命令编码器执行内核，绑定张量与函数常量

```mermaid
sequenceDiagram
participant Py as "Python/MLX"
participant Bridge as "paged_ops.cpp"
participant MLX as "MLX 设备/流"
participant Metal as "Metal 命令编码器"
Py->>Bridge : 调用 reshape_and_cache / paged_attention
Bridge->>MLX : 获取设备/流
MLX->>Bridge : get_library / get_kernel
Bridge->>Metal : 设置输入/输出数组与函数常量
Metal-->>Bridge : 执行内核
Bridge-->>Py : 返回结果
```

**图表来源**
- [vllm_metal/metal/paged_ops.cpp:134-193](file://vllm_metal/metal/paged_ops.cpp#L134-L193)
- [vllm_metal/metal/paged_ops.cpp:209-315](file://vllm_metal/metal/paged_ops.cpp#L209-L315)
- [vllm_metal/metal/paged_ops.cpp:321-461](file://vllm_metal/metal/paged_ops.cpp#L321-L461)

## 详细组件分析

### 组件A：JIT 构建与常量注入
- 构建入口
  - build.py 通过 subprocess 调用 clang++，链接 MLX、Metal、Foundation 框架
  - 注入 VLLM_METAL_PARTITION_SIZE 宏，使 C++ 层使用常量参与编译
- 依赖解析
  - 自动解析 Python 包路径（nanobind、mlx），并校验关键头文件与库是否存在
- 输出
  - 生成共享库 _paged_ops(.so)，缓存于 ~/.cache/vllm-metal

```mermaid
flowchart TD
Start(["开始构建"]) --> CheckPaths["检查 Python/include/nanobind/mlx 路径"]
CheckPaths --> |存在| BuildCmd["构建命令行注入常量与包含路径"]
CheckPaths --> |缺失| Error["抛出 FileNotFoundError"]
BuildCmd --> Compile["clang++ 编译 C++/Metal 源码"]
Compile --> Link["链接 MLX/Metal/Foundation"]
Link --> Output["输出共享库到缓存目录"]
Output --> End(["完成"])
Error --> End
```

**图表来源**
- [vllm_metal/metal/build.py:29-82](file://vllm_metal/metal/build.py#L29-L82)
- [vllm_metal/metal/build.py:83-126](file://vllm_metal/metal/build.py#L83-L126)

**章节来源**
- [vllm_metal/metal/build.py:1-126](file://vllm_metal/metal/build.py#L1-L126)
- [vllm_metal/metal/constants.py:1-6](file://vllm_metal/metal/constants.py#L1-L6)

### 组件B：内核预处理与源码拼接（v2）
- 拼接策略
  - kernels_v2/pagedattention.metal 通过包含 utils.metal、float8.metal、turboquant.metal 实现向量类型、FP8 与 TurboQuant 支持
  - 使用宏 instantiate_paged_attention_v2_* 与 instantiate_paged_attention_v2_reduce_* 展开大量内核变体
- 函数常量与缓存键
  - 内核名称包含 dtype、cache 类型、head_size、block_size、线程配置与分区大小等，确保 MLX 缓存键唯一
- 分区与 reduce
  - v2 支持分区（PARTITION_SIZE）与 reduce 阶段，将 softmax 统一到 reduce 内核

```mermaid
flowchart TD
A["kernels_v2/pagedattention.metal"] --> B["包含 utils/float8/turboquant"]
B --> C["宏展开 instantiate_* 展示大量内核变体"]
C --> D["函数常量 use_partitioning/use_fp8_scales 等"]
D --> E["内核名称编码函数常量，作为 MLX 缓存键"]
E --> F["分区与 reduce 阶段"]
```

**图表来源**
- [vllm_metal/metal/kernels_v2/pagedattention.metal:11-1464](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L11-L1464)
- [vllm_metal/metal/kernels_v2/utils.metal:1-260](file://vllm_metal/metal/kernels_v2/utils.metal#L1-L260)
- [vllm_metal/metal/kernels_v2/float8.metal:1-150](file://vllm_metal/metal/kernels_v2/float8.metal#L1-L150)
- [vllm_metal/metal/kernels_v2/turboquant.metal:1-366](file://vllm_metal/metal/kernels_v2/turboquant.metal#L1-L366)

**章节来源**
- [vllm_metal/metal/kernels_v2/pagedattention.metal:11-1464](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L11-L1464)
- [vllm_metal/metal/kernels_v2/utils.metal:1-260](file://vllm_metal/metal/kernels_v2/utils.metal#L1-L260)
- [vllm_metal/metal/kernels_v2/float8.metal:1-150](file://vllm_metal/metal/kernels_v2/float8.metal#L1-L150)
- [vllm_metal/metal/kernels_v2/turboquant.metal:1-366](file://vllm_metal/metal/kernels_v2/turboquant.metal#L1-L366)

### 组件C：reshape_and_cache 内核（v1/v2）
- 功能
  - 将投影后的 key/value 写入分页缓存，支持 FP8 缩放与 TurboQuant
- 数据布局
  - 缓存布局：[num_blocks, block_size, num_heads, head_size]，token 连续
- 写入策略
  - 根据 slot_mapping 计算 block_idx 与 block_offset，按 head/head_offset 计算目标索引
  - 支持 use_fp8_scales 函数常量，按需进行 FP8 解码与缩放

```mermaid
flowchart TD
Start(["输入 key/value 张量"]) --> Map["根据 slot_mapping 计算 block_idx/block_offset"]
Map --> Layout["计算目标索引: [block, offset, head, head_offset]"]
Layout --> Scale{"use_fp8_scales ?"}
Scale --> |是| Dequant["FP8 解码并按 scale 缩放"]
Scale --> |否| Direct["直接写入"]
Dequant --> Write["写入缓存"]
Direct --> Write
Write --> End(["完成"])
```

**图表来源**
- [vllm_metal/metal/kernels_v1/reshape_and_cache.metal:31-93](file://vllm_metal/metal/kernels_v1/reshape_and_cache.metal#L31-L93)
- [vllm_metal/metal/kernels_v2/reshape_and_cache.metal:31-93](file://vllm_metal/metal/kernels_v2/reshape_and_cache.metal#L31-L93)

**章节来源**
- [vllm_metal/metal/kernels_v1/reshape_and_cache.metal:1-124](file://vllm_metal/metal/kernels_v1/reshape_and_cache.metal#L1-L124)
- [vllm_metal/metal/kernels_v2/reshape_and_cache.metal:1-124](file://vllm_metal/metal/kernels_v2/reshape_and_cache.metal#L1-L124)

### 组件D：paged_attention 内核（v1/v2）
- v1（传统 softmax）
  - 按 block 与 token 迭代，计算 Q·K^T，应用 ALiBi 与掩码，计算 softmax，再与 V 累加
  - 支持 FP8 缓存解码与缩放
- v2（在线 softmax + 分区）
  - 引入在线 softmax：每块 KV 计算局部 max/logsumexp，合并到全局 max/logsumexp
  - 支持分区（PARTITION_SIZE）与 reduce 阶段，将各分区结果按权重合并
  - 支持 TurboQuant：K 采用非对称均匀量化，V 采用 3-bit Lloyd-Max + FWHT 重构

```mermaid
flowchart TD
QK["计算 Q·K^T"] --> Softcapping["可选 softcapping"]
Softcapping --> ALiBi["可选 ALiBi 偏置"]
ALiBi --> Mask["掩码因果/滑动窗口/sink"]
Mask --> LocalMax["每块局部 max/logsumexp"]
LocalMax --> OnlineMerge["在线合并到全局 max/logsumexp"]
OnlineMerge --> VAcc["按权重累加 V"]
VAcc --> Partition{"是否分区?"}
Partition --> |是| Reduce["reduce 阶段合并分区"]
Partition --> |否| Output["输出"]
Reduce --> Output
```

**图表来源**
- [vllm_metal/metal/kernels_v1/pagedattention.metal:759-1124](file://vllm_metal/metal/kernels_v1/pagedattention.metal#L759-L1124)
- [vllm_metal/metal/kernels_v2/pagedattention.metal:790-1275](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L790-L1275)
- [vllm_metal/metal/kernels_v2/pagedattention.metal:1277-1409](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L1277-L1409)

**章节来源**
- [vllm_metal/metal/kernels_v1/pagedattention.metal:1-1401](file://vllm_metal/metal/kernels_v1/pagedattention.metal#L1-L1401)
- [vllm_metal/metal/kernels_v2/pagedattention.metal:1-1602](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L1-L1602)

### 组件E：TurboQuant 支持
- K 量化
  - 支持 int8/uint8 与 sub-8-bit（打包）量化，采用非对称均匀量化（scale 与 zero_point）
- V 量化
  - 3-bit Lloyd-Max 量化，结合 FWHT 旋转与随机符号表进行重建
- 内核集成
  - turboquant.metal 提供 unpack、centroid lookup、FWHT 与 load/accumulate 流程
  - pagedattention.metal 条件包含并使用 TurboQuant 路径

**章节来源**
- [vllm_metal/metal/kernels_v2/turboquant.metal:1-366](file://vllm_metal/metal/kernels_v2/turboquant.metal#L1-L366)
- [vllm_metal/metal/kernels_v2/pagedattention.metal:1016-1160](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L1016-L1160)

### 组件F：桥接层（C++/nanobind）
- 库与内核缓存
  - init_libraries/init_v2_library：将内核源码注册为 MLX 库，供 get_library/get_kernel 使用
- 内核调度
  - reshape_and_cache_impl：设置函数常量（use_fp8）、缓冲区绑定与线程组尺寸
  - paged_attention_v1_impl：构造内核名称（dtype/cache/head_size/block_size/线程配置/分区），设置共享内存与函数常量
  - paged_attention_v2_online_impl_common：支持非分区与分区两种路径，必要时调用 reduce 内核
- 函数常量与共享内存
  - 通过函数常量（use_partitioning/use_alibi/use_fp8/use_sinks/use_turboquant/k_bits/v_bits）控制分支
  - 根据 head_size、block_size、NUM_THREADS 计算共享内存大小

```mermaid
classDiagram
class PagedOps {
+init_libraries()
+init_v2_library()
+reshape_and_cache()
+paged_attention_v1()
+paged_attention_v2_online()
+paged_attention_v2_online_partitioned()
}
class MLXDevice {
+get_library()
+get_kernel()
}
PagedOps --> MLXDevice : "动态加载/缓存库与内核"
```

**图表来源**
- [vllm_metal/metal/paged_ops.cpp:76-97](file://vllm_metal/metal/paged_ops.cpp#L76-L97)
- [vllm_metal/metal/paged_ops.cpp:134-193](file://vllm_metal/metal/paged_ops.cpp#L134-L193)
- [vllm_metal/metal/paged_ops.cpp:209-315](file://vllm_metal/metal/paged_ops.cpp#L209-L315)
- [vllm_metal/metal/paged_ops.cpp:321-656](file://vllm_metal/metal/paged_ops.cpp#L321-L656)

**章节来源**
- [vllm_metal/metal/paged_ops.cpp:1-1039](file://vllm_metal/metal/paged_ops.cpp#L1-L1039)

## 依赖关系分析
- 源码依赖
  - kernels_v2/pagedattention.metal 依赖 utils/float8/turboquant
  - 内核名称与函数常量决定 MLX 缓存键，避免不同变体复用错误内核
- 构建依赖
  - build.py 依赖 nanobind、mlx 头文件与库，Metal、Foundation 框架
- 运行时依赖
  - paged_ops.cpp 依赖 MLX 设备/流与命令编码器，nanobind 用于 Python/C++ 互操作

```mermaid
graph LR
Utils["utils.metal"] --> PA["pagedattention.metal(v2)"]
Float8["float8.metal"] --> PA
Turbo["turboquant.metal"] --> PA
PA --> Bridge["paged_ops.cpp"]
Build["build.py"] --> Bridge
Const["constants.py"] --> Build
```

**图表来源**
- [vllm_metal/metal/kernels_v2/pagedattention.metal:11-1464](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L11-L1464)
- [vllm_metal/metal/paged_ops.cpp:76-97](file://vllm_metal/metal/paged_ops.cpp#L76-L97)
- [vllm_metal/metal/build.py:83-126](file://vllm_metal/metal/build.py#L83-L126)
- [vllm_metal/metal/constants.py:1-6](file://vllm_metal/metal/constants.py#L1-L6)

**章节来源**
- [vllm_metal/metal/kernels_v2/pagedattention.metal:11-1464](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L11-L1464)
- [vllm_metal/metal/paged_ops.cpp:76-97](file://vllm_metal/metal/paged_ops.cpp#L76-L97)
- [vllm_metal/metal/build.py:83-126](file://vllm_metal/metal/build.py#L83-L126)
- [vllm_metal/metal/constants.py:1-6](file://vllm_metal/metal/constants.py#L1-L6)

## 性能考虑
- 分区大小（PARTITION_SIZE）
  - 通过 constants.py 配置，影响内核分块与 reduce 阶段的并行度与内存占用
  - 分区大小需与 block_size 整除，以确保块边界对齐
- 线程配置与向量化
  - NUM_THREADS（默认 256）与 NUM_SIMD_LANES（默认 32）影响 warp 数与每 warp 线程数
  - VEC_SIZE 与 HEAD_SIZE 决定向量加载粒度与寄存器占用
- 共享内存
  - v1：logits 与 reduce 工作区共享内存
  - v2：warp_scores、FWHT 缓冲区与 merge 工作区共享内存，需根据 head_size 与 NUM_WARPS 计算
- FP8 与 TurboQuant
  - FP8 缩放与 TurboQuant 解码/重建带来额外开销，需权衡带宽与计算
- 函数常量与缓存
  - 内核名称编码函数常量，避免 MLX 复用错误变体；合理设置常量可减少内核实例数量

**章节来源**
- [vllm_metal/metal/constants.py:1-6](file://vllm_metal/metal/constants.py#L1-L6)
- [vllm_metal/metal/paged_ops.cpp:258-266](file://vllm_metal/metal/paged_ops.cpp#L258-L266)
- [vllm_metal/metal/kernels_v2/pagedattention.metal:981-988](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L981-L988)
- [vllm_metal/metal/kernels_v2/pagedattention.metal:1277-1295](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L1277-L1295)

## 故障排查指南
- 构建失败（找不到头文件/库）
  - 检查 nanobind、mlx 包路径与 Metal/MLX 库是否存在
  - 确认 Python include 目录与 sysconfig 获取的路径一致
- 内核加载失败（MLX 缓存键冲突）
  - 确认内核名称包含所有函数常量（use_partitioning/use_fp8/use_sinks/use_turboquant/k_bits/v_bits）
  - 避免仅通过 dtype/cache 类型区分，需包含 head_size/block_size/线程配置等
- 运行时错误（数组生命周期）
  - 在 eager 路径下，需调用 add_temporary 保持数组存活至命令缓冲完成
  - 在 primitive 内部，由 MLX 评估器管理生命周期，避免重复 add_temporary
- 性能异常
  - 检查分区大小是否与 block_size 整除
  - 调整 NUM_THREADS/NUM_SIMD_LANES 与 VEC_SIZE 以匹配 head_size
  - 启用 TurboQuant 时，确认 scale/zero_point/centroids 维度与 head_size 对齐

**章节来源**
- [vllm_metal/metal/build.py:69-82](file://vllm_metal/metal/build.py#L69-L82)
- [vllm_metal/metal/paged_ops.cpp:186-192](file://vllm_metal/metal/paged_ops.cpp#L186-L192)
- [vllm_metal/metal/paged_ops.cpp:683-702](file://vllm_metal/metal/paged_ops.cpp#L683-L702)

## 结论
本架构通过清晰的源码分层（v1/v2）、严格的 JIT 构建与常量注入、完善的内核预处理与拼接策略，以及稳健的桥接层与运行时调度，实现了高性能、可扩展的 Metal 内核体系。v2 在长上下文与变长序列场景下具备显著优势，同时通过 TurboQuant 进一步降低带宽压力。合理配置分区大小、线程与向量化参数，可获得更优性能。

## 附录
- 版本管理与弃用计划
  - v1 作为活跃内核集，v2 为演进方向，未来将支持原生可变长内核，以支撑连续批处理、分块预填充与推测解码等特性
- 常用内核名称模式
  - paged_attention_<T>_cache_<K_CACHE_T>_<V_CACHE_T>_hs<HEAD_SIZE>_bs<BLOCK_SIZE>_nt<NUM_THREADS>_nsl<NUM_SIMD_LANES>_ps<PARTITION_SIZE>
  - 函数常量：use_partitioning/use_alibi/use_fp8/use_sinks/use_turboquant/k_bits/v_bits

**章节来源**
- [vllm_metal/metal/README.md:19-26](file://vllm_metal/metal/README.md#L19-L26)
- [vllm_metal/metal/kernels_v2/pagedattention.metal:1411-1464](file://vllm_metal/metal/kernels_v2/pagedattention.metal#L1411-L1464)