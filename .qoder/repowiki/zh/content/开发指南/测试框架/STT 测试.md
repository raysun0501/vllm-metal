# STT 测试

<cite>
**本文引用的文件**
- [tests/test_stt.py](file://tests/test_stt.py)
- [tests/test_stt_serve.py](file://tests/test_stt_serve.py)
- [tests/test_transcribe.py](file://tests/test_transcribe.py)
- [tests/test_qwen3_asr.py](file://tests/test_qwen3_asr.py)
- [tests/test_whisper.py](file://tests/test_whisper.py)
- [tests/test_v1_stt_integration.py](file://tests/test_v1_stt_integration.py)
- [vllm_metal/stt/__init__.py](file://vllm_metal/stt/__init__.py)
- [vllm_metal/stt/audio.py](file://vllm_metal/stt/audio.py)
- [vllm_metal/stt/whisper/transcriber.py](file://vllm_metal/stt/whisper/transcriber.py)
- [vllm_metal/stt/qwen3_asr/transcriber.py](file://vllm_metal/stt/qwen3_asr/transcriber.py)
- [vllm_metal/stt/serve.py](file://vllm_metal/stt/serve.py)
- [vllm_metal/stt/protocol.py](file://vllm_metal/stt/protocol.py)
- [vllm_metal/stt/loader.py](file://vllm_metal/stt/loader.py)
- [vllm_metal/stt/runtime.py](file://vllm_metal/stt/runtime.py)
- [tests/conftest.py](file://tests/conftest.py)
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
本文件为 vLLM Metal 的 STT（语音转文本）模块提供系统化的测试文档。内容覆盖 STT 服务测试、转录测试、Qwen3 ASR 测试、Whisper 测试与 STT 集成测试，重点说明测试策略、测试用例设计、音频数据准备、测试环境配置与结果评估方法。文档旨在帮助开发者与测试工程师快速理解并编写高质量的 STT 测试，确保语音输入处理、音频预处理与转录结果验证的正确性与稳定性。

## 项目结构
STT 测试主要分布在 tests 目录，核心模块位于 vllm_metal/stt 下，包括音频处理、模型加载、转录器、运行时适配器与服务边界适配器等。测试文件按功能分层组织，分别覆盖数据类型与音频管道、服务边界请求归一化、转录编排、模型权重清洗与缓存路径、Qwen3-ASR 模型与权重映射、Whisper 权重清洗与缓存路径、以及 v1 集成路径的端到端行为。

```mermaid
graph TB
subgraph "测试层"
T1["tests/test_stt.py"]
T2["tests/test_stt_serve.py"]
T3["tests/test_transcribe.py"]
T4["tests/test_qwen3_asr.py"]
T5["tests/test_whisper.py"]
T6["tests/test_v1_stt_integration.py"]
end
subgraph "STT 核心模块"
A["stt/audio.py"]
L["stt/loader.py"]
P["stt/protocol.py"]
S["stt/serve.py"]
RT["stt/runtime.py"]
W["stt/whisper/transcriber.py"]
Q["stt/qwen3_asr/transcriber.py"]
I["stt/__init__.py"]
end
T1 --> A
T2 --> S
T3 --> W
T3 --> L
T4 --> Q
T4 --> L
T5 --> W
T6 --> RT
T6 --> W
T6 --> Q
I --> W
I --> Q
```

**图表来源**
- [tests/test_stt.py:1-245](file://tests/test_stt.py#L1-L245)
- [tests/test_stt_serve.py:1-73](file://tests/test_stt_serve.py#L1-L73)
- [tests/test_transcribe.py:1-354](file://tests/test_transcribe.py#L1-L354)
- [tests/test_qwen3_asr.py:1-550](file://tests/test_qwen3_asr.py#L1-L550)
- [tests/test_whisper.py:1-161](file://tests/test_whisper.py#L1-L161)
- [tests/test_v1_stt_integration.py:1-654](file://tests/test_v1_stt_integration.py#L1-L654)
- [vllm_metal/stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [vllm_metal/stt/loader.py:1-105](file://vllm_metal/stt/loader.py#L1-L105)
- [vllm_metal/stt/protocol.py:1-31](file://vllm_metal/stt/protocol.py#L1-L31)
- [vllm_metal/stt/serve.py:1-61](file://vllm_metal/stt/serve.py#L1-L61)
- [vllm_metal/stt/runtime.py:1-78](file://vllm_metal/stt/runtime.py#L1-L78)
- [vllm_metal/stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)
- [vllm_metal/stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)
- [vllm_metal/stt/__init__.py:1-16](file://vllm_metal/stt/__init__.py#L1-L16)

**章节来源**
- [tests/test_stt.py:1-245](file://tests/test_stt.py#L1-L245)
- [tests/test_stt_serve.py:1-73](file://tests/test_stt_serve.py#L1-L73)
- [tests/test_transcribe.py:1-354](file://tests/test_transcribe.py#L1-L354)
- [tests/test_qwen3_asr.py:1-550](file://tests/test_qwen3_asr.py#L1-L550)
- [tests/test_whisper.py:1-161](file://tests/test_whisper.py#L1-L161)
- [tests/test_v1_stt_integration.py:1-654](file://tests/test_v1_stt_integration.py#L1-L654)
- [vllm_metal/stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [vllm_metal/stt/loader.py:1-105](file://vllm_metal/stt/loader.py#L1-L105)
- [vllm_metal/stt/protocol.py:1-31](file://vllm_metal/stt/protocol.py#L1-L31)
- [vllm_metal/stt/serve.py:1-61](file://vllm_metal/stt/serve.py#L1-L61)
- [vllm_metal/stt/runtime.py:1-78](file://vllm_metal/stt/runtime.py#L1-L78)
- [vllm_metal/stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)
- [vllm_metal/stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)
- [vllm_metal/stt/__init__.py:1-16](file://vllm_metal/stt/__init__.py#L1-L16)

## 核心组件
- 语言与配置校验：WhisperTranscriber 提供语言代码校验、任务校验与解码选项归一化，确保输入语言与任务在模型能力范围内。
- 音频处理：audio.py 提供采样率、STFT、汉宁窗、RMS 能量、对数梅尔谱图、音频加载与长音频分片等核心能力。
- 转录编排：WhisperTranscriber 与 Qwen3ASRTranscriber 负责将音频切片、编码为梅尔谱、构建提示词、贪心解码与时间戳段提取。
- 服务边界适配：serve.py 将 vLLM 的 STT 请求归一化为 STTRequestInput，确保 input_features 的存在与结构正确。
- 模型加载：loader.py 读取配置、下载/解析权重、权重清洗与量化、初始化模型参数。
- 运行时适配器：runtime.py 定义 STTRuntimeAdapter 抽象，约束模型特定的特征提取与解码策略。
- 协议与结果：protocol.py 定义 TranscriptionResult 与 TranscriptionSegment 的数据结构。

**章节来源**
- [vllm_metal/stt/whisper/transcriber.py:43-378](file://vllm_metal/stt/whisper/transcriber.py#L43-L378)
- [vllm_metal/stt/qwen3_asr/transcriber.py:18-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L18-L86)
- [vllm_metal/stt/audio.py:55-420](file://vllm_metal/stt/audio.py#L55-L420)
- [vllm_metal/stt/serve.py:19-61](file://vllm_metal/stt/serve.py#L19-L61)
- [vllm_metal/stt/loader.py:21-105](file://vllm_metal/stt/loader.py#L21-L105)
- [vllm_metal/stt/runtime.py:28-78](file://vllm_metal/stt/runtime.py#L28-L78)
- [vllm_metal/stt/protocol.py:9-31](file://vllm_metal/stt/protocol.py#L9-L31)

## 架构总览
下图展示了 STT 测试的总体架构与关键交互：测试驱动音频预处理、模型加载、转录执行与结果验证，服务边界适配器负责请求归一化，运行时适配器负责特征提取与解码策略。

```mermaid
graph TB
subgraph "测试层"
TS["STT 基础测试<br/>test_stt.py"]
TServe["服务边界测试<br/>test_stt_serve.py"]
TTrans["转录编排测试<br/>test_transcribe.py"]
TQwen["Qwen3-ASR 测试<br/>test_qwen3_asr.py"]
TWhisper["Whisper 测试<br/>test_whisper.py"]
TV1["v1 集成测试<br/>test_v1_stt_integration.py"]
end
subgraph "STT 核心"
Audio["音频处理<br/>audio.py"]
Loader["模型加载<br/>loader.py"]
WTrans["Whisper 转录器<br/>whisper/transcriber.py"]
QTrans["Qwen3-ASR 转录器<br/>qwen3_asr/transcriber.py"]
Serve["服务边界适配<br/>serve.py"]
RTA["运行时适配器<br/>runtime.py"]
Proto["协议与结果<br/>protocol.py"]
end
TS --> Audio
TServe --> Serve
TTrans --> WTrans
TTrans --> Loader
TQwen --> QTrans
TQwen --> Loader
TWhisper --> WTrans
TV1 --> RTA
TV1 --> WTrans
TV1 --> QTrans
WTrans --> Proto
QTrans --> Proto
```

**图表来源**
- [tests/test_stt.py:1-245](file://tests/test_stt.py#L1-L245)
- [tests/test_stt_serve.py:1-73](file://tests/test_stt_serve.py#L1-L73)
- [tests/test_transcribe.py:1-354](file://tests/test_transcribe.py#L1-L354)
- [tests/test_qwen3_asr.py:1-550](file://tests/test_qwen3_asr.py#L1-L550)
- [tests/test_whisper.py:1-161](file://tests/test_whisper.py#L1-L161)
- [tests/test_v1_stt_integration.py:1-654](file://tests/test_v1_stt_integration.py#L1-L654)
- [vllm_metal/stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [vllm_metal/stt/loader.py:1-105](file://vllm_metal/stt/loader.py#L1-L105)
- [vllm_metal/stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)
- [vllm_metal/stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)
- [vllm_metal/stt/serve.py:1-61](file://vllm_metal/stt/serve.py#L1-L61)
- [vllm_metal/stt/runtime.py:1-78](file://vllm_metal/stt/runtime.py#L1-L78)
- [vllm_metal/stt/protocol.py:1-31](file://vllm_metal/stt/protocol.py#L1-L31)

## 详细组件分析

### STT 服务测试（请求归一化）
- 目标：验证 STT 服务边界请求归一化逻辑，确保 input_features 的存在与结构正确，拒绝缺失或空的 mm_features。
- 关键点：
  - 归一化将 vLLM 的多模态特征包装为 STTRequestInput。
  - 缺失 input_features 或 mm_features 时抛出带请求 ID 的错误。
  - 正常路径返回 STTRequestInput，包含 req_id、prompt_token_ids 与 input_features。
- 测试用例设计：
  - 归一化多模态特征规格。
  - 拒绝空 mm_features。
  - 拒绝缺失 input_features。
  - 拒绝包装为 None 的 input_features。

```mermaid
sequenceDiagram
participant Test as "测试用例"
participant Adapter as "VLLMSTTRequestAdapter"
participant Input as "STTRequestInput"
Test->>Adapter : "from_vllm_request(request)"
Adapter->>Adapter : "_extract_input_features(req_id, mm_features)"
alt "mm_features 为空"
Adapter-->>Test : "抛出 ValueError(含 req_id)"
else "input_features 为 None"
Adapter-->>Test : "抛出 ValueError(含 req_id)"
else "正常"
Adapter-->>Input : "构造 STTRequestInput"
Test-->>Test : "断言字段正确"
end
```

**图表来源**
- [tests/test_stt_serve.py:15-73](file://tests/test_stt_serve.py#L15-L73)
- [vllm_metal/stt/serve.py:19-61](file://vllm_metal/stt/serve.py#L19-L61)

**章节来源**
- [tests/test_stt_serve.py:1-73](file://tests/test_stt_serve.py#L1-L73)
- [vllm_metal/stt/serve.py:1-61](file://vllm_metal/stt/serve.py#L1-L61)

### 转录测试（Whisper）
- 目标：验证 Whisper 转录编排、提示词编码、解码选项解析、分片策略与贪心解码。
- 关键点：
  - 语言与任务校验：支持多语言与任务，英文模型限制翻译与非英文语言。
  - 提示词截断：超过最大长度时截断并保留起始标记。
  - 分片策略：当禁用分片或超过 Whisper 窗口时抛出错误；启用时按能量静音点切分。
  - 贪心解码：支持带时间戳与不带时间戳的解码，返回 token 流。
  - 时间戳段提取：从 token 中解析段落起止时间与文本。
- 测试用例设计：
  - 语言与任务解析与校验。
  - 提示词编码与截断。
  - 分片策略边界条件（禁用分片、超过窗口、能量切分）。
  - 贪心解码输出类型与带时间戳行为。
  - 时间戳段提取与偏移量处理。

```mermaid
flowchart TD
Start(["开始 transcribe"]) --> Load["加载/转换音频"]
Load --> Duration["计算总时长"]
Duration --> ChunkPolicy{"是否启用分片?"}
ChunkPolicy --> |否| ValidateWindow{"是否超过 Whisper 窗口?"}
ValidateWindow --> |是| Error["抛出错误"]
ValidateWindow --> |否| SingleChunk["单块处理"]
ChunkPolicy --> |是| Split["按能量静音点切分"]
Split --> Encode["编码为梅尔谱并 pad/trim"]
SingleChunk --> Encode
Encode --> Decode["贪心解码"]
Decode --> WithTS{"with_timestamps?"}
WithTS --> |是| Extract["提取时间戳段"]
WithTS --> |否| Join["拼接文本"]
Extract --> Result(["返回 TranscriptionResult"])
Join --> Result
```

**图表来源**
- [tests/test_transcribe.py:107-354](file://tests/test_transcribe.py#L107-L354)
- [vllm_metal/stt/whisper/transcriber.py:106-378](file://vllm_metal/stt/whisper/transcriber.py#L106-L378)
- [vllm_metal/stt/audio.py:371-420](file://vllm_metal/stt/audio.py#L371-L420)
- [vllm_metal/stt/protocol.py:23-31](file://vllm_metal/stt/protocol.py#L23-L31)

**章节来源**
- [tests/test_transcribe.py:1-354](file://tests/test_transcribe.py#L1-L354)
- [vllm_metal/stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)
- [vllm_metal/stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [vllm_metal/stt/protocol.py:1-31](file://vllm_metal/stt/protocol.py#L1-L31)

### Qwen3 ASR 测试
- 目标：验证 Qwen3-ASR 模型配置适配、CNN 输出长度、音频编码器形状、注意力与缓存、权重清洗映射、语言模型前向与解码、后处理输出与集成路径。
- 关键点：
  - 配置适配：从上游配置映射到本地 MLX 配置，保留本地默认值。
  - CNN 输出长度：3x 卷积 stride-2 的帧长度计算。
  - 音频编码器：支持单块与多块输入，输出形状正确。
  - 注意力：GQA 头数与缓存形状校验。
  - 权重清洗：去除前缀、映射模型到语言模型、跳过 lm_head（当 tie_word_embeddings=True）、转置卷积权重、按 dtype 转换。
  - 语言模型：prefill 与 decode_step 形状校验。
  - 模型：encode、prefill、decode_step 端到端。
  - 后处理：从输出文本中提取 <asr_text> 与 之间的内容。
  - 集成：运行时适配器的特征提取、解码策略与 EOT 处理。
- 测试用例设计：
  - 配置适配与默认值保留。
  - CNN 输出长度与边界条件。
  - 音频编码器输出形状。
  - 注意力头数与缓存扩展。
  - 权重清洗映射与 dtype 转换。
  - 语言模型前向与增量解码。
  - 模型 encode/prefill/decode_step。
  - 后处理输出提取。
  - 集成路径：特征提取、解码、EOT 附加。

```mermaid
classDiagram
class Qwen3ASRConfig {
+from_vllm_config()
+cnn_output_length()
+feat_extract_output_length()
}
class AudioEncoder {
+__call__(mel) mx.array
}
class Qwen3Attention {
+__call__(x, cache) tuple
}
class Qwen3LM {
+forward_embeds(embeds, cache) tuple
+decode_step(token_input, cache) tuple
}
class Qwen3ASRModel {
+encode(mel) mx.array
+prefill(tokens, audio_emb) tuple
+decode_step(token_input, cache) tuple
+sanitize(weights) dict
}
class Qwen3ASRTranscriber {
+greedy_decode_tokens(audio_features, prompt_token_ids, max_tokens) list
+post_process_output(text) str
}
Qwen3ASRModel --> Qwen3ASRConfig : "使用"
Qwen3ASRModel --> AudioEncoder : "包含"
Qwen3ASRModel --> Qwen3LM : "包含"
Qwen3ASRTranscriber --> Qwen3ASRModel : "依赖"
```

**图表来源**
- [tests/test_qwen3_asr.py:34-550](file://tests/test_qwen3_asr.py#L34-L550)
- [vllm_metal/stt/qwen3_asr/transcriber.py:18-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L18-L86)

**章节来源**
- [tests/test_qwen3_asr.py:1-550](file://tests/test_qwen3_asr.py#L1-L550)
- [vllm_metal/stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)

### Whisper 测试（权重清洗与缓存路径）
- 目标：验证 Whisper 模型权重清洗、卷积权重转置、位置嵌入跳过、dtype 转换与解码缓存一致性。
- 关键点：
  - 权重清洗：HuggingFace 键名重命名、跳过 encoder.embed_positions、卷积权重转置、dtype 转换。
  - 解码缓存：prefill 与增量解码路径、多 token 增量解码、缓存长度一致性校验。
- 测试用例设计：
  - 键名重命名与跳过。
  - 卷积权重转置。
  - dtype 转换。
  - 缓存路径：单 token、多 token、与全量解码一致性。

**章节来源**
- [tests/test_whisper.py:1-161](file://tests/test_whisper.py#L1-L161)

### STT 集成测试（v1）
- 目标：验证 vLLM v1 运行器中的 STT 集成路径，包括运行时适配器、采样参数校验、音频特征提取、解码策略与请求生命周期管理。
- 关键点：
  - WhisperRuntimeAdapter：解码委托给 transcriber，附加 EOT；特征提取支持 numpy/torch 输入并进行形状转换。
  - Qwen3ASRRuntimeAdapter：从配置获取 EOT，特征提取 2D/3D 形状处理，解码时提取 <asr_text> 内容并附加 EOT。
  - 采样参数校验：仅接受 temperature=0 的贪心策略。
  - 请求生命周期：新请求批量输出、缓存请求附加 EOT、完成请求清理状态、空批处理直接返回。
  - KV 缓存：STT 路径返回固定规格与块大小常量。
- 测试用例设计：
  - Whisper 与 Qwen3-ASR 运行时适配器行为。
  - 特征提取输入格式与形状校验。
  - 采样参数校验与错误传播。
  - 请求生命周期与状态管理。
  - KV 缓存规格与块大小。
  - 端到端：真实 Whisper 模型解码静音音频。

```mermaid
sequenceDiagram
participant Runner as "MetalModelRunner"
participant Adapter as "STTRuntimeAdapter"
participant Transcriber as "Whisper/Qwen3ASRTranscriber"
participant Model as "Whisper/Qwen3ASRModel"
Runner->>Adapter : "extract_audio_features(input_features)"
Adapter->>Model : "encode(mel)"
Model-->>Adapter : "audio_features"
Runner->>Adapter : "decode_tokens(audio_features, prompt_token_ids)"
Adapter->>Transcriber : "greedy_decode_tokens(...)"
Transcriber->>Model : "decode/prefill + decode_step"
Model-->>Transcriber : "logits"
Transcriber-->>Adapter : "tokens"
Adapter-->>Runner : "tokens + EOT"
Runner-->>Runner : "更新 _pending_output / 状态"
```

**图表来源**
- [tests/test_v1_stt_integration.py:33-654](file://tests/test_v1_stt_integration.py#L33-L654)
- [vllm_metal/stt/runtime.py:28-78](file://vllm_metal/stt/runtime.py#L28-L78)
- [vllm_metal/stt/whisper/transcriber.py:193-309](file://vllm_metal/stt/whisper/transcriber.py#L193-L309)
- [vllm_metal/stt/qwen3_asr/transcriber.py:39-72](file://vllm_metal/stt/qwen3_asr/transcriber.py#L39-L72)

**章节来源**
- [tests/test_v1_stt_integration.py:1-654](file://tests/test_v1_stt_integration.py#L1-L654)
- [vllm_metal/stt/runtime.py:1-78](file://vllm_metal/stt/runtime.py#L1-L78)

### STT 基础测试（音频与数据类型）
- 目标：验证 STT 数据类型、配置与音频管道，包括梅尔谱形状与数值范围、STFT 与汉宁窗、RMS 能量、音频加载回退与超时、音频时长与分片策略。
- 关键点：
  - log-mel 谱图：输出二维、默认梅尔带数、数值范围归一化。
  - STFT：频率轴长度正确。
  - 汉宁窗：对称性与峰值位置。
  - RMS 能量：部分窗口使用真实样本数。
  - 音频加载：librosa 优先，失败回退 ffmpeg；超时与非正超时参数校验。
  - 音频分片：短音频不切分、长音频按能量静音点切分、覆盖所有样本、避免过小块。
- 测试用例设计：
  - log-mel 谱图形状与范围。
  - STFT 频率轴长度。
  - 汉宁窗属性。
  - RMS 能量边界条件。
  - librosa 回退与 ffmpeg 超时。
  - 音频时长与分片策略。

**章节来源**
- [tests/test_stt.py:1-245](file://tests/test_stt.py#L1-L245)
- [vllm_metal/stt/audio.py:55-420](file://vllm_metal/stt/audio.py#L55-L420)

## 依赖分析
- 模块耦合：
  - WhisperTranscriber 依赖 audio.py（音频加载、分片、梅尔谱）、loader.py（模型加载）、protocol.py（结果结构）。
  - Qwen3ASRTranscriber 依赖 qwen3_asr 模型与 tokenizer，后处理依赖特殊标记。
  - 运行时适配器依赖具体模型与 transcriber，负责特征提取与解码策略。
  - 服务边界适配器依赖 serve.py 的请求归一化。
- 外部依赖：
  - transformers（WhisperTokenizer、FeatureExtractor）、huggingface_hub（模型下载）、librosa/ffmpeg（音频加载）。
- 潜在循环依赖：
  - 测试文件与核心模块单向依赖，无循环。

```mermaid
graph TB
W["whisper/transcriber.py"] --> A["audio.py"]
W --> L["loader.py"]
W --> P["protocol.py"]
Q["qwen3_asr/transcriber.py"] --> L
RT["runtime.py"] --> W
RT --> Q
S["serve.py"] --> RT
```

**图表来源**
- [vllm_metal/stt/whisper/transcriber.py:17-30](file://vllm_metal/stt/whisper/transcriber.py#L17-L30)
- [vllm_metal/stt/qwen3_asr/transcriber.py:12-13](file://vllm_metal/stt/qwen3_asr/transcriber.py#L12-L13)
- [vllm_metal/stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [vllm_metal/stt/loader.py:1-105](file://vllm_metal/stt/loader.py#L1-L105)
- [vllm_metal/stt/protocol.py:1-31](file://vllm_metal/stt/protocol.py#L1-L31)
- [vllm_metal/stt/runtime.py:1-78](file://vllm_metal/stt/runtime.py#L1-L78)
- [vllm_metal/stt/serve.py:1-61](file://vllm_metal/stt/serve.py#L1-L61)

**章节来源**
- [vllm_metal/stt/whisper/transcriber.py:1-378](file://vllm_metal/stt/whisper/transcriber.py#L1-L378)
- [vllm_metal/stt/qwen3_asr/transcriber.py:1-86](file://vllm_metal/stt/qwen3_asr/transcriber.py#L1-L86)
- [vllm_metal/stt/audio.py:1-420](file://vllm_metal/stt/audio.py#L1-L420)
- [vllm_metal/stt/loader.py:1-105](file://vllm_metal/stt/loader.py#L1-L105)
- [vllm_metal/stt/protocol.py:1-31](file://vllm_metal/stt/protocol.py#L1-L31)
- [vllm_metal/stt/runtime.py:1-78](file://vllm_metal/stt/runtime.py#L1-L78)
- [vllm_metal/stt/serve.py:1-61](file://vllm_metal/stt/serve.py#L1-L61)

## 性能考虑
- 音频处理：
  - 使用向量化 STFT 与 as_strided 构建帧矩阵，避免 Python 循环，提升频谱计算效率。
  - LRU 缓存梅尔滤波器，重复计算相同参数时复用结果。
- 解码：
  - Whisper/Qwen3-ASR 使用增量解码与 KV 缓存，减少重复计算。
  - 通过提示词截断与上下文窗口限制，控制解码长度。
- I/O：
  - librosa 优先加载音频，失败回退 ffmpeg；合理设置超时避免长时间阻塞。
- 内存：
  - 长音频按能量静音点切分，避免一次性加载过长音频导致内存压力。

[本节为通用性能建议，不直接分析具体文件]

## 故障排查指南
- 语言与任务错误：
  - 英文模型不支持翻译或非英文语言；任务必须为 transcribe/translate。
- 分片策略错误：
  - 禁用分片但音频超过 Whisper 窗口时抛出错误；max_audio_clip_s 超过窗口时抛出错误。
- 音频加载错误：
  - ffmpeg 未安装或超时；非正超时参数；librosa 加载失败回退 ffmpeg。
- 特征提取错误：
  - 输入维度不正确（1D/4D）；Qwen3-ASR 期望 2D/3D，Whisper 期望 2D/3D 并进行形状转换。
- 采样参数错误：
  - v1 集成路径仅支持 temperature=0 的贪心策略。
- 运行时适配器错误：
  - Qwen3-ASR 解码需要非空 prompt_token_ids；Whisper 解码空提示时返回空 token 流。

**章节来源**
- [tests/test_transcribe.py:178-288](file://tests/test_transcribe.py#L178-L288)
- [tests/test_stt.py:122-173](file://tests/test_stt.py#L122-L173)
- [tests/test_v1_stt_integration.py:188-220](file://tests/test_v1_stt_integration.py#L188-L220)
- [vllm_metal/stt/whisper/transcriber.py:234-256](file://vllm_metal/stt/whisper/transcriber.py#L234-L256)
- [vllm_metal/stt/qwen3_asr/transcriber.py:39-49](file://vllm_metal/stt/qwen3_asr/transcriber.py#L39-L49)

## 结论
本测试文档系统性地覆盖了 vLLM Metal STT 模块的测试策略与用例设计，从音频预处理、模型加载、转录编排到服务边界与 v1 集成路径，确保语音输入处理、音频预处理与转录结果验证的正确性与稳定性。通过分层测试与边界条件覆盖，能够有效发现并定位问题，保障 STT 在不同模型与场景下的可靠性。

[本节为总结性内容，不直接分析具体文件]

## 附录

### STT 测试编写指南
- 音频数据准备：
  - 使用短音频（如 1-3 秒）进行基础功能验证；使用长音频（>30 秒）验证分片策略与能量静音点切分。
  - 准备静音音频用于测试解码稳定性。
- 测试环境配置：
  - 确保安装 ffmpeg；在 CI 中设置固定随机种子以保证可重复性。
  - 对于 Qwen3-ASR 集成测试，设置模型路径与音频路径环境变量以运行真实模型加载与解码。
- 结果评估方法：
  - 文本完整性：非空文本、无多余空白。
  - 时间戳段：起止时间与段 id 正确，偏移量与段 id 偏移正确。
  - 形状与类型：梅尔谱、编码特征、解码 token 流形状与类型符合预期。
  - 错误处理：对非法输入与边界条件抛出明确错误并包含请求上下文。

**章节来源**
- [tests/conftest.py:13-44](file://tests/conftest.py#L13-L44)
- [tests/test_qwen3_asr.py:467-550](file://tests/test_qwen3_asr.py#L467-L550)
- [tests/test_transcribe.py:339-354](file://tests/test_transcribe.py#L339-L354)