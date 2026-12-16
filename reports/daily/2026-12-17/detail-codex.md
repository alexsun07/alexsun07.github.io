---
title: "AI News Feed · 2026-12-17 · 详细报告 · GPT-6.2 Sol"
period: daily
kind: detail
date: 2026-12-17
window_start: 2026-12-16T06:00:00+08:00
window_end: 2026-12-17T06:00:00+08:00
writer: codex
model: "GPT-6.2 Sol"
---

## 重点方向

### TikTok 让多张 PCIe GPU 从共享内存复用检索请求的前缀 KV {#a1}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-vllm-gr-onetrans-production-serving) · 发布时间 2026-12-16 · 博客
- 其他链接：[前缀缓存设计](https://vllm.ai/blog/2026-12-16-vllm-gr-onetrans-production-serving#:~:text=Sharing%20prefix%20KV%20across%20GPUs)

TikTok 在 vLLM-GR 上部署 OneTrans，将用户按一致性哈希路由到服务副本，由副本内的多张 GPU 从同一个队列取批次。没有 NVLink 的副本用共享主机内存保存完整的前缀 KV 页，单卡 HBM 则保存热块。同一用户的后续请求即使分到另一张卡，也能通过偏移量找到共享页，并在同一轮 prefill 中逐层异步搬回 KV，与新后缀的 attention 重叠。

在单张 H20 的测试里，KV 页大小为 128 token，命中主机缓存比命中本地 HBM 增加 0.27–3.85 ms 的平均 EngineCore 批次延迟。输入历史为 4K token、batch size 为 4 时，整段前缀命中主机缓存将延迟从 103.83 ms 降到 37.75 ms。

### PyTorch 将 CUDA Graph 中的 kernel 映射回模型层名 {#a2}

- 来源：[PyTorch Blog](https://pytorch.org/blog/performant-profiling-mapping-cuda-graph-kernels-to-fully-qualified-pytorch-layer-names/) · 发布时间 2026-12-16 · 博客
- 其他链接：[实现 PR](https://github.com/pytorch/pytorch/pull/187061)

PyTorch 的 Inductor 在编译和图捕获时记录 kernel 对应的模块全限定名，以 CUDA 13.1 提供的持久图节点 ID 为键。采样结束后用同一 ID 将名称并入 trace，融合多个算子的 Triton kernel 会列出参与融合的层名。博客称映射不会为模型的运行路径增加开销。该功能面向训练和推理，支持 Nsight Systems 和 PyTorch Profiler，需 CUDA 13.1 或更新版本及 `cuda-python`，正在集成到 SGLang、TensorRT-LLM 和 vLLM。

### CoKV 让数据并行 rank 共享前缀目录，各自负责不同的 KV 页 {#a3}

- 来源：[CoKV 预印本](https://arxiv.org/abs/2612.23532) · 发布时间 2026-12-15 · 论文

CoKV 把前缀查询与 KV 页的存放位置分开。每个数据并行 rank 都维护一致的前缀目录，每个页由一个 rank 负责跨存储层保存和从主机载入，再通过 NVLink 等 GPU 互连分发。这样可以合用多张 GPU 的 PCIe 带宽，共享前缀只存一份，调度请求时也能独立选择计算 rank。

作者在八张 NVIDIA B200 上用真实 coding agent 请求 trace 服务 GLM-5.3，与 SGLang HiCache 和模拟的 LMCache 相比，prefill 吞吐最高提高 37%，P95 TTFT 最多降到五分之一。

### FlashFix 用 SmartNIC 同步备用节点，在分布式训练中热替换故障节点 {#a4}

- 来源：[FlashFix 预印本](https://arxiv.org/abs/2612.24905) · 发布时间 2026-12-15 · 论文

FlashFix 通过 SmartNIC 在 GPU 关键路径之外把归约后的梯度镜像到备用节点，由备用节点执行同样的优化器更新。如果故障打断训练步，系统利用 Adam 等优化器的可逆性回退这一步，使各节点回到一致状态，再把备用节点接入当前任务，只修复受影响的节点间连接。作者在六个视觉和语言模型上测得 0.4–14.1 秒的恢复时间，相当于对照系统的 3.2–38 倍恢复速度，无故障时的训练额外开销低于 4%。

### Hugging Face 重写 Tokenizers 的编码热路径，单线程吞吐最高提高到原来的 50 倍 {#a5}

- 来源：[Hugging Face Blog](https://huggingface.co/blog/tokenizers-v1-release) · 发布时间 2026-12-16 · 版本发布

Hugging Face 在 Tokenizers 1.0 中用 SIMD 加速预分词，用 perfect hashing 压缩词表查找，并在 BPE 合并前加入缓存、复用临时缓冲区。官方对比 0.23.3，称单线程编码吞吐最高达到旧版的 50 倍。在 FineWeb 和对话语料的比对中，99.99% 的编码产生相同的 token ID，差异主要集中在 BERT 风格 tokenizer 的部分低频文字系统，与标点和 Unicode 表更新有关。

### llama.cpp 让 MoE 专家缓存可在计算图内完成查找和填充 {#a6}

- 来源：[llama.cpp 发布说明](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) · 发布时间 2026-12-16 · 版本发布
- 其他链接：[图内缓存操作](https://github.com/ggml-org/llama.cpp/pull/33963)、[复用 prefill 缓冲区](https://github.com/ggml-org/llama.cpp/pull/33473)、[流水线 direct I/O](https://github.com/ggml-org/llama.cpp/pull/33698)

llama.cpp 在小 ubatch 下将 MoE 专家缓存的查找和填充移入计算图。该缓存还会在 decode 时复用 prefill 的大块临时空间，并支持流水线式 direct I/O 读取专家权重。

### TikTok 改用打包的 gRPC 请求和响应降低 OneTrans 的检索延迟 {#a7}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-vllm-gr-onetrans-production-serving) · 发布时间 2026-12-16 · 博客
- 其他链接：[低开销请求路径](https://vllm.ai/blog/2026-12-16-vllm-gr-onetrans-production-serving#:~:text=A%20Low%2DOverhead%20Serving%20Path)

vLLM-GR 通过 gRPC 和 Protobuf 传入打包的 token ID，前端用零拷贝 NumPy view 读取，输出则打包为连续的 token ID 和分数数组。团队在单张 H20 上用随机初始化的 Qwen3-MoE 测试，每批 4 个请求，每个请求输入 4K token、返回约 1,000 个候选。独立 EngineCore 进程的条件下，客户端平均往返延迟由 HTTP／JSON 的 152 ms 降到 gRPC 的 114 ms。前端和 EngineCore 放进同一进程后，团队估计还能再省约 2 ms。

### FlashInfer 可在无 GPU 的进程中预编译稀疏 MLA decode kernel {#a8}

- 来源：[FlashInfer 发布说明](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8) · 发布时间 2026-12-16 · 版本发布
- 其他链接：[PrimTS 预编译 PR](https://github.com/flashinfer-ai/flashinfer/pull/10730)

FlashInfer 为实验性的 PrimTS sparse MLA decode kernel 增加预编译入口 `precompile_prims_ts_sparse_mla_decode`，可在无 GPU 的 worker 进程中先完成编译，启动推理服务时直接使用已编译的 kernel。

### FlashInfer 为 RTX PRO 6000 增加 W4A4 MegaMoE 路径 {#a9}

- 来源：[FlashInfer 发布说明](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8) · 发布时间 2026-12-16 · 版本发布
- 其他链接：[SM120 MegaMoE PR](https://github.com/flashinfer-ai/flashinfer/pull/10367)

FlashInfer 在 SM120 上为专家并行的 MegaMoE 增加 `nosync` W4A4 路径，支持 MXFP4 和 NVFP4 格式。

### LMCache 的 Mooncake 后端支持写入 NVMe-oF SSD 池 {#a10}

- 来源：[LMCache 发布说明](https://github.com/LMCache/LMCache/releases/tag/v0.6.0rc2) · 发布时间 2026-12-16 · 版本发布
- 其他链接：[NVMe-oF 写入 PR](https://github.com/LMCache/LMCache/pull/7114)

LMCache 在多进程模式的 Mooncake 后端加入向 NVMe over Fabrics SSD 池写入缓存的支持。

## AMD 动态

### vLLM 在 MI355X 上把 Kimi K3.1 Pro 的 prefill 和 decode 拆到不同节点 {#b1}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · 发布时间 2026-12-16 · 博客
- 其他链接：[集群架构和成本测试](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x#:~:text=AgentX%20TCO%20Frontier%20and%20System%20Architecture)

团队在每节点八张 AMD Instinct MI355X 的集群上测试了五种 prefill／decode 配比。Prefill 固定按序列用 DCP8 切分 DSA 的 KV，以容纳 100 万 token 上下文。低延迟配置在 decode 一侧用 DCP1，MoRI-IO 先将切片经 RoCE 传到对应的卡，再通过节点内 xGMI 广播。高并发配置用 DCP8，并跳过 decode 节点已有的 DSA 前缀页。在一次多轮 1P2D 测试中，这让 RDMA 写入量中位数从 1,126 MiB 降至 668 MiB。

按 InferenceX 每 GPU 小时 \$1.50 的参考价格，40 卡的 2P3D 配置在 264 并发下达到每美元 6,308 万总 token、每用户 55.2 tok/s。16 卡的 1P1D 配置在 8 并发下达到每用户 335.3 tok/s、每美元 574 万总 token。总 token 包含已缓存输入。在可对齐的交互速度下，多节点配置比单节点的每 GPU 吞吐和每美元 token 数高 21.9%–48.4%。AgentX 吞吐扫描使用校准后的合成投机接受率，实际采样精度另用 GSM8K 验证。

### vLLM 用跨节点主机内存池为 Kimi K3.1 Pro 复用长前缀 {#b2}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · 发布时间 2026-12-16 · 博客
- 其他链接：[MoRI-UMBP 缓存测试](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x#:~:text=Trade%20host%20DRAM)

MoRI-UMBP 将 prefill 和 decode 节点的主机 DRAM 合成共享缓存层，每节点约贡献 1.8 TB。管理节点只追踪元数据，缓存数据经点对点 RDMA 搬运，并保留与同一前缀对应的 DSA KV、KDA 循环状态和 DSpark 滑窗 KV。在 40 卡、264 并发的 AgentX 测试中，主机缓存供应了 62.2% 的待查询 prefill token，GPU HBM 命中占 33.5%。配套的 Shortest-Prefill-First 按未命中后缀的长度排队。在受控 A/B 测试中，主机缓存命中请求的 TTFT 从 6.08 秒降到 4.42 秒。

### RCCL 为 DPX 模式合入分层 AllGather {#b3}

- 来源：[ROCm RCCL 合并 PR](https://github.com/ROCm/rocm-systems/pull/17475) · 发布时间 2026-12-16 · 其他

RCCL 为 DPX 模式加入分层 AllGather。数据走预先注册的 staging buffer，调用者无需对自己的缓冲区做对称内存注册。Scale-up 和 scale-in 两个通信域均使用远程写入，CU 按通信域分配。在 scale-up 域内直接做 AllGather，并把每个 CU 的 warp 分成推送和转发两组。

### vLLM 复制 Kimi K3.1 Pro 的共享专家权重，省去 EP8 prefill 前后的 TP 集合通信 {#b4}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · 发布时间 2026-12-16 · 博客
- 其他链接：[EP8 prefill 测试](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x#:~:text=Pairing%20Sequence%20Parallelism)、[此前的 FlyDSL MegaMoE EP](../2026-12-16/brief.md#b2)

这是 AITER FlyDSL MegaMoE EP 在具体部署中的后续应用。Kimi K3.1 Pro 在 MI355X 上单独启用 EP8 时，共享专家和合并后的 latent up-projection 仍做 TP8 切分，在每个 MoE block 前后增加了 all-gather 和 reduce-scatter。团队改为在每张卡复制这两组较小的权重，让各卡就地处理自己的 token 切片，再将大 batch 的路由专家 GEMM 切到 Large-M MXFP4 W4A4。

在 64 个请求、单请求输入 128K token、输出 100 token、并发为 16 的测试中，单独启用 EP8 使耗时从 420.0 增至 466.0 秒。复制权重并换用 W4A4 后，在约等量的 prefill KV 容量下，耗时中位数降至 358.1 秒。复制 BF16 共享专家权重需要每张卡额外约 20.1 GiB HBM，团队另做了缓冲区去重和临时工作区控制。

### SGLang 缩小 MI355X 上 DeepSeek V4 Pro 的 prefill chunk，恢复 FP8 EP16 配置的精度 {#b5}

- 来源：[SGLang 合并 PR](https://github.com/sgl-project/sglang/pull/58733) · 发布时间 2026-12-16 · 其他

SGLang 把两套 DeepSeek V4 Pro FP8 EP16 配置的 prefill chunk 从 131,072 降到 32,768 token，并把 MoRI dispatch 容量设为每个数据并行 rank 4,096 token，使 BF16 中间缓冲小于 2 GiB。提交者在独立测试中发现，gfx950 上两阶段 AITER FP8 MoE 在大规模 padding 后会把部分有效输出写成零。缩小 chunk 绕开了该问题，底层 kernel 的缺陷仍待调查。

在使用相同代码基线和镜像的 GSM8K 测试里，关闭 MTP 时准确率从 40.7% 恢复到 95.8%，开启 MTP 时从 16.6% 恢复到 95.5%。由于匹配基线在精度检查时停止，PR 未给出这次改动对吞吐的单独影响。

### vLLM 在 MI355X 上融合 Kimi K3.1 Pro 的投机验证和 gated RMSNorm {#b6}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · 发布时间 2026-12-16 · 博客
- 其他链接：[高并发解码测试](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x#:~:text=Throughput%20regime%3A%20rollback%2Dsafe%20KDA%20verification)

Kimi K3.1 Pro 在高并发配置下每步起草 4 个 token。KDA 的 RecoverSSM 保留一份 FP32 循环状态快照，验证 5 个 token 的窗口时记录紧凑增量，再只重放接受的前缀。团队把 FlyDSL 验证过程与 gated RMSNorm 合进一个 kernel，省去归一化之前的 HBM 往返。在 8–96 个请求的测试里，单层延迟比未融合的 Triton 路径低 45.9%–59.7%，96 个请求时从 71.41 µs 降到 28.81 µs。

### SGLang 在 MI355X 上融合 Ergo 的专家归一化与加权归约 {#b7}

- 来源：[SGLang 合并 PR](https://github.com/sgl-project/sglang/pull/58696) · 发布时间 2026-12-16 · 其他

SGLang 在 gfx950 的 Ergo BF16 all-reduce EP 路径上，用一个 Triton kernel 完成每个路由专家的 RMSNorm 和加权 top-k 求和。此前在 8,192 token 时，写入再读回八个路由槽会为每个 rank 的每层 MoE 产生约 2 GiB 中间流量。单卡 MI355X、EP8 分片和合成专家输出的测试里，8,192 token 的 finalize 耗时中位数从 562.16 µs 降到 66.95 µs。八卡端到端测试中，使用随机的 8,192 输入／1,024 输出 token 和 32 并发，启用 DSpark 时总吞吐提高 7.04%。

### RCCL 为不完整支持 RDMA 操作的网卡加入 IB-CAST GIN 兼容模式 {#b8}

- 来源：[ROCm RCCL 合并 PR](https://github.com/ROCm/rocm-systems/pull/17700) · 发布时间 2026-12-16 · 其他

RCCL 的 IB-CAST GIN 增加 write-only 模式，在网卡的 RDMA READ 或 FETCH_AND_ADD 能力探测失败时自动选用。该模式通过 RDMA WRITE、WRITE_WITH_IMM 和对端 CPU 处理模拟 GIN 的 Get 和 Signal 操作。提交者报告，两节点上选取的 10 项 GIN 测试在原生和 write-only 模式下均通过。另有一项 all-to-all 性能测试在两种模式下都报告了相同数量的错误值。

### AMD Silo AI 用 23 种语言测试模型在明确国家后的回答一致性 {#b9}

- 来源：[AMD Blog](https://www.amd.com/en/blogs/2026/amd-silo-ai-develops-an-evaluation-set-to-test-cultural-robustne.html) · 发布时间 2026-12-16 · 博客

AMD Silo AI 介绍了与 OpenEuroLLM、DeployAI 合作伙伴构建的跨文化评测，覆盖饮食、教育、工作和社交习惯。Cultural Signal Purity 衡量未指定国家时答案随提问语言的变化，以及指定同一国家后换语言提问时答案的一致程度。AMD 测试了六个家族的 18 个指令模型，覆盖 23 种语言和九种书写系统。Llama 3.1 70B 得分最高，Qwen3.5-122B 则低于 Mistral Small 3.1 24B。

### LMCache 提供与 ROCm 7.2.4 绑定的预编译 wheel {#b10}

- 来源：[LMCache ROCm 发布说明](https://github.com/LMCache/LMCache/releases/tag/v0.6.0rc2-rocm-torch210) · 发布时间 2026-12-16 · 版本发布

LMCache 为 v0.6.0rc2 提供 AMD ROCm wheel。该构建绑定 ROCm 7.2.4、AMD PyTorch 2.10.0 的 `3d3aa833` 构建、Python 3.12 和 x86-64，使用 C++11 ABI。项目在 AMD 的 Ubuntu 24.04 ROCm PyTorch 容器中构建并测试。

## 业界要闻

### Gemini Live Duplex 1 能在说话时继续听音频和看实时画面 {#c1}

- 来源：[Google 公告](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-live-duplex-1/) · 发布时间 2026-12-16 · 模型发布
- 其他链接：[全双工模型介绍](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-live-duplex-1/#:~:text=Powering%20natural%2C%20real%2Dtime%20audio%2Dvisual%20conversations)

Google 发布以英语为主要优化对象的 Gemini Live Duplex 1。模型同时处理输入音频、实时视频和自身语音输出，能在用户说话时给出简短回应，也能被打断或主动插话。用户授权后，模型在说话时仍能根据摄像头或共享屏幕里的变化调整回答。Google 公布的 Full-Duplex-Bench v1.5 四项平均分为 88.4%。模型可在 Google AI Studio 试用，也可通过 Live Interactions API 的 WebRTC 和 WebSocket 接入。

### Google 向获批伙伴开放网络防御模型 Gemini Titanium {#c2}

- 来源：[Google 公告](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-titanium-frontier-cyber-defense/) · 发布时间 2026-12-16 · 模型发布

Google 发布面向网络防御的 Gemini Titanium，由 Fairwind 项目新设的 Beacon 层向通过额外审核的伙伴提供。Google 也已开始向部分内部安全团队部署。Google Security Operations 团队在基于真实客户告警和模拟事件的评测中，报告告警判断准确率为 85.2%，模拟根因分析准确率为 79.9%，运行速度为此前得分最高模型的 2.3 倍以上。

### Anthropic 与 Arm 将 Model Hardware Standard 扩展到联网设备群 {#c3}

- 来源：[Anthropic 公告](https://www.anthropic.com/news/model-hardware-standard-arm) · 发布时间 2026-12-16 · 行业动态

Anthropic、Arm 和 HHMI Janelia 扩展处于研究预览阶段的 Model Hardware Standard。获授权的 agent 可以在网络上发现并操作来自不同厂商的设备，按设备施加安全限制。Arm 的工作也覆盖内存和功耗受限的芯片，温度传感器可直接运行该接口，无需额外电脑转发读数。Infineon 正在为芯片加入兼容支持，AWS 正在为开源的 Strands Agents 加入这一标准。三方正准备将标准开源。

### Gemini Live 1 开始为移动端 Gemini Live 和多语言语音 agent 提供服务 {#c4}

- 来源：[Google 公告](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-live-duplex-1/) · 发布时间 2026-12-16 · 模型发布
- 其他链接：[Gemini Live 1 模型介绍](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-live-duplex-1/#:~:text=Scaling%20voice%20agents%20with%20Gemini%20Live%201)

Google 发布支持 70 多种语言、2,000 多种声音的 Gemini Live 1，并开始在移动端 Gemini App 推出。模型能边说话边执行多步函数调用。在 Google 公布的 Sierra Tau-Bench 3.0 Voice 结果中，任务完成率从上一代的 79.2% 提高到 88.0%。API 支持隐式上下文缓存，缓存的输入 token 享受 95% 折扣。

### DeepSeek-V4.1-Flash-1214 在 Requesty 的 Go 编码测试中并列第四 {#c5}

- 来源：[Requesty 测试报告](https://www.requesty.ai/blog/deepseek-v4-1-flash-1214-coding-benchmark) · 发布时间 2026-12-16 · 博客
- 其他链接：[此前的模型发布](../2026-12-15/brief.md#c1)

这是 DeepSeek-V4.1-Flash-1214 发布后的独立测试。Requesty 从自家 Go 后端提取 129 项实际改动，在统一的 agent harness 和最多 80 轮的限制下，用隐藏测试判定任务是否完成。1214 解决 113 项，完成率为 87.6%，与 Claude Sonnet 5.5 和 GPT-6 Astra 并列第四。在相同任务上比 1017 版高约 15 个百分点，按 Requesty 的运行账单，每完成一项任务的成本为 \$0.13。

### NVIDIA 开放 Kumo-Labs TLP 权重，让语言模型可结合表格和字段说明做分类 {#c6}

- 来源：[NVIDIA 团队发布帖](https://huggingface.co/blog/nvidia/nvidia-kumo-labs-tabular-language-prediction-model) · 发布时间 2026-12-15 · 模型发布
- 其他链接：[模型权重](https://huggingface.co/nvidia/Kumo-Labs-Tabular-Language-Predictor)、[模型代码](https://github.com/NVIDIA/structured-data-models)

Kumo-Labs TLP 由 KumoTabular 编码器、一个小型投影器和 Nemotron 3 Nano 组成。编码器读取带标签的表格行和待预测行，投影器把表示送进语言模型，占用的 token 数固定。字段、数据和任务说明另外以文本输入。团队称，加入相关说明后，达到相近准确率所需的示例行更少。该研究模型只用合成数据做预训练，权重以允许商用的 OpenMDW-1.1 许可开放。

### NVIDIA 把签名的 agent skills 作为 OCI 包分发，并开放打包规范 {#c7}

- 来源：[NVIDIA Developer Blog](https://developer.nvidia.com/blog/making-agentic-artifact-distribution-more-secure-with-verifiable-oci-packaged-skills/) · 发布时间 2026-12-16 · 产品

NVIDIA 在 NGC Catalog Registry 上提供带版本和签名的 OCI skill 包。组织可以把获批版本复制到内部 registry。验证时分别检查外层 OCI 包和包内 skill 的签名，发布者还可关联评测报告和软件物料清单。NVIDIA 开放了 Agent Package Specification，供其他 registry 和 agent 运行框架采用。

### Google Flow 的 agent 开始在同一对话里制作和修改多镜头视频 {#c8}

- 来源：[Google Labs 公告](https://blog.google/innovation-and-ai/models-and-research/google-labs/google-flow-agent-preview/) · 发布时间 2026-12-15 · 产品

Google Flow 开放新版视频制作 agent 的早期访问。用户可以在一条对话里规划分镜、生成画面和旁白，并用 Lyria 生成与剪辑同步的背景音乐，成片最长 60 秒。用户可单独替换一个镜头、调整旁白时机或修改标题字样。目前面向符合条件的 Google AI Ultra 桌面网页用户，Google 计划于 2027 年初扩大开放。

### PhotoPeel 复用 RGB-VAE 将照片拆成可编辑的前景和背景图层 {#c9}

- 来源：[Apple Machine Learning Research](https://machinelearning.apple.com/research/photopeel-layer-decomposition) · 发布时间 2026-12-16 · 论文

PhotoPeel 在保持预训练 RGB-VAE 冻结的情况下适配 diffusion transformer，把每个前景的 alpha 蒙版表示成灰度图，让同一个 VAE 分别编码颜色和透明度。输入图像和各层蒙版后，模型联合生成补全的 RGB 背景和多个 RGBA 前景。为训练该模型，作者构建了 PhotoPeel-170k，包含 17 万个合成场景和 39.6 万个 RGBA 前景图层。
