---
title: "AI News Feed · 2026-12-17 · 详细报告 · Claude Opus 5.5"
period: daily
kind: detail
date: 2026-12-17
window_start: 2026-12-16T06:00:00+08:00
window_end: 2026-12-17T06:00:00+08:00
writer: claude
model: "Claude Opus 5.5"
---

## 重点方向

### TikTok 用 vLLM-GR 在线服务电商召回模型 OneTrans，结果缓存加前缀 KV 复用让约 55%–80% 的输入 token 跳过 prefill {#a1}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-vllm-gr-onetrans-production-serving) · 发布时间 2026-12-16 · 博客

TikTok 全球电商团队和 vLLM-GR 团队介绍了用 vLLM-GR（基于 vLLM 的生成式推荐推理引擎）在生产环境服务召回基础模型 OneTrans 的设计。

- OneTrans 是 decoder-only Transformer，用 GQA 和稀疏 MoE，每个交互编码为若干上下文 token 加一个 3 token 的语义 ID（SID）。典型请求有几千个输入 token：先 prefill 一次历史，再在 3 个 SID 位置上做宽 beam search，返回约 1,000 个经过商品目录约束的候选。
- 部署：每个副本是一台多张 PCIe GPU、没有 NVLink 的主机，测试用 H20。每个副本一个 Batcher，每张 GPU 一个 vLLM-GR worker。代理按用户 ID 做一致性哈希保留缓存局部性，用 token 预算限制溢出到其他副本的请求；Batcher 拒绝或 RPC 失败时回退到预先算好的近线候选。
- 请求路径：用 gRPC/Protobuf 替代 JSON，输入走零拷贝 NumPy 视图，结果以打包二进制数组返回。单张 H20、batch 4、4K 输入、每请求 1,000 个候选的条件下，客户端平均往返从 152 ms（HTTP/JSON）降到 114 ms（gRPC）；进程内直接调用 EngineCore 估计再省约 2 ms。
- Batching 与过载保护：一个副本内所有 GPU 共用一个队列，达到目标大小或最老请求超时就 flush；Batcher 处理时间 P99 小于 1 ms（不含排队）。过载时用 LIFO 调度和按 deadline 逐出，来源称不加这两项时 P99 延迟会迅速恶化直到服务不可用。
- 缓存：用户序列和上下文未变时直接命中结果缓存，否则复用未变前缀的 KV。热块留在本地 HBM，主机上所有 worker 映射同一段共享内存来共享前缀 KV。调度器只做一次简短的主机缓存查找，KV 在同一次 prefill 中由专用 CUDA stream 逐层异步恢复，兼容 CUDA Graph 回放；恢复超时则重算前缀。
- 缓存代价与收益：H20 上 128 token 页时，主机内存命中比 HBM 命中多 0.27–3.85 ms。4K 历史、batch 4、前缀全部命中时，延迟从 103.83 ms 降到 37.75 ms（主机内存）或 33.91 ms（HBM），数字包含 prefill、宽度 256/512/1,024 的 beam search 和 top-k 选择。
- 约束解码与更新：用商品目录 trie 约束召回；sidecar 逐个 worker 更新权重（drain、reload、resume）；trie 用双缓冲加原子切换刷新。结果缓存按 checkpoint 和 trie 版本标记，重载权重前清空本地 HBM KV，主机内存 KV 按 checkpoint 版本分命名空间。
- 数字：回放测试中 H20 平均 GPU 利用率 86.1%、SM activity 77.6%、Tensor Core activity 56.2%，仍在延迟预算内。结果缓存直接服务 30%–50% 的请求；到达引擎的请求中，前缀缓存复用 35%–60% 的输入 token；合计估计 55%–80% 的输入 token 跳过 prefill。没有公布绝对 QPS 和成本。
- 共享主机内存缓存和 Batcher 目前在生产分支，正在合入 vLLM-GR 主线。

### PyTorch 在编译期把 CUDA graph 里每个 kernel 映射到 PyTorch 层的全限定名，profile 时没有额外运行时开销 {#a2}

- 来源：[PyTorch Blog](https://pytorch.org/blog/performant-profiling-mapping-cuda-graph-kernels-to-fully-qualified-pytorch-layer-names/) · 发布时间 2026-12-16 · 博客
- 其他链接：[PyTorch Issue #186026](https://github.com/pytorch/pytorch/issues/186026)、[PR #187061](https://github.com/pytorch/pytorch/pull/187061)

PyTorch 新增一项编译器功能：开启 CUDA Graphs 和 `torch.compile` 时，profiler trace 里的每个 kernel 都能对应回它来自哪个层（Fully Qualified Name）。

- 问题：SGLang、TensorRT-LLM、vLLM 通常开着 CUDA Graphs 和 `torch.compile` 运行，一次 graph launch 展开成许多 kernel，Inductor 又会融合算子、改写 kernel 名，trace 里看不出 kernel 来自哪一层。NVTX 在 graph 回放时会消失，“先跑一遍 eager 再跑一遍 graph”耗时且不一定一一对应。
- 做法：映射在编译期建立。Inductor 编译和捕获 graph 时，用已有的 `mark_kernels()` API 记录每个 kernel 的模块名，并以 CUDA 13.1 通过 `cudaGraphNodeGetToolsId` 给每个 graph 节点分配的持久 node ID 为键保存。运行后用 trace 里每个 kernel 带的同一个 node ID 做 join。Inductor 把多个算子融合成一个 Triton kernel 时，层名用 `+` 连接；cuBLAS GEMM 这类库 kernel 对应单个层。
- 开销：识别发生在编译期，join 发生在 profile 之后，trace 里不增加任何内容，没有额外运行时开销；采集窗口也不受限制，可以在长任务中任意启停 profile。
- 用法：需要 CUDA 13.1 及以上和 `cuda-python`，设置 `torch._inductor.config.triton.cudagraphs = True` 和新开关 `torch._inductor.config.triton.cudagraph_kernel_annotations = True`。可配合 Nsight Systems（需 `--cuda-graph-trace node`，用 `save_kernel_annotations` 保存映射后按 `graphNodeId` join）或 PyTorch profiler（Chrome trace 里的 `graph node id` 字段）使用，训练和推理都适用。
- 来源称该功能正在集成进 SGLang、TensorRT-LLM 和 vLLM。

### FlashInfer 0.7.8 在 Rubin 上加入实验性的 NVFP4 MoE 后端，并按 die 把专家权重放到各自的显存里 {#a3}

- 来源：[FlashInfer v0.7.8 release](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8) · 发布时间 2026-12-16 · 版本发布

FlashInfer v0.7.8 中针对 Rubin（SM107）的一组新能力：

- `FireflyNvfp4Config`（#10276）：Rubin 上的 NVFP4 MoE 后端，实验性，需要通过 `MoELayer` 的后端候选显式启用。
- `prepare_weights(..., localize=True)`（#10460）：当驱动报告有两个 locality domain（Rubin、GB200、GB300）时，把专家权重放到各自 die 的显存里；同一 PR 还在 SM107 上加入 long-batch PDL 和按 die 的 K-256 gate/up。
- `msa_blockscore_topk_indexer`（#9590）：为 MiniMax sparse attention（MSA）挑选 top-k key 块的单次融合调用，实验性。
- `qsa_sparse_paged_attention` 增加 FP8 的 `"specialized"` 后端（#9591）。
- `flashinfer.deco_attention`（#10437）：移植自 TensorRT-LLM 的 DeCo-Attention（稠密、非因果、QK 用 NVFP4），支持 SM100、SM103、SM107、SM120；另有 FP8 变体 `deco_fp8_attention`（#10484），支持 SM90、SM100、SM103、SM107。

### FlashInfer 0.7.8 在 SM103 上补齐 DeepSeek 式稀疏注意力和 MLA prefill，MLA decode 的自动后端选择改为更多走 CAKE kernel {#a4}

- 来源：[FlashInfer v0.7.8 release](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8) · 发布时间 2026-12-16 · 版本发布

FlashInfer v0.7.8 中针对 SM103（Blackwell Ultra 数据中心卡）的稀疏注意力和 MLA 改动：

- 块稀疏 MSA decode 的 `"specialized"` 后端，Q 为 BF16，paged KV 为 FP8 E4M3（#9586）。
- 融合的 FP8 paged-MQA top-k 稀疏 prefill indexer（#9587）。
- 针对 DeepSeek-R1 形状的 ragged MLA prefill，输出 LSE（#9612）。
- 默认行为变化（#10434、#10442）：MLA decode 的 `backend="auto"` 在 GB300 和 B200 上对更多 BF16 sink decode bucket 选用 CAKE kernel。
- `precompile_prims_ts_sparse_mla_decode`（#10730）：在没有 GPU 的 worker 上提前编译 PrimTS 稀疏 MLA decode kernel，服务启动时 kernel 已就绪，实验性。
- QToken 稀疏 decode 支持 BF16 query 读 FP8 E4M3 KV cache（#10181），实验性。
- 同一版本还加入 SM103 上 GLM-5.2 MTP 草稿层的 BF16 MoE decode kernel（#9615）、Qwen3.5-397B-A17B-FP8 的 FP8 block-scale MoE prefill（#9616）、MiniMax-M3 NVFP4 prefill 的两卡 allreduce 融合（#9736）。

### FlashInfer 0.7.8 的其他默认行为和依赖变化：H100/H200 上部分 paged prefill 改走 cuDNN，要求 cudnn-frontend 1.34 以上 {#a5}

- 来源：[FlashInfer v0.7.8 release](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8) · 发布时间 2026-12-16 · 版本发布

FlashInfer v0.7.8 中需要升级时注意的变化，以及 Hopper 上的新路径：

- 默认行为变化（#10353）：`backend="auto"` 在 H100 上把 causal、head dim 256 的 paged prefill 交给 cuDNN（最多 131072 个 key），H200 上同样如此。
- 不兼容变化（#10361）：要求 `nvidia-cudnn-frontend>=1.34.0`，把它限制在 1.34 以下的项目需要去掉上限。
- CUTLASS 升到 v4.9.0（#10311）；SM100/SM103 上 `mm_mxfp8_mxfp4` 拒绝未按 32 字节对齐的权重（#10280）；SwapAB CuTe-DSL 的冷 L2 autotune 默认改用 CUDA graph 回放（#10304）；import 时不再初始化 CUDA（#10066）。
- Hopper（SM90）新增：基于 `fp8_ds_mla` Page64 cache、按 top-k 索引的 DSA MLA decode（#9575）；batch-MLA decode 的全 FP8 paged 快速路径（#9582）；SM90 上 MXFP4/NVFP4 专家并行 MoE 的 decode 形式和 8 卡默认配置（#10124）。
- 扩散语言模型采样：`softcap_sampling_from_logits` 把 softcap、argmax、Gumbel-max 采样、熵和概率计算融合在一起，支持 SM90、SM100、SM103（#9997）。
- 来源给出的数字只有两处：向量化 combine quantize “最高快 82 倍”、融合的量化 combine 快 1.7 倍（#10310）；B200 上小规模 causal prefill 的 PrimTS batch prefill 提升 2.0%–3.8%（#10575）。其余改动只说“更快”，没有数字。

### llama.cpp 的 MoE 专家缓存改为在计算图内查找和填充，并用流水线化的 direct I/O 读取专家 {#a6}

- 来源：[llama.cpp v1.2.0 release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) · 发布时间 2026-12-16 · 版本发布

llama.cpp v1.2.0 扩展了 MoE cache（把部分专家放在 GPU 缓存、其余按需从主机或磁盘取的机制）：

- 小 ubatch 时，专家缓存的查找和填充在计算图内完成（#33963）。
- prefill 用的大块 scratch 缓冲区在 decode 时兼作专家缓存（#33473）。
- 上传的专家用流水线化的 direct I/O 读取（#33698）；MoE cache 可以和 direct I/O 同时使用（#34038），macOS 上也支持（#34226）。
- `-lm auto` 时 pin 住主机上的专家（#33612），已经 pin 住的专家不再重复读取（#33966）；专家可以放在非 host memory 的 CPU 缓冲区（#34635）。
- `moe-cache-tune.py` 增加 `--ple` 和 `--shard` 选项（#34176）。
- release notes 没有给出性能数字。

### llama.cpp v1.2.0 支持 NVIDIA 的决策模型 Nemotron 3.5 Decision 8B，通过 /v1/systemone 接口返回选项判断 {#a7}

- 来源：[llama.cpp v1.2.0 release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) · 发布时间 2026-12-16 · 版本发布
- 其他链接：[PR #33620](https://github.com/ggml-org/llama.cpp/pull/33620)、[之前的报道：NVIDIA 发布 Nemotron 3.5 Decision](../2026-12-16/detail-claude.md#c4)

这是 NVIDIA 开放权重决策模型 Nemotron 3.5 Decision 的后续：llama.cpp v1.2.0 加入 NVIDIA Nemotron 3.5 Decision 8B BF16 的支持（#33620），通过 `/v1/systemone` 接口回答选择题、是非题和顺序量表题，另有一处改动把最大 decision span 限制为固定常数（#34514）。

同一版本还加入 Cloudflare 的决策模型 clef-2（#34533，新增 `build_qsa_sel_no_mem` helper）、语音识别模型 Cohere Transcribe 2.0（#34034），以及 Spark 2.5 的 DSpark 草稿模型（#34316）。DSpark 相关的投机解码改动包括：Markov-context 草稿不再使用 draft sampler、greedy 草稿跳过采样链（#34340），草稿块只查找一次、不再复制 anchor ID（#34357），草稿 context 与目标模型共享计算缓冲区（#34202）。

### ggml v1.3.0 新增 PTQ1_0 三值量化格式，并在各后端加入原生 FP8 矩阵乘 {#a8}

- 来源：[llama.cpp v1.2.0 release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) · 发布时间 2026-12-16 · 版本发布

随 llama.cpp v1.2.0 发布的 ggml v1.3.0 中的后端改动：

- ggml 核心：新增 group size 128 的三值量化格式 PTQ1_0（#29672）；MUL_MAT 和 MUL_MAT_ID 可以直接输出 BF16（#33024）；scheduler 原地扩容而不是重建（#34398）。
- CUDA：Blackwell 上更宽的 MoE MMQ tile（#34769）；MMVQ/MMVF 融合 BF16 残差（#33381）；q8_0 K/V cache 的稀疏 flash-attention decode（#33682）。
- Vulkan：原生 FP8 matmul（#33830）、按需编译 shader（#33639）、初步支持 PowerVR GPU（#32400）。
- Metal：原生 F8_E4M3（#33533）和直接的 mul_mm 路径（#33917）。
- 其他：SYCL 启用 XMX（#32728、#32730）、OpenCL 的 DP4A GEMM（#32510）、OpenVINO 2026.5.1（#34374）。
- llama-server 新增 service mode（#31489）：`--service-sock` 控制端点、`llama service` 命令和 `/service/*` 路由，遵守 `--models-max` 和 `--models-memory-margin`。
- release notes 没有给出性能数字。

### Hugging Face 发布 tokenizers 1.0.0，单线程编码比 0.23 最多快约 50 倍，99.99% 的编码结果与旧版一致 {#a9}

- 来源：[Hugging Face Blog](https://huggingface.co/blog/tokenizers-v1-release) · 发布时间 2026-12-16 · 版本发布

tokenizers 在第一个 release candidate 三个月后发布 1.0.0。

- 速度：在 14 种语言和 5 个多语言 tokenizer（Llama 3、Qwen 2、DeepSeek V4、GLM-5.2/5.3、gpt-oss）上，单线程编码比 0.23.1 快 4 到 51 倍。测试用 tokbench `measure encode`，单线程，HF Jobs `cpu-performance`（AMD EPYC 7R13）。来源也承认在部分基准上其他库仍然更快。
- 多线程（单独的微基准，Llama 3、28 MB 文本、32 线程）：batch 比单线程快 11 倍；含特殊 token 的长字符串快 7 倍；不含特殊 token 的长字符串不变，因为单个字符串只在特殊 token 处切分。小于 8 KiB 的 batch 和小于 16 KiB 的单个字符串仍走单线程。
- 体积和内存：Python wheel 里的原生库在 Linux 和 macOS 上小 2.1 倍；Rust API 内存占用低 2.7 倍，Llama 3 tokenizer 从 27.1 MiB 降到 9.8 MiB。
- 主要做法：用 SIMD 预分词器 `bitcannon` 替代正则引擎；词表用 PtrHash 完美哈希；SIMD 扫描 added tokens；BPE 前加 fold table 和 word cache；稳态零分配。运行时不再依赖 Oniguruma。
- 正确性：与 0.23.3 相比，99.99% 的编码 token id 一致。比对覆盖 Hub 下载量前 5 万个模型里的 3,611 个不同 tokenizer，其中最常用的 143 个跑了约 400 万篇、覆盖 1,914 种语言的 FineWeb/FineWeb 2 文档。差异集中在 BERT 类 tokenizer 的少见文字上。
- 平台：Python wheel 覆盖 16 个平台；Node.js 绑定支持 Linux、macOS、Windows、Android；新增浏览器和边缘运行时用的 WebAssembly 绑定 `tokenizers-wasm`，解包后不到 2 MB。
- 限制：1.0.0 还没有训练 API；windowing、token 字节偏移等 0.23 功能尚未移植，因此 transformers 仍依赖 0.23。全进程共用一个线程池，池启动后 fork 出的进程只能单线程编码。新增免分配的 `encode_into` 和流式解码 `DecodeStream`。

### Huawei 和 vLLM 团队让 NVIDIA GPU 上的 vLLM rollout 与 Atlas 950 上的 GRPO 训练算出逐位相同的 log-prob {#a10}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-15-zero-mismatch-gpu-atlas950-deepseek-v41) · 发布时间 2026-12-15 · 博客

Huawei 和 vLLM 团队在 DeepSeek-V4.1-Flash-1017 上做到了跨厂商的 RL 训推一致：rollout 用 4 张 NVIDIA GPU 上的 vLLM 0.31.0，训练用 8 张 Atlas 950 NPU 上的纯 PyTorch GRPO trainer，两边对每个采样 token 算出完全相同的 FP32 log-prob。

- 结果：两步同步 GRPO 共 3,466 个 token 全部一致，更新前 ratio 恰好为 1.0，clip fraction 和 KL 都是 0。LoRA 更新后的权重同步回 vLLM 后，第二步的 1,926 个 token 仍然一致。
- 矩阵乘用 “Ozaki-I” 整数拆分：把操作数拆成三个 INT8 切片做精确的 INT8×INT8→INT32 运算，在两种硬件上逐位相同，再按固定顺序重建为 FP32。FP4/FP8 权重保持打包格式，GPU 上有融合 kernel 把 FP4 权重直接转成 Ozaki 切片。
- exp、log、rsqrt、sigmoid、RMSNorm、log_softmax、Sinkhorn 等函数改用显式排序的 IEEE-754 运算，不调用厂商库；求和和求最大值用固定的成对归约树，零统一为 +0.0；GPU 上的 Triton kernel 用 inline PTX 的 `add.rn`/`mul.rn` 避免 FMA，以匹配 NPU 的舍入。
- vLLM 侧通过插件注册模型、patch `Sampler.compute_logprobs`，没有修改 vLLM 核心文件。
- 限制：Ozaki-I 是可复现的跨架构约定，不是精确的 FP32 点积；与原生 vLLM 的 log-prob 不同（8 token greedy 测试中选的 token 相同，log-prob 有差异）；反向传播没有走这套算子；只训练了 LoRA、只跑了两步；没有给出吞吐开销数字，作者称原型优先保证一致性，Ozaki 切片和 FP4 反量化在 NPU 上仍是 eager PyTorch。

## AMD 动态

### AMD 和 Inferact 在 MI355X 上用 vLLM 多节点 PD 分离服务 Kimi K3.1 Pro，每美元 token 数最高 6,308 万，比单节点部署高 21.9%–48.4% {#b1}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · 发布时间 2026-12-16 · 博客

AMD 和 Inferact 的工程师在 vLLM 博客介绍了在 AMD Instinct MI355X 上用多节点 prefill/decode 分离（Disaggregated Inference）部署 Kimi K3.1 Pro（2.8T 参数、约 104B 激活、1M 上下文）的结果。相关改动已合入 vLLM 上游（#71832、#71055），镜像为 `vllm/vllm-openai-rocm:kimi-k31-278c367`，benchmark 日志在 InferenceX PR #5313。

- 拓扑：每节点 8 张 MI355X，测试了 1P1D（16 卡）、1P2D（24 卡）、1P3D（32 卡）、2P3D（40 卡）。prefill 一律用 TP8 + DCP8 + MegaMoE EP8 加 sequence parallelism。decode 分两种：低 ITL 档（c8、c16）用 TP8/DCP1、草稿长度 K=7、常驻 FlyDSL MonoKernel、不用主机缓存；吞吐档（c48、c64、c264）用 TP8/DCP8、K=4、MoRI-UMBP 主机缓存加负载感知路由。decode 的 MoE 保持 TP8，来源称窄 batch 下 all-to-all 的开销超过 GEMM 收益。
- 负载：SemiAnalysis InferenceX 的 AgentX 多轮 agent trace，回放 10 万 token 以上的历史，每轮追加较短的工具输出；每个工作点跑一次 3,600 秒。
- 结果（按 InferenceX 设定的每卡每小时 1.50 美元计）：

| 配置 | 每用户 tok/s | 每美元 token | 相比单节点 |
|---|---|---|---|
| 2P3D c264 | 55.2 | 63.08M | +27.9% |
| 1P2D c64 | 104.5 | 38.01M | +48.4% |
| 1P3D c48 | 156.2 | 22.33M | +21.9% |
| 1P2D c16 | 258.3 | 10.95M | +42.2% |
| 1P1D c8 | 335.3 | 5.74M | 超出单节点可达范围 |

- 2P3D c264 的每美元 token 比单节点峰值（54.78M）高 15.1%，交互速度高 78.4%；比 Day-0 峰值（44.92M）高 40.4%。1P1D c8 超过单节点 314.1 tok/s/user 的上限，p90 ITL 2.98 ms，但 P90 TTFT 达 27.6 秒（单节点 c1 为 1.81 秒）。
- 限制：每美元 token 用的是建模价格并计入缓存命中的输入 token，不含电力和主机内存成本；吞吐测试用校准过的合成接受率曲线（K=7 时 3.96、K=4 时 3.36），真实拒绝采样只用 GSM8K 验证（严格匹配 97.88%–98.33%）；每个工作点只跑一次，与单节点的对比按交互速度线性插值。

### 在 MI355X 上的 Kimi K3.1 Pro 分离部署中，prefill 用 DCP8、decode 用 DCP1 时 KV 只走同一条 rail 传一次，再在节点内用 xGMI 广播 {#b2}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · 发布时间 2026-12-16 · 博客

同一篇博客里关于 prefill 到 decode 的 KV 交接：

- KV 通过 MoRI-IO 以 RDMA WRITE 走 RoCE 传输。prefill 是 DCP8、decode 是 DCP1 时，用同 rail 传输只做一次 RDMA 拷贝（而不是 8 次），到 decode 节点后再用节点内 xGMI 广播复制分片。
- decode 从 DCP8 改为 DCP1 后，ITL 从 3.20 ms 降到 2.93 ms，TTFT 从 1.96 秒升到 2.41 秒。
- DSA 的本地前缀跳过：decode 本地命中率 71.2%，p50 RDMA 写入量减少 41%（1,126 → 668 MiB）。
- 默认关闭的可选项“延迟预留接收块”：c192 压力测试中，空块请求从平均 27 个降到 0.1 个，KV 饱和时间从 53% 降到 7%。

### Kimi K3.1 Pro 在 MI355X 上的分离部署用 MoRI-UMBP 把每节点约 1.8 TB 主机内存做成 KV 池，高并发下六成多的 prefill token 来自主机内存 {#b3}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · 发布时间 2026-12-16 · 博客

同一篇博客里关于缓存和调度的部分：

- MoRI-UMBP 把每个节点约 1.8 TB 主机内存汇成 KV 池（2P3D 共约 9 TB），只存元数据的 master 管理租约，KV 通过 RDMA 点对点传输。
- 95.7%–96.8% 的 prefill token 命中已缓存前缀，需要新算的不到 4.3%。c264 时 GPU HBM 命中比例降到 33.5%（c8 时 96.5%），62.2% 的 prefill token 由主机内存提供。
- Shortest-Prefill-First 准入让恢复后的等待时间减少 66.6%（2.41 → 0.80 秒），主机命中请求的 TTFT 降 27.3%。
- 负载感知路由相比一致性哈希，P90 TTFT 降 11.7%（8.06 → 7.12 秒）。

### 在 MI355X 上给 Kimi K3.1 Pro 的 prefill 开 MegaMoE EP8 起初反而慢 11%，复制共享专家和 latent 权重后变为快 9.9% {#b4}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · 发布时间 2026-12-16 · 博客

同一篇博客里关于 prefill 和显存的部分（测试为 1P1D、c16、64 个 128K 输入/100 输出的 prompt）：

- 只开 MegaMoE EP8 时 prefill 从 420.0 秒变成 466.0 秒，慢 11%；复制 shared expert 和 latent 权重、去掉 TP 集合通信后变为减少 9.9%；再加上 a4w4 MXFP4 大 batch kernel，总共减少 14.7%（358.1 秒）。sequence parallelism 再带来 1.1%–5.0%。
- 把 AITER prefill scorer 按 2 的幂分桶，prefill worker 吞吐提高 25.7%；ShardQ 在冷启动的 32K–128K 突发请求上提高 2.5%–4.1%，热请求上无变化。
- 权重复制每卡多占约 20.1 GiB 显存，通过 RCCL 缓冲区复用（8.13–10.37 GiB）、权重别名（2.44 GiB）、MegaMoE 缓冲区拆分（1.17 GiB）以及 workspace 分块和分配器调优收回。显存利用率 0.95 时，每卡可用 KV 在 prefill 侧为 44.73 GiB、decode 侧为 72.60 GiB。
- decode 侧，融合的 FlyDSL RecoverSSM + gated RMSNorm 让单层延迟降 45.9%–59.7%，每个验证 step 省约 2.94 ms；HIP graph 按不超过 256 行分块，使融合的 drafter kernel 在 c264 下仍可用。MonoKernel 只覆盖窄 batch，宽 batch 下未分块的算子回退到普通实现。

### LMCache v0.6.0rc2 提供基于 ROCm 7.2.4 和 torch 2.10 的 AMD wheel {#b5}

- 来源：[LMCache release v0.6.0rc2-rocm-torch210](https://github.com/LMCache/LMCache/releases/tag/v0.6.0rc2-rocm-torch210) · 发布时间 2026-12-16 · 版本发布
- 其他链接：[LMCache v0.6.0rc2 release notes](https://github.com/LMCache/LMCache/releases/tag/v0.6.0rc2)、[之前的报道：LMCache 开始发布 ROCm nightly wheel](../2026-12-14/detail-claude.md#b10)

这是 LMCache 开始发布 ROCm nightly wheel 之后的进展：LMCache 为 v0.6.0rc2 单独发布了 AMD ROCm wheel，在 `rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0` 镜像中构建和测试，要求 cp312、CXX11 ABI=1，torch wheel 来自 repo.radeon.com 的 ROCm 7.2 源。同一版本也发布了 Intel XPU（SYCL）wheel。

v0.6.0rc2 主线的改动包括：GDS 对齐传输在 NVMe DMA 上下文中重叠（#7178）；为 Rust 实现的 LMCache 准备构建路径（#7173、#7350）；multiprocess 模式下预打开 CUDA IPC 映射时释放 GIL（#7254）、DeepSeek-V4 的有界 SWA replay（可选，#7245）、sliding-window MLA 在 TP rank 间去重（#7313）；SGLang 连接器注册 QSA indexer 和量化缓冲区（#7227）。release notes 没有给出性能数字。

### Deloitte 与 AMD 建立战略合作，面向企业的算力更新、云迁移和 agentic AI 系统 {#b6}

- 来源：[PR Newswire（Deloitte 新闻稿）](https://www.prnewswire.com/news-releases/deloitte-announces-strategic-relationship-with-amd-to-accelerate-enterprise-ai-with-core-optimized-infrastructure-for-the-hybrid-era-302968761.html) · 发布时间 2026-12-16 · 行业动态

Deloitte 宣布与 AMD 建立战略合作，计划联合开发算力更新、云迁移与优化、AI 转型、agentic AI 系统，以及金融服务、医疗等行业的解决方案。思路是先更新企业“核心” IT，整合老旧、分散的 CPU 核心，为之后的 GPU 投入留出预算，覆盖本地、私有云、公有云和边缘或主权云。新闻稿没有点名具体的 AMD 产品，也没有披露金额或指标。

### llama.cpp v1.2.0 针对 RDNA2 和 RDNA3 调整 HIP kernel 参数，Vulkan 后端加快 GCN 上的 prompt 处理 {#b7}

- 来源：[llama.cpp v1.2.0 release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) · 发布时间 2026-12-16 · 版本发布

llama.cpp v1.2.0 中与 AMD GPU 相关的改动：HIP 后端对 RDNA2 和 RDNA3 做了调优（#34732、#34229、#34209），其中 RDNA3 的 mmf 列数阈值从 8 提高到 14（#34229），RDNA2 的 MMVQ 在 2–8 列时每个 block 处理 2 行（#34732）；Vulkan 后端加快了 AMD GCN 上的 prompt 处理（#34197）。release notes 没有给出性能数字。

## 业界要闻

### 美国四个州起诉 OpenAI、Anthropic、Google、Meta、SpaceX 和多家中国 AI 公司，要求在安全得到独立验证前停止训练和发布高风险模型 {#c1}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/16/state-ags-say-they-dont-need-new-laws-to-rein-in-frontier-ai/) · 发布时间 2026-12-16 · 行业动态

罗德岛、肯塔基、新墨西哥和新罕布什尔四州总检察长组成的两党联盟在联邦法院起诉多家前沿 AI 公司，援引的是已有法律，而不是等待新的 AI 立法。

- 被告：美国的 Alphabet、Google、Anthropic、OpenAI、Meta、SpaceX，中国的 Alibaba、DeepSeek、Moonshot AI、Z.ai。
- 法律依据：异常危险（ultrahazardous）活动，新墨西哥总检察长 Raúl Torrez 称这是最新颖的论点，即风险严重到州政府不必等到损害发生；过失，包括在人类监督不足的情况下自动化 AI 研究、走向递归自我改进，训练期间未能控制模型，仓促做安全测试、不披露安全事故，安全团队人手不足（起诉称 Meta 约 5 名安全人员，SpaceXAI 在 2025 年有 2 到 3 名）；公共妨害，即 AI 驱动的攻击威胁电力、供水、医疗、金融等公共系统；以及 COPPA。
- 诉求：在安全得到独立验证前停止训练和发布新的高风险 AI；由法院批准、公司付费的安全评估人员，享有类似员工的访问权限；向独立审计方和公众披露安全事故和险情；至少 10% 的算力用于安全研究，用于提升能力的算力不超过 10%；如果联邦出台类似保护，法院施加的限制自动失效。
- 回应：Anthropic 发言人表示认同需要强有力的监督和法定的独立评估，但“不同意这起诉讼中的主张”。其他被告的回应没有报道。

### Google 发布网络安全模型 Gemini Titanium，只向经过审核的关键基础设施运营方、盟国政府和授权的红队开放 {#c2}

- 来源：[Google Blog](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-titanium-frontier-cyber-defense/) · 发布时间 2026-12-16 · 模型发布
- 其他链接：[Hacker News 讨论](https://news.ycombinator.com/item?id=50921547)

Google DeepMind 发布面向网络防御的前沿模型 Gemini Titanium。

- 能力覆盖七个方面：漏洞发现、漏洞利用、渗透测试、打补丁、恶意软件逆向、安全运营、AI 红队，其中后三项是 Gemini 模型新训练的能力。
- 访问：通过 Fairwind 计划新增的更严格档位 Fairwind Beacon 提供，面向经批准的关键基础设施运营方、盟国政府和授权的红队及安全研究机构。价格为每百万输入 token 6 美元、每百万输出 token 30 美元。几周内将集成到 CodeMender，以及 Wiz Red Agent 和 Wiz 的 Scan for Good 计划。Beacon 企业合作方包括 CrowdStrike、Fortinet、Palo Alto Networks、SentinelOne、Snowflake、Zscaler 等。
- 基准：SEC-bench Pro pass@1 92.2%；ExploitBench PLUS 上 63.5% Chrome ACE；ExploitBench V8 100%；SRE-Bench 99.2%；WebExploitBench v1.2 比 Gemini 4 Neon 高 14.6 个百分点；Gray Swan 间接 prompt injection 1.0/2.0 的攻击成功率为 0.0%/0.3%（Neon 为 2.3%）。
- 实测：在 Chrome 中找到的已验证漏洞是竞品模型的 5 倍，其中 140 个此前未知，补丁在 97% 以上的情况下优于其他领先模型；Wiz 用 15 分钟完成完整绕过，此前 370 多个 agent 小时没有发现严重问题；Mandiant 测试中约 99.05% 的独立程序被逐字节重建，前代模型不到 1%；五位早期测试者在 48 小时内发现 100 多个 0-day，正在走负责任披露流程。
- 安全措施：基于 Gemini 4 的安全体系，CBRN 和反蒸馏防护始终开启，网络滥用控制可在 Beacon 内为授权测试调整。

### Google 就 COPPA 指控与 FTC 和解，支付 10 亿美元，并允许学校关闭 Search 里的 AI 功能 {#c3}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/16/google-will-let-schools-switch-off-ai-in-search-after-1b-ftc-settlement/) · 发布时间 2026-12-16 · 行业动态
- 其他链接：[Reuters](https://www.reuters.com/business/google-pay-1-billion-let-schools-opt-out-ai-mode-ftc-settlement-2026-12-16/)

Google 与美国 FTC 达成和解，支付 10 亿美元。据路透社，这是 COPPA 下金额最大的和解，此前纪录是 TikTok 的 4 亿美元。

- FTC 指控 Google 在没有家长同意的情况下向 13 岁以下儿童提供 Gemini，违反 COPPA。
- Google 同意让 K-12 学校管理员选择不含 AI 功能的 Google Search，没有 AI Overviews、AI Mode 和 Google Lens，只保留网页、图片、视频、新闻和图书标签；家长也将获得类似的控制。改动将在未来几个月推出。
- 2026 年 11 月，Google 曾宣布限制 AI 的学校实际上将无法使用 Search，理由是 AI 与 Search“深度整合”无法分开，此后遭到学校、家长和政界反对。

### 中方称特朗普在与习近平会面时表示美国愿意向中国出口更多芯片，美方未确认 {#c4}

- 来源：[Forbes](https://www.forbes.com/sites/siladityaray/2026/12/16/trump-told-xi-he-was-willing-to-export-more-chips-to-china-beijing-says/) · 发布时间 2026-12-16 · 行业动态
- 其他链接：[之前的报道：Nvidia 暂停向中国发运多款合规芯片](../2026-12-16/detail-claude.md#c1)

据中国外交部的通报，特朗普与习近平在 G20 峰会后于迈阿密 Trump National Doral 共进晚餐，特朗普表示“美国愿意向中国出口更多芯片”；新华社称双方同意在芯片领域合作、实现互利共赢。

- 通报没有说明是指扩大已获批芯片的销售，还是放宽对先进 AI 芯片的限制，也没有点名具体芯片；白宫没有公布自己的会谈纪要。
- 消息公布后 Nvidia、AMD、Broadcom、Micron 等芯片股上涨。
- 背景：Nvidia 上月停止向中国发运 H200，据报道还暂停了四款符合现行规定的 AI 芯片的发运；会面前两天，一批两党参议员敦促商务部长 Lutnick 撤销或暂停 Nvidia 向中国和东南亚中间商出口先进 AI 芯片的许可；Lutnick 将于 12 月 17 日在参议院作证。

### Google 发布实时语音模型 Gemini Live 1 和首个全双工模型 Gemini Live Duplex 1 {#c5}

- 来源：[Google Blog](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-live-duplex-1/) · 发布时间 2026-12-16 · 模型发布

Google 发布两款实时音视频对话模型，均基于 Gemini 4 Live。

- Gemini Live 1：生产级语音 agent 模型，支持 70 多种语言、2,000 多种声音，在多步工具调用期间旁白更连贯；Gemini App 里可异步完成任务，包括用户挂断后继续工作。Tau-Bench 3.0 Voice 得分 88.0%（前代 79.2%）。
- Gemini Live Duplex 1：Google 第一个全双工模型，可以同时看、听、说。能处理重叠说话，用户简短附和时不会停下；会在用户说话时给出“嗯”之类的倾听信号；双方都可以打断；说话时持续观看摄像头或屏幕画面，因为音频、视频和自身语音合并成一条连续流。主要针对英语优化。Full-Duplex-Bench v1.5 平均 88.4%。
- Artificial Analysis Speech-to-Speech Index 上 Duplex 1 排第一、Live 1 排第三。Google 同时发布新基准 LiveAV-Bench 和论文。来源没有给出具体延迟数字。
- 可用性：两款模型都可在 Google AI Studio 试用；Duplex 1 通过 Live Interactions API（`gemini-live-duplex-1`，WebRTC 或 WebSocket）提供，支持异步工具调用和 Google Search grounding；Live 1 通过 Gemini API（`gemini-live-1`）提供；移动端 Gemini Live 开始换用 Live 1。合作平台包括 LiveKit、Pipecat、Vercel 等。所有音频输出带 SynthID 水印。

### Anthropic 与 Arm、HHMI Janelia 扩展让 agent 操作物理设备的 Model Hardware Standard，计划开源 {#c6}

- 来源：[Anthropic](https://www.anthropic.com/news/model-hardware-standard-arm) · 发布时间 2026-12-16 · 行业动态

Anthropic 宣布与 Arm 和 HHMI Janelia 研究园区合作约一年，扩展 Model Hardware Standard（MHS）。MHS 是一套让 AI agent 安全操作物理设备的规范，agent 通过统一接口控制多种设备，每台设备带有自己的安全约束。

- Arm 是主要共同开发方，贡献了网络能力：授权的 agent 可以在网络中发现并操作大量设备，例如协调工厂里不同厂商的机器人和摄像头；MHS 也能运行在低内存、低功耗芯片上，例如温度传感器无需中间计算机即可直接提供读数。
- 其他参与方：Infineon 让其芯片兼容 MHS，NXP 在探索把 MHS 加入其提供给设备厂商的 AI 软件；Universal Robots 已让 agent 在保留安全限制的前提下为其协作机械臂编程；AWS 在开源的 Strands Agents 工具包中加入 MHS 支持；Oracle 在探索用 agent 协调数据中心和自动化实验室里的机器人。
- MHS 仍处于研究预览，三方正准备将其开源。

### Requesty 的编码基准上，DeepSeek V4.1 Flash 1214 与 Claude Sonnet 5.5、GPT-6 Astra 并列第四，每个解决的任务成本约 0.13 美元 {#c7}

- 来源：[Requesty Blog](https://www.requesty.ai/blog/deepseek-v4-1-flash-1214-coding-benchmark) · 发布时间 2026-12-16 · 博客
- 其他链接：[Artificial Analysis 的推文](https://twitter.com/ArtificialAnlys/status/2133008110524805444)、[之前的报道：DeepSeek 发布 V4.1-Flash-1214](../2026-12-15/detail-claude.md#c1)

这是 DeepSeek 发布 V4.1-Flash-1214 的后续：模型路由服务 Requesty 用自家基准测试了这个版本。

- 基准：129 个取自 Requesty 自己 Go 后端真实改动的任务，按难度分为 easy 14、medium 28、hard 39、xhard 30、xtreme 18。模型从改动前的提交开始，按描述实现，用隐藏测试评分，所有测试通过才算解决。所有模型用同一 agent harness，每任务一个容器，最多 80 轮。成本取实际计费。
- 结果（解决率 / xhard 解决率 / 每个解决任务的成本）：Claude Opus 5.5 92.2% / 86.7% / \$1.01；Claude Fable 5.1 89.1% / 80.0% / \$3.90；Gemini 4 Argon 88.4% / 80.0% / \$2.43；DeepSeek V4.1 Flash 1214 87.6% / 83.3% / \$0.13，与 Claude Sonnet 5.5（87.6% / 70.0% / \$0.59）和 GPT-6 Astra（87.6% / 73.3% / \$2.40）并列第四。
- 与 1017 版相比解决率高约 15 个百分点，xhard 高 37 个百分点、xtreme 高 28 个百分点；两者都解决的任务上，中位轮数从 26 降到 22。整轮测试花费 14.86 美元，不开 prompt caching 将是 76.10 美元。
- 限制：每个模型只跑一次；1214 有 4 个任务被标记可能存在答案泄漏，排除后得分 84.5%；其他模型的数据来自更早的日期。
- 另据 Hacker News 上的帖子，Artificial Analysis 称新版 DeepSeek Flash 在其 Coding Agent Index 上提高 12 分。

### Allstate 承认大规模 IT 故障由 AI 驱动的网络攻击造成 {#c8}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/15/allstate-finally-admits-massive-tech-outage-was-caused-by-ai-driven-cyberattacks/) · 发布时间 2026-12-16 · 行业动态
- 其他链接：[Allstate 服务更新页面](https://www.allstate.com/serviceupdate)

美国保险公司 Allstate 承认此前的大规模技术故障是 AI 驱动的网络攻击造成的。公司称仍在调查事件的范围和影响，但预计不会产生重大财务影响。Allstate 的服务更新页面在 Hacker News 上的标题为“Allstate 几乎持续不断地遭到 AI 工具攻击”。

### 黄仁勋在国会闭门听证中承认更多与外国女性的婚外关系，与此前证词不一致 {#c9}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/16/nvidia-ceo-jensen-huangs-affair-with-alleged-chinese-spy-a-timeline/) · 发布时间 2026-12-16 · 行业动态
- 其他链接：[The New York Times](https://www.nytimes.com/2026/12/15/us/politics/nvidia-chief-affairs-testimony.html)

据《纽约时报》12 月 15 日报道（TechCrunch 时间线转述），Nvidia CEO 黄仁勋在国会闭门听证中承认了比此前更多的婚外关系，包括一名台湾女性和至少另一名外国女性。这与他此前“自 2023 年 1 月以来除 Alice Huang 外没有与外国人有婚外关系”的证词存在出入，其律师称该说法仍然成立；目前没有迹象表明这些女性与情报机构有关。另据 Bloomberg，Kimberly Powell 已休假，其医疗业务副总裁职责由 Rory Kelleher 接手。

### 帮助企业监控和审批 agent 行为的安全公司 Cyera 融资 10 亿美元，估值 200 亿美元 {#c10}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/16/cyera-a-cybersecurity-startup-focused-on-agent-safety-raises-1b/) · 发布时间 2026-12-16 · 行业动态

网络安全创业公司 Cyera 融资 10 亿美元，估值达到 200 亿美元。Cyera 销售帮助企业监控和审批 AI agent 行为的软件平台。
