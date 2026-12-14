---
title: "AI News Feed · 2026-12-15 · 详细报告 · GPT-6.2 Sol"
period: daily
kind: detail
date: 2026-12-15
window_start: 2026-12-14T06:00:00+08:00
window_end: 2026-12-15T06:00:00+08:00
writer: codex
model: "GPT-6.2 Sol"
---

## 重点方向

### vLLM-Ascend 把 DeepSeek-V4.1-Flash 的专家并行扩到 64 张昇腾 NPU {#a1}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash) · 发布时间 2026-12-14 · 博客

vLLM 团队在 Atlas 950 SuperPoD 上用 8 个节点、64 张 NPU 测试 DeepSeek-V4.1-Flash 的 W4A4 解码。每张 NPU 同时处理 32 个请求时，从 DEP8 扩到 DEP64 后，单卡输出吞吐从 3,409.63 增至 6,604.65 tok/s，平均解码步耗时从 30.13 降至 15.80 ms。

- DEP64 使用 DP64、EP64、TP1。384 个路由专家分布到更多 NPU，每张卡驻留的专家由 49 个降至 7 个，两端均包含一个冗余专家。目标模型的 MegaMoE 阶段从 18.16 降至 5.06 ms。DEP8 将 Engram 卸载到 CPU，DEP16 至 DEP64 将其留在 HBM。在后三种配置中，从 DEP16 到 DEP64 的单卡吞吐提高 39.4%。
- 测试用 Mock KV 模拟 131,072 token 输入，每个请求生成 1,024 token。DSpark 每步提议 3 个 token，使用合成的 3.25 接受长度。在 DEP64 的稳态测试中，每卡 batch 从 8 增至 256 时，单用户速度从 319.88 降至 43.21 tok/s，单卡吞吐从 2,559.02 增至 11,062.70 tok/s。

### NVIDIA 披露 TensorRT LLM 在千卡 Rubin 上承担 GRPO 训练的 rollout {#a2}

- 来源：[NVIDIA Developer Blog](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/) · 发布时间 2026-12-14 · 博客

NVIDIA 公布了 MLPerf Training v6.1 的 Qwen3.5 397B GRPO 提交所用的 rollout 设计。以 TensorRT LLM 为 rollout 引擎的 Vera Rubin 提交，在 56、64 和 1,024 张 GPU 三档拿到该档最短训练时间。NVIDIA 的 56 卡 NeMo RL 提交用时 28.47 分钟，Nebius 的 64 卡提交用时 24.82 分钟。成绩衡量达到目标精度约 10 步所需的时间，验证时间单独计算。

这套引擎用可选的 Ray orchestrator 布置各类 worker，支持生成暂停和恢复及训练中的权重更新。NeMo Gym 在沙盒中运行并给轨迹打分，trainer 从 replay buffer 取出完成的轨迹，rollout 可以继续进行。NVIDIA 的 64 卡配置中，一次 rollout 约 140 秒，其中单是 decode 就超过一半，工具调用约占 5%。

### InferGen 把 PyTorch 模型的训练前向编译成增量推理 {#a3}

- 来源：[arXiv](https://arxiv.org/abs/2612.18018) · 发布时间 2026-12-11 · 论文

InferGen 根据算子语义和依赖分析，从模型原有的前向计算里推导增量执行和状态管理，再生成可交给 vLLM、SGLang、Hugging Face Transformers 或独立 runtime 执行的程序。原始模型实现无须修改。

作者在 9 个模型上用不到 30 秒生成推理实现。对已有 vLLM 原生支持的模型，吞吐的几何均值为原生实现的 1.00 倍。对缺少原生支持的模型，相对每步重算完整前缀的编译基线，吞吐最高为 789.1 倍。同一套编译计划移到 SGLang 后，LFM2-2.6B 的吞吐为原生实现的 1.09 至 1.18 倍。

### Downshift 在解码中降低 KV 精度来应对显存压力 {#a4}

- 来源：[arXiv](https://arxiv.org/abs/2612.18060) · 发布时间 2026-12-11 · 论文

Downshift 在运行中的请求上调整 KV cache 精度。显存紧张时，它可以在一个解码步内丢弃嵌套 INT8 格式的低位，原地释放内存块。混合精度 attention kernel 让整个 batch 继续用同一张 CUDA graph 解码。压力缓解后，新 KV 页恢复以较高精度写入，也可以用空闲算力按 INT8 校验暂定 token。

作者基于 vLLM 0.26 实现，在 RTX PRO 6000、H100 和 H200 上测试了 5 个模型和 3 类工作负载。相对固定 FP8 和 BF16 KV，延迟 SLO 未达标率分别降低 54% 和 89%。在 Qwen3-8B 的 agent 工作负载上，同一主机内存预算下，未达标率从 FP8 offload 的 27% 降到 1%。

### TensorRT LLM 将 PrimTS 设为 Blackwell 上 DeepSeek-V4.1 的默认 CSA2 后端 {#a5}

- 来源：[TensorRT LLM PR #22659](https://github.com/NVIDIA/TensorRT-LLM/pull/22659) · 发布时间 2026-12-14 · 其他

TensorRT LLM 合入 DeepSeek-V4.1 的 CSA2 sparse MLA PrimTS 实现，并在 SM100、SM103 和 SM107 上默认选用它。需要 packed sparse attention 或显式设定 FP8 staging 时，自动选择会走原生路径。

该改动还规定显式 `fp8` 的滑动窗口 KV 行采用 512 字节的 E4M3 布局，`fp8_ds_mla`、`auto` 和 `bfloat16` 使用 528 字节布局。分离部署的 prefill 和 decode 需要使用相同的滑动窗口布局，KV 传输不做布局转换。

### Dynamo 用实验性 sidecar 接入 vLLM prefill 和 TileRT decode {#a6}

- 来源：[Dynamo PR #18966](https://github.com/ai-dynamo/dynamo/pull/18966) · 发布时间 2026-12-14 · 其他

Dynamo 合入实验性 TileRT sidecar，将一个原版 vLLM prefill 服务和一个 TileRT decode 服务注册为同一个 worker。TileRT 要求在 prefill 请求发出前就指定接收 KV 的 decode 服务，sidecar 因此在同一 worker 内配对两个引擎。它通过 vLLM 原生 gRPC 发起 prefill，再通过 TileRT 的 HTTP API 流式生成。当前实现需自行构建，项目计划在 TileRT 支持 OpenEngine gRPC 接口后改用该接口。

### Dynamo 允许调度策略在派发请求时更新后端优先级 {#a7}

- 来源：[Dynamo PR #20521](https://github.com/ai-dynamo/dynamo/pull/20521) · 发布时间 2026-12-14 · 其他

Dynamo 合入 dispatch gate 的后端优先级接口。策略可以结合路由队列和 worker 容量选择当前要放行的请求，并把最新的 `backend_priority` 交给支持请求优先级的后端，包括原版 vLLM。省略该值时沿用请求进入时的优先级，请求一旦进入引擎队列，策略后续的分数变化就不会更新它。

### Ollama 为 Qwen4 和 Qwen3.8 Flash Next 加入 QSA 融合 Metal kernel {#a8}

- 来源：[Ollama v0.40.23 预发布说明](https://github.com/ollama/ollama/releases/tag/v0.40.23-rc0) · 发布时间 2026-12-14 · 版本发布
- 其他链接：[QSA 融合 Metal kernel PR](https://github.com/ollama/ollama/pull/20342)

Ollama 的 MLX runner 在 v0.40.23 预发布版加入 QSA 融合 Metal kernel，用于 Qwen4 和 Qwen3.8 Flash Next 的 sparse attention。

### IBM 用模型生成的检查程序在推理时重试未通过的调用 {#a9}

- 来源：[IBM Research](https://huggingface.co/blog/ibm-research/programmatic-inference) · 发布时间 2026-12-14 · 博客

IBM Research 的 ProgInf 让 Granite 4.1 的 LoRA 版本把用户请求写成 Python 程序，以 Python 检查或模型判断表达输出要求。程序用同一个 Granite 基础模型执行生成调用，检查失败时带着反馈重试对应调用，并随答案返回检查、重试和未满足条件的记录。

IBM 在 7 项指令遵循基准上报告，3B 和 8B 版的平均分比同模型直接作答分别提高 4.7 和 5.3 分。3B 用 ProgInf 得到 42.1 分，8B 直接作答为 41.0 分。

### llama.cpp 让 Turing 之前的 NVIDIA GPU 也能跑隐式 GEMM 卷积 {#a10}

- 来源：[llama.cpp b13269](https://github.com/ggml-org/llama.cpp/releases/tag/b13269) · 发布时间 2026-12-14 · 版本发布
- 其他链接：[SIMT implicit GEMM PR](https://github.com/ggml-org/llama.cpp/pull/34625)

llama.cpp 把已有的 SIMT tiling 路径用于 Maxwell、Pascal 和 Volta 的 `CONV_2D`，沿用 AMD 路径的归约阈值。发布说明称，这些 GPU 原来的直接卷积 kernel 在实际形状上耗时是隐式 GEMM 路径的 5 至 30 倍。

## AMD 动态

### vLLM 在 RDNA 3.5 上为 W4A16 MoE 分别使用 HIP decode 和 Triton prefill {#b1}

- 来源：[vLLM PR #65754](https://github.com/vllm-project/vllm/pull/65754) · 发布时间 2026-12-14 · 其他

vLLM 合入 `rdna_hybrid` MoE 后端。它在 gfx115x 上为对称 INT4、group size 128 的 compressed-tensors checkpoint 自动启用，decode 走融合 HIP skinny GEMM，prefill 走 Triton。

在 Radeon 8060S（gfx1151）上测试 Qwen3.6-35B-A3B W4A16 时，batch 1 和 4 的端到端解码速度分别为原 Triton 后端的 1.45 倍和 2.31 倍。1 至 32 并发时的 serving 吞吐为原来的 1.19 至 1.37 倍。2,048 和 8,192 token 的 prefill 表现接近原后端，GSM8K 结果相差不到一个标准误差。

### vLLM 的 Muse Spark monokernel 支持 FP8 稠密权重和 FP8 KV cache {#b2}

- 来源：[vLLM PR #71788](https://github.com/vllm-project/vllm/pull/71788) · 发布时间 2026-12-14 · 其他

vLLM 在 gfx950 合入 Muse Spark monokernel 的两种 FP8 支持。QKV、pooler 和 unpooler 的 E4M3 权重在计算时扩为 BF16，再按行缩放部分和。目标模型和 DSpark drafter 都可以读写 E4M3 KV，验证注意力在将 KV 搬入 LDS 时扩为 BF16，矩阵指令仍用 BF16。

在 MI355X 上运行 Muse Spark Open、TEP8、100K 上下文和 DSpark k=7 时，使用 FP8 权重的 monokernel 覆盖 1 至 4 个请求，5 个以上请求走常规 FP8 层。固定 FP8 稠密权重并使用合成接受长度 4.05，在 4 个请求下，FP8 KV 和 BF16 KV 的解码步 P50 分别为 11.493 和 11.634 ms。

### AMD 披露第六代 EPYC 在 agent 基础设施和沙盒负载上的测试 {#b3}

- 来源：[AMD Blog](https://www.amd.com/en/blogs/2026/the-workloads-behind-every-agent-6th-gen-amd-epyc-serve.html) · 发布时间 2026-12-14 · 博客

AMD 公布 EPYC 9006 系列的通用服务和 agent 工作负载数据。该系列每插槽最高 256 核、512 线程，内存带宽最高 1.6 TB/s，并支持 PCIe Gen 6。AMD 报告，单路 EPYC 9996 在 agent 流程的 5 个 CPU 密集阶段合计达到单路 Xeon 6980P 的 2.74 倍性能。

在 AMD 的双路内测中，512 核 EPYC 9996 与 256 核 Xeon 6980P 都满载 KVM 虚拟机，以各自全部虚拟机汇总吞吐计算。包含 NGINX、Redis 等在内的 8 个云原生负载，吞吐几何均值之比为 3.31。AMD 另按机柜规格估算，采用 400 W 版 256 核 EPYC 的 Helion 机柜，在相同机柜高度下可容纳的 agent 数是 NVIDIA Vera 48U MGX 机柜的约 1.5 倍。

### SGLang 在 MI350X 上缩短确定性 MoE 推理的首 token 延迟 {#b4}

- 来源：[SGLang PR #46323](https://github.com/sgl-project/sglang/pull/46323) · 发布时间 2026-12-14 · 其他

SGLang 为 gfx950 上未量化的 Triton MoE 加入第二套确定性 kernel 配置。超过 64 个 token 时用更大的 tile，较小的 batch 沿用原配置。两种配置对同一 token 的结果逐位一致。

在单张 MI350X 上，Qwen3-30B-A3B 和 DeepSeek-V2-Lite 处理 1K token 输入时，TTFT 降低 15% 至 17%，吞吐最高提高 9%。端到端测试把相同 prompt 放在 1 至 50 不同大小的 batch 中，两种模型各 2,550 个响应的 token ID 和 logprob 均与单请求结果一致。

### SGLang 在 gfx950 上按层重排 Muse Spark 的 MXFP4 专家 {#b5}

- 来源：[SGLang PR #52811](https://github.com/sgl-project/sglang/pull/52811) · 发布时间 2026-12-14 · 其他

SGLang 将 Muse Spark 的专家重排扩展到 gfx950 的 MXFP4 路径。该功能默认关闭，在 TP=EP 且并行度大于 1 时可开启。它按各层早期请求的专家负载做一次重排，以减少 collective 等待最慢 rank 的时间。

在单节点 8 卡 gfx950 的 TP4=EP4 测试中，对 128K 上下文，20、28、44 个运行请求下的解码步 P50 降低约 1.2% 至 3.1%。分离部署下，全 batch prefill 从 441 降至 423 ms。重排会暂停一次，耗时随模式和迁移量变化。PR 还指出，不同的首批请求可能得到不同的专家布局，进而改变部分 greedy 输出。

### vLLM 为 Amazon Ergo 增加 MI355X 上的八卡专家并行 {#b6}

- 来源：[vLLM PR #71245](https://github.com/vllm-project/vllm/pull/71245) · 发布时间 2026-12-14 · 其他

vLLM 为 Amazon-FMR/Ergo 合入 gfx950 支持，覆盖 TP8+EP8 和 DP8+EP8。MoE 路径使用 AITER CK-Tile 的 gate-only squared ReLU，权重为 MXFP4，激活为 BF16。在 8 张 MI355X 上的 TP8+EP8 验证中，测试覆盖 DSpark 投机解码，并对 16 层全注意力使用 FP8 KV cache。

### SGLang 为 Muse Spark 的长 prefill 接入 FlyDSL FP8 投影 {#b7}

- 来源：[SGLang PR #52812](https://github.com/sgl-project/sglang/pull/52812) · 发布时间 2026-12-14 · 其他

SGLang 让 gfx950 上 Muse Spark 的全宽 prefill QKV 和输出投影可选用 AITER FlyDSL 的 preshuffle FP8 GEMM，覆盖收集后的 Ulysses shard，改动也为 pipeline stage 提供同一路径。开关默认关闭。

在单节点 8 卡 gfx950 的 TP4 测试中，16K token 的 prefill 里每 rank 的 FP8 稠密 GEMM 从 80.1 降至 69.9 ms。作者报告，在约 2,048 行及以下，preshuffle 路径的输出投影慢于 CK。

### llama.cpp 让 RDNA 3 和 RDNA 4 的 tile attention 直接读取 Q4 和 Q8 KV {#b8}

- 来源：[llama.cpp b13267](https://github.com/ggml-org/llama.cpp/releases/tag/b13267) · 发布时间 2026-12-14 · 版本发布
- 其他链接：[量化 KV tile kernel PR](https://github.com/ggml-org/llama.cpp/pull/31234)

llama.cpp 为 tile flash attention 加入 `q4_0` 和 `q8_0` K/V 组合，在载入时把 KV 块反量化到共享内存。RDNA 3 和 RDNA 4 会为调优过的 GQA 形状选择该 kernel，覆盖 head size 64、128、256，且要求无 logit softcap。每个 KV head 对应的 Q 列数超过 64 时，主机侧先把 K/V 转为 FP16。

### ROCm 上的 Plasm 在 RDNA 4 上提供 UEFI 和 Linux 两条推理路径 {#b9}

- 来源：[ROCm/plasm](https://github.com/ROCm/plasm) · 发布时间 2026-12-14 · 其他

Plasm 仓库公开了面向 RDNA 4 gfx1201 和 Zen 5 的推理引擎，分别提供裸机 UEFI 和 Linux `/dev/kfd` 执行路径。项目 README 在 32 GiB Radeon AI PRO R9700 上报告，搭配 DFlash2 时，EXL3-INT8 的 UEFI 配置解码达到 535.54 tok/s，同量化格式的 Linux 路径使用 CPU 和 GPU drafter 分别达到 462.42 和 430.10 tok/s。

### AMD 在 MI300X 上微调 π0.5 并用 Radeon 驱动机械臂叠积木 {#b10}

- 来源：[ROCm Blogs](https://rocm.blogs.amd.com/artificial-intelligence/vla-il-pi05/README.html) · 发布时间 2026-12-14 · 博客

AMD 演示了 Franka Research 3 机械臂的模仿学习流程。团队遥操作采集 112 次叠积木演示，留出 12 次用于评估，在 8 张 MI300X 上用分布式数据并行微调 π0.5，再用 32 GB Radeon AI PRO R9700 执行推理。模型以 25 Hz 预测 50 个动作，即每次约 2 秒的轨迹。实际机械臂上表现最好的 checkpoint 出现在约 7,000 至 10,000 步，每项实机情景的评估规模为 2、3 或 7 次试验。

## 业界要闻

### DeepSeek-V4.1-Flash-1214 通过并行工具调用缩短 agent 任务耗时 {#c1}

- 来源：[DeepSeek 发布公告](https://api-docs.deepseek.com/news/news261214/) · 发布时间 2026-12-14 · 模型发布
- 其他链接：[模型权重与评测](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)

DeepSeek 将 V4.1-Flash-1214 上线网页、App 和 API，沿用现有 API 调用方式，并以 MIT 许可证公开权重。与 1017 版相比，1214 在输出长度相近时可通过并行工具调用减少来回次数和等待时间，DeepSeek 报告其在 DeepSWE v1.1 和 Terminal-Bench 4.1 上的得分与任务耗时关系均有改善。

模型卡给出的 Terminal-Bench 4.1 得分由 39.2 升至 61.1，编码 agent 评测用了 Claude Code harness。OSWorld V2.1 的 82 项离线任务上，分数由 74.9 升至 83.3。公告还称，新版在配套 agent 框架和授权下可以读取屏幕并在后台操作电脑。

### ChatGPT 的 Skydive 开始实时操作 Mac 桌面 {#c2}

- 来源：[OpenAI](https://openai.com/index/meet-skydive/) · 发布时间 2026-12-14 · 产品

OpenAI 在 ChatGPT 的 macOS 客户端推出 Skydive。用户可用语音或文字让它点击、打字和切换应用，也能在运行中纠正方向或停止操作。Skydive 可以在屏幕上叠加文字、图形和标注。OpenAI 称，这项功能采用了 GPT-6 系列在 computer use 速度、准确率和 alignment 上的新进展。

在从看到新信息到点击的动作测试中，OpenAI 报告默认档和最快档分别比使用同一个 GPT-6.1 Terra 模型的既有 ChatGPT computer use 快 17 倍和 26 倍。首批面向欧洲经济区、英国和瑞士以外的 Pro 用户，以及全球 Business Premium 用户。最快档向 Pro 500 开放。

### Google 在 Gemini App 推出可持续对话并在后台执行任务的 Agent {#c3}

- 来源：[Google Gemini Agent](https://gemini.google/overview/agent/) · 发布时间 2026-12-14 · 产品
- 其他链接：[Google 向 The Verge 提供的上线说明](https://www.theverge.com/tech/1055733/google-gemini-ai-agent)

Google 在面向个人用户的 Gemini App 新增 Agent 页签，让用户在同一段连续对话中委托任务，例如跟进邮件、选购商品或代打电话。Google 表示，后台网页任务在专用的硬件隔离虚拟机内运行。用户开启 Personal Intelligence 后，Gemini 可使用 Gmail 和 Calendar 等应用的数据。

Google 从美国、加拿大、澳大利亚和韩国开始推出该功能，覆盖移动端、网页和桌面。Gemini Live 也增加了在语音对话中接收任务并转到后台执行的能力。

### Apple 让 Siri AI 在 27.3 更新中执行更多跨应用任务 {#c4}

- 来源：[Apple Newsroom](https://www.apple.com/newsroom/2026/12/apple-expands-siri-ai-to-be-even-more-helpful-with-27-3-software-updates/) · 发布时间 2026-12-14 · 产品

Apple 随 27.3 系统更新扩展 Siri AI 的跨应用操作。用户可以让 Siri 在 Photos 整理某次旅行的照片、在 Mail 批量移动邮件，或者依据 Safari 网页的完整内容在 Notes 建立清单。iPad 的相机加入 Siri 模式，可以从镜头中的传单提取日历事件。HomePod mini 2 也可借助配对的 iPhone 使用 Siri AI。

在 iPhone、iPad、Mac、Apple Watch 和 Apple Vision Pro 上，Siri AI 新增繁体中文、挪威语、土耳其语和越南语。Apple 称，受支持的 Health 查询通过设备端处理和 Private Cloud Compute 保护个人数据。

### Perplexity 以 350 亿美元估值完成有 NVIDIA 参与的新一轮融资 {#c5}

- 来源：[Perplexity CEO Aravind Srinivas 的披露](https://www.linkedin.com/feed/update/urn:li:activity:7538273805308391425/) · 发布时间 2026-12-14 · 行业动态
- 其他链接：[TechCrunch 对原帖的引述](https://techcrunch.com/2026/12/14/perplexity-raises-at-35-billion-valuation-with-participation-from-nvidia/)

Perplexity CEO Aravind Srinivas 披露，公司以 350 亿美元估值完成一轮融资，NVIDIA 提供了大额支持。他同时称，企业业务目前占收入的 48%，覆盖 52 家 Fortune 100 公司。按 Srinivas 公布的年内用量，Perplexity 已处理超过 1,000 万亿 token，其中 74% 来自 Computer 或 Teammates 中的 agent 任务。

### Apple 推迟公开发布 Apple Watch 的 Siri Recap 和 Live Rewind {#c6}

- 来源：[Apple 发言人提供给 The Verge 的声明](https://www.theverge.com/news/1055729/apple-is-delaying-siri-recap-and-live-rewind) · 发布时间 2026-12-14 · 产品
- 其他链接：[Apple 27.3 更新公告](https://www.apple.com/newsroom/2026/12/apple-expands-siri-ai-to-be-even-more-helpful-with-27-3-software-updates/)

Apple 发言人 Nikki Rothberg 表示，公司将推迟原定年内公开发布的 Siri Recap 和 Live Rewind，继续调整功能并处理收到的反馈。两项功能留在开发者和公开测试版中，适用于 Apple Watch Series 12 和 Ultra 4。Siri Recap 生成对话摘要，Live Rewind 可显示最近 15 秒的转写，均需用户主动开启。

### Microsoft 测试拒答行为失效后训练式防护能否继续起作用 {#c7}

- 来源：[Microsoft Research](https://www.microsoft.com/en-us/research/blog/small-model-edits-can-remove-ai-refusal-behavior-but-a-training-based-defense-persists/) · 发布时间 2026-12-14 · 博客

Microsoft Research 测试了模型拒答行为被移除后，训练式防护 Fool’s Gold 的表现。研究团队报告，在所测模型修改下，Fool’s Gold 仍能降低模型给出有害回答时的可靠性。

### Dean Ball 提议用独立评估为前沿 AI 实验室的失控风险定价 {#c8}

- 来源：[Dean Ball 在 OpenAI 网站发表的文章](https://openai.com/index/is-insurance-the-answer/) · 发布时间 2026-12-14 · 博客

Dean Ball 提议让保险公司依据第三方技术评估，为前沿 AI 实验室内 agent 失控的风险承保和定价。他提出，保费和承保条件可以让独立评估影响开发者的决策，保险公司则对低估风险可能带来的赔付承担经济责任。文章以 Ball 个人名义发表。
