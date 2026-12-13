---
title: "AI News Feed · 2026-12-14 · 详细报告 · Claude Opus 5.5"
period: daily
kind: detail
date: 2026-12-14
window_start: 2026-12-11T06:00:00+08:00
window_end: 2026-12-14T06:00:00+08:00
writer: claude
model: "Claude Opus 5.5"
---

## 重点方向

### vLLM 与 Dynamo 在 Vera Rubin NVL72 上服务 Kimi K3.1 Pro，同等交互速度下每卡吞吐达到 GB300 NVL72 的 8.08 倍，prefill 和 decode 各用不同的并行布局 {#a1}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) · 发布时间 2026-12-10 · 博客

NVIDIA、Inferact 和 vLLM 团队发文，介绍用 vLLM + NVIDIA Dynamo 在 Vera Rubin NVL72 上服务 Kimi K3.1 Pro 的优化。两套系统都跑 Dynamo vLLM。

- 模型：2.78T 参数 MoE，约 105B 激活参数，93 层，Kimi Delta Attention（KDA，线性注意力）与稀疏注意力约 3:1 混合。
- 测试：SemiAnalysis AgentX / InferenceX 的 agentic trace，指标是每卡总 tokens/s 对 P90 交互速度。新 token 的 prompt 长度从几千到几万，会话上下文常超过 100K。
- 主要数字：在 238 tok/s/user 下每卡 103.5K tok/s，是 GB300 的 8.08 倍；峰值每卡 175.8K tok/s；单请求 885 tok/s/user。
- Prefill：低并发用 TP8 + DCP8，把一个 prompt 切到 8 张卡上，TTFT 比 DEP 低；高吞吐用 DEP + DWDP，在每卡 8K 新 token 时 DEP 比 TP8 + DCP8 快约 1.5 倍。
- DWDP（源自 TensorRT LLM）：每张卡只存 dense 权重的一个分片，提前两层通过 NVLink 从其他卡拉取其余部分，专家仍走 EP。原本放不下的 DEP8 因此能放下（不用 DWDP 时每卡需约 180 GiB 专家权重加一份完整的 68 GiB dense 权重）；DEP16 下每卡 KV cache 从 71 GiB 增到 129 GiB。中等负载下两组 DEP8 + DWDP8 优于一组 DEP16，最大吞吐时 DEP16 + DWDP16 更好，因为瓶颈是 KV 容量。
- Decode：每卡低于约 1.5 个请求时用 TP16 + DCP16，在每卡 ≤0.25 个请求时比 DP 布局快 2–3.5 倍；更高负载用混合的 DP8 ×（TP4 + DCP4）配 EP32。EP32 每卡读 44.6 GiB 专家权重（EP16 为 89.1 GiB），在每卡 2–16 个请求时快约 2 ms，每卡可容纳 36 个请求（EP16 为 26）。与纯 DEP16/32 相比速度差 1–2 ms 以内，但每卡多 51 GiB KV，每步读取的 dense 字节少 4 倍，需要同步步进的 rank 从 32 个降到 8 个。
- 文中没有说明哪些改动已合入 vLLM 主线。

### 同一套 Vera Rubin 部署把 prefill 和 decode GPU 上空闲的 HBM 并入 Mooncake 的全局 KV 池，在 2176 并发下前缀缓存命中率保持 95.5% {#a2}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) · 发布时间 2026-12-10 · 博客

在最大吞吐点，KV 存储容量是硬约束，被逐出的会话需要很长的重新 prefill。

- 做法：缓存的上下文放在一个覆盖所有 tray 主机 DRAM 的全局 Mooncake 池里，任何 prefill rank 都能通过 RDMA 加载任意会话的前缀；prefill 和 decode GPU 上未用的 HBM 也以 “HBM slices” 的形式加入同一个池。这延续了作者此前在 MiniMax M3.1 Flash 上的工作。
- C2176 下：新增 2,752 GiB（每张 prefill GPU 42 GiB，每张 decode GPU 44 GiB），在 17,824 GiB 主机 DRAM 基础上多出 15%；测量的一小时内前缀缓存命中率保持 95.5%。

### vLLM 为 Rubin 写的 MegaMoE 按 die 放置专家，KDA decode 改成单个常驻 kernel 后每层从 162.3 µs 降到 42.7 µs {#a3}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) · 发布时间 2026-12-10 · 博客

同一篇文章里 Rubin 专用 kernel 的部分：

- 低延迟 decode：基于 vLLM 已有的专用 decode 后端（一张 CUDA graph，由 PDL 串起的 CuTe DSL kernel，kernel 内完成通信），batch 1 下 decode step 快 1.57 倍，batch 10 下快 3.2 倍。针对 Rubin 的 SM 数重新调优，用细粒度信号代替整 kernel 等待；新的 MoE expert kernel 融合激活函数，shared expert 与 routed expert 重叠；KDA head 融合到一个 thread-block cluster 上，每步只写一次递归状态；草稿 token 的校验按词表分片完成，不 gather 完整 logits；top-k 合并用一次 NVLink multicast，并与稀疏注意力重叠。
- MegaMoE（基于 FlashInfer 的实现）：EP16 快 1.8 倍，EP32 快 2.8 倍。用对称内存 arena 代替 NVSHMEM，每步专家规模交换的数据量缩小 32 倍，加深 dispatch 流水线，按形状选 tile，把输入 norm 折进 combine，输出逐位一致。
- 按 die 放置：本 die HBM 读取约 18 TB/s，跨两个 die 条带化时约 13 TB/s；把每个专家放在一个 die 上，EP16 decode 规模下 MoE 时间减少 16–18%。
- KDA decode：整体快 3.8 倍。一个常驻 kernel 循环处理（request, head）对，完成 64 KiB FP32 状态、checkpoint 写回、8×8 delta-rule 求解、RMSNorm、gate 和 MXFP8 量化，每层时间从 162.3 µs 降到 42.7 µs。

### Dynamo 路由和 vLLM 调度器改按注意力计算量而不是 token 数在 DP rank 之间均衡负载 {#a4}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) · 发布时间 2026-12-10 · 博客

文章指出，各 DP rank 的 token 数已经很接近（最忙 rank 与均值之比在 1.10 以内），但长上下文下的注意力计算量并不均衡。

- Dynamo router：同时选择 prefill 实例和 DP rank，按未命中缓存的 token 数、已缓存上下文上的注意力开销和排队工作量估计哪个选择最先完成。C512 下吞吐 +7%，P90 TTFT −13%，P99 TTFT −45%。
- vLLM 调度器：按估计耗时而不是 token 数给每个 rank 的一步设上限，长 prompt 排在最后。DEP16 A/B 测试中，等待最忙 rank 的时间占比从 30.0% 降到 24.5%，prefill 吞吐提升 10–14%。

### OpenAI 称 GPT-6.3 Astra 的持久模式可连续工作一天以上，在为定制 AI 硬件写 kernel 的 KernelGen 1P 上得分从 60.8% 升到 76.5% {#a5}

- 来源：[OpenAI](https://openai.com/index/introducing-gpt-6-3-astra) · 发布时间 2026-12-12 · 模型发布

OpenAI 在 GPT-6.3 Astra 的发布文中介绍了新的 persistent mode：模型可以独立工作数小时，“有时超过一天”，在 Codex 和 Responses API 中可用，需在 Codex 设置中开启。

- KernelGen 1P（为定制 AI 硬件生成 kernel）：持久模式下 76.5%，max effort 下为 60.8%。
- 数学研究题（提出时尚未解决，每题最多 24 小时）：78.5%，max effort 下为 67.3%。
- 模型发布本身见“业界要闻”小节。

### Ollama 的 MLX 运行时把不活跃的对话分页到磁盘，回到长对话时从检查点恢复，不再重新处理 prompt {#a6}

- 来源：[ollama/ollama v0.40.22](https://github.com/ollama/ollama/releases/tag/v0.40.22) · 发布时间 2026-12-11 · 版本发布
- 其他链接：[v0.40.22-rc2](https://github.com/ollama/ollama/releases/tag/v0.40.22-rc2)

Ollama v0.40.22 的 MLX 运行时会把闲置对话保存到磁盘，用户回到对话时重新加载。模型被卸载、中间用过别的模型或 Ollama 重启之后，长对话都能从最后保存的检查点继续。

- 默认自动开启，无需配置。
- 未使用的磁盘检查点默认 24 小时后过期（rc2 说明可用 `OLLAMA_KV_CACHE_DISK_TTL` 调整），启动时、模型加载和卸载时以及每五分钟清理一次。
- 分页数据最多占文件系统的 10%，并始终保留至少 5% 的空闲磁盘。大小、过期时间和存储位置都可以调整，也可以关闭。
- 同一版本还让 `deepseek-v4.1-flash` 可在 Apple 硬件上本地运行，需要至少 300 GB 显存，推荐 512G 的 Mac Studio；Windows CUDA 构建新增 B300（sm103）支持。

### Unsloth 让 Qwen4 的 GGUF 训练能在 Kaggle 的两张 T4 上运行，22 GB 显卡上快约 1.4 倍 {#a7}

- 来源：[unslothai/unsloth v0.1.933-beta](https://github.com/unslothai/unsloth/releases/tag/v0.1.933-beta) · 发布时间 2026-12-11 · 版本发布
- 其他链接：[v0.1.934-beta 补丁](https://github.com/unslothai/unsloth/releases/tag/v0.1.934-beta)

Unsloth 的这次更新称 Qwen4 GGUF 训练现在可以在 Kaggle 的两张 T4 上运行，在 22 GB 显卡上约快 1.4 倍；另外 Qwen4 在 Mac 上最多快 72%，RTX 显卡上的 QLoRA 也更快，并新增实时显示 tokens/s、CPU、GPU、内存和最近请求的 Monitor 页面。次日的 v0.1.934-beta 是修复 Qwen4 相关问题的小补丁。

### llama.cpp 修复 CUDA flash attention 在多个序列共用一个 mask 时越界读取的问题 {#a8}

- 来源：[ggml-org/llama.cpp b13250](https://github.com/ggml-org/llama.cpp/releases/tag/b13250) · 发布时间 2026-12-14 · 版本发布

修复说明：`flash_attn_mask_to_KV_max` 按 `sequence*nb[3]` 步进扫描 mask，而注意力 kernel 按 `(sequence % ne33)*nb[3]` 读取。当多个 Q 序列共用一个 mask（`mask->ne[3] == 1`，`Q->ne[3] > 1`）时，扫描会读到 mask 之外。修复后扫描与 kernel 使用相同的索引方式（PR #34597）。

## AMD 动态

### AMD 的 MOAT 用 coding agent 把 127 个 CUDA 项目移植到 ROCm，已向上游提交 119 个 PR、合入 38 个 {#b1}

- 来源：[AMD ROCm Blogs](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html) · 发布时间 2026-12-11 · 博客
- 其他链接：[Phoronix 报道](https://www.phoronix.com/news/AMD-MOAT-AI-Porting-CUDA-Code)

MOAT（Migration Orchestration via Automated Translation）是 AMD 在 2026 年 5 月底启动的开源项目，用现成的 coding agent（Claude Code 或 Codex）把 CUDA 项目通过 HIP 移植到 AMD GPU。数据截至 2026-11-30。

- 流程：五个 agent 角色，分别是 Intake（查许可证和已有 AMD 支持，只给建议，是否采纳由人决定）、Planner（写 `plan.md`）、Porter（实现并构建）、Reviewer（审 diff，可退回）、Validator（在 AMD GPU 上跑项目自己的测试，绑定到具体 commit）。
- 移植方式：CMake 项目加 CUDA→HIP 兼容头和 `enable_language(HIP)`；PyTorch 扩展走 PyTorch 的 hipify；也覆盖 Make、qmake、Rust、Go/cgo、Java FFM 和运行时 PTX。移植后仍用 `nvcc` 编译，保证 NVIDIA 用户可用。diff 中位数约 500 行。
- 完成标准：测试需在 wave64（Instinct MI200/MI300/MI350）、wave32（Radeon RX 7000/9000）和 Windows 上都通过，原文称“编译通过不算证据”。共在九种 GPU 和操作系统组合上验证，包括 MI450。
- 人工把关：采纳、预批准范围外的许可证、豁免、所有对上游可见的动作都由人决定；每个项目最多一个 PR，PR 描述里注明由 agent 起草，维护者可以选择退出。
- 数字：筛选 587 个候选，fork 179 个，完成 127 个，其中 105 个三项验证全部通过；PR 开 119 个、合入或落地 38 个、仍开着 77 个、关闭 4 个。137 个项目共用约 1.11 亿 token（验证约 4800 万、移植约 3200 万、审查约 1200 万、规划约 700 万），完成一个移植的 token 中位数约 71 万。构建 6,257 次，失败 1,992 次；测试 6,411 次，出错 1,760 次。
- 已合入或落地的例子：COLMAP、ALIEN、k2、TornadoVM（新增原生 HIP 后端）、PyTorch3D、FAISS、NVIDIA 的 barney 和 cuBQL、Leela Chess Zero、arbor、stdgpu。
- 经验沉淀为公开的 skill `moat-cuda-to-rocm`，有 330 多条记录，其中 93 条是运行时故障模式。
- 局限：数字只说明“能在 ROCm 上跑”，不涉及性能；52 个 fork 尚未完成，22 个已完成的移植未通过全部三项验证。

### MOAT 移植中最常见的错误来自 warp 宽度假设，过程中还发现 70 多个上游潜在 bug 和 8 个 LLVM 编译器 bug {#b2}

- 来源：[AMD ROCm Blogs](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html) · 发布时间 2026-12-11 · 博客
- 其他链接：[Hardware Busters 报道](https://news.google.com/rss/articles/CBMizwFBVV95cUxPelBYNHU4SlVIQlZ4aFY5SW1Bc3dpal9zeEN0T3dPVVhRN2NyOGdnUldzN0Y3Q2EzUDgyYmpWeXdyM3pYUHUtejdMWXY3azRNR1RRZGcwV3ZuZURNNE05Vnc1ODdTMzJiaVQ0STBkcVo5bkJJY1lIcHVZWEVHWFVoYlFHaGxpbDNmVWFtR0xTcURib2VKek1LYUhCMDZlSkRyeXd3eG1PVXJEb1kzSm9CSXJOcG9yZ0Z6aU1sU1FPWmw4aHV5NmFGQTAtR3otcm8?oc=5)

同一篇博客总结的常见 bug 类型：

- warp 宽度：GCN/CDNA 1–4 的 wavefront 是 64 lane，RDNA/CDNA 5 是 32 lane。每 lane 数组要按 64 分配，而 `blockDim / warpSize` 之类的计算要按 32 考虑。wave64 验证抓到的 bug 最多。
- lane mask：`__ballot_sync` 的结果转成 `uint32_t` 后，在 wave64 上丢掉一半 lane。
- shuffle 宽度：过大的 `__shfl` 宽度会被悄悄截断到 wavefront 大小。
- 内存：越界读取，以及假设设备内存初始为零。
- 浮点收缩：clang 的 `-ffp-contract=fast` 会跨表达式融合运算，导致精确比较的浮点测试失败。
- 宏顺序：`__HIP_PLATFORM_AMD__` 要等包含 `hip_runtime.h` 后才被定义；AMD 的 compute capability 数值与 NVIDIA 的有重叠。

合计在 40 个项目中发现至少 70 个上游潜在 bug，向 ROCm 和 AMD 库提交 45 个 issue，发现 8 个 LLVM 编译器 bug。例子包括：qrack 的设备到设备拷贝方向写反（在 NVIDIA 上同样出错），Leela Chess Zero 的竞态，HIP RT 和 Orochi 使用 32 位 lane mask，以及 ROCm 首次启动 kernel 时会重置应用的 `rand()` 种子。

### AMD 的 ReWiND 让只在 4k–16k 上训练的投机解码 drafter 在 400 万 token 上下文下仍有效，单节点 MI355X 上 decode 最快 2.60 倍 {#b3}

- 来源：[AMD ROCm Blogs](https://rocm.blogs.amd.com/artificial-intelligence/rewind-spec-dec/README.html) · 发布时间 2026-12-11 · 博客

ReWiND（Rebased Window Drafting）出自 AMD 论文 *Long-Context Drafting Does Not Require Long-Context Drafters*，是一种推理时方法，不改权重、不重新训练，目标模型仍对照完整前缀校验每个草稿。

- 问题：drafter 读完整上下文时，每轮要顺序读 K 次整个 KV cache，而目标模型只读一次；只加窗口又会撞上 RoPE 位置表上限（这里 P_max = 1,048,576），超过后平均接受长度（MAL）跌到约 1.1。
- 做法：EAGLE、DSpark 这类以目标模型隐状态为条件的 drafter，已经通过目标模型的特征拿到远处信息，所以 drafter 只看最后 W = 4096 个位置；位置减去一个运行中的偏移量（re-basing），窗口内相对距离保持精确；到达位置表末尾时一次性把缓存的 key 旋转回开头，摊销后增加约 0.4% 的 rotary 计算（cache-relative 重旋转约 10%）。
- 设置：单节点 8 × MI355X，TP8，基于 vLLM v0.34.0 的补丁；greedy，batch 1，K = 3，每个长度 5 个样本。通过 `draft_mode: "win_rebasing"` 和 `draft_window` 开启；draft KV cache 必须不量化。
- Kimi-K3（PG19，FP8 KV）相对只跑目标模型的加速比：Inferact drafter（5 层 MLA，16K 训练）在 8k / 128k / 1M / 2M / 4M 下分别为 2.05× / 2.22× / 1.96× / 2.20× / 2.60×（4M 时 MAL 3.73），不加窗口时 4M 只有 0.40×；RadixArk drafter（5 层 GQA，4K 训练）4M 下 1.87×，不加窗口 0.06×。BEAM-10M 对话在 4M 下两个 drafter 都是 2.02×。
- 其他模型：MiniMax-M3 在 4k–1M 下 2.08–2.62×；RULER 单针测试 8k–1M 共 120 个 prompt 结果全部与目标模型一致；Qwen3.5-35B-A3B 在 248k 下，原版 EAGLE-3 1.09×，加窗口后 3.05×，原生 MTP 2.87×，加窗口的 MTP 3.33×。
- 局限：有原生 MTP head 时 MTP 可能更强；只适用于以目标模型为条件的 drafter；结果都是 greedy、batch 1、n = 5。

### AMD 高层调整：Mark Papermaster 升任总裁兼 CTO，Vamsi Boppana 执掌新的 AI Group，Forrest Norrod 将于 2027 年退休 {#b4}

- 来源：[AMD 新闻稿](https://ir.amd.com/news-events/press-releases/detail/1309/amd-announces-executive-appointments-and-leadership-transitions-to-support-next-phase-of-growth) · 发布时间 2026-12-09 · 行业动态

AMD 于美东时间 12 月 8 日宣布一组高管任命和交接：

- Mark Papermaster：总裁兼 CTO，负责长期技术战略、路线图协调以及与关键客户、行业和政策制定者的沟通。
- Dan McNamara：EVP 兼数据中心解决方案事业部 GM，负责服务器和网络业务，1 月起从 Norrod 手中接过运营。
- Vamsi Boppana：EVP 兼 AI Group GM，这是一个更大的组织，合并了 GPU 业务、架构、芯片设计和平台/系统工程。
- Jack Huynh：EVP 兼计算与图形事业部 GM（客户端、游戏、边缘 AI）。
- Salil Raje：EVP 兼自适应与嵌入式计算事业部 GM，扩展 physical AI 和半定制业务。
- Anush Elangovan：SVP，中央软件工程，进入高管团队，负责把 AMD 各软件团队统一到共同基础上。
- 新闻稿还列出 Dr. Fei-Fei Li 任 EVP 兼首席科学家，领导 AMD Research。
- 退休：Forrest Norrod 1 月交出运营后担任顾问，2027 年 9 月退休；GPU 技术与工程 SVP David Wang 2027 年 3 月退休。
- Lisa Su 称公司带着强劲势头进入 2027 年，EPYC 和 Instinct 需求增长，Helios 正在扩大生产。

### AITER v0.1.32 在 gfx950 上把 bf16/fp16 线性 KV 的 batch prefill 默认后端从 CK 换成 FlyDSL，几何平均快 1.41 倍 {#b5}

- 来源：[ROCm/aiter v0.1.32](https://github.com/ROCm/aiter/releases/tag/v0.1.32) · 发布时间 2026-12-13 · 版本发布

AITER 每周版本 v0.1.32 中的这项改动（#9194）把 gfx950 上 bf16/fp16 线性 KV 的 batch prefill 默认实现从 CK 换成 FlyDSL，几何平均加速 1.41 倍。同版本的其他性能改动：MXMOE 对调优过的 1–8 token 行跳过 BM16 排序，最多快 1.35 倍（#9360）；gfx950 上为 DeepSeek-V4.1 decode 加速 MXFP8 GEMM（#9221）；gfx942 的 whole-MoE 后端支持 fp8 per_1x128 block scale（#9251）；MegaMoEV2 的 DeepSeek-V4.1-Flash EP8 草稿小输入路径扩展到每 rank 1024 token（#9493）。

### AITER 为 gfx1250 加入 MiniMax-M3.1 的 NVFP4 稀疏注意力 kernel，prefill 快 1.73 倍 {#b6}

- 来源：[ROCm/aiter v0.1.32](https://github.com/ROCm/aiter/releases/tag/v0.1.32) · 发布时间 2026-12-13 · 版本发布

v0.1.32 中针对 gfx1250 的改动：

- NVFP4 稀疏 prefill v3 kernel 把 tile 行分散到多个 wave 上，在 M3.1 prefill 上快 1.73 倍（#8819）。
- 新增 NVFP4 prefill 索引块打分（#8458）和 MiniMax-M3.1 NVFP4 decode 索引器加 top-k（#8817）。
- 新增 page-256 布局和滑动窗口的 `pa_decode_bf16` kernel（#9208），BF16/FP16 TDM GEMM 融合 SwiGLU epilogue（#9200）。
- 同一版本还为 `unified_attention` 加入确定性、batch-invariant 的 decode 选项（#6876），并加入 DFlash2 支持（#9110）。

### AMD 用 Warp 和 MuJoCo Warp 的 ROCm 移植在单张 MI350X 上约 16.5 分钟训练出四足机器人的速度跟踪策略 {#b7}

- 来源：[AMD ROCm Blogs](https://rocm.blogs.amd.com/artificial-intelligence/mujoco-warp/README.html) · 发布时间 2026-12-11 · 博客

博客演示 Warp（1.13.0）和 MuJoCo Warp（MuJoCo 3.9.0）的 ROCm 移植（`AMD-Ecosystem/warp`、`AMD-Ecosystem/mujoco_warp` 的 `amd-integration` 分支），主要面向 MI350X/MI355X（gfx950），也支持 MI300X/MI325X（gfx942）。

- 任务：Unitree Go1 四足机器人（12 个关节）的速度跟踪，用 PyTorch PPO 训练；物理、观测、奖励和重置都是 Warp kernel，策略也在 GPU 上。
- 4,096 个环境并行，每次迭代 98,304 个样本；500 次迭代在一张 MI350X 上约 16 分 29 秒（含首次模型下载和 kernel 编译）。
- 结果：零摔倒，完整跑满 20 秒的 episode，速度误差约 0.12 m/s。文中没有给出单独的吞吐数字，性能分析留到后续博客。

### AMD 的 Hummingbird-S2V 在 4 张 MI300X 上实时生成说话视频，5 秒片段耗时 4.83 秒 {#b8}

- 来源：[AMD ROCm Blogs](https://rocm.blogs.amd.com/artificial-intelligence/flashs2v/README.html) · 发布时间 2026-12-11 · 博客

Hummingbird-S2V 根据参考图像、语音和文字提示流式生成人物说话视频，有 1.3B 和 14B 两个规模，14B 版本基于 Wan2.2-S2V-14B 训练。

- 加速：用 DMD2 式蒸馏把采样从 50 步减到 4 步，推理时 `cfg=1.0`；用 FramePack 把历史帧压缩成固定大小的运动历史（73 帧），每段计算量不随已生成段数增长；部署上用 vLLM-Omni 加速和来自 Hummingbird-XT 的轻量 VAE 解码器。
- 延迟（81 帧、16 fps、480×832 的 5 秒片段）：4 × MI300X 上去噪 4.19 秒、解码 0.64 秒，共 4.83 秒；同配置下 LiveAvatar 7.39 秒，教师模型 Wan2.2-S2V 去噪 103.9 秒；单卡 MI300X 15.93 秒。
- 另有两个多人版本：免训练的 Hummingbird-S2V-CFG，以及用 person-aware attention 训练的 Hummingbird-S2V-Multi。页面没有给出代码仓库或权重地址。

### FastFlowLM 1.0.16 把 OGA-HIPEP GPU 后端以预览形式带到 Linux {#b9}

- 来源：[Phoronix](https://www.phoronix.com/news/AMD-FastFlowLM-1.0.16) · 发布时间 2026-12-13 · 版本发布

FastFlowLM 是用于在 Ryzen AI NPU 上运行 LLM 的开源软件，现已并入 ROCm。Phoronix 报道，周五发布的 1.0.16 版本以预览形式把 OGA-HIPEP GPU 后端带到 Linux，用于 GPU 加速。

### LMCache 开始发布面向 ROCm 7.2 的 nightly wheel，支持 MI300X/MI325X 和 MI350X/MI355X {#b10}

- 来源：[LMCache nightly-rocm](https://github.com/LMCache/LMCache/releases/tag/nightly-rocm) · 发布时间 2026-12-13 · 版本发布

LMCache 的 nightly 发布包含基于 ROCm 7.2 构建的 wheel，面向 gfx942（MI300X/MI325X）和 gfx950（MI350X/MI355X），ABI 与上游 `vllm/vllm-openai-rocm` 镜像（torch 2.13，cp312）匹配，可在上游 vLLM ROCm 容器里用 `pip install lmcache==0.5.10.dev139+rocm7.2 --no-deps` 安装。同日还有 Intel XPU 和 Rebellions RBLN NPU 的 nightly wheel。

## 业界要闻

### OpenAI 发布旗舰模型 GPT-6.3 Astra，原生理解音频和视频，Terminal-Bench 4.1 上以约十分之一的单任务成本超过 Claude Fable 5.2 {#c1}

- 来源：[OpenAI](https://openai.com/index/introducing-gpt-6-3-astra) · 发布时间 2026-12-12 · 模型发布
- 其他链接：[The Verge](https://www.theverge.com/ai-artificial-intelligence/1054987/openai-gpt-6-3-astra)、[Artificial Analysis](https://artificialanalysis.ai/articles/gpt-6-3-astra-new-number-two-intelligence)、[Simon Willison](https://simonwillison.net/2026/Dec/11/gpt-63-astra/)

GPT-6.3 Astra 是 GPT-6.2 Astra 的继任者，API 名为 `gpt-6.3-astra`。

- 可用性：在 ChatGPT 和 Codex 向 Plus、Pro、Business、Edu、Enterprise 用户推出，API 已可用；Plus、Pro、Business 的用量上限是 GPT-6.2 Astra 的三倍；standard 和 fast 模式在 API 上快 25%。
- 价格与 GPT-6.2 Astra 相同：每百万 token 输入 \$8、缓存输入 \$0.40、输出 \$40。
- 新能力：音频直接作为 token 处理，能捕捉语气和背景声；原生视频理解，多帧联合编码以节省 token，可以对短片段用更高帧率重看；面向 3D 模型转 2D 工程图、PCB 布局布线等物理工程任务；持久模式可连续工作数小时到一天以上。
- 基准（括号内为单任务成本）：Terminal-Bench 4.1 为 67.3%（\$4.40），Opus 5.5 和 Fable 5.2 为 65.8%（Fable \$49.98）；AA Intelligence Index v5.0.2 为 64.0（\$6.13），Fable 5.2 为 64.8（\$26.54）；Vals Index v2.3 为 71.7%；FrontierCode-AA 2.0 为 48.4%，Fable 5.2 为 48.8%；Harvey Legal Agent-AA v1.1 为 17.5%，Fable 5.2 为 7.2%。
- 安全：Preparedness 评级与 GPT-6.2 Astra 相同，网络安全为 Critical，生物/化学为 High，AI 自我改进为 High。OpenAI 称新模型更容易无视警告或超出用户要求行事，但多为低严重度行为。

### OpenAI 公开 12 篇由内部模型写的预印本，声称证明了 abc 猜想、Schanuel 猜想和 Dedekind zeta 函数的广义黎曼假设 {#c2}

- 来源：[openai/math：The abc conjecture](https://github.com/openai/math/blob/main/preprints/The-abc-conjecture-December-11-2026/paper.pdf) · 发布时间 2026-12-12 · 论文
- 其他链接：[Schanuel 猜想预印本](https://github.com/openai/math/blob/main/preprints/Schanuels-conjecture-December-11-2026/paper.pdf)、[MIT Andrew Sutherland 的 ERH 检查页面](https://math.mit.edu/~drew/erh/)、[Notebookcheck 报道](https://www.notebookcheck.net/OpenAI-claims-an-AI-proof-of-the-abc-conjecture-What-is-verified.1476883.0.html)

OpenAI 在 openai/math 仓库新增 12 篇署日期 12 月 11 日的预印本，作者署为一个未具名的内部模型。据报道：

- 分三组：超越数论 8 篇（含 Schanuel 猜想、阿贝尔簇的 Mumford–Tate 猜想、p-adic Schanuel）；丢番图 3 篇（abc、Vojta 猜想加强 Bombieri–Lang、有效 Zilber–Pink）；单独一篇约 145 页的 Dedekind zeta 函数广义黎曼假设。abc 论文 82 页，Schanuel 论文 21 页。
- 验证：MIT 数学家 Andrew Sutherland 对广义黎曼假设 Lean 证明的独立检查全部通过；abc 的四个 Lean 挑战中三个通过，一个辅助结果未通过 OpenAI 的 Comparator 工具；约 140 万行的 Schanuel Lean 证明目前检查全部通过。报道指出，这些检查只确认 Lean 代码证明了 OpenAI 写下的 Lean 命题，命题是否与论文所述一致是另一个问题；约 42% 的主要结果做了形式化，OpenAI 提醒未形式化的部分“可能有问题”。
- 尚无数学家完成对论文的审阅。OpenAI 在 10 月曾在一天内撤回同一系列的三篇论文。
- 此前 12 月 7 日，Anthropic 的数学家 Levent Alpöge 公布过借助 Claude 得到的 abc 和 Vojta 结果；OpenAI 表示在署名、优先权和并行工作问题上完全交给数学界判断。

### Anthropic 更新 8 月的风险报告，把自动化 AI 研发风险改为“不确定”，并把下一个前沿模型的预训练推迟到 1 月 {#c3}

- 来源：[Anthropic](https://www.anthropic.com/news/risk-report-updates) · 发布时间 2026-12-10 · 博客

Anthropic 针对其最强的内部模型 “Model 7” 发布了 2026 年 8 月风险报告的两项更新。

- 失调（misalignment）风险：仍为“低”，但高于 8 月。改评级不是因为内部事件或观察到的行为，而是 Model 7 能力强得多，更难有把握地评估。
- 自动化 AI 研发风险：从“低”改为“不确定”，Anthropic 认为已不能有把握地说低，但说“中”或“高”又会夸大。主要原因是安全：Anthropic 认为目前没有任何前沿开发者能阻止最老练、资源最充足的攻击者窃取模型权重等关键资产。AI 研发尚未完全自动化，但有些情况下模型已端到端做出可以直接用于生产的改进。
- 缓解措施：下一个前沿模型的预训练推迟到 1 月，可能进一步推迟，小规模研发、实验性预训练和现有基座模型的后训练继续进行；正在试行新前沿模型用于能力研究前等待 14 天；今后的前沿模型在预训练和对外部署前都要做风险评估，并由 Responsible Scaling Officer 批准；训练和运行最强模型必须使用高度受限的计算集群。
- 完整的风险报告预计在“未来几个月”发布。

### 据《华尔街日报》，OpenAI 11 月未完成大部分营收目标，企业产品销售比目标低 42% {#c4}

- 来源：[The Wall Street Journal](https://www.wsj.com/tech/ai/openai-financials-show-just-how-much-it-has-riding-on-new-model-launches-e6b6ac98) · 发布时间 2026-12-13 · 行业动态
- 其他链接：[TechCrunch](https://techcrunch.com/2026/12/12/openai-reportedly-sees-major-revenue-slowdown/)

TechCrunch 转述 WSJ 的报道（数字未经 OpenAI 确认）：

- OpenAI 11 月没有完成大部分营收目标，增长比夏季和初秋明显放缓。
- 企业产品销售比目标低 42%；面向企业客户的销售环比只增长 1%，消费者业务环比增长 6%。
- 此前 WSJ 报道 11 月底年化营收约 500 亿美元，意味着约两个月增长持平。
- 消费者订阅未达目标，难以让大广告主追加投入；GitHub、Jane Street、OpenRouter 等大客户的支出据称大幅下降。
- 可能原因包括年初的降价和 GPT 6.2 反响不佳，Sam Altman 承认“显然人们不喜欢 6.2 的一些地方”。OpenAI 寄望刚发布的 GPT-6.3 Astra 扭转趋势。

### 华为称 2026 年昇腾 AI 芯片出货超过 100 万，全年营收预计超过 1 万亿元 {#c5}

- 来源：[South China Morning Post](https://www.scmp.com/tech/big-tech/article/3377825/huawei-projects-tenfold-surge-ascend-ai-chip-shipments-despite-us-export-controls) · 发布时间 2026-12-12 · 行业动态

华为轮值董事长徐直军 12 月 12 日在深圳的全球核心供应商大会上发言，讲话发布在华为心声社区，多家媒体报道：

- 2026 年昇腾 AI 计算产品出货超过 100 万，超过年初预期；未来五年可能增长十倍。
- 预计大约每年推出一代新的昇腾，每代算力翻倍。
- 未来几年的主要瓶颈仍是供应不足，而不是需求。
- 全年营收预计超过 1 万亿元人民币（约 1500 亿美元），高于 2020 年 8910 亿元的纪录；2025 年营收为 8809 亿元。
- 报道指出，100 万的数字没有按芯片、加速卡或系统拆分，也不是审计数据；十倍目标是按芯片数、营收还是算力计算，华为没有说明。

### Broadcom 第四财季 AI 芯片收入 223 亿美元，同比增长 245%，并把 2027 财年 AI 收入指引上调到 1250 亿美元 {#c6}

- 来源：[Broadcom](https://investors.broadcom.com/news-releases/news-release-details/broadcom-inc-announces-fourth-quarter-and-fiscal-year-2026) · 发布时间 2026-12-10 · 行业动态
- 其他链接：[CNBC](https://www.cnbc.com/2026/12/09/broadcom-avgo-q4-2026-earnings-report.html)

Broadcom 公布 2026 财年第四季度（截至 11 月 1 日）业绩：

- 季度营收 354.4 亿美元，同比增长 97%；AI 芯片收入 223 亿美元，同比增长 245%；定制芯片（XPU）增长 270%，约占 AI 收入的 75%。
- 全财年营收 1065 亿美元，增长 67%，其中 AI 收入 580 亿美元。
- 指引：2027 财年第一季度营收约 387 亿美元，AI 收入 260 亿美元；2027 财年 AI 收入指引从 1150 亿美元上调到 1250 亿美元。
- 管理层预计 2027 财年将有四款 XPU 为四家前沿模型客户量产，2028 财年至少五款下一代 XPU 供四家客户。
- 公司向两家客户提供了残值担保，11 月 1 日敞口为 15 亿美元，预计到 2027 财年末增至约 500 亿美元。

### 约 255 位密码学研究者联名，要求 Anthropic 和 OpenAI 在有限保护措施下向密码学界开放最新模型 {#c7}

- 来源：[A Statement from Cryptography Researchers](https://cryptography-letter.ai) · 发布时间 2026-12-11 · 其他
- 其他链接：之前的报道：[Anthropic 禁止用 Claude 研究破解主流密码体系的新方法](../2026-12-10/brief.md#b1)

这封公开信回应 Anthropic 和 OpenAI 此前对使用其模型研究广泛使用的密码体系安全性的新限制，是对之前报道的后续。

- 诉求：两家公司“改变方向”，在“针对滥用的有限保护措施”下，让密码学界能使用最先进的模型。
- 理由：寻找漏洞对设计安全的密码学和保护依赖它的系统都是必要的，现有限制“妨碍了这项工作”；对手可以用其他模型找同样的漏洞，限制防御者“可能给攻击者带来优势”。
- 签名者约 255 人，均以个人身份签名，包括 Martin Hellman、Bruce Schneier、Philip Zimmermann、Dan Boneh、Cynthia Dwork、Joan Daemen、Vincent Rijmen、Phillip Rogaway、Matthew Green 等。

### Mozilla 用 GPT-6 Cyber 在约三周的测试中找到 146 个 Firefox bug，其中 17 个为高危 {#c8}

- 来源：[OpenAI](https://openai.com/business/customer-stories/mozilla-firefox-security) · 发布时间 2026-12-11 · 博客

OpenAI 发布的客户案例介绍 Mozilla 的做法：

- 用基于 Codex SDK 的轻量 Python 编排层，结合 Mozilla 已有的 fuzzing 和测试工具；按文档、威胁模型和文件级风险挑选目标，每个目标由一个 agent 在独立虚拟机里分析并验证假设。
- 两道检查：一个确定性测试（例如能让 Firefox 崩溃的测试用例），以及第二个 agent 确认发现属实、确认第一个 agent 没有为制造崩溃而改代码，并按威胁模型评定严重度。之后由工程师审查补丁是否修复了根因，再交第二位工程师 review 后合入。
- 结果：约三周发现 146 个 bug，17 个高危；以 2023 年修复的高危 bug 为基础对 198 个目标做变体扫描，又找到 14 个新 bug，其中 3 个高危。Mozilla 称 2026 年整体发现和修复的 bug 约为 2025 年的 8 倍。

### Meta 将于 12 月 14 日在大部分国家把 Instinct、Twin 等第三方 AI agent 移出 WhatsApp，英国 CMA 已开展调查 {#c9}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/10/ai-agent-instinct-rolls-out-its-own-app-ahead-of-whatsapp-removal/) · 发布时间 2026-12-11 · 行业动态
- 其他链接：[OfficeChai](https://news.google.com/rss/articles/CBMixAFBVV95cUxOWGd2cU10WW1EMkZXd1p5bS12SjBZZjdWQ2dtVlpQUE10bjlKUERNQzAyUkprcDNBYm1OZnhnZ0VzQ0U4dUlxa3RaNGxSRmxwMmFreEUwOWNkSTlDbnpqZkpheVlnZFZFZHByT1UzTWtZZ3dHaldFM0pOWlVISTlhLUxfczlHNm1aTXZHbDdHNXpydmJURUJzUmsxdDBsb21sTDdqcXQ1WmhNSlV6djJTVkxlcTRpSjMteEdPZGlJNlNWdWN2?oc=5)

- 个人 AI agent Instinct 将在 2026 年 12 月 14 日退出 WhatsApp，但在欧洲、巴西和土耳其保留，这些地方的监管机构已阻止 Meta 排除竞争对手的助手。Instinct 同时在美国上线 RCS，发布 Android 应用并开放 iOS 测试版；CEO Noah Shinn 称有“数百万用户”。
- Twin 的 CEO Hugo Mercier 称 Meta 给了它 30 天时间在全球大部分地区退出 WhatsApp，并指责 Meta 试图“扼杀竞争者”。
- WhatsApp 在 2025 年 10 月宣布禁止第三方通用 AI 聊天机器人，2026 年生效，现在也开始限制 agent；与此同时，Meta 正在扩大自家 agent Muse 的上线范围。
- 英国竞争与市场管理局（CMA）本周就 Meta 在 WhatsApp 上屏蔽竞争 agent 展开调查；意大利、巴西、欧盟和土耳其此前已迫使 Meta 允许竞争对手的 AI 助手。据报道，以色列竞争监管机构也将寻求法院命令，让竞争对手的 AI 留在 WhatsApp 上。

### Anthropic 的 Claude Managed Agents 以预览形式上线 Amazon Bedrock，模型调用在客户账户的 IAM 角色下运行 {#c10}

- 来源：[AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/introducing-claude-managed-agents-for-amazon-bedrock-preview/) · 发布时间 2026-12-12 · 产品

Claude Managed Agents for Amazon Bedrock 进入预览：Anthropic 托管的 agent 循环作为 AWS 服务运行，模型调用在客户账户的 IAM 角色下执行，工具运行在客户控制的环境中，访问私有系统通过 AgentCore Gateway。AWS 的博客介绍了工作方式，并演示如何构建第一个 agent。
