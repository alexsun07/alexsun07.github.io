---
title: "AI News Feed · 2026-12-16 · 详细报告 · GPT-6.2 Sol"
period: daily
kind: detail
date: 2026-12-16
window_start: 2026-12-15T06:00:00+08:00
window_end: 2026-12-16T06:00:00+08:00
writer: codex
model: "GPT-6.2 Sol"
---

## 重点方向

### SGLang 路由器结合共享 L3 KV cache 和实时负载预测首 token 延迟 {#a1}

- 来源：[SGLang PR #56952 合并记录](https://github.com/sgl-project/sglang/pull/56952) · 发布时间 2026-12-15 · 其他

SGLang 合入新的 `load_based` 路由策略，在整个 worker 池中按预计首 token 延迟（TTFT）选择 worker。策略用引擎上报的计数器在线估计 prefill 开销、L3 预取时间和 decode 步长，结合计算排队及正在 decode 的请求评分。它还跟踪已从 GPU L1 逐出、但仍可从共享 L3 读取的前缀，避免把这部分请求计作必须重算。

PR 在 8 张 GPU、179 并发和共享 Mooncake RDMA L3 的多轮 agent 负载下，与 `cache_aware` 对比。GPU 利用率不均衡的变异系数下降 26.5%–78.3%，prefill 排队时间缩短 25%–56%。GLM-5.3-Flash 的统一部署中，P95 TTFT 从 1,650 ms 降至 1,482 ms，平均值从 634 ms 升至 691 ms。DeepSeek-V4.1 Flash 统一部署的 P95 TTFT 从 764 ms 升至 788 ms。

### Coda 在投机解码验证时才从主机读取完整 KV cache {#a2}

- 来源：[Coda 论文摘要](https://arxiv.org/abs/2612.22688) · 发布时间 2026-12-14 · 论文

Coda 把分层 KV cache 和 self-speculative decoding 放进同一个 vLLM 实现。起草阶段用稀疏注意力读取 GPU 上的一小部分 KV，验证阶段每次从主机读取完整 KV，保留无损验证。它把小 KV 页组织成按页对齐的大段以合并 DMA 传输，在同一次 forward 中混排起草和验证请求，并按层预取 KV，与计算重叠。

作者报告，在长上下文负载上，token 生成吞吐相对 vLLM 在 PCIe 连接的 H100 NVL 上为 1.30–2.79 倍，在使用 NVLink-C2C 的 GH200 上为 2.16–3.44 倍。相对论文比较的无损 KV offload 系统，吞吐提高 23%–48%。

### TensorRT-LLM 为冷 KV 页加入 2.5-bit 和 3.5-bit TurboQuant 格式 {#a3}

- 来源：[TensorRT-LLM v1.4.0rc7 发行说明](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc7) · 发布时间 2026-12-15 · 版本发布
- 其他链接：[分数位宽 PR #22622](https://github.com/NVIDIA/TensorRT-LLM/pull/22622)、[此前的冷页压缩](../2026-12-10/detail-claude.md#a3)

继上一候选版给 offload 的冷 KV 页加入 TurboQuant 压缩后，TensorRT-LLM 在 v1.4.0rc7 加入 2.5-bit 和 3.5-bit 两种可选格式。发行说明将它们列为需显式开启的冷页格式。

### ChronoServe 把块扩散语言模型的块切换移到 GPU {#a4}

- 来源：[ChronoServe 论文摘要](https://arxiv.org/abs/2612.21600) · 发布时间 2026-12-14 · 论文

ChronoServe 让主机调度器只在请求到达或完成时介入，在两次调度之间由 GPU 连续执行多个去噪步骤。它把 prompt 块和去噪块放进同一个 CUDA graph，使用预留的 KV 页在 GPU 上原地切换块，并在 GPU 状态表中保存尚未完成的块内状态。

在六个开放权重的块扩散模型上，论文报告多 GPU 峰值吞吐平均为 LMDeploy 和 vLLM 的 2.23 倍。在线请求测试中，系统在保留解码语义的同时降低延迟，服务容量最高为基线的 3.6 倍。

### SGLang 在昇腾上按 token 交错切分 MLA 和 DSA 的注意力 KV {#a5}

- 来源：[SGLang PR #49271 合并记录](https://github.com/sgl-project/sglang/pull/49271) · 发布时间 2026-12-15 · 其他

SGLang 将 NPU 上 decode context parallelism（DCP）的 MLA 和 DSA 目标注意力 KV 从按页分片改为按 token 交错分片，覆盖 Kimi K3 的混合 MLA。prefill 和 decode 分离时，NPU 上的 Triton kernel 会先把发往每个 decode rank 的 KV 打包成连续缓冲区，再批量传输。普通 DSA 的 index-K、scale 及 draft KV 继续复制。

在昇腾 A3 的 1,024-token 传输测试中，使用相同数据量，旧按页传输耗时 33.45 ms，按 token 切分并打包后为 18.55 ms。另一个使用 16 层 GLM-5.2 W4A8 的端到端测试中，两种布局的 TTFT 和每 token 耗时差异都在 1% 以内。

### TensorRT-LLM 可通过 gRPC 接入外部推理引擎 {#a6}

- 来源：[TensorRT-LLM v1.4.0rc7 发行说明](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc7) · 发布时间 2026-12-15 · 版本发布
- 其他链接：[外部引擎 PR #23555](https://github.com/NVIDIA/TensorRT-LLM/pull/23555)、[PR #23628](https://github.com/NVIDIA/TensorRT-LLM/pull/23628)、[PR #23772](https://github.com/NVIDIA/TensorRT-LLM/pull/23772)、[PR #23764](https://github.com/NVIDIA/TensorRT-LLM/pull/23764)

TensorRT-LLM 的 `LLM`、`trtllm-serve` 和 OpenEngine 可以通过 `TLLM_ENGINE_ENDPOINT` 指向外部引擎。外部引擎用 gRPC 提供 `trtllm.engine.v1` 接口。

### Diffusers.js 用 WebGPU 在浏览器本地运行图像、视频和音乐模型 {#a7}

- 来源：[Hugging Face 博客](https://huggingface.co/blog/diffusersjs) · 发布时间 2026-12-15 · 产品

Hugging Face 发布 Diffusers.js 预览版，用 JavaScript 实现模型并调用 WebGPU kernel。它直接读取 Hugging Face Hub 上的 safetensors、GGUF、MLX 和 bitsandbytes NF4 权重，提供类似 Python Diffusers 的 `from_pretrained`、LoRA、scheduler、CPU offload 和可复现的随机种子。

首批支持八个模型家族，包括生成和编辑图像的 Qwen-Image 2.1、图像放大的 Kandinsky ImageSR 2.0、生成视频的 Wan 2.1 和生成音乐的 ACE-Step 1.5。模型权重首次运行时下载并缓存，提示词和生成内容在本机处理。

### BigRabbit 随上下文增长调整本地 MoE 推理的 batch 大小 {#a8}

- 来源：[BigRabbit 论文摘要](https://arxiv.org/abs/2612.22935) · 发布时间 2026-12-14 · 论文

BigRabbit 面向权重放不下消费级 GPU 显存的 MoE 模型，在并发请求状态和 GPU 专家缓存之间动态分配显存。它用性能模型预测专家缓存未命中，用在线学习调整 batch 大小，并通过 CUDA 虚拟内存池在两类缓存间转移显存容量，暂停的请求状态可移到主机内存。

作者在三款消费级 GPU 和 35B–320B 参数的 MoE 模型上测试，报告 decode 吞吐最高为开源基线 Strata 的 1.75 倍。对比预先知道请求输出长度的离线调度，平均 decode 耗时多 1.4%。

### vLLM 用 PyNvVideoCodec 3.0 从内存解码视频请求 {#a9}

- 来源：[vLLM PR #74096 合并记录](https://github.com/vllm-project/vllm/pull/74096) · 发布时间 2026-12-15 · 其他

vLLM 的 PyNvVideoCodec 后端升级到 3.0，复用解码器时可直接传入视频字节，省掉临时文件。PR 在 Qwen3-VL-8B、4 个 API server 和 32 个并发视频请求下测得，关闭 CUDA MPS 时，升级后 GB300 的吞吐从 2.10 升至 4.42 请求每秒，H100 从 1.19 升至 2.08。PR 将吞吐变化归因于库升级，并把 CUDA MPS 从必需改为建议。

### Unsloth 为 DeepSeek-V4.1-Flash-1214 自动 offload MoE 和 Engram {#a10}

- 来源：[Unsloth v0.1.935-beta 发行说明](https://github.com/unslothai/unsloth/releases/tag/v0.1.935-beta) · 发布时间 2026-12-15 · 版本发布
- 其他链接：[此前的模型发布](../2026-12-15/brief.md#c1)

继 DeepSeek 开放 DeepSeek-V4.1-Flash-1214 后，Unsloth 为这版模型加入自动 MoE 和 Engram offload。发行说明列出的本地运行起点是 RAM 与 VRAM 合计 64 GB，Engram 放在 SSD 上。

## AMD 动态

### AITER 在 MI355X 上把 MegaMoE 专家并行的通信和计算合进一个 FlyDSL kernel {#b1}

- 来源：[AMD ROCm 博客](https://rocm.blogs.amd.com/software-tools-optimization/flydsl_mega_moe_ep/README.html) · 发布时间 2026-12-15 · 博客
- 其他链接：[此前的 DeepSeek-V4.1-Flash EP8 草稿 MoE 路径](../2026-12-14/detail-codex.md#b6)

继 AITER 扩展 DeepSeek-V4.1-Flash 草稿 MoE 的 EP8 容量后，AMD 公开了 MegaMoE EP 在 MI355X 上的融合实现。每张卡用一个 FlyDSL kernel 完成 dispatch、两次 GEMM、结果回传和 combine，通过写入对端 GPU 内存传输数据，按 tile、行和 token 的就绪状态交错执行。权重用 MXFP4，支持 MXFP8 或 MXFP4 激活，并可把 shared expert 放进同一个 kernel。

对 DeepSeek-V4.1-Flash，EP4 prefill 在每 rank 2,048–32,768 行时，融合版的逐层测试速度为同一构建中分阶段实现的 1.6–2.5 倍。EP8 decode 重放每 rank 630 行的 A8W4 路由时，将 shared expert 放进融合 kernel，使每层从 332.2 µs 增至 343.5 µs。分阶段实现单独运行该 shared expert 增加 57.7 µs。

### AMD 在 MI355X 上用 FLy 提高三种 MoE 投机解码部署的吞吐 {#b2}

- 来源：[AMD ROCm 博客](https://rocm.blogs.amd.com/artificial-intelligence/FLy_on_LLM/README.html) · 发布时间 2026-12-15 · 博客

AMD 把免训练的 FLy 验证方法用于 GLM-5.3＋DFlash2、Kimi-K3＋DFlash 和 Kimi-K3＋DSpark。目标模型的输出分布熵低时，FLy 立即拒绝不匹配的 draft token。熵高时先暂时接受，若后续窗口内再次出现不匹配，再撤销接受。这一步复用目标模型的 logits。AMD 称 FLy 已进入 vLLM 上游。

- GLM-5.3＋DFlash2 在 8 张 MI355X 上用 SGLang 做单流测试。draft 深度为 3 时，相对 DFlash2 的吞吐增幅约 2%，深度为 7–8 时约 16%–17%。
- Kimi-K3＋DFlash 在 vLLM 的 46 组数据集与并发组合中，吞吐均为 DFlash 基线的 1.02–1.12 倍。以未加速模型为参照，各数据集的 GSM8K 相对得分为 99.3%–99.4%。
- Kimi-K3＋DSpark 在 SpeedBench-Qualitative、draft 深度 9、并发 2–64 下，吞吐为 DSpark 基线的 1.16–1.18 倍。并发 64 时，相对未启用投机解码的吞吐，DSpark 单独为 0.99 倍，叠加 FLy 后为 1.17 倍。

### AMD 在 vLLM 的 TP8 trace 中把 all-reduce 等待追溯到 HIP graph 回退和 CPU 争用 {#b3}

- 来源：[vLLM 博客](https://vllm.ai/blog/2026-12-15-when-the-trace-blamed-all-reduce) · 发布时间 2026-12-15 · 博客
- 其他链接：[HIP graph 与 CPU 争用小节](https://vllm.ai/blog/2026-12-15-when-the-trace-blamed-all-reduce#:~:text=Fix%3A%20incomplete%20HIP%20graph%20coverage)

AMD 在 8 张 MI355X 上分析 gpt-oss-120b 时，TP8 prefill 的 rocprof trace 显示 QuickReduce 占近一半时间。一处 all-reduce 的 rank 到达时间相差 7.81 ms，而按约 39 MB 数据量和 150–240 GB/s 带宽估计，传输约需 0.16–0.26 ms。团队随后在 host timeline 中发现 130–160 ms 的 GPU 空档，关联到 HIP graph 未覆盖的形状回退为逐 kernel 提交，以及主机 CPU 争用。

换用 AITER 算子路径后，示例迭代的 rank 到达时间差缩短至 0.017 ms。扩大 HIP graph 捕获范围后，余下的通信不均衡由 22.5% 降至 6%–12%。在没有竞争负载的主机上，最长的主机空档为 2.7 ms。

### ROCm Hyperloom 开始自动调优 Radeon 和 Ryzen AI Max 上的 vLLM {#b4}

- 来源：[AMD ROCm 博客](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-radeon/README.html) · 发布时间 2026-12-15 · 博客

AMD 将开源推理调优系统 Hyperloom 从 Instinct 扩展到 Radeon AI PRO R9700、R9600D、Radeon PRO W7900 和 Ryzen AI Max+ 395。Hyperloom 可调整服务配置、修改 vLLM 并通过 KernelForge 改写 GPU kernel，每次保留变更前都测量性能和准确率。

AMD 在这些设备上完成 12 次单 GPU、各 20 小时的搜索，再用新容器重新做 A/B 测试。随机输入为 512 token、输出为 128 token，并发 15 时吞吐为默认配置的 1.12–2.73 倍，中位数 1.63 倍。单用户速度为 1.03–4.22 倍，逐题对比未发现显著的 GSM8K 准确率差异。

### vLLM 在 RDNA 3.5 上默认选用 ROCM_RDNA_ATTN，并将后端移植到 RDNA 4 {#b5}

- 来源：[vLLM PR #67445 合并记录](https://github.com/vllm-project/vllm/pull/67445) · 发布时间 2026-12-15 · 其他

vLLM 为 `ROCM_RDNA_ATTN` 增加 gfx1150–gfx1153 和 gfx1200／gfx1201 的调优表。gfx1150–gfx1153 现在优先选用该后端，遇到不支持的输入回退到 Triton。RDNA 4 仍须显式开启，调优表在 RX 9070 XT 上测得。

PR 的 FP16 kernel 形状测试以几何平均计，相对 `TRITON_ATTN`，gfx1150 的 decode 和 prefill 分别为 3.58 倍和 8.59 倍，gfx1201 分别为 1.81 倍和 1.87 倍。

### vLLM 在 MI355X 上按 TP 度选择 gpt-oss-120b 的 MX scale 布局 {#b6}

- 来源：[vLLM 博客](https://vllm.ai/blog/2026-12-15-when-the-trace-blamed-all-reduce) · 发布时间 2026-12-15 · 博客
- 其他链接：[MX scale 布局 PR #44804](https://github.com/vllm-project/vllm/pull/44804)

AMD 为 gpt-oss-120b 的 W4A8 专家 GEMM 在 vLLM 中加上布局选择。TP1 和 TP2 使用 swizzled MX scale，TP4 和 TP8 使用普通 strided 布局，权重加载和 kernel 参数复用同一个选择逻辑。TP4 和 TP8 的每卡 GEMM 收缩维度分别为 720 和 360。

两种路径都调优后，strided 在 28 组 TP4／TP8 配置中赢了 23 组。对部分以 decode 为主的 1K 输入／1K 输出配置，swizzled 最多慢 19%。

### vLLM 在 ROCm 上让 DeepSeek-V4.1 的 DSpark 草稿专家参与 EPLB {#b7}

- 来源：[vLLM PR #74531 合并记录](https://github.com/vllm-project/vllm/pull/74531) · 发布时间 2026-12-15 · 其他

vLLM 让 DeepSeek-V4.1 的 DSpark 草稿模型在 ROCm 上注册其 MoE 层，支持同步和异步专家并行负载均衡（EPLB）。目标模型启用 EPLB 时，草稿侧现在也默认启用。若将草稿从 AITER MegaMoE 换到其他 MoE 后端，PR 要求关闭草稿 EPLB。

8 张 MI355X 的 DeepSeek-V4.1-Flash DEP8 测试中，AgentX 512 并发 profile 的草稿 MoE 从每步 394.4 µs 降至 351.6 µs，缩短 10.9%。该部分约占一步的 0.25%，PR 未报告端到端增益。

### AMDA 用 Rust 运行时在 AMD GPU 上运行 CUDA 二进制 {#b8}

- 来源：[AMDA 项目](https://github.com/cleett/amda) · 发布时间 2026-12-15 · 其他

AMDA 作者公开了一个 10.04 MiB 的 Rust 核心运行时，直接与 Linux 的 `/dev/kfd` 通信，提供 CUDA、cuBLAS、cuBLASLt、NCCL 和 NVML 的兼容接口，支持项目列出的 CDNA 和 RDNA GPU。

项目在同一张 MI300X 上将未修改的 llama.cpp CUDA 二进制与原版 ROCm 对比，报告 Qwen2.5-0.5B Q4_0 的 decode 为 1,007.3 对 788.3 token/s，约 1.28 倍。Qwen2.5-7B Q4_0 的 decode 为 337.3 对 302.3 token/s，约 1.12 倍。

### SGLang 在 MI300X 和 MI325X 上为 MiniMax-M3.1 Quark checkpoint 保留自定义 all-reduce {#b9}

- 来源：[SGLang PR #56400 合并记录](https://github.com/sgl-project/sglang/pull/56400) · 发布时间 2026-12-15 · 其他

SGLang 将 MiniMax-M3.1-Flash Quark MXFP4 的自定义 all-reduce 默认路径从 gfx950 扩展到 gfx942。启用条件是 attention TP 不超过该模型的 KV head 数，普通 TP2 和 TP4 满足条件，超过时继续走 RCCL。

在 4 张 MI325X 上，与 RCCL 相比，1–64 token 的 BF16 all-reduce 微基准速度为 1.30–1.64 倍。TP4、8K 输入／1K 输出、并发 1 的服务吞吐平均提高 22.3%，并发 32 时提高 1.4%。8K 输入／128 输出的首个测点在一次未预热运行中下降 26.6%，另一次预热后提高 5.0%。

### vLLM 在 Radeon 上测得 Octave 压缩 KV 可容纳 1.86–3.59 倍 token {#b10}

- 来源：[vLLM 博客](https://vllm.ai/blog/2026-12-14-radeon-attention) · 发布时间 2026-12-14 · 博客

AMD 与 Embedded LLM 比较了三代 Radeon 上的 vLLM 注意力后端。对 Qwen3.8-27B，在相同 KV memory 下，`ROCM_OCTAVE` 的 `octave_k3v4` 用有损 3／4-bit 压缩容纳 1.86–3.59 倍的 KV token，单请求速度与未压缩路径接近。测试用两张 R9700 跑 FP8、两张 RX 7900 XTX 或单张 Strix Halo 集显跑 W4A16。

## 业界要闻

### 英国 CMA 下令 Meta 在调查期间恢复竞争对手的 WhatsApp AI agent 接入条件 {#c1}

- 来源：[英国竞争与市场管理局公告](https://www.gov.uk/government/news/cma-orders-meta-to-allow-rival-ai-agents-access-to-whatsapp) · 发布时间 2026-12-14 · 行业动态
- 其他链接：[此前的 CMA 调查](../2026-12-14/detail-codex.md#c6)

继 12 月 9 日启动调查后，CMA 对 Meta 采取临时措施，要求它在英国按调查启动前的条件，允许第三方 AI agent 在 WhatsApp 上运营。监管机构将继续调查 Meta 在 WhatsApp 推广自家 Muse 的同时限制第三方 agent 的做法，是否违反英国竞争法。临时措施在调查期间有效。

### Gemini Decision 2 支持对最长 256K 的多模态输入直接输出选项概率 {#c2}

- 来源：[Google 发布公告](https://deepmind.google/blog/gemini-decision-2-a-frontier-decision-model/) · 发布时间 2026-12-15 · 模型发布

Google 发布 Gemini Decision 2，可在一次请求里针对同一份文本、图片、音频、视频或 PDF 批量回答是非题、多选题和按评分标准打分的问题，直接返回各选项概率。Google 报告，该模型在 Artificial Analysis Decision Index 得 79 分，比前一代高 13 分，端到端 API 延迟为 120–170 ms。

模型已通过 Google AI Studio 的 Gemini Decisions API 提供，企业端 Gemini for business 为公开预览。定价维持每百万输入 token \$0.10，输出 token 免费。

### NVIDIA 开放首个决策模型 Nemotron 3.5 Decision 8B 的权重 {#c3}

- 来源：[NVIDIA Technical Blog](https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/) · 发布时间 2026-12-15 · 模型发布

Nemotron 3.5 Decision 读取状态、问题和给定选项，一次为每个选项返回概率，供应用判断工具选择、检索相关性或是否把低置信度任务转交其他模型或人工。NVIDIA 提供 NVFP4 和 BF16 权重，列出 vLLM、SGLang 和 llama.cpp 等本地运行方式。

NVIDIA 引用 SAP 的发票付款工作流测试称，该模型在给定业务规则后正确回答了 4,062 个留出决策中的 98.7%。NVIDIA 还报告，Docusign 在一个文档分类任务上短程 LoRA 微调后，F1 从约 66% 升至约 82%。

### Anthropic 建议立法要求独立评估机构常驻前沿 AI 公司 {#c4}

- 来源：[Anthropic 政策公告](https://www.anthropic.com/news/policy-principles-embedded-evaluators) · 发布时间 2026-12-15 · 行业动态

Anthropic 提出七项立法原则，建议按 AI 收入或研发支出确定适用开发者，对这些开发者训练算力超过 10²⁵ FLOPs 的模型开展常驻评估。公司称 METR 团队已在 Anthropic 开展常驻工作。

提案建议独立评估员可使用与内部安全人员相近的模型、工具、算力和资料，并可与自愿参与的员工交谈。评估员应独立发表有证据的结论，对敏感信息作受约束的删节，并可将更完整的发现安全地提交政府。在证据表明存在紧迫的灾难性风险时，政府应能寻求法院命令限制相关模型的开发、内部使用或部署。

### OpenAI 让 ChatGPT 和 Codex 共用使用额度 {#c5}

- 来源：[ChatGPT 发行说明](https://help.openai.com/en/articles/6825453-chatgpt-release-notes) · 发布时间 2026-12-14 · 产品

OpenAI 在 ChatGPT 合并 Chat 和 Work 入口的更新中，将 ChatGPT 与 Codex 纳入同一个使用额度。用完额度后，Instant 的文本聊天依然不限量。用户可在 Settings 的 Usage 页面查看剩余额度和重置时间。此次更新从 Plus、Pro 和 Business 开始在移动端、网页和桌面端推出，Enterprise 将先做 beta。

### 《纽约时报》与 Google 扩大合作，授权在 Google AI 产品中使用新闻内容 {#c6}

- 来源：[The New York Times Company 公告](https://www.nytco.com/press/the-new-york-times-and-google-expand-relationship-to-include-a-i-content-agreement/) · 发布时间 2026-12-15 · 行业动态

The New York Times Company 宣布扩大与 Google 的现有商业合作，向 Google 的 AI 产品和服务提供获授权的《纽约时报》内容。

### Anthropic、OpenAI 和 Meta 披露并处置以虚假招聘招募俄军人员的活动 {#c7}

- 来源：[Anthropic 事件报告](https://www.anthropic.com/news/disrupting-deceptive-recruitment-russia) · 发布时间 2026-12-15 · 行业动态

Anthropic、OpenAI 和 Meta 表示，它们分别发现并处置了通过各自服务欺骗性招募外国人员、为俄乌战争中的俄方提供兵员的活动。Anthropic 称，其自动化系统于 2026 年 9 月发现一个违反使用政策的 Claude 账号，随后识别出至少 12 个与该活动有关的账号。三家公司封禁或停用了涉事账号，Anthropic 又根据调查结果加强了相关识别与审核流程。

### Google 发布可编辑歌曲段落和独立音轨的 Lyria 4 {#c8}

- 来源：[Google DeepMind 发布公告](https://deepmind.google/blog/lyria-4-evolving-music-generation-into-co-production/) · 发布时间 2026-12-15 · 模型发布

Lyria 4 在生成音频前会规划曲式、BPM、配器和歌词，生成 45 秒至 5 分钟的 48 kHz 音频。用户可以用自己的录音作为参考，重写指定段落，或提取、更换和重新编配独立音轨。Google 称生成或编辑的音轨都带有 SynthID 水印。

Lyria 4 开始在 Google Flow Music、Gemini API、Google AI Studio 和面向符合条件的 Google AI Ultra 订阅者的 Gemini app 上推出。Google 称 Gemini app 的编辑功能将在后续开放。

### Google 披露 Gemini 协助证明一族三维量子模型可实现被动量子存储 {#c9}

- 来源：[Google 研究案例](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-4-accelerating-science/) · 发布时间 2026-12-15 · 博客

Google 称，斯坦福物理学家 Patrick Hayden 使用 Antigravity 中的 Gemini，证明一族显式构造的三维局域量子模型同时耐受热噪声和微小扰动。研究者用 Lean 4 形式化验证了证明，并以预印本公开。

### OpenAI 报告 agent 产品占其 11 月企业输出 token 的 76% {#c10}

- 来源：[OpenAI 企业使用报告](https://openai.com/index/enterprise-ai-in-2027/) · 发布时间 2026-12-15 · 行业动态

OpenAI 按产品划分企业使用数据，将 ChatGPT Work、Codex 和 Dots 计为 agent 产品。按这个口径，agent 产品占企业输出 token 的比例半年内从 38% 升至 76%，去年同期为 3%。在所研究的各行业中，11 月这一比例从金融与保险的 62% 到制造业的 82%。

OpenAI 按每活跃用户的输出 token 对企业每月排名，报告前 10% 与中间 10% 企业的用量之比从 5 月的 4.9 倍升至 11 月的 8.1 倍。
