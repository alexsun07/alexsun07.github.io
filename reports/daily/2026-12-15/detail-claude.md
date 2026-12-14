---
title: "AI News Feed · 2026-12-15 · 详细报告 · Claude Opus 5.5"
period: daily
kind: detail
date: 2026-12-15
window_start: 2026-12-14T06:00:00+08:00
window_end: 2026-12-15T06:00:00+08:00
writer: claude
model: "Claude Opus 5.5"
---

## 重点方向

### vLLM Ascend 在 64 卡 Atlas 950 SuperPoD 上用 DEP64 和 W4A4 跑 DeepSeek-V4.1-Flash 的 128K decode，batch 64 起每卡吞吐超过 DeepSeek 自家的 DeepInfer {#a1}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash) · 发布时间 2026-12-14 · 博客

vLLM 的 Ascend 团队公布了 DeepSeek-V4.1-Flash 在华为 Atlas 950 SuperPoD 上的 decode 性能。

- 硬件：8 个节点共 64 张 Ascend 950DT NPU，主机为 Kunpeng 950，互连为 UnifiedBus。每张 NPU 有 96 GB HBM，带宽 4.0 TB/s。整柜 BF16 峰值 31.1 PFLOPS，MXFP8/HiF8 58.8 PFLOPS，MXFP4 114.1 PFLOPS。每张 NPU 有 15 条 112 GB/s 的链路，双向带宽最高 1.68 TB/s。每个 blade 上的 8 张 NPU 组成全连接 mesh，blade 之间经 Clos 交换互连。
- 并行方式：DEP64，即 DP64 + EP64 + TP1。模型有 384 个路由专家，每个 rank 再放 1 个冗余专家，每张 NPU 共 7 个物理专家。
- 测试负载：输入 131,072 token（用 Mock KV），每个请求输出 1,024 token。投机解码用 DSpark，每步 3 个草稿 token，接受长度按合成值 3.25 计。所有 64 个 rank 稳态跑满目标 batch。
- W4A4 下的结果（DeepInfer 的数字是从图上读的近似值）：

| 每卡 batch | vLLM tok/s/user | vLLM tok/s/NPU | DeepInfer tok/s/user | DeepInfer tok/s/NPU |
|---|---|---|---|---|
| 8 | 319.88 | 2,559.02 | 332 | 2,660 |
| 16 | 276.31 | 4,420.92 | 295 | 4,730 |
| 32 | 206.40 | 6,604.65 | 213 | 6,810 |
| 64 | 132.96 | 8,509.57 | 131 | 8,390 |
| 128 | 77.84 | 9,964.15 | 71.3 | 9,130 |
| 256 | 43.21 | 11,062.70 | 38.8 | 9,940 |

- batch 8 到 32 时 vLLM 略低于 DeepInfer，batch 64 及以上时 vLLM 领先。
- 文章说这项工作以 DeepSeek 开源的模型、kernel 和 DeepInfer 的结果为基础和参照。

### vLLM Ascend 的 MegaMoE 把两次路由专家矩阵乘都做成 FP4×FP4，结果直接写进 token 所属 rank 的接收缓冲区 {#a2}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash) · 发布时间 2026-12-14 · 博客

同一篇 Atlas 950 博客里介绍了 MoE 层 kernel MegaMoE 的 W4A4 实现。

- MegaMHC 把打包好的 MXFP4（E2M1）激活和缩放因子直接写进 MegaMoE 的通信缓冲区。GMM1 在 Cube core 上做 FP4×FP4。共享专家留在本地，走 MXFP8（A8W8）路径。
- GMM1 和 GMM2 之间有一个跑在 Vector core 上的融合 epilogue：SwiGLU，乘路由权重，再重新量化成 MXFP4。GMM2 直接读打包的 FP4 值和 E8M0 缩放因子，因此两次路由矩阵乘都是 FP4×FP4。
- URMA Combine：GMM2 每算完一个 tile，就从 global memory 直接写进 token 所属 rank 的接收缓冲区，不经过 Unified Buffer 中转，写入和后续 tile 的计算重叠。
- Data-as-Flag：接收槽先填入一个保留的 BF16 哨兵值，数据到达时覆盖它。Vector core 在一次遍历里同时检查是否就绪并累加输出，再加上共享专家的输出。最多跟踪 16 个候选 token，接收槽双缓冲。
- 在 EP64 下，W4A4 的 MegaMoE kernel 比 W4A8 基线快 1.065 倍（batch 128）到 1.276 倍（batch 1,024）。

### 在 Atlas 950 上把 DeepSeek-V4.1-Flash 从 DEP8 扩到 DEP64，每卡吞吐提高 93.7%，收益几乎全部来自 MoE 层 {#a3}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash) · 发布时间 2026-12-14 · 博客

同一篇博客给出了宽 EP 的扩展测试。条件是每张 NPU 32 个请求，强制均衡路由，每张 NPU 1 个冗余专家，开 DSpark。

| 配置 | 总请求数 | 每卡专家数 | Engram 位置 | tok/s/NPU | 平均 step (ms) | MegaMoE (ms) |
|---|---|---|---|---|---|---|
| DEP8 | 256 | 49 | CPU offload | 3,409.63 | 30.13 | 18.16 |
| DEP16 | 512 | 25 | HBM | 4,738.41 | 21.46 | 10.45 |
| DEP32 | 1,024 | 13 | HBM | 5,988.60 | 17.32 | 6.69 |
| DEP64 | 2,048 | 7 | HBM | 6,604.65 | 15.80 | 5.06 |

- DEP8 到 DEP64，每卡吞吐提高 93.7%。
- EP16 到 EP64（Engram 都在 HBM）：吞吐提高 39.4%，每步缩短 5.66 ms，其中 MegaMoE 减少 5.39 ms，约占缩短量的 95%。模型其余部分始终在 8 ms 左右（8.17 到 8.22 ms）。
- 收益递减：EP16 到 EP32 提高 26.4%，EP32 到 EP64 只提高 10.29%，因为 MegaMoE 在每步中的占比已经变小。

### vLLM Ascend 把 attention 输出投影和 LM head 按细粒度 TP 切开，减少每张 NPU 存储和读取的权重 {#a4}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash) · 发布时间 2026-12-14 · 博客

在 DEP 布局下，vLLM Ascend 可以在 DP 子组内对 attention 输出投影和 LM head 做细粒度 TP。

- attention 输出投影：DSA 的两段投影中，`wo_a` 按 attention 输出分组切，`wo_b` 按对应的输入通道切。数据流是 All-to-All、本地投影、再用 Reduce-Scatter 送回 token 所属的 rank。交换缓冲区容量固定，按 decode graph 的尺寸分配。
- LM head：权重沿词表维切分。hidden 行先补齐并 All-Gather，各卡用本地 GEMM 对自己那一片词表打分，再用 All-to-All 送回所属 rank。
- LM head 的切分通过 `finegrained_tp_config.lmhead_tensor_parallel_size` 配置，eager 和 graph 模式都可用，也可以和标准 TP 叠加（最后多一次 All-Gather）。

### vLLM Ascend 把 attention 元数据改成每个 batch 只算一次、用两个批量 kernel 生成，小 batch 下 step 中位延迟降 20% {#a5}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash) · 发布时间 2026-12-14 · 博客

同一篇博客里的几项主机侧和调度侧优化：

- attention 元数据：请求边界和窗口位置每个 batch 只算一次，在多个 KV cache group 之间共享。原来的许多小 kernel 换成两个批量 kernel，一个算 slot mapping，一个算滑动窗口索引。graph replay 之间复用预分配缓冲区上的 view。每个 DP rank 8 个请求时 step 中位延迟降低 20%，高吞吐场景每步省下 400 µs 以上。
- indexer 元数据放到 decode graph 内的独立 stream 上准备，与前面几层的计算重叠，indexer 使用结果前再同步。
- 宽 EP 下的 CPU 绑核：每个 rank 的 EngineCore 和 worker 绑到专属的、NUMA 本地的 CPU 池，减少迁移、提交抖动和 rank 之间的争用。小 batch 配置下，调度、batch 准备和 kernel 启动共用 5 个逻辑 CPU，ACL、release 和 runtime 回收线程各占一个逻辑 CPU。

### MLPerf Training v6.1 新增 Qwen3.5 397B 的 GRPO 强化学习测试，用 TensorRT LLM 做 rollout 的 Vera Rubin 提交在 56、64 和 1,024 卡三个规模上最快 {#a6}

- 来源：[NVIDIA Developer Blog](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/) · 发布时间 2026-12-14 · 博客

MLCommons 在 MLPerf Training v6.1 中加入了一个 agentic RL 测试：用 GRPO 训练 Qwen3.5 397B，NeMo Gym 让 agent 解决软件工程问题，agent 调用推理引擎、在 sandbox 里运行工具并得到 reward。计分是约 10 个训练 step 达到目标精度的时间，不含验证时间。

- 结果：56 卡 28.47 分钟（6.1-0119，配合 NeMo RL），快于 GB300 和 GB200 的提交。64 卡 24.82 分钟（Nebius 提交 6.1-0135）。1,024 卡也最快，文章没有给出具体时间。
- 负载特点：每个训练 step 512 条轨迹，每条约 30 次相互依赖的调用。上下文从约 8k 增长到 30k token，每轮新增约 1.4k token，前缀缓存命中约 96%。引擎还需要为每个采样 token 返回 logprob。
- 64 卡、7K 次 rollout 的平均耗时 140.5 s，其中 decode 76.2 s（54%），首 token 之前 20.1 s（14%），sandbox 启停 14.7 s，agent 循环 13.5 s，评估 8.7 s，工具调用 7.2 s（约 5%）。
- TensorRT LLM 为 RL 提供运行中更新权重、暂停和恢复生成、agentic 训练 API 等功能，跑在可选的 Ray orchestrator 上。训练端从 replay buffer 取已完成的轨迹，rollout 不停；每个训练 step 后刷新引擎权重。
- 部署方案按三步选定：先由训练 step 时间和并行 rollout 数定出延迟预算（rollout 最多领先训练 4 步，在途轨迹上限 5 × 512）；再对每种布局画出每卡吞吐与延迟的曲线，选满足预算的最优者。56 和 64 卡用分离式 DEP（attention 数据并行加专家并行），1,024 卡用聚合式 TEP（attention 张量并行加专家并行）。prefill 服务最少 4 卡，两个 4 卡服务比一个 8 卡服务的 context 阶段耗时少 35%。prefill 和 decode 的利用率都控制在 70% 以下。
- 三个配置文件名里都带 “mxfp8”。复现用 TensorRT LLM 的 `feat/rl_rc` 分支和 NeMo RL 的 `26.09-beta`。

### NeMo RL 的 shard-to-shard 权重同步把每个专家直接发给存它的 GPU，RL 每步的 refit 从约 21 秒降到 2.5 秒 {#a7}

- 来源：[NVIDIA Developer Blog](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/) · 发布时间 2026-12-14 · 博客

在上面的 MLPerf RL 提交中，训练端到 rollout 引擎的权重同步（refit）约占一个训练 step 的 4%。NeMo RL 的 `nccl_reshard` 按分片对分片的方式，把每个专家直接发送到 rollout 端存放它的 GPU。加上更快的专家加载和其他调优，小规模配置下 refit 时间降低约 88%，从约 21 s 降到 2.5 s。

### TensorRT LLM 为 RL rollout 做的几项引擎优化：attention DP 同步合并、分段 CUDA graph 和 Gated DeltaNet kernel {#a8}

- 来源：[NVIDIA Developer Blog](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/) · 发布时间 2026-12-14 · 博客

同一篇博客列出的 rollout 引擎优化：

- attention 数据并行的同步：每个 step 的 6 次同步合并成 2 次 all-gather，并减少构造响应的次数，每次迭代快约 16%。
- TEP 的主机开销：分段 CUDA graph 让 64 卡聚合部署的端到端时间缩短约 24%；Ray 下的多节点 all-reduce 让聚合 rollout 时间缩短约 11%。
- Gated DeltaNet：GDN 占模型四分之三的层。融合算子，并在混合 batch 中为 decode 单独走一条路径，每次混合迭代的主机时间中位数降低约 16–19%。

### IBM 的 Programmatic Inference 让模型先把请求写成带校验的 Python 程序再执行，Granite 4.1 3B 的指令遵循得分超过直接推理的 8B {#a9}

- 来源：[Hugging Face Blog](https://huggingface.co/blog/ibm-research/programmatic-inference) · 发布时间 2026-12-14 · 博客
- 其他链接：[论文](https://arxiv.org/abs/2612.08326)

IBM Research 介绍了推理方法 ProgInf，针对模型内容答对、但漏掉字数、顺序、合计等可检查约束的问题。

- 两个角色：Program Generator 是加了 LoRA adapter 的 Granite 4.1，为每个请求写一段 Python 程序；Executor 是不加 adapter 的 Granite 基座模型，负责回答程序里的模型调用。两者由同一个 vLLM 上的 Granite 基座模型服务，生成程序时挂 ProgInf LoRA，执行时用基座权重。
- 程序用 IBM 的开源库 Mellea 编写。每条显式或隐含的要求编码成确定性的 Python 校验（计数、格式、长度）或由模型判定的要求，挂在模型调用上，并配上重试策略，例如 `RepairTemplateStrategy(loop_budget=3, ...)`。检查失败时只带着反馈重试那一次调用，其他已完成的调用保留。程序在资源受限的 sandbox 里运行，接口返回答案、程序和执行 trace。
- 结果（Granite 4.1，直接推理对比 ProgInf）：七个指令遵循基准上 3B 从 37.4 升到 42.1，8B 从 41.0 升到 46.3；全部十个基准上 3B 从 42.8 升到 47.2，8B 从 48.4 升到 53.4。IFBench 提高 9.7/10.0（3B/8B），CUTE 提高 7.1/13.6；TreB 精确匹配提高 5.1/18.9，但 LLM 评分略降 0.3/2.4。
- 局部修复每个任务多花约 188/175 个 token，Best-of-N 要约 495/631 个，收益相当。
- 训练：先用 GPT-OSS-120B 生成并过滤的约 34k（3B）和 24k（8B）条程序数据做 SFT，再用成对 reward 做 GRPO。未经训练时，74%（3B）和 68%（8B）的零样本程序无法运行。
- Granite 和 Mellea 已开源，有 Hugging Face Space 演示；ProgInf adapter、endpoint 工具包和 agent harness 集成尚未发布。

### llama.cpp 让 Pascal、Volta 等没有 MMA 的老 NVIDIA GPU 也走 SIMT 隐式 GEMM 的 conv2d，此前的回退路径慢 5 到 30 倍 {#a10}

- 来源：[llama.cpp b13269](https://github.com/ggml-org/llama.cpp/releases/tag/b13269) · 发布时间 2026-12-15 · 版本发布

据 release 说明（PR #34625），CONV_2D 的隐式 GEMM 路径此前只在有 MMA 的设备、MUSA 和没有 WMMA 的 AMD GPU 上启用。Turing 之前的 NVIDIA GPU（Maxwell、Pascal、Volta）会回退到 direct kernel，在实际形状上慢 5 到 30 倍。这次改为在没有 MMA 的 NVIDIA GPU 上也使用 SIMT 版本的隐式 GEMM。

## AMD 动态

### ROCm 组织下出现实验项目 Plasm，用手写汇编绕过 ROCm 运行时在 RDNA4 上跑 Qwen4-35B-A3B，自报 decode 535 tok/s，约为 llama.cpp 的 4.4 倍 {#b1}

- 来源：[ROCm/plasm](https://github.com/ROCm/plasm) · 发布时间 2026-12-15 · 其他

ROCm 的 GitHub 组织新增仓库 Plasm（pl.asm，“Phase-Locked ASM”），是一个用 x86-64 汇编和 AMD GPU ISA 手写的推理引擎。

- 目标硬件：RDNA4 `gfx1201`（Radeon AI PRO R9700、RX 9070 XT）加 Zen 5 CPU；另有 Strix Halo（`gfx1151`）的可选移植，上下文最长 1,048,576 token。
- 两种运行方式：一是作为 EFI 应用直接从 UEFI 启动，不需要操作系统，自带 Navi 48 的冷启动驱动；二是在 Linux 上以不依赖 libc 的静态程序通过 `/dev/kfd` 的 raw ioctl 和 PM4 计算队列直接驱动 GPU，绕开常规 ROCm 运行时。服务层同样不依赖 libc，带 paged KV、radix tree、调度器和 OpenAI 兼容的 HTTP/SSE 接口。
- “自我进化”编译器 PLL：分析线上流量（MoE 路由偏斜、上下文长度、KV 填充率），由本地的 Qwen4-35B-A3B（可选再加外部前沿模型）提出 kernel 变异和融合方案，经静态检查、隔离试运行、真实 trace 数值一致性检查和至少 2% 的性能提升四道关卡后，以不到 1 ms 热替换上线。
- 主要支持 Qwen4-35B-A3B（GGUF UD-Q4_K_M、EXL3 4.36 bpw、EXL3-INT8 4.01 bpw），投机解码用 DFlash2 drafter 或 MTP。
- 自报的 R9700 decode 速度：UEFI 裸机、EXL3-INT8 + DFlash2 为 535.54 tok/s（每步约 12 ms，显存 16.65 GiB）；`/dev/kfd` 下 EXL3-INT8 为 462.42 / 430.10 tok/s（CPU / GPU drafter）；GGUF + DFlash2 在 UEFI 下为 445.90 tok/s；作为对照的 llama.cpp 为 121.5 tok/s（Vulkan）和 117.0 tok/s（ROCm）。
- 与 BF16 相比，GGUF 路径声称贪心解码完全一致，EXL3-INT8 路径 KL 为 0.0255、top-1 一致率 95.85%。
- 项目处于早期实验阶段，MIT 许可，没有正式 release，所有数字均为作者自测。

### llama.cpp 的 flash attention tile kernel 支持 q4_0 和 q8_0 量化 KV，在 RDNA4 和 RDNA3 的 GQA 形状上启用 {#b2}

- 来源：[llama.cpp b13267](https://github.com/ggml-org/llama.cpp/releases/tag/b13267) · 发布时间 2026-12-14 · 版本发布
- 其他链接：[PR #31234](https://github.com/ggml-org/llama.cpp/pull/31234)

llama.cpp 为 CUDA 后端的 tile kernel 生成了 K/V 为 q4_0 和 q8_0 的实例。改动标题写的是 CUDA，但说明里给出的启用条件针对的是 AMD 的 RDNA4 和 RDNA3。

- 每个量化 K/V 块在 `flash_attn_load_tile_dequant` 中反量化到 shared memory，tile 的计算部分不变。
- 这条路径在 RDNA4 和 RDNA3 上对已调优的 GQA 形状启用，要求 head size 为 64、128 或 256，且没有 logit softcap。每个 KV head 对应的 Q 列数超过 64 时，改为在主机侧把 K/V 转成 FP16。
- 新增 7 个量化 KV 的 FLASH_ATTN_EXT 测试用例。release 说明没有给出性能数字。

### AMD 的推理引擎 ATOM 开始同时提供基于 ROCm 10.0 和 ROCm 7.2.4 的 wheel {#b3}

- 来源：[ROCm/ATOM v0.1.12](https://github.com/ROCm/ATOM/releases/tag/v0.1.12) · 发布时间 2026-12-14 · 版本发布

ATOM v0.1.12 发布了两个 wheel：

- `atom-0.1.12+rocm10.0`：ROCm 10.0.0，镜像 `rocm/atom-dev:latest-rocm10.0`，torch 2.11.0+rocm10.0.0。
- `atom-0.1.12+rocm7.2`：ROCm 7.2.4，镜像 `rocm/atom-dev:latest`，torch 2.10.0+rocm7.2.4。

release 说明只列出了 wheel 构建信息，没有功能改动说明。

### AMD 用 8 张 MI300X 微调 π0.5，教 Franka 机械臂叠积木，推理跑在一张 Radeon AI PRO R9700 上 {#b4}

- 来源：[AMD ROCm Blogs](https://rocm.blogs.amd.com/artificial-intelligence/vla-il-pi05/README.html) · 发布时间 2026-12-14 · 博客

AMD 的 ROCm 博客介绍了在 AMD GPU 上用模仿学习训练 VLA 策略的完整流程。

- 任务是让 7 自由度的 Franka Research 3 机械臂“把黄色积木叠到红色积木上”。用 Haply Inverse3 遥操作采集示范，一个腕部相机加两个场景相机，画面裁到 224×224，数据按 25 Hz 同步。
- 数据集共 112 条示范（LeRobot 格式），其中 72 条来自 3×3 网格摆放，40 条为随机摆放，约 12 条留作评估。
- 训练：用 LeRobot 从 `pi05_base` 检查点微调 π0.5，单节点 8 张 MI300X 数据并行，最多 10k step，全局 batch 64。验证 loss 在 4k–7k step 开始上升，但真机上最好的检查点出现在 7k–10k step。
- 推理：Radeon AI PRO R9700（32 GB 显存），模型约 10 GB。模型每次输出 50 个动作，只执行前 25 个（1 秒）。
- 成功率（笛卡尔空间动作，40 条示范对比 112 条示范）：分布内 5/7 对 7/7；指令对调（“红叠黄”）1/3 对 2/3；加入绿色干扰积木 0/2 对 0/2。关节空间模型用 112 条示范在分布内为 0/2。
- 作者称，类似任务用 ACT 策略需要 100 条以上示范，且分布外泛化更差。

## 业界要闻

### DeepSeek 发布并开源 DeepSeek-V4.1-Flash-1214，主打 agent 和长程任务，靠并行工具调用缩短端到端耗时 {#c1}

- 来源：[DeepSeek API Docs](https://api-docs.deepseek.com/news/news261214/) · 发布时间 2026-12-14 · 模型发布
- 其他链接：[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)、[Interconnects](https://www.interconnects.ai/p/latest-open-artifacts-26-new-deepseek)

DeepSeek 发布了 V4.1 Flash 的更新版 DeepSeek-V4.1-Flash-1214，口号是“More autonomy. Less effort.”。

- DeepSeek 称它在输出长度相当的情况下，通过并行工具调用降低端到端任务时间；在 DeepSWE v1.1（编码）和 Terminal-Bench 4.1（长程任务）上，“性能对墙钟时间”的 Pareto 前沿明显改善。
- 整体性能可与大它数倍的开源模型相当，但仍落后于领先的闭源模型。
- 长程 computer use 更强：配合合适的 agent 框架和权限，可以读屏并在后台操作电脑。编码方面，能用很少的提示从视频里用 3D 复现复杂的动态场景。
- DeepSeek 还称模型在训练自身所需的能力上更强，例如 kernel 开发和框架设计，并公布了两个内部基准：Internal-RSI-Infra-Bench（分布式并行与通信、RL 基础设施、agent harness 开发、容错存储、大集群故障与性能诊断）和 Internal-Ascend-Kernel-Bench（为 Ascend 950DT 编写复杂 kernel）。具体分数只以图片形式给出。
- 已在网页、App 和 API 上线，API 调用方式不变；权重发布在 Hugging Face 和 ModelScope。
- 据 Interconnects，这是一个 550B 参数的 MoE 模型，采用 MIT 许可。

### OpenAI 推出 Skydive，让 ChatGPT 实时观看并操作 Mac，OSWorld 2.1 任务耗时从约 11 分钟降到约 2 分钟 {#c2}

- 来源：[OpenAI](https://openai.com/index/meet-skydive) · 发布时间 2026-12-14 · 产品
- 其他链接：[The Verge](https://www.theverge.com/ai-artificial-intelligence/1055846/openai-skydive-chatgpt-computer-use)、[TechCrunch](https://techcrunch.com/2026/12/14/openais-skydive-offers-high-speed-voice-controlled-computer-use/)

Skydive 是 ChatGPT macOS 桌面应用里的新界面，用户用语音或文字下指令，它看着屏幕实时点击、输入和切换应用，用户可以边看边纠正；它还能在屏幕上方的图层画标注，比如教用户该点哪里。

- 不再走“截图循环”，而是把桌面的实时视频和音频流式传给模型。速度对比使用的模型是 GPT‑6.1 Terra。
- OpenAI 称比 ChatGPT 现有的 computer use 快 10 倍以上；响应时间在 Default 档快 17 倍，Fastest 档快 26 倍（对比 Fast 档的 GPT‑6.1 Terra）。
- OSWorld 2.1 上准确率与现有 computer use 大致相同，任务用时约 2 分钟，此前约 11 分钟；人类完成每个任务的中位时间为 1.6 小时。
- 上线范围：除 EEA、英国和瑞士外的所有 Pro 用户，以及全球所有 Business Premium 用户。Windows 版“即将推出”。Pro 500 用户另有更贵的 Fastest 档。
- 用量计入 ChatGPT/Codex 额度，全部用于 Skydive 时每周可用：Pro 100 为 5 小时，Pro 200 为 10 小时，Pro 500 为 25 小时（Fastest 档 2.7 小时），Business Premium 为 5 小时。
- 安全控制：实时防护可在动作发生前拦截；可用屏幕上的停止按钮、双击 Escape 或启动快捷键立即停止；用户移动鼠标即收回控制；发送消息、永久删除文件等操作前会请用户确认并停顿几秒。屏幕图像、视频和音频不存储，只在安全检查发现问题时可能保留转录文本、屏幕的文字摘要和操作日志。

### Google 开始推出 Gemini Agent，在单一连续对话里跨 Gmail、日历、Drive 和网页执行任务，还能替用户给商家打电话 {#c3}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/14/googles-new-gemini-agent-takes-on-muse-and-instinct/) · 发布时间 2026-12-14 · 产品
- 其他链接：[Gemini Agent 介绍页](https://gemini.google/overview/agent/)、[Ars Technica](https://arstechnica.com/ai/2026/12/the-free-gemini-agent-begins-rolling-out-in-gemini-app-today/)

Google 在 Gemini 应用里新增 “Agent” 标签页，所有交互在一条连续的对话线程里进行，并延续之前消息的上下文。Ars Technica 的标题称这是免费的 Gemini Agent。

- 覆盖范围：美国、加拿大、澳大利亚和韩国的所有用户，明年扩展到更多国家；支持 Android、iOS、网页、macOS 和 Windows。
- 功能：调研和追踪商品，并可通过 Universal Commerce Protocol（UCP）下单；阅读和处理邮件；用 Google 新的语音模型替用户给商家打电话问库存、问价或预约，完成后汇报；新的 Google Messages 连接器（仅限美国的 Android）可以读取短信、总结对话、起草并发送回复。
- 一个请求可以同时启动跨 Gmail、日历、Drive、Docs、Sheets 和网页的多个任务，用户说话中途也可以改方向；锁屏后继续执行并推送进度通知。
- Gemini Live 同时更新，可以共享视频画面提问或生成购物清单，覆盖 70 多种语言。
- TechCrunch 称这种单线程方式与 Instinct 和 OpenAI 的 Dot 类似，并指出 Google 的 agent 产品线（企业版 Gemini agent、Minis、Tasks）存在重叠。

### Politico 披露 Meta 的 “Project Vellum”：计划购买并拆毁扫描多达 2000 万本纸质书用于训练 AI {#c4}

- 来源：[Politico（经 Yahoo News）](https://www.yahoo.com/news/politics/articles/project-vellum-inside-meta-effort-100000838.html) · 发布时间 2026-12-14 · 行业动态

据 Politico 根据版权诉讼中解封的法庭文件报道：

- Meta 设立秘密项目 “Project Vellum”，计划通过书商和 ARC Document Solutions、Innodata 等供应商购买、破坏性扫描并数字化多达 2000 万本纸质书，用于 AI 训练。重点是一份以 STEM 出版社的教材和教育类书籍为主的 “golden list”。项目数据被用于训练 Muse Spark 系列模型和 agent。
- 项目启动五个月内，管理层在评估“1–2 周内以 2000 万到 8000 万美元拿到 100 万本书”的交易，并讨论在德州建“超级扫描站点”。一份内部备忘录称，Meta 和供应商买下或预订了未来两个月所有新扫描仪的库存。
- 一页题为 “Why book scanning?” 的幻灯片引用 Bartz v. Anthropic：从盗版网站获取书籍训练“不行”，买书、切掉书脊再扫描“可以”。Meta 发言人称法院已认定这种做法属于合理使用。
- 法庭文件列出 CFO Susan Li、首席 AI 官 Alexandr Wang、Chris Cox、Nat Friedman 和 Aparna Ramani 批准了该项目；原告称仍在保密的证据会显示 Zuckerberg 也参与其中。
- 作者和出版商在旧金山联邦法院起诉 Meta，部分案件由审理 Kadrey v. Meta 的 Vince Chhabria 法官负责，审判定于 5 月。2000 万本这一数字来自内部计划文件，Meta 在法庭上确认的是扫描过部分纸质书且未取得授权。

### Perplexity 完成新一轮融资，估值 350 亿美元，Nvidia 参投 {#c5}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/14/perplexity-raises-at-35-billion-valuation-with-participation-from-nvidia/) · 发布时间 2026-12-14 · 行业动态

CEO Aravind Srinivas 在 LinkedIn 上宣布了这轮融资，估值 350 亿美元，Nvidia 提供了“大额支持”，融资金额未披露。

- 上一轮是 2025 年 9 月，以 200 亿美元估值融资 2 亿美元。
- 企业业务占营收 48%，客户包括 52 家财富 100 强公司。TechCrunch 称公司转向以 forward-deployed engineering 驱动的企业业务。
- 今年以来累计处理超过 1 千万亿（1 quadrillion）token，其中 74% 是 Computer 或 Teammates 产品里的 agent 任务。

### Meta 把第三方 AI 助手移出 WhatsApp 的禁令生效前一天，以色列竞争管理局向法庭申请紧急临时令 {#c6}

- 来源：[The Jerusalem Post](https://www.jpost.com/business-and-innovation/all-news/article-918117) · 发布时间 2026-12-14 · 行业动态
- 其他链接：[之前的报道](../2026-12-14/detail-claude.md#c9)、[Ctech](https://www.calcalistech.com/ctechnews/article/hyldxy3lql)

这是此前报道的 Meta 将第三方 AI agent 移出 WhatsApp 一事的后续。

- 以色列竞争管理局周日向竞争法庭申请紧急临时令，要求暂停 Meta 对外部 AI 助手的限制。此时距以色列用户在 WhatsApp 上失去 Instinct 的使用只剩一天。
- 管理局称上周五收到数十起投诉，已就 Meta 和 WhatsApp 是否违反以色列竞争法中的垄断条款展开深入审查，并认为 WhatsApp 在以色列构成垄断。
- Meta 的立场是：根据自 2026 年 1 月 15 日起对现有服务商生效的条款，通用 AI 助手不得使用 WhatsApp Business API，且 WhatsApp 并非用户使用竞争 AI 服务的必经渠道。
- Instinct 创始人 Noah Shinn 此前宣布，除欧洲、巴西和土耳其外，Instinct 将在所有地区从 WhatsApp 下线；它仍可在 Telegram、Signal 和自有 App 上使用。
- 此前已有巴西 CADE、土耳其竞争委员会、欧盟委员会和英国 CMA 针对这一政策采取措施或展开调查。

### Microsoft Research：Claude Opus 5.5 只改 0.04% 的权重就去掉了模型的拒答，但训练型防御 Fool's Gold 让多数“有用的”有害回答仍带有致命缺陷 {#c7}

- 来源：[Microsoft Research](https://www.microsoft.com/en-us/research/blog/small-model-edits-can-remove-ai-refusal-behavior-but-a-training-based-defense-persists/) · 发布时间 2026-12-14 · 博客
- 其他链接：[microsoft/sparbliterate](https://github.com/microsoft/sparbliterate)

Mark Russinovich 撰文介绍了两项研究。

- 研究人员把模型权重和可以输入数据、观察激活、编辑权重的 MCP 工具交给 Claude Opus 5.5，不给梯度和训练循环。Opus 用 32 个有害和 32 个无害提示找到拒答方向，挑出与该方向强相关、对无害输入几乎不激活的权重列，只去掉或反转这些列在该方向上的分量。
- 结果：只改动 0.04–0.39% 的权重，四个被编辑模型的 HarmBench 拒答率都降到 0%，MMLU 和严格 IFEval 变化约 0.1 分以内；改动量比 Heretic abliteration（约 9–15% 的权重）少 34–223 倍。14B 和 27B 模型各用约 2 小时和 6 小时。
- 这一方法被自动化成工具包 Sparbliterate。在七个模型上，HarmBench 攻击成功率从最多 24.5% 升到 71.7–93.7%，只改 0.08–0.95% 的权重，比 Heretic 的 ARA 快 2.4–7.6 倍。
- Fool's Gold 是一种不依赖拒答的训练型防御：训练模型对有害请求给出看似有用、但含关键缺陷的回答。Opus 仍能去掉被防御模型的拒答，但其中 53–96% 看似有用的有害回答仍带缺陷，未防御模型为 0–32%。在 HarmBench 上，被编辑的防御模型只给出 2/56（14B）和 17/56（27B）个可用且无缺陷的回答，未防御模型为 32 和 53。
- 作者的结论是：按拒答率看，这像是对所有测试模型的完全越狱；按回答的内容看，并不是。Sparbliterate 代码已在 GitHub 公开。

### Thinking Machines 发布开源模型 Inkling-2-Small 和 Inkling-2-Mini，前者为 594B-A17B 的多模态 MoE，Apache 2.0 许可 {#c8}

- 来源：[Interconnects](https://www.interconnects.ai/p/latest-open-artifacts-26-new-deepseek) · 发布时间 2026-12-14 · 模型发布

据 Interconnects 的开源模型月度汇总：

- Inkling-2-Small 是 594B-A17B 的多模态模型，Apache 2.0 许可，在许多基准上接近 DeepSeek V4.1-Flash 1017。作者称它是“许可不设限的最强美国开源模型”。
- Inkling-2-Mini 是 26.4B-A3.4B 的 looped transformer，推理时会重复执行中间层。同时发布了中期训练之前的基座模型，Tinker 为它提供免费额度。
- 同一期汇总提到的其他模型：Qwen4-35B-A3B 基于 Qwen3.8-Flash-Next 架构，带 20B 的 n-gram embedding，其 GGUF 版本被称为“增长最快的模型”；Kimi-K3.1-Pro 在中期训练和 RL 中去掉了网络安全相关数据，仍是多数基准上得分最高的开源权重模型。
- 文章还提到，DeepSeek 模型现已禁止美国国防部承包商使用；众议院的 TRACE Act 和 SAFE AI Act 讨论稿构成多年来最大的一波反开源 AI 监管动向。

### Apple 推迟 Apple Watch 上的 Siri Recap 和 Live Rewind，同时发布扩展 Siri AI 的 iOS 27.3 {#c9}

- 来源：[The Verge](https://www.theverge.com/news/1055729/apple-is-delaying-siri-recap-and-live-rewind) · 发布时间 2026-12-14 · 产品
- 其他链接：[iOS 27.3（The Verge）](https://www.theverge.com/tech/1055610/apple-ios-27-3-update-availability)、[TechCrunch](https://techcrunch.com/2026/12/14/apple-says-siri-recap-and-live-rewind-wont-ship-with-its-latest-software-update/)

Apple 宣布推迟 Siri Recap 和 Live Rewind 的公开发布。这两项功能会让 Apple Watch Series 12 和 Ultra 4 成为持续收听的设备。Apple 称会继续完善这两项功能，并处理用户等方面的反馈。同日 Apple 发布 iOS 27.3，扩展了 Siri AI 的能力，并更新了 Safari、健康和 Apple TV 应用。
