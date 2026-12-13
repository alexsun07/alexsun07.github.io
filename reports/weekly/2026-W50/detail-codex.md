---
title: "AI News Feed · 周报 · 2026-W50 · 详细报告 · GPT-6.2 Sol"
period: weekly
kind: detail
date: 2026-12-14
window_start: 2026-12-07T07:00:00+08:00
window_end: 2026-12-14T07:00:00+08:00
writer: codex
model: "GPT-6.2 Sol"
---

## 重点方向

### vLLM 和 Dynamo 在 Rubin 机柜上分开优化 Kimi K3.1 Pro 的 prefill 与 decode {#a1}

- 来源：[vLLM 的 Vera Rubin 部署报告](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) · 发布时间 2026-12-10 · 博客
- 其他链接：[稠密权重切分](../../daily/2026-12-14/brief.md#a1)、[负载均衡](../../daily/2026-12-14/brief.md#a2)、[全局 KV 池](../../daily/2026-12-14/detail-claude.md#a2)、[Rubin kernel](../../daily/2026-12-14/detail-claude.md#a3)

NVIDIA、Inferact 和 vLLM 团队用 vLLM 与 Dynamo 在 Vera Rubin NVL72 上服务 2.78T 参数的 Kimi K3.1 Pro。按 AgentX／InferenceX 的 agent 请求轨迹，在 P90 交互速度同为每用户 238 token/s 时，Rubin 的每卡总吞吐为 103.5K token/s，是 GB300 NVL72 部署的 8.08 倍。这个数字涵盖硬件和整套软件配置的变化。

- Prefill 在低并发时用 TP8＋DCP8，在高负载时用 DEP 配合 DWDP。后者让每卡只常驻一片稠密权重，提前两层经 NVLink 取齐，专家权重继续按 EP 分布。这样可部署 8 卡组，16 卡组的每卡 KV 空间也从 71 GiB 增至 129 GiB。
- Decode 在低并发时用 TP16＋DCP16，高负载改用 DP8×（TP4＋DCP4）并配合 EP32。Rubin 专用实现还把 Kimi Delta Attention 的解码计算合并进一个常驻 kernel，单层从 162.3 µs 降到 42.7 µs。
- Mooncake 将主机 DRAM 和两类 GPU 的闲置 HBM 纳入同一个前缀缓存池。2,176 并发下增加 2,752 GiB，一小时内的前缀命中率为 95.5%。Dynamo 另外按未命中 token、已有上下文上的注意力开销和排队量选 rank，在 512 并发的对照下将 P99 TTFT 降低 45%。

各项改动合入 vLLM 主线的状态，原文未说明。

### 阿里百炼用全规模 CPU 影子集群筛选线上推理路由策略 {#a2}

- 来源：[ShadowSched 论文](https://arxiv.org/abs/2612.14428) · 发布时间 2026-12-09 · 论文
- 其他链接：[12 月 10 日简报](../../daily/2026-12-10/brief.md#a3)、[生产对照与仿真流程](../../daily/2026-12-10/detail-codex.md#a6)

ShadowSched 把生产网关的请求复制给几个运行在 CPU 上的全规模仿真集群，用同一批实时流量比较前缀缓存命中和负载均衡的不同权重。系统先在已录制的流量上搜索参数，再用一路现行策略检查模拟结果与生产是否吻合，其余各路才验证候选策略。

在四个规模相近的 Qwen-Plus 短请求 prefill 集群上做 24 小时对照，两组启用候选配置后，平均 TTFT 下降 13%，P90 下降 27%。论文评估范围为 prefill 集群，模型、引擎或硬件变动后需要重新校准仿真。

### ZAYA 在 vLLM 中用一次前向验证旧草稿并生成下一轮草稿 {#a3}

- 来源：[vLLM、Zyphra 与 Inferact 的实现说明](https://vllm.ai/blog/2026-12-10-zaya1.5-8b-diffusion) · 发布时间 2026-12-10 · 博客
- 其他链接：[12 月 11 日简报](../../daily/2026-12-11/brief.md#a1)、[单前向的数据流](../../daily/2026-12-11/detail-codex.md#a1)、[上游 PR](https://github.com/vllm-project/vllm/pull/73426)

ZAYA1.5-8B-Diffusion 用同一套权重做 masked diffusion 起草和自回归校验。每次前向预先为所有可能的接受长度计算候选位置，校验结束后，从新确认的 token 之后取出下一轮草稿。每层只读一次该请求的 KV cache，最终输出保持同一套权重的自回归采样分布。

在团队选定的 agent 和推理请求上，单前向平均提交 3.2 个 token。单张 GB300 上相对同模型自回归解码，并发 1 和 128 的输出吞吐分别为 2.2 倍和 1.7 倍。发布时上游 PR 仍在合入流程中。

### KVCC 把 KV cache 优化编译成 vLLM 和 SGLang 插件 {#a4}

- 来源：[KVCC 论文](https://arxiv.org/abs/2612.16243) · 发布时间 2026-12-10 · 论文
- 其他链接：[12 月 14 日简报](../../daily/2026-12-14/brief.md#a3)、[实验口径](../../daily/2026-12-14/detail-codex.md#a3)

KVCC 用类似 PyTorch 的 DSL 描述 KV cache 的形状、数据类型或内容如何改变，再编译成一组由引擎插件实现的可复用操作。两套引擎通过插件接入这套操作，研究者由此可以用同一份方法描述接入 vLLM 和 SGLang。

作者评估了 14 种方法。对已有手写集成的项目，KVCC 用约 1/22 至 1/631 的代码量达到相当或更高的吞吐。实验结果来自论文的插件实现。

### Anyscale 沿 token 维切分 MLA 缓存，将 GLM-5.3 的单节点 KV 容量扩大到 7.6 倍 {#a5}

- 来源：[Anyscale 自托管 GLM-5.3 的工程记录](https://anyscale.com/blog/migrating-claude-code-traffic) · 发布时间 2026-12-10 · 博客
- 其他链接：[12 月 11 日简报](../../daily/2026-12-11/brief.md#a2)、[缓存容量和长会话对照](../../daily/2026-12-11/detail-codex.md#a6)

Anyscale 用八张 B200 自托管 GLM-5.3 时，TP8 会在八张卡上各留一份 MLA latent KV。启用 vLLM 的 Decode Context Parallelism 后，每卡保留每条序列的八分之一，解码时交换 query 并合并各卡的部分结果。单节点 KV 容量由 202 万增至 1,540 万 token。

在一次 40 个热会话、90 分钟的测试中，配置调整让各半小时窗口的中位 TTFT 从 53–135 秒降至 1.0–3.8 秒。这组测试同时把最大并行序列数从 24 增至 48，两组均保留 1.3 TiB 的 CPU KV offload。

### Clasp 和 vLLM Sleep 在 RL 训推切换时回收显存并保留恢复所需的状态 {#a6}

- 来源：[Clasp 论文](https://arxiv.org/abs/2612.14743) · 发布时间 2026-12-09 · 论文
- 其他链接：[vLLM Sleep 工程报告](https://vllm.ai/blog/2026-12-07-sleep-whole-gpu)、[Clasp 简报](../../daily/2026-12-10/brief.md#a7)、[vLLM Sleep 详细报道](../../daily/2026-12-10/detail-claude.md#a8)

两项工作都针对 rollout 和训练轮流用同一批 GPU 时，闲置阶段仍占用的显存。12 月 7 日，vLLM 报告在常规休眠后对 worker 做 CUDA checkpoint，把驱动和执行状态迁到主机，恢复时放回原地址。DeepSeek-V4.1-Flash 的 GB300 实验配置中，显存占用最高的一张卡在休眠后由 16,730 MiB 降到 3 MiB。主线实现当时只支持单节点、无 EP 的 TP，完整实验还用了开发中的改动。

12 月 9 日发表的 Clasp 专门回收通信区的物理页，保留 GPU 虚拟地址与对端看到的间接 RDMA key，因此恢复后可以沿用通信组与 CUDA Graph。四节点 32 张 H20 的实验中，Clasp 回收了超过 95% 的闲置通信显存。一个每步耗时较长的多轮 GRPO 任务中，训练吞吐达到通信显存常驻基线的 2.49 倍，完全拆除再重建通信栈的对照也接近这一吞吐。

### DModel 把 FSDP 参数 all-gather 交给 RDMA 和 GPU 拷贝引擎 {#a7}

- 来源：[DModel 论文](https://arxiv.org/abs/2612.15224) · 发布时间 2026-12-09 · 论文
- 其他链接：[12 月 11 日简报](../../daily/2026-12-11/brief.md#a5)、[通信和训练基准](../../daily/2026-12-11/detail-claude.md#a5)、[内存快照恢复](../../daily/2026-12-11/detail-codex.md#a7)

DModel 用跨节点 RDMA 把参数分片发给对应 rank，再由节点内拷贝引擎把分片直接写进完整的参数缓冲区。这样 all-gather 的搬运无需占用 SM，reduce-scatter 则只用少量 SM 执行求和。

论文在 256 至 1,024 卡上训练 Nex N3-266B，测得每卡吞吐为 TorchTitan 的 2.13–2.14 倍。对比使用了不同的并行配置，GPU 型号和对比框架版本原文未说明。框架还把训练快照复制到不同节点的主机内存，在单节点故障模拟里，从隔离故障到恢复首个 step 用时 256 秒，从共享存储恢复的对照为 322 秒。

### TorchTitan 在单个 Rubin 机柜上运行 816B MoE 预训练负载 {#a8}

- 来源：[Meta 与 NVIDIA 在 PyTorch Blog 的联合报告](https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/) · 发布时间 2026-12-10 · 博客
- 其他链接：[12 月 11 日简报](../../daily/2026-12-11/brief.md#a7)、[训练配置和算子对照](../../daily/2026-12-11/detail-codex.md#a8)

Meta 和 NVIDIA 用单个 Vera Rubin NVL72 机柜中的 64 张 GPU，运行按 Muse Spark Open 816B-A42B 构造的预训练负载。配方结合 FSDP2、跨 64 卡的 EP 和长序列 CP，并把激活和优化器状态 offload 到 Vera CPU 内存。Dist-MoE 把专家通信和矩阵乘融合到同一个 kernel。

短跑测得 MXFP8 稳态每卡吞吐是最初 GB300 基线的 4 倍，其中在 GB300 上先做的软件优化已将吞吐翻倍。优化后的运行使用强制均衡的专家路由，初始基线使用训练得到的路由。同为 64 卡且使用均衡路由的 MXFP8 Dist-MoE 微基准中，Rubin 的每卡算子吞吐是 GB300 的 1.81 倍。

### FlashInfer 将低比特推理的逐位批不变性扩展到 attention 和 MoE {#a9}

- 来源：[FlashInfer v0.7.7 发布说明](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.7) · 发布时间 2026-12-10 · 版本发布
- 其他链接：[低比特 attention 实现](../../daily/2026-12-11/detail-claude.md#a7)、[DeepSeek block-FP8 MoE 实现](../../daily/2026-12-10/detail-codex.md#a2)、[FlashInfer v0.7.8rc1 发布说明](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8rc1)

FlashInfer v0.7.7 把逐位批不变的 attention 路径从 BF16 KV 扩到 FP8 和 NVFP4。kernel 先把低比特数据精确转成 BF16，再沿用原计算顺序并固定缩放位置，使同一请求换 batch 后仍可逐位复算。支持 paged decode、paged prefill 和 ragged prefill。

同周的 v0.7.8rc1 给 DeepSeek block-FP8 MoE 加入独立的批不变路径，固定两次 GEMM 之间的重新量化次序和专家输出累加顺序。Rubin NVL4 微基准中，相对既有后端，小 batch decode 为 0.93 倍，大 batch prefill 为 1.62 倍，当前路径暂不支持 expert parallel 分片。

### SwiftReboot 让 SGLang 在更换配置时复用仍然有效的启动资源 {#a10}

- 来源：[SwiftReboot 论文](https://arxiv.org/abs/2612.16000) · 发布时间 2026-12-10 · 论文
- 其他链接：[12 月 14 日简报](../../daily/2026-12-14/brief.md#a4)、[启动与首 token 对照](../../daily/2026-12-14/detail-codex.md#a4)

SwiftReboot 把模型数据、执行资源、编译产物和调优结果交给引擎进程之外的组件管理，并记录每项资源依赖的配置属性。换配置时逐项复用、修复或重建，再用已初始化的备用进程缩短主机侧启动。

作者将它接入 SGLang，与各测试中最快的基线相比，重新配置后的启动速度为 7.1–8.3 倍，给出首 token 的速度为 6.8–8.3 倍。

## AMD 动态

### AMD 把 GPU 业务、芯片设计和系统工程整合进 AI Group {#b1}

- 来源：[AMD 投资者关系公告](https://ir.amd.com/news-events/press-releases/detail/1309/amd-announces-executive-appointments-and-leadership-transitions-to-support-next-phase-of-growth) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[12 月 14 日简报](../../daily/2026-12-14/brief.md#b3)、[完整人事调整](../../daily/2026-12-14/detail-codex.md#b1)

AMD 晋升 Mark Papermaster 为总裁兼 CTO，负责长期技术方向和产品路线图协调。Vamsi Boppana 领导扩大的 AI Group，统一 GPU 业务、架构、芯片设计与平台和系统工程。Anush Elangovan 领导新整合的中央软件工程部门，Fei-Fei Li 担任首席科学家并领导 AMD Research。

Forrest Norrod 将在 2027 年 1 月把数据中心部门运营交给 Dan McNamara，随后担任顾问并于 9 月退休。GPU 技术与工程负责人 David Wang 将于 2027 年 3 月退休。

### AMD 的 MOAT 完成 127 项 CUDA 到 ROCm 移植，38 个上游 PR 已合入或落地 {#b2}

- 来源：[AMD 的 MOAT 项目报告](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html) · 发布时间 2026-12-11 · 博客
- 其他链接：[12 月 14 日简报](../../daily/2026-12-14/brief.md#b2)、[验证口径](../../daily/2026-12-14/detail-claude.md#b1)、[常见移植缺陷](../../daily/2026-12-14/detail-claude.md#b2)

MOAT 让 coding agent 分别做筛选、规划、移植、审查和验证，向上游提交的动作由人批准。截至 11 月 30 日，项目筛选了 587 个仓库，完成 127 个移植，其中 105 个通过 Instinct wave64、Radeon wave32 和 Windows 三项验证。119 个已发往上游的 PR 中，38 个已合入或以其他方式落地。

AMD 报告，移植中最常见的错误来自写死的 warp 宽度，例如以 32 位掩码保存 wave64 的投票结果。过程中还发现至少 70 个潜在上游缺陷和 8 个 LLVM 编译器缺陷。公布的移植数字衡量功能验证，性能对照原文未说明。

### ReWiND 让短上下文草稿模型在单节点 MI355X 上加速 400 万 token 解码 {#b3}

- 来源：[AMD 的 ReWiND 实验报告](https://rocm.blogs.amd.com/artificial-intelligence/rewind-spec-dec/README.html) · 发布时间 2026-12-11 · 博客
- 其他链接：[12 月 14 日简报](../../daily/2026-12-14/brief.md#b1)、[草稿模型和测试配置](../../daily/2026-12-14/detail-claude.md#b3)

ReWiND 让以目标模型隐状态为输入的草稿模型仅读取最近 4,096 个位置，平移位置编号以保留窗口内的相对距离。这个方法沿用已有权重，目标模型仍对照完整前缀验证草稿。

在八张 MI355X、TP8、贪心解码、batch 1 的 vLLM 实验中，Kimi-K3 在 400 万 token 的 PG19 样本上，两款 DSpark 草稿模型分别达到目标模型单独解码的 2.60 倍和 1.87 倍。两款草稿模型训练时的上下文分别为 16K 和 4K，同为 400 万 token 的 BEAM-10M 对话负载中，两者均为 2.02 倍。

### DeepSeek-V4.1-Flash 在 ROCm 上获得八卡融合解码与百万 token prefill 支持 {#b4}

- 来源：[vLLM v0.35.0 发布说明](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · 发布时间 2026-12-08 · 版本发布
- 其他链接：[TP8 实现](https://github.com/vllm-project/vllm/pull/67540)、[AMD 与 Sciforium 的 SGLang 报告](https://www.amd.com/en/blogs/2026/deepseek-v4-1-flash-1m-context-on-amd-instinct-mi355x-gpus.html)、[vLLM 简报](../../daily/2026-12-10/brief.md#a2)、[SGLang 简报](../../daily/2026-12-11/brief.md#a6)

12 月 8 日，vLLM 把 DeepSeek-V4.1-Flash 在 gfx942 上原先只支持 TP4 的 monokernel decode 路径扩到 TP8。八张 MI300X 上的中位解码步耗时在并发 1 时从 12.50 ms 降至 5.80 ms，在并发 4 时从 16.73 ms 降至 9.81 ms。开启后每卡多占约 36 GiB 权重显存，实验配置的 KV 空间从 69.52 GiB 降至 33.82 GiB。

12 月 9 日，AMD 与 Sciforium 报告用主线 SGLang 在两卡和四卡 MI355X 上跑通 1,048,576 token。Prefill 的稀疏索引器把打分矩阵按 query 行切块，复用一个 2 GiB 缓冲区，每行仍检查它可见的完整上下文。单独缩小此缓冲区对 prefill 延迟的影响，原文未说明。

### AITER 将 MI350 系列的批量 prefill 默认切到 FlyDSL {#b5}

- 来源：[AITER v0.1.32 发布说明](https://github.com/ROCm/aiter/releases/tag/v0.1.32) · 发布时间 2026-12-13 · 版本发布
- 其他链接：[12 月 14 日简报](../../daily/2026-12-14/brief.md#b4)、[gfx1250 稀疏注意力更新](../../daily/2026-12-14/detail-claude.md#b6)、[草稿 MoE 更新](../../daily/2026-12-14/detail-codex.md#b6)

AITER 在 gfx950 上将 BF16／FP16 线性 KV 的 batch prefill 默认后端从 CK 改为 FlyDSL，发布说明给出的几何平均提速为 1.41 倍，具体测试配置和精度对比原文未说明。

同一版为 gfx1250 增加 MiniMax-M3.1 的 NVFP4 稀疏 prefill kernel，报告的 prefill 提速为 1.73 倍。DeepSeek-V4.1-Flash 草稿侧的 MegaMoEV2 EP8 路径也把适用上限扩到每 rank 1,024 token。

### UltraQuant 让多个投机验证位置共享一次 4-bit KV 读取 {#b6}

- 来源：[AMD 的 UltraQuant 与投机解码报告](https://rocm.blogs.amd.com/software-tools-optimization/spec-decode-ultraquant/README.html) · 发布时间 2026-12-10 · 博客
- 其他链接：[12 月 11 日简报](../../daily/2026-12-11/brief.md#a3)、[packed verify 与负载对照](../../daily/2026-12-11/detail-codex.md#a3)

AMD 在 vLLM 中用 FlyDSL kernel 一次处理 2 至 8 个待验证位置，让这组 query 共享同一块 4-bit KV 的读取，并在 MI355X 上验证了 MTP、DSpark、DFlash2。单卡 Qwen3.8-27B 的 AgentX 回放中，MTP 在并发 8 至 24 时与 FP8 KV 基线的吞吐差异不到 2.5%。并发 40 时，4-bit 路径以较大的缓存容量把吞吐从 218.8 提升到 320.5 输出 token/s，中位 token 间隔也由 22.17 ms 增至 26.67 ms。每个并发档只回放一次。

### RCCL 把节点内 AllGather 的数据搬运交给 SDMA {#b7}

- 来源：[AMD 的 PyTorch 训练通信报告](https://rocm.blogs.amd.com/software-tools-optimization/rccl-sdma-pytorch/README.html) · 发布时间 2026-12-10 · 博客
- 其他链接：[12 月 11 日简报](../../daily/2026-12-11/brief.md#a4)、[训练吞吐和接入方式](../../daily/2026-12-11/detail-codex.md#a2)

RCCL 通过 PyTorch 的 symmetric memory 映射对端缓冲区，再用 GPU 的 SDMA 引擎搬运 AllGather 数据。AMD 的 MI355X 示例中，传统路径要用 256 个 CU 中的 64 个执行搬运 kernel。SDMA 路径腾出这些 CU，PyTorch FSDP 已可通过 `SymmMemAllGather` 启用。

配套论文对 Llama 3.1 8B、GPT-OSS 20B 和 FLUX.1 测得的训练吞吐增幅分别为 2.1%、4.5% 和 3.1%。博客给出的平均 1.16 倍对应计算与通信重叠的区段。

### Petit MegaMoE 在 MI350X 上用 xGMI 直传和常驻 worker 执行专家并行 {#b8}

- 来源：[AMD 与 CausalFlow 的 Petit MegaMoE 实测](https://rocm.blogs.amd.com/ecosystems-and-partners/petit-megamoe/README.html) · 发布时间 2026-12-07 · 博客

AMD 与 CausalFlow 公布了 DeepSeek V4 Pro 在八张 MI350X 上的 MoE 实测。Petit 把对端缓冲区排成线性布局，经 xGMI 直接搬运数据，用细粒度同步和常驻 GPU worker 让专家计算与通信衔接起来。

A4W4 微基准计入路由、搬运、专家计算与结果合并，每 rank 处理 8 和 1,024 个 token 的中位耗时分别为 0.273 ms 和 0.915 ms。并发 128 的 vLLM 对照中，同一 Petit 构建启用可中断 CUDA Graph 后，三组配对测试的 TPOT 降幅中位数约为 36%。

本周日报未覆盖。

### MI455X 合并同一 Shader Engine 内多个 workgroup 的 GEMM 输入读取 {#b9}

- 来源：[AMD 的 Triton Gluon multicast 实践](https://rocm.blogs.amd.com/software-tools-optimization/triton-gluon-multicast/README.html) · 发布时间 2026-12-08 · 博客
- 其他链接：[12 月 10 日简报](../../daily/2026-12-10/brief.md#a4)、[布局及计数器结果](../../daily/2026-12-10/detail-codex.md#a4)

AMD 用 Triton Gluon 把 16 个 workgroup 排成 4×4 的 cluster，同一行复用 A 矩阵块，同一列复用 B 矩阵块。硬件合并同一 Shader Engine 内的匹配请求，从 L2 取一份，再广播到各 workgroup 的 LDS。每个 K 步的这段输入流量在理想情况下可从 1 MiB 降到 256 KiB。

对比单 workgroup 的 AITER BF16 GEMM，8192³ 和 16384³ 两个方阵配置分别提速 12.0% 和 8.2%。8192³ 配置的 L2 命中次数减少约四分之三，L2 miss 变化很小。

### AMD 将间歇性训练 NaN 定位到 hipBLASLt 和 CK 的两处同步错误 {#b10}

- 来源：[AMD 的训练 NaN 排查记录](https://rocm.blogs.amd.com/artificial-intelligence/random-training-nan/README.html) · 发布时间 2026-12-09 · 博客
- 其他链接：[12 月 10 日简报](../../daily/2026-12-10/brief.md#a1)、[两个 kernel 的修复](../../daily/2026-12-10/detail-claude.md#a1)

AMD 通过放大争用、切换代码路径、隔离 kernel 与单改指令，定位了两个间歇性故障。hipBLASLt 的 TF32 GEMM 有时在 LDS 读取完成前使用寄存器中的旧值，修复是等读取全部完成。CK 的 attention 前向在复用 LDS 时缺少 workgroup barrier，较快的 wave 可能覆盖其他 wave 仍在读的 K 数据，最后表现为反向梯度 NaN。

hipBLASLt 五组配对实验中，旧 kernel 在 240 万次调用中出现 33 次 NaN 或 Inf，修复版为 0 次。AMD 称两项修复已进入 ROCm 7.14.0 及后续版本，PyTorch 内置的 CK 则取决于其构建采用的版本。

## 业界要闻

### GPT-6.3 Astra 原生处理音视频，并在 Codex 与 API 提供持久模式 {#c1}

- 来源：[OpenAI 的 GPT-6.3 Astra 发布公告](https://openai.com/index/introducing-gpt-6-3-astra/) · 发布时间 2026-12-11 · 模型发布
- 其他链接：[12 月 14 日简报](../../daily/2026-12-14/brief.md#c1)、[发布与价格](../../daily/2026-12-14/detail-codex.md#c1)、[持久模式](../../daily/2026-12-14/detail-codex.md#c5)

OpenAI 开始在 ChatGPT、Codex 和 API 上线 GPT-6.3 Astra。模型将声音直接编码为 token，并联合编码多个视频帧。分析长视频时可以对局部片段以更高帧率回看。API 价格沿用 GPT-6.2 Astra，每百万 token 的输入、缓存输入和输出价格分别为 \$8、\$0.40 和 \$40。

OpenAI 公布的 Terminal-Bench 4.1 结果为 67.3%、每任务 \$4.40，同表中的 Claude Fable 5.2 为 65.8%、每任务 \$49.98。Codex 和 Responses API 的 persistent mode 允许单任务运行数小时，个别任务超过一天。在 OpenAI 的 KernelGen 1P 测试中，persistent mode 得分为 76.5%，max effort 为 60.8%。

### OpenAI 发布一批模型生成的数论预印本，部分 Lean 证明通过独立检查 {#c2}

- 来源：[OpenAI 数学仓库的 12 月 12 日更新](https://github.com/openai/math/commit/0a7d702ba75d) · 发布时间 2026-12-12 · 论文
- 其他链接：[Andrew Sutherland 的独立校验](https://math.mit.edu/~drew/erh/)、[12 月 14 日简报](../../daily/2026-12-14/brief.md#c3)、[预印本与形式化范围](../../daily/2026-12-14/detail-claude.md#c2)、[独立检查详情](../../daily/2026-12-14/detail-codex.md#c3)

OpenAI 公开 12 篇署日期为 12 月 11 日、由未具名内部模型撰写的预印本，主张证明了 abc 猜想、Schanuel 猜想和扩展黎曼猜想等。OpenAI 的仓库说明称，约 42% 的主要结果做了形式化，部分未形式化结果可能存在问题。

MIT 数学家 Andrew Sutherland 于 12 月 12 日公布独立校验结果。OpenAI 提交的扩展黎曼猜想组以及 Hecke 和 Artin L 函数组均通过检查。此次检查针对 Lean 项目中写下的命题，形式化陈述与论文所主张定理是否一致仍待独立审查。

### Anthropic 将自动化 AI 研发风险改为“不确定”，推迟下一代模型预训练 {#c3}

- 来源：[Anthropic 的风险报告更新](https://www.anthropic.com/news/risk-report-updates) · 发布时间 2026-12-10 · 行业动态
- 其他链接：[12 月 14 日简报](../../daily/2026-12-14/brief.md#c2)、[评估与缓解措施](../../daily/2026-12-14/detail-codex.md#c4)

Anthropic 把自动化 AI 研发的灾难性风险评级从“低”调为“不确定”。公司称，现有防护仍不足以保护权重等关键资产免遭资源最充足的攻击者窃取，同时已观察到模型独立做出某些可直接用于生产的改进。失调风险仍定为“低”，高于 8 月评估时的水平。

Anthropic 将下一代前沿模型的预训练推迟到 2027 年 1 月，并将根据权重安全和模型对齐工作的进展决定是否继续推迟。公司也在试行将新前沿模型用于能力研发之前等待 14 天。

### NVIDIA 计划向区域云商提供 Vera Rubin 整机并保留所有权 {#c4}

- 来源：[黄仁勋提交国会的书面证词全文，由 The Verge 刊载](https://www.theverge.com/tech/1054033/jensen-huang-nvidia-house-intelligence-hearing) · 发布时间 2026-12-10 · 行业动态
- 其他链接：[美国司法部的追加起诉公告](https://www.justice.gov/opa/pr/three-defendants-charged-superseding-indictment-conspiring-divert-us-technology-china)、[Megaspeed 案](../../daily/2026-12-10/detail-claude.md#b6)、[NVIDIA 方案](../../daily/2026-12-11/brief.md#b1)

12 月 8 日，美国司法部公布替代起诉书，指控新增被告 Shuwei Shao 等人合谋为新加坡云公司 Megaspeed 及其客户采购集成 NVIDIA GPU 的服务器并转运到中国。12 月 10 日，黄仁勋在为美国众议院情报委员会听证会准备的证词中以 Megaspeed 为例，提出 NVIDIA 将向区域云商提供集成系统，并在设备的整个使用寿命内保留所有权。

方案包括现场检查和最终用户披露，并要求按需取得许可。证词称区域云商将经该框架获得 Vera Rubin。首批适用云商与合同安排原文未说明。

### 欧盟将 AWS 和 Azure 指定为《数字市场法》守门人服务 {#c5}

- 来源：[欧盟委员会的云服务指定公告](https://digital-markets-act.ec.europa.eu/commission-designates-amazons-and-microsofts-cloud-services-under-digital-markets-act-2026-12-08_en) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[12 月 10 日简报](../../daily/2026-12-10/brief.md#b3)、[指定依据和期限](../../daily/2026-12-10/detail-codex.md#b2)

欧盟委员会将 Amazon 和 Microsoft 指定为云计算服务的守门人，覆盖 AWS 和 Azure。两家公司有六个月履行《数字市场法》的适用义务。

委员会指出，两家公司在欧盟长期处于领先位置，产品和专有功能提高了客户迁移成本，对 AI 服务的投资进一步加深了依赖。委员会还在评估现行义务能否覆盖云市场中限制竞争或有失公平的做法。

### Claude 收紧密码分析用途，密码学研究者联名要求提供受控访问 {#c6}

- 来源：[Claude 使用政策变更说明](https://claude.com/changelog/cyber-safeguards-cryptanalysis) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[密码学研究者公开信](https://cryptography-letter.ai/)、[12 月 10 日简报](../../daily/2026-12-10/brief.md#b1)、[12 月 14 日的联名信报道](../../daily/2026-12-14/detail-claude.md#c7)

12 月 8 日起，Anthropic 禁止用 Claude 开发或改进破解广泛部署的密码体系的方法，或求解这些体系安全性所依赖的数学问题，参加 Cyber Verification Program 的客户也适用。为应用加入加密和修复加密实现中的缺陷仍然允许。Anthropic 表示，与密码分析重叠的数学研究可能被误拦。

12 月 11 日，密码学研究者发表公开信，要求 Anthropic 和 OpenAI 在有针对性的防滥用措施下向研究界开放最先进的模型。签署者称，发现弱点是设计和维护安全密码系统的一部分。

### Broadcom 将 2027 财年的 AI 收入指引上调至 1,250 亿美元 {#c7}

- 来源：[Broadcom 的第四财季业绩公告](https://www.prnewswire.com/news-releases/broadcom-inc-announces-fourth-quarter-and-fiscal-year-2026-financial-results-and-quarterly-dividend-302962491.html) · 发布时间 2026-12-09 · 行业动态
- 其他链接：[12 月 14 日简报](../../daily/2026-12-14/brief.md#c5)、[季度收入和管理层指引](../../daily/2026-12-14/detail-claude.md#c6)

Broadcom 披露，2026 财年第四季度 AI 芯片收入为 223 亿美元，同比增长 245%，定制芯片约占 AI 收入的四分之三。2027 财年 AI 收入指引从 1,150 亿美元上调至 1,250 亿美元，管理层预计该财年将有四款定制 XPU 为四家前沿模型客户量产。

### 美国 TRACE Act 提议对部分境外模型的上传和下载进行登记 {#c8}

- 来源：[提案议员 Josh Gottheimer 的公告](https://gottheimer.house.gov/posts/release-gottheimer-moolenaar-introduce-bipartisan-legislation-to-stop-cybercriminals-from-using-open-source-ai-hacking-tools) · 发布时间 2026-12-09 · 行业动态
- 其他链接：[TRACE Act 草案](https://d12t4t5x3vyizu.cloudfront.net/gottheimer.house.gov/uploads/2026/12/TRACE_Act_xml.pdf)、[12 月 11 日简报](../../daily/2026-12-11/brief.md#b5)、[适用范围与登记要求](../../daily/2026-12-11/detail-codex.md#b5)

美国两党众议员 Josh Gottheimer 和 John Moolenaar 提出 TRACE Act，拟要求位于美国或服务美国用户的平台，在分发部分与受关注外国实体有关的模型、agent 或工具前收集上传者和下载者的登记信息。草案涵盖符合一定条件的基础模型及其衍生版本，并把具体参数门槛交由商务部制定。该案处于提案阶段。

### Nano Banana 3 能把平面图拆成可分别编辑的图层 {#c9}

- 来源：[Google 的 Nano Banana 3 发布公告](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/) · 发布时间 2026-12-08 · 模型发布
- 其他链接：[12 月 10 日简报](../../daily/2026-12-10/brief.md#b4)、[分层和输出格式](../../daily/2026-12-10/detail-codex.md#b1)

Nano Banana 3 可以把现有图片拆成背景、对象和文字图层，生成先前被前景遮挡的背景，并只编辑选中的对象。Gemini API 和 Google Flow 支持输出文字仍可编辑的 SVG，模型也可生成透明背景素材。Google 开始在 Gemini、API 等入口上线，各入口支持的能力有差别。分层错误率和遮挡补全评测原文未说明。

### OpenAI、Microsoft、NVIDIA 和 Notion 承诺推动 agent 上下文互操作 {#c10}

- 来源：[Interoperable Context 联合公开信](https://interoperable-context.org/letter) · 发布时间 2026-12-07 · 行业动态

OpenAI、Microsoft、NVIDIA 和 Notion 等联合发布公开信，主张通过共同格式和协议，让不同 agent 复用同一份知识库、插件、技能、指令和文档。签署方将采用和扩展现有标准，并在缺少标准的地方合作制定新标准。信中列举了 MCP、AGENTS.md、Agent Skills 和 Agent Plugins，具体新规范及时间表原文未说明。

本周日报未覆盖。
