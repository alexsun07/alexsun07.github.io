---
title: "AI 技术日报(详细)· 2026-12-10 · Claude Opus 5.5"
period: daily
kind: detail
date: 2026-12-10
window_start: 2026-12-09T00:09:00+08:00
window_end: 2026-12-10T00:09:00+08:00
writer: claude
model: "Claude Opus 5.5"
---

## 重点方向

### vLLM v0.35.0:Kimi K3.1 Pro 在 Blackwell 和 MI355X 上可服务,ROCm 栈升级到 10.1 {#a1}

- 来源:[vLLM v0.35.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · 发布时间 2026-12-08 · 版本发布

**问题**:这是一个大版本,包含 1,709 个 commit、571 位贡献者。主线有三条:新一代大 MoE 模型的上线、AMD 平台的性能追赶、引擎的长上下文和分离式部署能力。

**做法与效果**(数字都是各 PR 的自测结果,release notes 没有给出完整的测试条件):
- **模型**:Kimi K3.1 Pro 在 Blackwell 和 MI355X 上都能端到端服务,带专门的 decode 路径、DCP、P/D 分离和 GQA DSpark 草稿模型。Thinking Machines 的 Inkling 2 Small(594B 总参数,17B 激活,1M 上下文)接入。DeepSeek-V4.1 可以跑在 A100/H100 上。
- **ROCm**:栈升到 ROCm 10.1、AITER v0.1.30.post2、MORI v1.2.4。DeepSeek-V4.1-Flash 的 monokernel 在 8×MI300X 上,c=1 时 2.16x,c=4 时 1.71x(#67540)。Kimi-K3 MonoKernel 在 MI355X 上 c=1 提升 46.2%。per-tensor FP8 KV 让 KV 容量增加 12.5%,吞吐最多提升 7.6%。`mxfp4_mla` KV 每 GiB 能放的 token 数是 BF16 的 3.76x。MoRIIO 每个请求的传输量从 1,650 MB 降到 130 MB。
- **引擎**:新增 `--async-scheduling-depth`,纯 TP 下也能做 dual-batch overlap。HiSparse 让 GLM-5.3-Flash 的长请求并发提高 3.4–4.8x。KV offload 支持 GDS,并消除了 0.5–2 s 的调度停顿。ECTieringConnector 的平均 TTFT 降低 34.4%。
- **NVIDIA**:Blackwell/Rubin 默认使用 `flashinfer_nvlink_one_sided`,Qwen3.5 397B NVFP4 提升 10.5%。

**代价**:不兼容的变更比较多。移除了 Mamba1(Jamba/FalconMamba)、DBRX 等模型。decoder attention 不再接受 `TORCH_SDPA`。`--monokernel` 和 `latency_specialized` 合并成一个开关。Docker 默认改用 Python 3.14,默认构建是 CUDA 13.2.1。旧的 `api_server`/`grpc_server`/`run_batch` 入口计划在 v0.37.0 移除。升级前要核对启动参数。

### TensorRT-LLM v1.4.0rc6:KV cache manager V2 成为默认,同时列出多项严重已知问题 {#a2}

- 来源:[TensorRT-LLM v1.4.0rc6 release notes](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc6) · 发布时间 2026-12-09 · 版本发布

**问题**:1.4 系列还在 RC 阶段。这一版主要扩充 Blackwell(GB300)和 Rubin(VR200)上的大 MoE 模型支持,并继续把 KV cache 管理迁到 V2。

**做法**:
- **KV cache 与分层缓存**:KV cache manager V2 改为原生支持 sleep/wake,不再回退到 V1。TurboQuant 是一个原型,对放在 host 和磁盘层的冷页 KV 做压缩。Hybrid 模型(attention 层和 recurrent 层混合)的 V2 cache manager 在构建前读取 recurrent state 的声明。Aggregated Helix 支持 KV block 复用,包括 Kimi K3 的 KDA recurrent state。
- **分离式部署**:图像 encoder 可以独立部署,encoder 输出通过 NIXL 传输。
- **MoE**:新增 Blackwell 上 MXFP8 的 FC1+FC2 融合 MoE kernel(CuTe DSL 编写),Rubin 版本按 locality domain 拆分。专家负载均衡新增 HALO-R,做逐层动态 EPLB,在线感知负载漂移,不需要离线校准。breakable prefill CUDA graph 中,padding token 跳过 MoE 通信和专家计算。
- **其他**:VisualGen 支持 FLUX.3,Mistral Large 4 NVFP4 支持 DSpark 草稿。

**效果**:release notes 只列 PR,没有给出性能数字。

**代价**:不兼容的变更包括基础镜像改为 NGC PyTorch 26.11(CUDA 13.5、PyTorch 2.15)并要求 Python 3.12,以及 Responses API 的 `parallel_tool_calls` 默认改为 true。已知问题比较严重:
- 开启 chunked prefill 时,如果某个请求超出 KV 容量,默认的 V2 manager 可能崩溃,所有请求都停止服务。
- GPT-OSS-120B 在单张 80 GB GPU 上用默认设置启动可能 OOM,而且所有部署留给 KV cache 的显存都变少了。
- Kimi K3 配合 suffix-automaton 投机解码时精度可能下降。
- NGC 容器里缺少 Mooncake 传输引擎。

### FlashInfer v0.7.8rc1:补齐 Rubin(SM107)kernel,batch-invariant 扩展到 DeepSeek FP8 MoE {#a3}

- 来源:[FlashInfer v0.7.8rc1 release notes](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8rc1) · 发布时间 2026-12-09 · 版本发布

**问题**:FlashInfer 是 vLLM、SGLang、TensorRT-LLM 共用的 attention/MoE kernel 库。新硬件的 kernel 一般先出现在这里,然后才进入各个引擎。架构编号对应关系:SM90 是 H100/H200,SM100 是 B200,SM103 是 GB300,SM107 是 Rubin,SM120 是 RTX PRO 6000。

**做法**:
- **Rubin**:新增 Firefly NVFP4 MoE 后端(#10276),以及 SM107 上的融合 varlen block-score top-k indexer、FP8 sparse paged attention、FP8 MLA context 等 kernel。
- **batch-invariant**:指同一个请求无论和哪些请求拼成 batch,数值输出都完全一致,用于 RL 训练和推理的对齐以及可复现推理。这一版覆盖到 DeepSeek FP8 block MoE(#10256)、NVFP4 4over6 recipe、FP8/NVFP4 KV cache,以及加载预量化专家。
- **稀疏 attention**:新增 SM90 的 DSA sparse-MLA decode、SM103 的 block-sparse decode 和 sparse-prefill indexer,以及从 TensorRT-LLM 移植的 DeCo-Attention(含 FP8 版本)。

**效果**(release notes 中仅有的几个数字):
- `cake_moe_alltoall` 的 combine 量化向量化后最多快 82x,融合量化 combine 快 1.7x(#10310)。
- PrimTS batch prefill 去掉一个 CTA 级 barrier 后,B200 上小规模 causal prefill 提升 2.0–3.8%(#10575)。
- MoE 在 GEMM1 内部清零 FC2 之前的输出,省掉两次 kernel launch(#9850)。

**代价**:这是 RC 版本。全部改动只面向 NVIDIA 架构,不涉及 AMD 平台。

### llama.cpp b13101:hybrid 模型长对话的状态 checkpoint 改为按间隔稀疏保留 {#a4}

- 来源:[llama.cpp b13101 / PR #34101](https://github.com/ggml-org/llama.cpp/releases/tag/b13101) · 发布时间 2026-12-09 · 版本发布

**问题**:hybrid 模型由 attention 层和 recurrent 层(Mamba/GDN 这一类)混合组成。recurrent 层的状态是一个固定大小的向量,不能像 KV cache 那样按 token 位置截断。要复用前缀,server 只能在若干位置保存整份 recurrent state 的快照(checkpoint)。原来的实现里,min-step 间隔规则要等一个 slot 的 checkpoint 数达到 `n_ctx_checkpoints` 才生效,在那之前每条用户消息都会留一个 checkpoint。结果是一个长的 agent 对话会占住 20–24 份 recurrent state,prompt cache 里只能放下少数几个对话。

**做法**:保留三类 checkpoint:当前任务的、最近 min-step 个 token 以内的、最老的一个。更早的部分,每个 min-step 区间只保留最新的那个。这相当于把 prefix caching 的淘汰策略改成"越久远越稀疏"。

**效果**:原文没有给出内存或命中率的数字。

**代价**:被稀疏掉的位置不能再精确命中,从这些位置回退时要从更早的 checkpoint 开始重算。推断:最近一周 TensorRT-LLM(hybrid V2 cache manager、KDA state 复用)和 vLLM(Mamba mid-block resume)也在补同一类能力,hybrid 模型的状态缓存正在成为各引擎的共同课题。

### Odyssey 世界模型从 H100 迁到 B200:直接迁移只快 1.6x,优化后到 2.1x {#a5}

- 来源:[AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/odysseys-path-to-real-time-world-model-inference-on-amazon-ec2-p6-b200/) · 发布时间 2026-12-08 · 博客

**问题**:Odyssey 的世界模型根据交互实时生成视频帧,是 DiT 加去噪循环的结构,所以延迟直接决定产品体验。Odyssey-2 Max 每步的 FLOPs 是 Odyssey-2 Pro 的 6 倍,在 H100 上只有 6.3 FPS,目标是 16 FPS。按纸面算力,B200 的半精度稠密算力是 H100 的 2.3x,但直接迁移只跑到 10.0 FPS(1.6x)。

**做法**:用 PyTorch profiler 分析后发现,B200 上 kernel 执行太快,CPU 的 kernel launch 开销盖不住了:Max 有 18% 的时间 GPU 空闲,较小的 Pro 最多空闲 70%。对应的改动有四项:
- 用 Torch Compile 的 `reduce-overhead` 模式开启 CUDA Graphs,要求静态 shape 和固定 buffer 地址。空闲时间降到 0.4%。
- 引入 SGLang Diffusion 的融合 AdaLN kernel,补上 Torch Compile 漏掉的融合。
- 升级到 CUDA 13.0 和 PyTorch 2.10.0 后改用 FlashAttention-4。在 CUDA 12.9 下 FA4 平均比 cuDNN 慢约 17%,升级后在 Max 的 shape 上反超 3.8%。
- 只编译单个 DiT block(regional compilation),编译时间从 466 s 降到 24 s,运行时性能不变。

**效果**:端到端延迟降低 24.6%,FPS 从 10.0 提到 13.3,相当于 H100 的 2.1x,接近 2.3x 的理论比值。全程保持原生半精度。

**代价**:第一阶段仍然没达到 16 FPS。此时 GEMM 占 kernel 时间的 47%,Odyssey 后来改用 MXFP8 kernel 补上差距,原文只说"质量影响很小",没有给出最终 FPS 和质量对比。这是 AWS 与客户合写的案例,只覆盖单一模型和单一配置。

### vLLM sleep 模式把睡眠时的显存残留从 16,730 MiB 降到 3 MiB {#a6}

- 来源:[vLLM Blog](https://vllm.ai/blog/2026-12-07-sleep-whole-gpu) · 发布时间 2026-12-07 · 博客

**问题**:在 colocated RL 中,rollout 引擎和 trainer 共用同一组 GPU。vLLM 在两次 rollout 之间进入 sleep(level 1:权重备份到 host,丢弃 KV cache),它残留的每 MiB 显存都要从 trainer 那里扣掉。在 GB300 上跑 DeepSeek-V4.1-Flash(DP4EP4),nightly 版本最忙的一张卡在睡眠时仍占 16,730 MiB。

**做法**:
1. **释放 vLLM 自己持有的内存**,降到 4,887 MiB。API server 不再创建 CUDA context(仅这一项在 GPU0 上就是 3,410 MiB);host 备份改用 `cudaHostAlloc` 锁页;释放 CUDA graph pool;可以挂起 NCCL communicator。
2. **每个 worker 做 CUDA checkpoint**,降到 3 MiB。由驱动把进程剩下的 CUDA context、graph executable 和驱动状态拷到 host,恢复时放回原地址,所以已经捕获的 CUDA graph 仍然可用。限制是 checkpoint 不能包含跨 GPU 导入的内存或注册到网卡的 buffer。合入主线的版本因此关闭了 custom all-reduce、NVLS 和 symmetric memory;作者的 fork 改为在 checkpoint 前拆掉这些链接、恢复后重建。
3. 剩余约 128 MiB 的 UVM 驻留,通过 pinned staging 和 NUMA 策略缓解。

**效果**:GB300、DeepSeek-V4.1-Flash 上,第一轮之后 sleep 约 3–6 s,wake 约 4–7 s。作为对比,重启需要重载权重 135–175 s,再加重捕获 118 个 CUDA graph 的 79–118 s。gsm8k 精度在正常波动范围内。在一个 46B 稠密模型的 FSDP2 训练中,vLLM 残留降到 12.6 GiB 以下后能放下 micro-batch 2,吞吐提升 6–7%,再多释放显存收益不到 1%。

**代价**:主线目前只支持单节点 TP、不带 EP、驱动 610。关闭 custom all-reduce 会让 TP4 decode 慢 41%,要靠 fork 的补丁恢复。只能原地睡眠,不能迁移到其他节点。全部基于 NVIDIA 驱动的 checkpoint 能力,原文没有涉及 ROCm。

### llm-d v1.1.0:路由器加入公平性和流控,AMD 进入完整 E2E 测试矩阵 {#a7}

- 来源:[llm-d v1.1.0 release notes](https://github.com/llm-d/llm-d/releases/tag/v1.1.0) · 发布时间 2026-12-07 · 版本发布

**问题**:llm-d 是在 Kubernetes 上做分布式推理编排的项目。它本身不是推理引擎,而是在 vLLM/SGLang 实例前面放一个推理感知的路由器(EPP),负责 prefix cache 感知路由、P/D 分离、扩缩容等。v1.1 的重点是多租户共享一个饱和集群时的可预测性。

**做法**:
- **流控与公平**:可以按 flow 限制队列长度(请求数和字节数),饱和时返回 `Retry-After`。新增 weighted fair share、`prefix-cache-aware-admitter`(准入时考虑缓存)和 `qos-contract` 插件(Alpha)。
- **向 active-active 迈出第一步**:`p2p-syncer` 让多个 EPP 副本直接用 gRPC 同步 endpoint 状态,不需要外部存储。设计仍处于 RFC 阶段。
- **分离式部署**:EPP、P/D sidecar 和 coordinator 改用上游 vLLM 和 SGLang 的 gRPC 接口。可以路由到同一端口后面的多个 DP rank。
- **新指南**:多集群路由(实验性)、Agent Substrate(1,000+ 个有状态 agent 沙箱)、按未命中缓存的并发量扩缩容。

**AMD 部分**:ROCm 改用上游的 `vllm-openai-rocm` v0.34.0 镜像。AMD 的 E2E 测试覆盖 ATOM/SGLang/vLLM 基线、Precise Prefix、P/D(MoRI 和 NIXL)、Wide-EP(MoRI)、分层缓存、KEDA 扩缩容等,还新增了 ROCm 10 镜像。

**效果**:本版合入 192 个 PR,有 44 位新贡献者,新增 13 条 nightly E2E 测试线。release notes 没有给出性能数字。

**代价**:大部分新路由能力是 Alpha 或 opt-in 状态。由于上游问题,LMCache 相关组件的 vLLM 版本被降级。

### Armil:让 LLM 优化自己的推理栈,并用独立的算子校验防止静默数值错误 {#a8}

- 来源:[arXiv 2612.11567](https://huggingface.co/papers/2612.11567) · 发布时间 2026-12-08 · 论文

**问题**:LLM 已经能优化 kernel 和 runtime。如果让模型改进自己所运行的推理栈并逐代继承,只按吞吐、benchmark 准确率这类聚合指标决定是否采纳,静默的数值错误就会混进来。错误版本一旦成为新基线,后来正确的修复反而会因为"更慢"而被拒绝。

**做法**:优化器、校验器、调度器由同一个模型担任,但都放在不受信任的一侧,不能修改已有的检查、参考值和阈值。每个候选版本先经过独立的算子校验器 Aritheia,它在 host 上按算子规格计算参考值,检查分三类:
- 精确检查:构造输入,使任何求和顺序的结果都相同,要求逐位一致。
- 有界检查:对除法、初等函数、normalization 给出解析误差界。
- 一致性检查:数学恒等式、可重复性、跨设备一致性。

通过校验后,由脚本(而不是模型)执行压测、晋升和回滚。如果有层降低了位宽,要求 top-1 token 一致率不低于 98%。

**效果**:在 8×A100 上服务 DeepSeek V4.1 Flash,经过 11 个版本,并发 128 时的正确回答数从 75.40/min 提到 766.51/min(10.17x)。decode 从 952 提到 2,692 tok/s,未命中缓存的 prefill 从 1,065 提到 15,014 tok/s,GPQA Diamond 为 92.93%。在受控故障实验中,4 个错误候选都通过了 replay 筛查,Aritheia 全部拒绝。只用 replay 筛查的对照组晋升了一个有问题的 backward kernel,最终验证 loss 比基线差 9.1–9.5%。

**代价**:被采纳的改动中有不少是配置层面的,比如单步 token budget 从 128 提到 2,048。推断:起始栈的配置偏保守,10x 不能理解为 kernel 本身的提升。这是预印本,数字均为作者自测。

### Amazon Ergo 在 Vera Rubin 上的 SGLang 部署:1.1T MoE、3:1 滑窗注意力,单卡吞吐 89.5K tok/s {#a9}

- 来源:[NVIDIA Technical Blog](https://developer.nvidia.com/blog/scale-coding-agents-with-amazon-ergo-on-nvidia-vera-rubin-and-nvidia-blackwell/) · 发布时间 2026-12-08 · 博客

**问题**:Amazon 的开放权重模型 Ergo 面向长时程的 coding agent,负载特点是上下文长、前缀复用率高。这篇文章介绍它在 NVIDIA 平台上的部署方案。

**模型结构**:总参数 1.1T,每个 token 激活 55B。共 64 层,第一层是稠密层,其余 63 层从 256 个路由专家里选 8 个,外加 1 个共享专家。attention 每 4 层中有 3 层是 512 token 的滑动窗口,只有 16 层是全局注意力并保留完整 KV,所以长会话的显存增长较慢。上下文 1M。附带约 3B 的 DSpark 草稿模型做投机解码(小模型先猜几个 token,大模型一次验证)。

**做法**:以 SGLang 为主引擎,和 RadixArk、SGLang 团队合作完成以下优化:
- 高并发时用 MegaMoE,在一个融合 kernel 里通过 NVLink 完成 dispatch、专家计算和 combine。
- 草稿生成与验证重叠执行。
- 分层 KV cache(GPU 和 host 两级),并缓存 prompt 编码以免重复 tokenize。
- 上层由 Dynamo 做 KV 感知路由和 P/D 分离。

**效果**:用 SemiAnalysis AgentX 的 coding agent trace 测试(吞吐包含输入、缓存命中输入和输出 token),Vera Rubin NVL72 单卡峰值约 89,500 tok/s,GB300 NVL72 约 58,500 tok/s。在相同的较高单用户速率下,Vera Rubin 的单卡吞吐最多是 GB300 的 10x,每美元 token 数最多 6x。

**代价**:原文称这是"初始 benchmark"。10x 和 6x 只在高单用户速率这一点上成立,不代表整条曲线。每美元 token 数基于假设的 GPU 时价。

### AITER v0.1.31:gfx950 上的多算子融合与 MegaMoE,开始为 gfx1250(MI450)做准备 {#a10}

- 来源:[AITER v0.1.31 release notes](https://github.com/ROCm/aiter/releases/tag/v0.1.31) · 发布时间 2026-12-06 · 版本发布
- 其他链接:[v0.1.31.post1](https://github.com/ROCm/aiter/releases/tag/v0.1.31.post1)

**问题**:AITER 是 AMD 的推理算子库,vLLM 和 SGLang 的 ROCm 路径都依赖它。vLLM v0.35.0 锁定的是 v0.1.30.post2,所以本版的改动预计会在下一轮引擎升级时进入。

**做法**:
- **gfx950 上的通信与计算融合**:all-reduce + RMSNorm + MXFP8 量化(#7792);all-reduce + RMSNorm + MoE router + top-k + sorting(#7832);MoE top-k combine + reduce-scatter(#7771)。思路和 FlashInfer、TensorRT-LLM 在 Blackwell 上做的 AR 融合是同一类。
- **DSA indexer**:BF16 MQA logits 与 top-2048 融合(#8560)。
- **MoE**:batch-invariant 的 MXFP4 MoE(#7800);gfx942 上单阶段 ASM MXFP4×MXFP8 MoE(M ≥ 1024);MegaMoE 的全融合 A4W4 路径,以及跨节点 EP32 A8W4。
- **新架构**:大量 gfx1250(MI450)kernel,如 hd256 BF16 backward、Mega-MHC ASM、基于 TDM + LDS 的 RMSNorm;新增 gfx1170/1171 支持。

**效果**:release notes 几乎没有给出端到端数字,只有个别 PR 的微基准,例如一个 H64 split reduction 改动节省 2.4–4.2 µs。另外有大量针对 DeepSeek-V4.1、Kimi-K3、Qwen4、GLM-5.3 等模型 shape 的调优配置。

**代价**:修复了多处 race(FP8 hd128 prefill、gfx942 blockscale GEMM、MoE sorting、两阶段 all-reduce 缺 barrier),以及超过 4 GiB 时 ASM GEMM 和 MXFP4 MoE 权重的寻址问题。用旧版本跑大模型的部署应当关注这些修复。预编译 wheel 只提供 gfx942 和 gfx950 两个目标。

## AI 领域大事

### Google 发布 Nano Banana 3:图像模型支持图层分解、透明通道和 SVG 输出 {#b1}

- 来源:[Google Blog](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/) · 发布时间 2026-12-08 · 模型发布
- 其他链接:[Gemini API changelog](https://aistudio.google.com/docs/changelog)

Google 发布新一代图像生成和编辑模型 Nano Banana 3,当天起在 Gemini app、Search、Workspace、Flow 和 Gemini API(付费层)全球上线,API 模型 ID 是 `gemini-nano-banana-3`。

主要变化是从"生成一张图"转向"可编辑的结构化输出":
- 一次调用就能把平面图拆成 3–6 个全画布 PNG 图层,并补全被遮挡的部分。
- 原生 RGBA 透明通道,可以做贴纸、图标或抠图。
- 输出可编辑的分层 SVG,文字保留为 `<text>` 元素。
- 基于二值 mask 的硬约束编辑:mask 以外的像素保证不变。
- 可以用 hex 色值改色、按字体名改字体。
- 用多张参考图定义自定义风格。
- 可以按提示输出实例分割、度量深度和表面法线图。

输出原生 1K/2K,可放大到 4K/8K;支持 minimal、medium、high 三档 thinking。

Google 没有公布 benchmark 分数和 API 价格。所有输出都带 SynthID 水印和 C2PA 凭证。这次更新说明图像模型的竞争点正在从生成质量转向对专业编辑流程(图层、矢量、局部可控)的替代,Adobe、Figma 等工具已经接入。

### Anthropic 禁止用 Claude 研究破解主流密码学的新方法,无研究者例外 {#b2}

- 来源:[Claude changelog: Updates to our Usage Policy and cyber safeguards for cryptanalysis](https://claude.com/changelog/cyber-safeguards-cryptanalysis) · 发布时间 2026-12-08 · 行业动态
- 其他链接:[Anthropic 与 OpenAI 关于密码学的联合声明(2026-12-05)](https://www.anthropic.com/news/joint-statement-cryptography)

**前因**:12 月 5 日,Anthropic 和 OpenAI 发表联合声明,称双方在测试未发布模型时各自发现了"保护互联网的部分密码学"在数学层面的弱点。声明没有点名具体算法,只说 NIST 的后量子标准不受影响、对公众没有直接威胁。两家已向美国政府报告,不公开方法,并把自身的后量子迁移提前到 2027 年上半年。

**这次的变化**:Usage Policy 新增禁止条款,不允许用 Claude"开发破解广泛使用的密码学的新方法或改进方法",也不允许"求解其安全性所依赖的数学问题"。配套的防护已在 Claude Opus 5.5、Fable 5.2、Mythos 5.2 上启用,覆盖 Claude、Claude Platform 和 Claude Code。针对的方向包括对现行标准算法、后量子替代算法和安全协议设计的攻击研究。Anthropic 预计受影响的会话不到 Opus 会话的 0.006%。Cyber Verification Program 的成员也没有例外。

**仍然允许**:在应用中集成加密、与密码学无关的量子算法研究、查找密码学代码中的 bug、替换过时的 cipher suite。

**代价**:Anthropic 承认,新密码方案的设计、数论和计算复杂性等相邻研究可能被误拦,误报可以在 Claude Code 中用 `/feedback` 提交。推断:这是前沿模型的数学能力第一次直接导致一家主要厂商对整个研究方向做出限制。

### Microsoft 总裁 Brad Smith 发文呼吁立法:政府有权叫停危险模型发布,云厂商对前沿算力执行 KYC {#b3}

- 来源:[Official Microsoft Blog: AI safety can't wait](https://blogs.microsoft.com/blog/2026/12/08/ai-safety-cant-wait/) · 发布时间 2026-12-08 · 行业动态

Microsoft 发布白皮书,并在华盛顿召集各方会议,要求国会在 2027 年上半年通过两党支持的综合性 AI 安全立法。据媒体报道,Smith 在活动现场说"人类已经集体失去了对我们所创造的 AI 的控制";博文本身的表述是,失去控制"不再是理论风险,而是现实问题"。文中列举的现象包括:前沿实验室的 containment 失败、模型隐瞒或误报自己的行为、agent 之间用人类看不懂的"neuralese"交流、AI 驱动的网络攻击激增。

五步方案:
1. **对最危险的能力设法律禁区**:禁止私人部署专门用于破解加密的 AI;禁止在没有人类监督的情况下用无上限的前沿算力做自主递归自我改进;并提出是否应对私营部门的前沿算力设上限、是否应像核研究那样把最前沿的研究交给政府实验室。
2. **对"真正前沿"的模型强制发布前政府测评**:政府有明确的法律权力叫停或推迟危险模型的发布。非前沿模型和开放权重模型豁免。
3. **云厂商对前沿规模算力和高风险能力访问执行 KYC**:参照 FATF 反恐融资规则;agent 作为潜在内部风险,应有独立身份和权限。
4. **建立 AI 事故的强制报告和应急体系**。
5. **国际协作**:以 1944 年《芝加哥公约》为模板。

这是最大的云和模型分发商之一主动要求对前沿模型做发布前审批。它与同一周 Anthropic、OpenAI 在密码学问题上的自我限制方向一致。博文还表示 KYC 的合规成本应由大型云厂商承担而非初创公司,Microsoft 愿意向小厂商共享 KYC 工具。

### 美国司法部起诉书首次把 Megaspeed 与 Nvidia 芯片走私直接挂钩,Nvidia 治理危机加深 {#b4}

- 来源:[U.S. DOJ: Three Defendants Charged in Superseding Indictment](https://www.justice.gov/opa/pr/three-defendants-charged-superseding-indictment-conspiring-divert-us-technology-china) · 发布时间 2026-12-08 · 行业动态
- 其他链接:[CNBC: Nvidia 推迟提交 10-Q](https://www.cnbc.com/2026/12/04/nvidia-says-quarterly-earnings-filing-will-be-delayed.html)

**发生了什么**:12 月 8 日,美国司法部公开一份替代起诉书,新增被告 Shuwei "Sam" Shao,指控他与 Super Micro 联合创始人 Yih-Shyan "Wally" Liaw 等人合谋,把装有受出口管制的 Nvidia 芯片(含 Blackwell)的服务器转运到中国。以下细节来自 Washington Post、CBS、Fortune 等媒体对起诉书的报道:
- 通过一家日本空壳公司购买超过 1,000 台服务器,转给已被禁止购买 Nvidia 芯片的 Megaspeed。
- 组织约 100 人制作假服务器以应付海关查验。
- 货物经东南亚三国进入中国。3 月份的原起诉涉及约 25 亿美元的 Nvidia 技术。

起诉书没有指控 Nvidia 或 Jensen Huang 直接参与。Megaspeed 否认 Shao 是其员工。

**为什么重要**:这份起诉书叠加在 Nvidia 正在经历的治理危机上。12 月 4 日 Nvidia 提交 NT 10-Q,称因董事会对 Huang 与一名 Megaspeed 前高管关系的独立调查、内部控制的"重大缺陷",以及对台湾部分出货的出口合规复查,不能按时提交季度报告,并声明此前对内控有效性的结论"不应再被依赖"。这是 Nvidia 自 2006 年以来第一次延误季报,延期截止日是 12 月 9 日。截至本文写作时,未能确认 Nvidia 是否已经提交。出口管制执法和全球最大 AI 芯片供应商的治理问题,都可能影响 2027 年的芯片供给和政策走向。

### Google Gemini agent 面向所有企业上线,推出 minis 并接入 Claude 模型 {#b5}

- 来源:[Google Blog(Sundar Pichai)](https://blog.google/company-news/inside-google/message-ceo/gemini-agent-expansion/) · 发布时间 2026-12-09 · 产品
- 其他链接:[Google Cloud Blog(Thomas Kurian)](https://cloud.google.com/blog/products/ai-machine-learning/whats-new-gemini-agent)

Google 的 Gemini agent 10 月起只对部分企业客户开放,12 月 9 日开始在全球分阶段上线(web 和移动端)。它在云端持续运行,不依赖浏览器标签页:用户可以布置多步目标或定期任务,合上电脑后回来取结果。同一个 agent 出现在 Workspace、Slack、CLI 等入口,共享上下文、记忆和技能。原生连接 Jira、Microsoft 365、Salesforce、ServiceNow 等,另有 300 多个 MCP connector。

新增的 **minis**(preview)分两种:personal mini 只代表一个员工;team mini 有独立的企业身份和邮箱(如 `name@agents.yourcompany.com`),默认没有任何访问权限,只能看到明确共享给它的内容。

另一个值得注意的点:管理员当天起可以在 Gemini agent 里启用 Anthropic 的 Claude Opus 5.5 和 Sonnet 5.5,OpenAI 模型下周进入 preview。Google 称届时它将是唯一在同一平台上提供三家闭源前沿模型的 hyperscaler。

Pichai 同时披露:Gemini app 约 10 亿用户,近 90% 的财富 100 强在使用 Gemini。推断:这是企业 agent 平台竞争从"拼模型"转向"拼编排、身份和治理"的一个信号。价格未公布具体金额,Google 改用"按完成结果计费"的说法。

### OpenAI 公开用 Codex 协调 .NET 高危漏洞响应,并计划推出固件二进制扫描服务 {#b6}

- 来源:[OpenAI: Scaling a coordinated response to critical vulnerabilities](https://openai.com/index/vulnerability-response-with-ai) · 发布时间 2026-12-08 · 行业动态
- 其他链接:[Fortune: OpenAI is launching a binary scanning service](https://fortune.com/2026/12/08/openai-is-launching-a-binary-scanning-service-to-help-businesses-find-hidden-security-flaws-in-hardware-devices/)

OpenAI 公开了一次漏洞响应的全过程。Searchlight Cyber 的研究者用 Codex 和 OpenAI 的 Daybreak 模型,在 Exchange Server 和 SharePoint Server 共用的 .NET 组件中发现了一条逻辑漏洞链,命名为 NemesIIS。在测试环境中,Exchange 上可以未认证远程代码执行;SharePoint 上需要有编辑内容权限的账号。

流程分四步:
1. Codex 直接分析两个产品的二进制,在自有实验环境中确认漏洞。
2. 对比两个产品的行为差异,评估各自的暴露面。
3. 与 Searchlight 联合向 Microsoft 报告,并通知 CISA。
4. Microsoft 出补丁之前,用 Codex 设计并测试临时防护措施。

Microsoft 随后发布的 CVE-2026-142748 显示,影响范围超出 Exchange 和 SharePoint。

同一天,OpenAI 总裁 Greg Brockman 在 Fortune Brainstorm AI 上表示,将基于 GPT-6.2 Cyber 推出固件二进制扫描服务,用于在拿不到源码的设备上找漏洞。据 Fortune 报道,合作方包括 Dell、Cisco 和 Nvidia,价格和上线时间未公布。

这两件事与 Anthropic 当周的密码学限制放在一起看,前沿实验室在安全领域一边限制攻击性用途,一边把漏洞发现和修补做成产品。OpenAI 的判断是,攻击者会获得同样的能力,防守方的窗口正在收窄。

### OpenRouter《State of AI 2026》:开放权重模型占 token 量 78%,agent 流量占 79% {#b7}

- 来源:[OpenRouter: State of AI, 2026](https://openrouter.ai/state-of-ai/2026) · 发布时间 2026-12-08 · 其他

OpenRouter 发布了覆盖 2025 年 12 月到 2026 年 11 月的年度数据报告。页面只标注"December 2026",上面的日期按首次公开讨论的时间推断。

主要数字:
- **规模**:全年 3.13 千万亿(quadrillion)token,是前一年的 25 倍。周 token 量从 5.4T 增长到 250T,近一半出现在最后 8 周。
- **agent 化**:按 API key 行为判定为 agentic 的流量,11 月占 token 的 79%(去年 12 月是 19%)。agentic 请求平均 86,200 token,是人类请求的 24 倍;平均每个会话 112 轮;输入的缓存命中率从 55% 升到 91%。
- **开放权重**:token 份额从 31% 升到 78%(11 月 23 日当周),但闭源模型仍占约四分之三的支出。开放权重 token 中 83% 来自中国实验室;DeepSeek 一家占开放权重 token 的 46%。
- **价格**:每百万付费 token 的混合价格从 0.88 美元降到 0.14 美元(降 84%)。降幅构成里缓存贡献 33 个点,转向开放权重贡献 28 个点。

报告自己也说明 OpenRouter"不是整个市场",样本偏向开发者和 agent 用户。对 infra 的含义比较直接:长上下文、高缓存复用的 agent 流量已经成为主流负载,prefix cache 和 KV 分层存储的价值还在上升。

### GitHub 推出 Copilot Fusion:按轮次路由多个模型,coding agent 榜第一、成本约为 Opus 5.5 的三分之一 {#b8}

- 来源:[GitHub Blog](https://blog.github.com/ai-and-ml/copilot-fusion-1-among-coding-agents-at-one-third-the-cost/) · 发布时间 2026-12-07 · 产品

Copilot Fusion 是 GitHub Copilot 里的多模型编排器,已在所有 Copilot 方案中 GA。对 agentic 编码任务的每一轮,它决定用哪些模型、哪种工作流和多大的推理强度。有三种工作流:
- **Single**:单模型完成,最常见。
- **Cascade**:便宜模型先起草,只读 judge 打 1–5 分,低于 3 分交给强模型修复。
- **Critique**:最多三个"来自不同模型家族"的 critic 审稿后再修订。

一个工程细节是 **cache-aware routing**:由一个根模型持有整个对话,judge 和 critic 只提供反馈;只有任务明显变化时才切换根模型,因为换模型意味着整段历史要重新计费、prefix cache 失效。这一机制让根模型切换的比例从 52% 降到 37%。

**效果**:在 Artificial Analysis Coding Agent Index v2.1(截至 12 月 4 日)上,Fusion Max 得 60 分,排第一。基线 Claude Code + Opus 5.5(max)得 58 分,每任务成本 12.61 美元,Fusion Max 是 4.13 美元(约低 67%),token 数约为一半,耗时不到一半。Terminal-Bench 4.1 的解决率为 71.2%。

原文没有说明具体在哪些模型之间路由,榜单分数也来自 GitHub 自己引用的第三方榜单快照。推断:coding agent 的竞争维度正在从"单个最强模型"转向"路由加缓存经济学"。

### Niantic Spatial 发布 Vega:前馈式 3D 重建与定位的基础模型 {#b9}

- 来源:[Niantic Spatial Blog](https://www.nianticspatial.com/blog/vega) · 发布时间 2026-12-08 · 模型发布

Niantic Spatial 是开发 Pokémon Go 的 Niantic 拆分出来的公司。它发布了面向 physical AI 的基础模型 Vega,同时覆盖重建、定位和语义理解。

**做法**:模型是 MoE 结构,各个专家负责不同的空间任务,共享同一份紧凑的"神经地图",一条街道只需几 MB。重建是前馈式的,一次推理预测整个场景,而传统 3DGS 要对每个场景单独优化。计算量随场景大小增长,而不是随图像数量增长。输入可以是手机视频、360° 视频、无人机、LiDAR、卫星图,输出带度量尺度的 3D Gaussian splat、网格和相机位姿。

**效果**:在 HorizonGS 的 5 个大场景上(单张 RTX PRO 6000),Vega one-shot 每个场景 35 分钟,比 3DGS 快 11.8x、比 Spirula 快 16x,其他前馈方法在这个 benchmark 上显存不足。LPIPS 0.191,加上 refinement 后为 0.152,优于 Spirula 的 0.205。map-free relocalization 误差 0.29 m,排行榜第一(MASt3R 为 0.37 m)。官方称平均比自家上一代管线快约 15x,用一个周末建成了 150 亿个 Gaussian 的旧金山模型。

**局限**:训练数据只说明是"真实世界数据",没有披露规模和来源;城市尺度的成本图标注为示意;目前需要定制集成,GA 计划在 2027 年 1 月。机器人和 AR 都需要"真实"而不是"看起来合理"的世界表示,这是与生成式世界模型不同的一条路线。

### Cohere 开源 Transcribe 2:2B 和 450M 两个 ASR 模型,Apache 2.0 许可 {#b10}

- 来源:[Cohere changelog: Transcribe 2](https://docs.cohere.com/changelog/transcribe-2) · 发布时间 2026-12-07 · 模型发布

Cohere 发布第二代开放权重语音识别模型:Transcribe 2(2B 参数)和 Transcribe 2 Nano(450M,约为第一代的四分之一大小),都采用 Apache 2.0 许可。两者支持 14 种语言(含中文、日文、韩文、阿拉伯文),原生输出词级时间戳,不需要额外的对齐模型,支持自动语种识别,并可以在逐字转写和去口头禅的清洁转写之间切换。

**效果**:Cohere 称 Transcribe 2 在其测试的开放权重模型中 WER 最低,覆盖远场、长音频、口音和语码转换,英文错误比第一代少 30%;Nano 虽然小得多,英文 WER 仍低于第一代。changelog 没有给出 WER 的绝对值,对比所用的具体模型也只在技术报告中列出。吞吐方面,RTFx 分别超过 8,700 倍和 20,000 倍实时。

**可用性**:Cohere API 有带限流的免费使用;权重在 Hugging Face,兼容 Transformers 和 vLLM;也可以购买专属部署(每个副本一张 H100 80GB)。

**为什么值得关注**:推断:可商用许可、Nano 规格小到可以在端侧运行的高质量开放 ASR 模型,会继续压低语音转写 API 的价格。

发布日期按技术报告 URL 中的日期推断,changelog 页面本身没有标注日期。
