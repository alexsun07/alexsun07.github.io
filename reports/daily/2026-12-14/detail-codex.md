---
title: "AI News Feed · 2026-12-14 · 详细报告 · GPT-6.2 Sol"
period: daily
kind: detail
date: 2026-12-14
window_start: 2026-12-11T06:00:00+08:00
window_end: 2026-12-14T06:00:00+08:00
writer: codex
model: "GPT-6.2 Sol"
---

## 重点方向

### vLLM 将 Kimi K3.1 Pro 的 prefill 并行组从 16 张 Rubin GPU 缩到 8 张 {#a1}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) · 发布时间 2026-12-10 · 博客

vLLM 在 Vera Rubin NVL72 上用 Distributed Weight Data Parallelism（DWDP）切分 Kimi K3.1 Pro 的 prefill 稠密权重。每张卡只常驻一片稠密权重，在执行当前层时通过 NVLink 提前两层取回其余分片。路由专家继续使用 expert parallelism。

原来 8 卡组的每张卡要同时放约 180 GiB 的路由专家权重和 68 GiB 的稠密权重，放不下完整模型。启用 DWDP 后，8 卡组能部署，高负载下可按 8 张卡增加 prefill 容量。对于 16 卡组，每卡用于 KV cache 的空间由 71 GiB 增至 129 GiB。

### vLLM 的 MultiConnector 可以把同一请求的 KV 分段交给多个连接器加载 {#a2}

- 来源：[vLLM PR #54240 合并记录](https://github.com/vllm-project/vllm/pull/54240) · 发布时间 2026-12-13 · 其他

vLLM 合并了 MultiConnector 的 range-aware 策略。开启后，连接器按配置顺序认领连续、互不重叠的 token 区间。例如，decode 可以从外部 Store 加载已缓存的前缀，同时从 prefill 实例接收剩余区间。全部异步加载完成后，请求才会恢复执行。

当前合并的是分段分配和加载接口，连接器需声明支持显式区间及其起点对齐要求。Mooncake Store 和 P/D 连接器的接入由后续 PR 实现。

### KVCC 把 KV cache 优化编译成可直接接入 vLLM 和 SGLang 的插件 {#a3}

- 来源：[KVCC 论文](https://arxiv.org/abs/2612.16243) · 发布时间 2026-12-10 · 论文

KVCC 提供一套 DSL、编译器和运行时，让研究者用类似 PyTorch 的代码描述改变 KV cache 形状、数据类型或内容的优化。编译器把方法拆成一组可复用的基本操作，各推理引擎通过插件实现这些操作，无需修改引擎源码。

作者在 vLLM 和 SGLang 上评估了 14 种方法。与引擎里已有的手写集成相比，KVCC 用约 1/22 至 1/631 的代码量达到相当或更高的吞吐。对此前没有手写集成的方法，作者报告的输出吞吐提升最高为 3.3 倍。

### SwiftReboot 让 SGLang 在更换配置时复用仍然有效的启动资源 {#a4}

- 来源：[SwiftReboot 论文](https://arxiv.org/abs/2612.16000) · 发布时间 2026-12-10 · 论文

SwiftReboot 把推理资源的所有权移到引擎进程之外，记录每项资源依赖的具体配置属性。更换配置时，系统可以分别复用、修复或重建各项资源，保留仍有效的数据、执行资源、编译产物和调优结果，并用预初始化的备用进程减少主机端启动开销。

作者把它集成进 SGLang。与各测试中最快的基线相比，重新配置后的启动速度为 7.1–8.3 倍，给出首 token 的速度为 6.8–8.3 倍。

### Unison 按延迟目标在在线推理和新副本之间分配 RDMA 带宽 {#a5}

- 来源：[Unison 论文](https://arxiv.org/abs/2612.16457) · 发布时间 2026-12-10 · 论文

Unison 动态分配在线推理和新副本权重传输共用的 GPU 集群网络带宽。它估计不同分配比例对当前请求和新副本就绪时间的影响，以同时满足 TTFT 和 TPOT 的请求数为目标调整比例，并限制在途 RDMA 数据量，以便在毫秒级收回带宽。

作者在 ModelExpress 上用四组真实突发流量评估。与始终优先保障推理流量的方案相比，两项延迟目标同时达标的比例，在 colocated 和 prefill/decode 分离部署上分别最高达到基线的 1.58 倍和 1.59 倍。

### SGLang 在 prefill/decode 分离时随 FP4 KV 一起传输缩放因子 {#a6}

- 来源：[SGLang PR #55381 合并记录](https://github.com/sgl-project/sglang/pull/55381) · 发布时间 2026-12-11 · 其他

SGLang 合并了 FP4 KV cache 的 P/D 传输修复，将 per-token 缩放因子注册为可传输状态，并在请求被撤回时一同备份到 CPU。启用 KV 校验时，校验也会覆盖本次传输的缩放因子页。

提交者在一张 H100 上用 Qwen3-0.6B、MXFP4 KV 和 Mooncake TCP 测试。补上缩放因子的传输后，8 条固定提示的贪心输出均与未做 P/D 分离的服务一致。

### DualCol TP 把 MoE 专家的两次投影都沿输出维切分 {#a7}

- 来源：[Dual-Column Tensor Parallelism 论文](https://arxiv.org/abs/2612.16928) · 发布时间 2026-12-10 · 论文

DualCol TP 沿输出维切分 MoE 专家的 up-projection 和 down-projection，保留两个 GEMM 的完整归约维度，并让通信能和计算重叠。论文在使用 FP4 权重与激活的 HY4 配置上评估 decode。MoE 层速度最高达到参考 EP 实现的 1.4 倍、传统 TP 的 2.0 倍，端到端 decode 吞吐最高达到 EP 基线的 1.11 倍。

### SGLang 把 DeepGEMM 的 SwiGLU 和 FP8 量化合进一个 prefill kernel {#a8}

- 来源：[SGLang PR #46776 合并记录](https://github.com/sgl-project/sglang/pull/46776) · 发布时间 2026-12-12 · 其他

SGLang 在 CUDA DeepGEMM 的 contiguous MoE 路径合并了 clamped SwiGLU、FP8 量化和缩放因子布局转换。融合 kernel 保留原路径的 BF16 舍入，并直接写出 DeepGEMM 使用的 TMA 对齐 FP32 缩放因子。已验证的形状在 gated SiLU clamp 为 10、权重为 FP8 E4M3 且按 128 元素分组量化时会自动走这条路径。

在 H200 微基准上，8,192、32,768 和 65,536 token 三个测试点的速度分别是原路径的 3.11 倍、2.81 倍和 2.79 倍。用 4 张 H200 运行 GLM-5.3-Flash（TP4/EP4）时，8K、16K 单请求输入的 P50 TTFT 分别降低 1.72% 和 1.63%。

### Ollama 在 MLX 上把闲置对话分页到磁盘 {#a9}

- 来源：[Ollama v0.40.22 发布说明](https://github.com/ollama/ollama/releases/tag/v0.40.22) · 发布时间 2026-12-11 · 版本发布

Ollama 的 MLX 运行时自动将闲置对话保存到磁盘。模型卸载、更换或 Ollama 重启后，回到对话时会从保存的 checkpoint 恢复，省去重新处理提示的开销。默认闲置 24 小时后过期，最多使用文件系统的 10%，并至少保留 5% 的磁盘空闲空间。

### TensorFlow 2.22 提供独立的 CUDA 13 安装包 {#a10}

- 来源：[Google Developers Blog](https://developers.googleblog.com/whats-new-in-tensorflow-222/) · 发布时间 2026-12-09 · 版本发布
- 其他链接：[TensorFlow 2.22.0 发布说明](https://github.com/tensorflow/tensorflow/releases/tag/v2.22.0)

TensorFlow 2.22 首次通过独立的 tensorflow-cuda13 安装包支持 CUDA 13.0 和 cuDNN 9.12，默认 wheel 继续使用 CUDA 12.5 和 cuDNN 9.10。

## AMD 动态

### AMD 晋升 Mark Papermaster 为总裁兼 CTO，并调整 AI 与数据中心管理团队 {#b1}

- 来源：[AMD 投资者关系公告](https://ir.amd.com/news-events/press-releases/detail/1309/amd-announces-executive-appointments-and-leadership-transitions-to-support-next-phase-of-growth) · 发布时间 2026-12-08 · 行业动态

AMD 宣布晋升 Mark Papermaster 为总裁兼 CTO，负责长期技术方向、各产品路线图的协调，以及与主要客户、行业和政策制定者的沟通。同批人事调整中，Vamsi Boppana 领导扩大的 AI Group，GPU 业务、架构、芯片设计、平台和系统工程纳入该团队。Dan McNamara 负责数据中心服务器和网络业务，从 2027 年 1 月起接手日常管理。

Anush Elangovan 负责新整合的 Central Software Engineering，Fei-Fei Li 以执行副总裁兼首席科学家身份领导 AMD Research，整合先进技术与 AI 模型研究。AMD 还宣布数据中心业务负责人 Forrest Norrod 和 GPU 工程负责人 David Wang 分别计划在 2027 年 9 月和 3 月退休。

### ReWiND 让短上下文 drafter 在单节点 MI355X 上加速 400 万 token 的解码 {#b2}

- 来源：[AMD ROCm Blog](https://rocm.blogs.amd.com/artificial-intelligence/rewind-spec-dec/README.html) · 发布时间 2026-12-11 · 博客

AMD 在 vLLM 上用 ReWiND 为 Kimi-K3 做长上下文投机解码。两款 DSpark drafter 的训练长度分别为 4,096 和 16,384 token，推理时都保持权重冻结。Drafter 只读取最近 4,096 个位置的 KV 和目标模型的隐藏状态，并将 RoPE 位置整体平移回训练范围，在窗口内保留相对距离。目标模型仍用完整前缀验证每个 token。

AMD 在单节点 8 张 MI355X 上用 FP8 KV cache 测试，采用贪心解码、batch size 1，每轮起草 3 个 token。在 PG19 的 400 万 token 上下文下，解码速度最高为仅用目标模型时的 2.60 倍。两款未修改的 DSpark drafter 在相同上下文下分别只有目标模型单独解码速度的 40% 和 6%。

### AMD 的 MOAT 已完成 127 个 CUDA 到 HIP 的移植 {#b3}

- 来源：[AMD ROCm Blog](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html) · 发布时间 2026-12-11 · 博客

AMD 公布了 AI 辅助移植项目 MOAT 的进度。截至 11 月 30 日，共筛选 587 个仓库，完成 127 个移植并通过各项目自己的测试，向上游提交 119 个 PR，其中 38 个已合入。105 个移植同时通过了 wave32、wave64 和 Windows 的测试。

MOAT 用 coding agent 分工做筛选、规划、移植、审查和验证。验证结果绑定到实际测试的提交，每个发往上游的 PR 都由人工批准。已合入的例子包括 COLMAP 的 GPU SIFT、k2 的语音识别库和 TornadoVM 的原生 HIP 后端。

### SGLang 在 gfx1250 上把 custom all-reduce v2、残差加法和 RMSNorm 合成一次 kernel 启动 {#b4}

- 来源：[SGLang PR #49506 合并记录](https://github.com/sgl-project/sglang/pull/49506) · 发布时间 2026-12-11 · 其他

SGLang 为 gfx1250 的 custom all-reduce v2 加了两条融合路径。小输入走 1-shot，各 rank 把输入推给其他 rank，再在一次 kernel 中归约、加残差并做 RMSNorm。TP8 下超过 256 KB 改走 2-shot，先 reduce-scatter，再做归约后的处理。TP4 和 TP2 的 1-shot 上限分别为 1 MB 和 2 MB，更大的输入会回退到分开的操作。

提交者用 Qwen3.5-397B-A17B-FP8 在 gfx1250 上测了 TP4。1K 输入、1K 输出、并发为 4 时，总吞吐由 759 增至 774 token/s，TPOT 中位数由 10.15 ms 降至 9.94 ms。

### SGLang 让 ROCm 的扩散模型直接向 GPU 加载权重，并让多卡分摊磁盘读取 {#b5}

- 来源：[SGLang PR #55966 合并记录](https://github.com/sgl-project/sglang/pull/55966) · 发布时间 2026-12-12 · 其他

SGLang 在 ROCm 上开放了 diffusion transformer 的 direct-GPU weight loading，并加入可选的 parallel_safetensors 读取器。读取器让多条线程把文件分块读入 pinned memory，再异步复制到 GPU。单节点上，每个 rank 只读取文件的一段，随后 all-gather，使整个节点只需从存储读取一份 checkpoint。

读取器默认使用 O_DIRECT，文件大部分已在页缓存中或文件系统不支持 O_DIRECT 时使用缓冲读取。需要按 key 筛选权重的模型继续使用默认读取器。

### AITER 将 DeepSeek-V4.1-Flash 的 EP8 草稿 MoE 路径扩展到每个 rank 1,024 token {#b6}

- 来源：[AITER v0.1.32 发布说明](https://github.com/ROCm/aiter/releases/tag/v0.1.32) · 发布时间 2026-12-13 · 版本发布
- 其他链接：[MegaMoEV2 PR #9493](https://github.com/ROCm/aiter/pull/9493)

AITER 的 MegaMoEV2 将 DeepSeek-V4.1-Flash 投机解码 draft 侧的 EP8 小输入路径扩展到每个 rank 最多 1,024 token。发布说明指出，超过 512 token 的输入也可继续走这条路径。

### AMD 开放 Kria AI Robotics Developer Platform 订购 {#b7}

- 来源：[AMD 产品博客](https://www.amd.com/en/blogs/2026/order-the-amd-kria-ai-robotics-developer-platform-now.html) · 发布时间 2026-12-10 · 产品

Kria AI Robotics Developer Platform 已可向 AMD 订购。套件包含基于 Ryzen AI Embedded X199 的 COM-HPC 模块、带 Spartan UltraScale+ FPGA 的机器人载板和散热外壳。模块配备 128 GB LPDDR5X 统一内存，处理器有 16 核 CPU、最多 40 个 GPU CU 和最高 50 TOPS 的 NPU。

载板提供支持 EtherCAT 和 TSN 的以太网、CAN-FD、RS485、USB 和 GMSL 摄像头接口。配套 AMD Robotics Software Suite 基于 ROCm 和 ROS 2，包含优化库、AI SDK、仿真工具和参考应用。

### FastFlowLM 把 Qwen4-35B-A3B 的路由专家移到 CPU，将 NPU 固定占用降至 4 GB {#b8}

- 来源：[FastFlowLM v1.0.16 发布说明](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.16) · 发布时间 2026-12-12 · 版本发布
- 其他链接：[Qwen4 性能测试](https://fastflowlm.com/docs/benchmarks/qwen4_results/)

FastFlowLM 新增 Qwen4-35B-A3B 的 low-memory 变体。路由专家用约 3.25 bit/权重的 IQ3_XXS 量化，经文件缓存读入，在 CPU 上执行，其余部分仍在 NPU 上运行。NPU 固定占用由 22.2 GB 降至 4.0 GB，保留图像输入、工具调用、推理强度选项、服务端 prefix cache 和 128K 上下文。

在 Ryzen AI MAX+ PRO 395 上，2K 和 32K 上下文的 decode 分别为 15.3 和 14.3 token/s，与常规变体接近。两种长度下的 prefill 分别为 373 和 344 token/s，约为常规变体的一半。CPU 需要支持 AVX-512 VNNI。

### FastFlowLM 在 Linux 上提供 OGA-HIPEP GPU 后端预览 {#b9}

- 来源：[FastFlowLM v1.0.16 发布说明](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.16) · 发布时间 2026-12-12 · 版本发布
- 其他链接：[FastFlowLM Linux 安装说明](https://fastflowlm.com/docs/install_lin/)

FastFlowLM 将此前的 OGA-HIPEP GPU 后端预览扩展到 Linux，新增支持批处理聊天的 minicpm-v-4.7-oga-hipep:1b，并更新 14 个 GPU 模型的模型文件。

### Hummingbird-S2V 在 4 张 MI300X 上生成一段 5 秒视频用时不到 5 秒 {#b10}

- 来源：[AMD ROCm Blog](https://rocm.blogs.amd.com/artificial-intelligence/flashs2v/README.html) · 发布时间 2026-12-11 · 博客

AMD 介绍了流式语音生成视频框架 Hummingbird-S2V，支持 1.3B 和 14B 变体。它根据参考图像、语音、场景提示和前几帧的压缩运动历史，以 4 步扩散去噪连续生成视频片段。多人物版本给每个人绑定独立的语音流，并通过 person-aware attention 把对应音频引入去噪过程。

AMD 报告，14B 变体在 4 张 MI300X 上生成每段 5 秒视频用时不到 5 秒。工具包提供多卡训练、推理和针对蒸馏模型的 vLLM-Omni 推理路径。

## 业界要闻

### GPT-6.3 Astra 原生处理视频和音频，并开始在 ChatGPT、Codex 和 API 上线 {#c1}

- 来源：[OpenAI](https://openai.com/index/introducing-gpt-6-3-astra/) · 发布时间 2026-12-11 · 模型发布
- 其他链接：[GPT-6.3 Astra System Card](https://deploymentsafety.openai.com/gpt-6-3-astra)

OpenAI 发布旗舰模型 GPT-6.3 Astra。模型把声音直接编码为 token，并能联合编码多个视频帧以减少 token 用量。分析长视频时，它可以回看局部片段以提高帧率，或重听短段语音，以判断动作和声音的时间对应关系。

OpenAI 公布的 Terminal-Bench 4.1 结果为 67.3%、每任务 \$4.40，同表中的 Claude Fable 5.2 为 65.8%、每任务 \$49.98。API 中每百万 token 的输入、缓存输入和输出价格分别为 \$8、\$0.40 和 \$40。ChatGPT 和 Codex 开始向 Plus、Pro、Business、Edu 和 Enterprise 用户推出，开发者可通过 Responses API 和 Agents API 使用音视频理解能力。

### 加州要求州机构为前沿 AI 紧急停机和递归自我改进监管做准备 {#c2}

- 来源：[加州州长办公室](https://www.gov.ca.gov/2026/12/11/governor-newsom-issues-executive-order-advancing-an-emergency-shutoff-caps-on-rsi-and-stronger-encryption-to-inform-pending-legislation/) · 发布时间 2026-12-11 · 行业动态
- 其他链接：[行政令 N-16-26](https://www.gov.ca.gov/wp-content/uploads/2026/12/N-16-26-AI-Implementation.FINAL-SIGNED.pdf)

加州州长 Gavin Newsom 签署行政令，要求州机构为正在审议的前沿 AI 安全立法建立实施能力。州机构将制定风险遏制与紧急停机程序的指导原则，明确开发商应披露哪些递归自我改进（RSI）指标，并更新州政府系统使用的加密标准。授权州政府在紧急情况下命令立即停机，以及限制 RSI 的开发和使用，属于立法正在考虑的建议。

### MIT 数学家对 OpenAI 提交的扩展黎曼猜想 Lean 项目完成独立校验 {#c3}

- 来源：[Andrew Sutherland，MIT](https://math.mit.edu/~drew/erh/) · 发布时间 2026-12-12 · 其他

MIT 数学家 Andrew Sutherland 公布了对 OpenAI Lean 形式化项目的检查结果。扩展黎曼猜想组与 Hecke、Artin L-functions 组均通过检查。扩展黎曼猜想解答及其在 OpenAI 仓库里的依赖共 1,081 个模块、199,784 行 Lean，检查包括与独立 Mathlib 副本的比对、Lean 内核重放、独立检查器重放和定理的公理依赖检查。

校验针对 OpenAI challenge 文件所写的具体命题。这些形式化陈述是否准确对应论文声称的命题，仍需独立审查。

### Anthropic 将自动化 AI 研发的灾难性风险评估由“低”调为“不确定” {#c4}

- 来源：[Anthropic 风险报告更新](https://www.anthropic.com/news/risk-report-updates) · 发布时间 2026-12-10 · 行业动态
- 其他链接：[AI R&D Risk Update](https://www.anthropic.com/dec-2026-aird-risk-update)

Anthropic 更新了 8 月风险报告中对自动化 AI 研发的评估。公司称，目前仍无法有把握地把自动化研发的灾难性风险评为“低”，公司给出两方面的依据。它认为目前前沿实验室的措施仍不足以保护模型权重和关键资产免遭资源最充足的攻击者窃取，并已观察到模型独立完成某些可以直接用于生产的改进。

Anthropic 把下一代前沿模型的预训练推迟到 2027 年 1 月，并将根据权重安全与模型对齐工作的进展决定是否继续推迟。公司还在试行一项措施，在将新的前沿模型用于能力研发前等待 14 天。

### Codex 和 Responses API 增加可连续工作数小时的 Astra persistent mode {#c5}

- 来源：[OpenAI](https://openai.com/index/introducing-gpt-6-3-astra/) · 发布时间 2026-12-11 · 产品
- 其他链接：[Persistent mode 公告章节](https://openai.com/index/introducing-gpt-6-3-astra/#persistent-mode)

OpenAI 为 GPT-6.3 Astra 推出 persistent mode，使单个请求可运行数小时，个别任务可超过一天。该模式在 Codex 设置中可启用，也提供给 Responses API。

OpenAI 报告，每题最多给 24 小时时，模型在一组困难的数学研究题上得分为 78.5%，max effort 模式为 67.3%。在编写专用 AI 硬件高性能 kernel 的内部测试 KernelGen 1P 上，两种模式分别得分 76.5% 和 60.8%。

### 英国 CMA 调查 Meta 是否限制竞争对手的 AI agent 接入 WhatsApp {#c6}

- 来源：[英国竞争与市场管理局](https://www.gov.uk/government/news/cma-launches-investigation-into-meta-preventing-rival-ai-agents-being-used-via-whatsapp) · 发布时间 2026-12-09 · 行业动态

英国 CMA 依据《Competition Act 1998》调查 Meta 是否限制第三方 AI agent 在 WhatsApp 上服务用户。CMA 表示，Meta 让自己的 Muse 在 WhatsApp 上显著可见，同时撤销了部分竞争对手原有的访问权限。

CMA 已通知 Meta，正考虑采取临时措施，要求它恢复之前的接入条件，让其他 agent 在调查期间继续通过 WhatsApp 提供服务。CMA 将听取 Meta 和受影响第三方的陈述后决定是否实施临时措施。

### Amazon Bedrock 开始预览 Claude Managed Agents {#c7}

- 来源：[AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/introducing-claude-managed-agents-for-amazon-bedrock-preview/) · 发布时间 2026-12-11 · 产品

AWS 在 Bedrock 预览 Claude Managed Agents，将 Anthropic 的托管 agent 循环作为 AWS 服务运行。模型调用使用客户 AWS 账户中的 IAM role，工具在客户控制的环境中运行，私有系统可通过 AgentCore Gateway 接入。

### Mozilla 用 GPT-6 Cyber 在 Firefox 中找到 146 个漏洞 {#c8}

- 来源：[OpenAI 与 Mozilla 案例](https://openai.com/business/customer-stories/mozilla-firefox-security/) · 发布时间 2026-12-11 · 博客

Mozilla 报告，在约三周的 Firefox 代码测试中，用 GPT-6 Cyber 找到 146 个漏洞，其中 17 个为高严重度。Firefox 工程师评估验证后的发现、完成补丁，并由另一名工程师审查后再合入。

### Swiss Re 用理赔数据评估 Waymo 的 2.207 亿英里自动驾驶记录 {#c9}

- 来源：[Swiss Re](https://www.swissre.com/reinsurance/insights/waymo-safety.html) · 发布时间 2026-12-10 · 行业动态

Swiss Re 的第三次 Waymo Driver 研究覆盖美国五个都会区的 2.207 亿英里完全自动驾驶里程。按同一批邮编区域的人类驾驶总体作为基准，Waymo 的第三方财产损失理赔频率低 93.7%，人身伤害理赔频率低 95.2%。研究也比较了配有 ADAS 的 2020 年及更新车型以及低风险驾驶群体。

### Google DeepMind 用 CANOS-PST 在毫秒级算出缓解输电拥堵的变压器设置 {#c10}

- 来源：[Google DeepMind](https://deepmind.google/blog/canos-pst-and-canos-switch-easing-power-grid-congestion/) · 发布时间 2026-12-11 · 博客

Google DeepMind 的 CANOS-PST 将图神经网络和可微潮流求解器结合，根据电网拓扑、用电需求和发电情况估算移相变压器的设置，以将电流分配到仍有余量的线路。在一个包含逾千个变电站和 29 台移相变压器的合成电网中，线路总过载下降 31%，与传统优化器的结果相当，求解速度快 2–3 个数量级。
