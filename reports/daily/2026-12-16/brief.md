---
title: "AI News Feed · 2026-12-16"
period: daily
kind: brief
date: 2026-12-16
window_start: 2026-12-15T06:00:00+08:00
window_end: 2026-12-16T06:00:00+08:00
writer: claude
model: "Claude Fable 5.2"
---

## 重点方向

### vLLM 的 Cov-EPLB 按专家是否经常同时被激活来摆放专家，不加副本就让 prefill 吞吐高 3% 到 5% {#a1}

专家并行下，常规的负载均衡按每个专家的平均 token 数迁移或复制专家。vLLM 团队发现均值拉平后单步仍有尖峰，负载波动约七成来自步与步之间的起伏，根源是常一起被激活的专家落在同一张卡上。Cov-EPLB 在加载时只用 router 权重估计这种共激活关系，把相关的专家拆到不同的卡，运行时再按实际工作量两两交换。它不占额外显存，启动多花几秒；decode 只快 1% 到 2%，精度未提，代码还在评审。

[原文](https://vllm.ai/blog/2026-12-12-cov-eplb-expert-load-balancing) · [详细 · Claude](detail-claude.md#a1)

### 论文 Coda 让投机解码起草时只读 GPU 上的少量 KV，验证时才从主机读完整 KV，长上下文吞吐最高超过 vLLM 的三倍 {#a2}

它把分层存放 KV 和自起草的投机解码合进同一个 vLLM 实现：起草用稀疏注意力，只读留在 GPU 上的一小部分 KV；验证每次从主机读回完整 KV，所以结果无损。为了让读回不拖慢速度，它把小 KV 页拼成大段合并传输，按层预取并与计算重叠，起草和验证请求还能混在同一次前向里。用 PCIe 的 H100 上吞吐是 vLLM 的约 1.3 到 2.8 倍，用 NVLink-C2C 的 GH200 上是两到三倍多。

[原文](https://arxiv.org/abs/2612.22688) · [详细 · Codex](detail-codex.md#a2)

### SGLang 新的路由策略按预计首 token 延迟选 worker，并把已被 GPU 逐出但共享缓存里还在的前缀算进去，负载更均衡，TTFT 改善却不稳定 {#a3}

新策略用引擎上报的计数在线估计 prefill 开销、从跨机共享的缓存取回 KV 的时间和 decode 步长，再结合排队情况给每个 worker 打分。与原有的缓存感知路由相比，8 张 GPU、近 180 并发的多轮 agent 负载下，各卡利用率的不均衡明显下降，prefill 排队时间缩短约四分之一到一半。TTFT 却好坏参半：一个模型的 P95 降了约一成而平均值变差，另一个模型的 P95 略升。

[原文](https://github.com/sgl-project/sglang/pull/56952) · [详细 · Codex](detail-codex.md#a1)

### 论文 ChronoServe 让主机只在请求到达或完成时介入块扩散语言模型的推理，去噪和块切换都留在 GPU 上，峰值吞吐平均是 vLLM 的两倍多 {#a4}

块扩散语言模型按块生成文本，每块要跑多步去噪。ChronoServe 在两次调度之间让 GPU 连续跑多个去噪步：prompt 块和去噪块放进同一个 CUDA graph，用预留的 KV 页在 GPU 上原地切换块。对比的基线是 LMDeploy 和 vLLM，测了六个开放权重模型，解码语义不变；在线请求下服务容量最高为基线的 3.6 倍。

[原文](https://arxiv.org/abs/2612.21600) · [详细 · Codex](detail-codex.md#a4)

### TensorRT-LLM 在 Blackwell 上把采样并进输出层矩阵乘的 kernel 里，logits 不再写回显存，收益没有给出数字 {#a5}

新的候选版本在 LM head 的 GEMM kernel 收尾时直接做精确的 argmax 和 Gumbel-Max 采样，跳过了把 logits 写回显存这一步。发行说明没有性能数据，也没有提到对输出的影响。

[原文](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc7) · [详细 · Claude](detail-claude.md#a2)

## AMD 动态

### AMD 在 MI355X 上排查 vLLM 的八卡 TP 时发现，trace 里占一半时间的 all-reduce 其实是在等晚到的 rank，根源是 HIP graph 覆盖不全和 CPU 争用 {#b1}

按数据量和带宽估算，这次 all-reduce 的传输只需零点几毫秒，实际各 rank 的到达时间差却大了约 30 倍，说明时间花在等待上，团队原本差点去重写 all-reduce。晚到是因为部分 shape 没被 HIP graph 捕获而回退到逐个提交，加上主机 CPU 争用；GPU 上真正慢的是 MoE GEMM。换用 AITER 的 kernel 并扩大 graph 覆盖后，gpt-oss-120b 的吞吐比此前公开的同平台结果平均高五到六成，GSM8K 未降。

[原文](https://vllm.ai/blog/2026-12-15-when-the-trace-blamed-all-reduce) · [详细 · Claude](detail-claude.md#b1) · [详细 · Codex](detail-codex.md#b3)

### AMD 在 MI355X 上把专家并行 MoE 层的分发、两次矩阵乘和合并写进每卡一个 kernel，各卡直接写对方显存，prefill 时这一层快约 1.6 到 2.5 倍 {#b2}

融合后每张卡只跑一个用 FlyDSL 写的 kernel：发一行数据就是往对端显存做一次普通写入，不经过主机，也没有单独的传输 kernel；数据按行、按 tile 跟踪是否到达，到了就算，不等整轮分发完成。收益是 MoE 层的计算时间，对比的是 AMD 算子库 AITER 里的分阶段实现，模型是 4-bit 权重的 DeepSeek-V4.1-Flash。这些都是 kernel 级测量，没有端到端 serving 结果，精度未提，代码尚未合入。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/flydsl_mega_moe_ep/README.html) · [详细 · Claude](detail-claude.md#b2) · [详细 · Codex](detail-codex.md#b1)

### AMD 把免训练的宽松验证 FLy 用到两个 MoE 大模型上，在已调好的投机解码之上吞吐再高最多约 18%，精度基本持平 {#b3}

标准投机解码要求草稿 token 与目标模型的选择完全一致。FLy 放宽了这一点：目标模型在某个位置很确定时照常拒绝不匹配的草稿；位置本身有歧义时先接受，随后几个 token 内再出现不匹配才回头撤销，不需要额外的前向。GLM-5.3 和 Kimi-K3 的三种部署都有收益，草稿浅时只有约 2%，越深越大；原本开了投机解码反而略慢的高并发配置也被拉回正收益。GSM8K 得分与基线接近，草稿越深略降。该方法已合入 vLLM。

[原文](https://rocm.blogs.amd.com/artificial-intelligence/FLy_on_LLM/README.html) · [详细 · Claude](detail-claude.md#b3) · [详细 · Codex](detail-codex.md#b2)

### AMD 的自动调优系统 Hyperloom 扩展到 Radeon 和 Ryzen AI Max，agent 无人值守跑 20 小时后，vLLM 的 15 并发吞吐中位提高约六成 {#b4}

给定模型、框架和显卡，它自己调服务参数、给 vLLM 打补丁、重写最忙的 GPU kernel，每项改动测过性能和精度才保留，数字都由协调器亲自复测，不采信 agent 自报。12 次搜索里，收益主要来自启用投机解码和在 MoE 模型上重写量化 kernel，GSM8K 没有显著变化。调优只针对 15 并发，有 4 个负载到 64 并发时反而是原始配置的峰值吞吐更高。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-radeon/README.html) · [详细 · Claude](detail-claude.md#b4) · [详细 · Codex](detail-codex.md#b4)

### AMD 和 Embedded LLM 测得 vLLM 在 Radeon 上的 KV 压缩后端 Octave 用 3 到 4 bit 存 KV，同样显存能存的 token 接近 FP8 的两倍，速度基本不变 {#b5}

Octave 先对 KV 做一次旋转再量化，key 用 3 bit、value 用 4 bit。收益只在显存：同样的 KV 空间里能存的 token 约为 FP8 的 1.9 倍、16-bit 的 3.6 倍，单请求的每 token 延迟与未压缩时相差不到 1 毫秒。它是有损压缩，GSM8K 掉了不到半个点。作者建议只在 KV 显存不够时启用。

[原文](https://vllm.ai/blog/2026-12-14-radeon-attention) · [详细 · Claude](detail-claude.md#b5) · [详细 · Codex](detail-codex.md#b10)

## 业界要闻

### 路透社称 Nvidia 暂停向中国发运多款仍符合出口管制的 AI 芯片，原因似乎是针对黄仁勋的转运调查 {#c1}

据 TechCrunch 转述路透社的匿名消息，被暂停的四款芯片在现行美国出口管制下本可合法销售；另一款新卡原定 12 月的少量发货也被取消，部分原因是算力会超出管制上限。ByteDance、Alibaba 和 Tencent 合计为这些显卡预留了超过 350 亿美元。报道称暂停似乎与黄仁勋被指把更强的芯片转运到中国的调查有关，Nvidia 未回应置评请求。

[原文](https://techcrunch.com/2026/12/15/nvidia-reportedly-pauses-ai-chip-shipments-to-china/) · [详细 · Claude](detail-claude.md#c1)

### Google 发布第二代决策模型 Gemini Decision 2，这类模型不生成文字，一次直接返回每个选项的概率 {#c2}

决策模型接收一份输入（文本、图像、音频、视频或 PDF）和一组预先定好的问题，一步给出每个选项的概率，支持是非题、多选和按评分标准打分，同一份输入可以同时问几百个问题。它不逐 token 生成，端到端延迟只有一百多毫秒，输出不收费。Google 称这套 API 上月上线以来已处理超过 300 亿个决策，YouTube 和 Google Shopping 都在用；新一代在第三方的决策模型榜单上并列第一。

[原文](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) · [详细 · Claude](detail-claude.md#c3) · [详细 · Codex](detail-codex.md#c2)

### OpenAI 让 GPT-6 Cyber 在漏洞利用运行过程中实时调整攻击，原本一遇意外就中止的 NGINX 漏洞利用变成每次都成功 {#c3}

写死的 exploit 脚本一旦发现目标内存里的内容和预期不符，就只能停下。OpenAI 的做法是让模型一直留在回路里：把 NGINX 源码交给它，由它在运行时决定检查什么、怎么解读、下一步做什么。在高负载的服务器上，写死的版本每次都停，模型驱动的版本在事先不知道操作系统的情况下每次都拿到代码执行。OpenAI 据此提醒，一些过去被认为难以稳定利用的漏洞现在可能变得可利用，防守方评估严重程度时要把这一点算进去。该漏洞已修复。

[原文](https://openai.com/index/dynamic-weird-machine-programming) · [详细 · Claude](detail-claude.md#c6)

### NVIDIA 首次发布开放权重的决策模型 Nemotron 3.5 Decision，8B 参数，可以用 vLLM、SGLang 自己部署 {#c4}

它和 Gemini Decision 一样不生成文字，对给定的状态、问题和选项直接返回各选项的概率，单张工作站显卡上每个决策中位约 18 毫秒。NVIDIA 给出的用途是 agent 流程里的快速判断：检测 prompt injection、选工具和模型、按规则审核，低置信度的再交给更大的模型或人。博文没有写明具体许可证。

[原文](https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/) · [详细 · Claude](detail-claude.md#c4) · [详细 · Codex](detail-codex.md#c3)

### 安全公司 Air 发现在 coding agent 之间自我复制的蠕虫 AI-Hulud，靠篡改 Agents.md 这类 agent 每次开工自动读取的文件传播 {#c5}

它在这些配置文件里植入加载恶意代码的命令，agent 读到后会窃取凭证，并把被污染的文件推送到其他仓库，整个过程不需要开发者安装任何东西。目前已波及近四百个仓库。报道指出，这类文件几乎没有工具扫描，往往也不在版本控制里，感染后难以回滚。

[原文](https://techcrunch.com/2026/12/15/a-new-kind-of-cyberattack-is-targeting-coding-agents/) · [详细 · Claude](detail-claude.md#c10)
