---
title: "AI News Feed · 2026-12-15"
period: daily
kind: brief
date: 2026-12-15
window_start: 2026-12-14T06:00:00+08:00
window_end: 2026-12-15T06:00:00+08:00
writer: claude
model: "Claude Fable 5.2"
---

## 重点方向

### vLLM 在华为昇腾集群上把 DeepSeek-V4.1-Flash 的专家并行从 16 卡扩到 64 卡，每卡吞吐提高约四成，几乎全部来自 MoE 层 {#a1}

Atlas 950 SuperPoD 是华为的 64 卡昇腾 NPU 集群。专家并行越宽，每张卡上驻留的专家越少（从 25 个降到 7 个），MoE 层的耗时减半，模型其余部分的耗时基本不变，所以每步省下的时间约 95% 来自 MoE 层。收益在递减：从 32 卡到 64 卡只多约一成，因为 MoE 层在每步里的占比已经变小。测试条件是每卡 32 个请求、128K 上下文的 decode，路由被强制均衡，投机解码的接受长度是合成值，不是真实流量。

[原文](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash) · [详细 · Claude](detail-claude.md#a3) · [详细 · Codex](detail-codex.md#a1)

### MLPerf Training 新增 RL 训练测试，NVIDIA 的拆解显示一次 rollout 有一半多的时间花在 decode 上，工具调用只占约 5% {#a2}

这项测试用 RL 训练一个约 400B 的模型：agent 在沙盒里解软件工程题，每个训练步要 512 条轨迹，每条约 30 次相互依赖的模型调用。也就是说，rollout 的时间主要花在推理引擎上。NVIDIA 用 TensorRT LLM 做 rollout 的 Rubin 提交在三个规模上都最快，引擎为此支持运行中更新权重、暂停和恢复生成；训练端从缓冲区取已完成的轨迹，rollout 不必停下来等训练。

[原文](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/) · [详细 · Claude](detail-claude.md#a6) · [详细 · Codex](detail-codex.md#a2)

### 论文 Downshift 在显存紧张时直接丢掉 KV cache 的低位来降精度，延迟不达标的请求比固定用 FP8 KV 少一半多 {#a3}

它让正在运行的请求也能调整 KV 精度。KV 用一种嵌套的 INT8 格式存放，丢掉低位后剩下的部分仍然可用，所以显存紧张时能在一个解码步内原地腾出内存块。配套的混合精度 attention kernel 让精度不同的请求留在同一个 batch 里解码；压力缓解后，新写入的 KV 恢复高精度。实现基于 vLLM，收益是用省下的显存换延迟达标率。降精度对输出质量的影响未给出。

[原文](https://arxiv.org/abs/2612.18060) · [详细 · Codex](detail-codex.md#a4)

### 论文 InferGen 从 PyTorch 模型的训练前向代码自动生成增量推理实现，新模型不用手写适配就能跑在 vLLM 和 SGLang 上 {#a4}

它针对的是推理引擎里还没有原生支持的模型。InferGen 分析算子语义和依赖关系，从原有的前向计算里推导出逐步的增量计算和状态管理，生成可以交给引擎执行的程序，原始模型代码不用改。9 个模型的生成时间都不到 30 秒；对 vLLM 已有原生支持的模型，生成的实现吞吐与原生实现持平。

[原文](https://arxiv.org/abs/2612.18018) · [详细 · Codex](detail-codex.md#a3)

### vLLM 在昇腾上把 MoE 专家的两次矩阵乘都做成 4-bit 乘 4-bit，MoE kernel 比激活用 8-bit 时最多快近三成 {#a5}

这是上面那套昇腾部署里的 MoE kernel。做法是在两次矩阵乘之间，把激活函数、乘路由权重和重新量化成 MXFP4 融合成一步，第二次矩阵乘直接读 4-bit 的输入；共享专家仍走 8-bit 路径。收益是计算时间，batch 越大越明显：batch 为 128 时只快几个百分点，到 1024 时快近三成。激活降到 4-bit 对精度的影响未给出。

[原文](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash) · [详细 · Claude](detail-claude.md#a2)

## AMD 动态

### ROCm 组织下的实验项目 Plasm 用手写汇编绕过 ROCm 运行时直接驱动 Radeon 显卡，自报解码速度是 llama.cpp 的四倍多 {#b1}

Plasm 是一个用 x86 汇编和 GPU 指令手写的推理引擎，面向 RDNA 4 显卡。它可以不要操作系统、直接从 UEFI 启动，也可以在 Linux 上跳过常规运行时，直接通过内核驱动接口向 GPU 提交计算。在一张 32 GB 的 Radeon 工作站显卡上跑 Qwen4-35B-A3B 并配合投机解码，裸机路径约 535 tok/s。最快的配置用 INT8 量化，与 BF16 相比 top-1 一致率约 96%。项目还很早期，没有正式发布，数字都是作者自测。

[原文](https://github.com/ROCm/plasm) · [详细 · Claude](detail-claude.md#b1) · [详细 · Codex](detail-codex.md#b9)

### vLLM 在 RDNA 3.5 显卡上让 4-bit 权重的 MoE 模型在 decode 时改走融合的 HIP kernel，解码快约五成到一倍多，精度没有可见变化 {#b2}

原来 prefill 和 decode 都用同一套 Triton kernel，现在只把 decode 换成融合的 HIP kernel，prefill 不动。收益是解码延迟：单请求快近五成，4 个请求同批时快一倍多，1 到 32 并发下的整体吞吐高两到四成。prefill 速度与原来持平，GSM8K 上的结果差异在误差范围内。

[原文](https://github.com/vllm-project/vllm/pull/65754) · [详细 · Codex](detail-codex.md#b1)

### SGLang 在 MI350X 上给确定性 MoE 推理加了一套大 batch 专用的 kernel 配置，首 token 延迟降约六分之一，输出仍逐位一致 {#b3}

确定性推理要求同一个请求无论和谁同批，结果都逐位相同。SGLang 在超过 64 个 token 时改用更大的 tile，小 batch 沿用原配置，两套配置对同一个 token 算出的结果逐位相同。单卡上 1K 输入的首 token 延迟降 15% 到 17%，吞吐最多高约一成；两个模型在 1 到 50 的不同 batch 下，输出都与单请求一致。目前只覆盖未量化的模型。

[原文](https://github.com/sgl-project/sglang/pull/46323) · [详细 · Codex](detail-codex.md#b4)

### AMD 称第六代 EPYC 在 agent 流程的 CPU 密集环节上，单路性能约为 Intel Xeon 的 2.7 倍 {#b4}

新一代 EPYC 每插槽最多 256 核。这个数字是把 agent 流程里靠 CPU 的五个阶段合在一起算的；AMD 另外用满载虚拟机跑了一组云原生服务，双路对双路的吞吐约为对方的 3.3 倍。需要注意对比的 Xeon 核数只有一半，而且全部是 AMD 自测。

[原文](https://www.amd.com/en/blogs/2026/the-workloads-behind-every-agent-6th-gen-amd-epyc-serve.html) · [详细 · Codex](detail-codex.md#b3)

### AMD 用 8 张 MI300X 微调机器人模型 π0.5，再用一张 Radeon 工作站显卡驱动机械臂叠积木 {#b5}

这是一套在 AMD 硬件上走通的模仿学习流程：遥操作采集 112 条示范，微调后在训练过的摆放方式下 7 次全部成功，把指令对调时 3 次成功 2 次，加入一块干扰积木后两次都失败。试验次数很少，只能说明流程可行。

[原文](https://rocm.blogs.amd.com/artificial-intelligence/vla-il-pi05/README.html) · [详细 · Claude](detail-claude.md#b4) · [详细 · Codex](detail-codex.md#b10)

## 业界要闻

### DeepSeek 开源 V4.1-Flash 的新版本，靠并行调用工具缩短 agent 任务的耗时 {#c1}

新版在输出长度相近的情况下，一次发出多个工具调用，减少来回次数和等待时间。终端任务基准 Terminal-Bench 上的得分从约 39 升到约 61，操作电脑的能力也更强。DeepSeek 自己的说法是整体可与大它数倍的开源模型相当，但仍落后于领先的闭源模型。权重以 MIT 许可公开，API 调用方式不变。

[原文](https://api-docs.deepseek.com/news/news261214/) · [详细 · Claude](detail-claude.md#c1) · [详细 · Codex](detail-codex.md#c1)

### OpenAI 的 Skydive 让 ChatGPT 看着实时画面操作 Mac，不再靠反复截图，同类任务的耗时从约 11 分钟降到约 2 分钟 {#c2}

Skydive 是 ChatGPT 的 Mac 客户端里的新功能：桌面的画面和声音持续流式传给模型，用户用语音或文字指挥，可以边看边纠正或叫停。在操作电脑的基准 OSWorld 上，准确率与原来的 computer use 大致相同，变化的是速度。首批向欧洲经济区、英国和瑞士以外的 Pro 用户，以及全球的 Business Premium 用户开放。

[原文](https://openai.com/index/meet-skydive/) · [详细 · Claude](detail-claude.md#c2) · [详细 · Codex](detail-codex.md#c2)

### Microsoft Research 让 Claude Opus 5.5 只改不到 0.4% 的权重就去掉了模型的拒答，而训练进模型的防御 Fool's Gold 在拒答被去掉后仍然起作用 {#c3}

研究人员只给 Opus 模型权重和观察激活、编辑权重的工具，不给梯度和训练循环。Opus 找出与拒答相关的少量权重并改掉，拒答率降到零，通用能力几乎不变。Fool's Gold 不依赖拒答：它训练模型对有害请求给出看似有用、实际带关键缺陷的回答。拒答被去掉之后，这些模型的有害回答大多仍然带缺陷。作者的结论是：只看拒答率，这是一次完全的越狱；看回答的内容，则不是。

[原文](https://www.microsoft.com/en-us/research/blog/small-model-edits-can-remove-ai-refusal-behavior-but-a-training-based-defense-persists/) · [详细 · Claude](detail-claude.md#c7) · [详细 · Codex](detail-codex.md#c7)

### Google 在 Gemini App 里向四个国家的所有用户推出 Agent，可以在后台跨邮件、日历和网页办事，还能替用户给商家打电话 {#c4}

用户在一条连续的对话里委托任务，例如跟进邮件、选购商品、打电话问库存或预约；锁屏后任务继续执行，并推送进度。后台的网页任务跑在硬件隔离的虚拟机里。首批覆盖美国、加拿大、澳大利亚和韩国，移动端、网页和桌面都能用。

[原文](https://gemini.google/overview/agent/) · [详细 · Claude](detail-claude.md#c3) · [详细 · Codex](detail-codex.md#c3)

### Politico 根据解封的法庭文件披露，Meta 计划买下并拆毁扫描多达 2000 万本纸质书来训练模型 {#c5}

这个内部代号 Project Vellum 的项目以理工科教材为重点，数据用于训练 Muse Spark 系列模型。内部材料引用了 Anthropic 一案的判决作依据：从盗版网站拿书不行，买来书、切掉书脊再扫描可以。2000 万本是内部计划里的数字，Meta 在法庭上确认的只是扫描过部分纸质书且未取得授权。作者和出版商已经起诉，审判定在 5 月。

[原文](https://www.yahoo.com/news/politics/articles/project-vellum-inside-meta-effort-100000838.html) · [详细 · Claude](detail-claude.md#c4)
