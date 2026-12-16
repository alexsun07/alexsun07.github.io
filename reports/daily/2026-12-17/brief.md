---
title: "AI News Feed · 2026-12-17"
period: daily
kind: brief
date: 2026-12-17
window_start: 2026-12-16T06:00:00+08:00
window_end: 2026-12-17T06:00:00+08:00
writer: claude
model: "Claude Fable 5.2"
---

## 重点方向

### TikTok 在没有 NVLink 的多卡主机上把前缀 KV 放进共享主机内存，哪张卡都能复用，全命中时延迟降到约三分之一 {#a1}

TikTok 用基于 vLLM 的推荐引擎 vLLM-GR 在线服务电商召回模型，每个请求带几千 token 的用户历史。同一用户的下一个请求可能落到另一张卡，所以完整的前缀 KV 放在各卡进程共同映射的主机内存里，命中后在 prefill 过程中逐层异步搬回 GPU。收益是不用重算前缀，比直接命中显存只慢几毫秒。线上连同结果缓存，估计五到八成的输入 token 不用 prefill。

[原文](https://vllm.ai/blog/2026-12-16-vllm-gr-onetrans-production-serving) · [详细 · Claude](detail-claude.md#a1) · [详细 · Codex](detail-codex.md#a1)

### 论文 CoKV 让各个数据并行 rank 共享一份前缀目录、每个 KV 页只由一个 rank 保管，prefill 吞吐最高提高近四成 {#a2}

它把“查前缀”和“KV 页放在哪”分开：每个 rank 都能查到全部前缀，每页由一个 rank 负责存取，再经 NVLink 这类 GPU 互连发给实际做计算的 rank。这样共享前缀只存一份，多张卡的 PCIe 带宽可以合用，调度也不必迁就缓存位置。八张 B200 上用真实 coding agent 请求测试，对比 SGLang 和模拟的 LMCache，P95 TTFT 最多降到五分之一；额外开销未提及。

[原文](https://arxiv.org/abs/2612.23532) · [详细 · Codex](detail-codex.md#a3)

### PyTorch 在编译期记下 CUDA Graph 里每个 kernel 来自哪一层，profile 时能按层归因且没有运行时开销 {#a3}

推理引擎通常开着 CUDA Graphs 和 torch.compile 运行，graph 回放展开成一串 kernel，算子又被融合改名，trace 里看不出哪个 kernel 属于哪一层。新功能在编译和捕获 graph 时，以新版 CUDA 给每个 graph 节点分配的持久 ID 为键存下层名，profile 结束后按同一个 ID 对回去。SGLang、vLLM 等正在集成。

[原文](https://pytorch.org/blog/performant-profiling-mapping-cuda-graph-kernels-to-fully-qualified-pytorch-layer-names/) · [详细 · Claude](detail-claude.md#a2) · [详细 · Codex](detail-codex.md#a2)

### Huawei 和 vLLM 团队让 NVIDIA GPU 上的采样和自家 NPU 上的 RL 训练算出逐位相同的 log-prob，吞吐代价没有公布 {#a4}

场景是 RL 训练：用 GPU 上的 vLLM 生成样本，用 Atlas 950 NPU 做训练，两边要对每个采样 token 算出同样的概率。做法是把矩阵乘拆成三片 INT8，做精确的整数乘法后按固定顺序拼回浮点；其他函数不调厂商库，运算顺序也固定。两步训练的三千多个 token 全部一致。但这样算出的 log-prob 与原生 vLLM 不同，反向传播没走这套算子，也只验证了两步 LoRA 训练。

[原文](https://vllm.ai/blog/2026-12-15-zero-mismatch-gpu-atlas950-deepseek-v41) · [详细 · Claude](detail-claude.md#a10)

### Hugging Face 重写 tokenizers，单线程编码比旧版最多快约 50 倍，但 transformers 暂时还用不上 {#a5}

1.0 版用 SIMD 预分词换掉正则引擎，词表查找改用完美哈希，BPE 合并前加了缓存。与旧版比对，99.99% 的编码结果相同，差异集中在 BERT 类 tokenizer 的少见文字上。它还没有训练接口，也缺几项旧功能，所以 transformers 仍依赖旧版。

[原文](https://huggingface.co/blog/tokenizers-v1-release) · [详细 · Claude](detail-claude.md#a9) · [详细 · Codex](detail-codex.md#a5)

## AMD 动态

### AMD 和 Inferact 在 MI355X 上把 Kimi K3.1 Pro 的 prefill 和 decode 拆到不同节点，每美元 token 比单节点多两成到近五成 {#b1}

Kimi K3.1 Pro 是 2.8T 参数的 MoE 模型。在 vLLM 里拆开后，两侧各用各的并行方式：prefill 节点按序列切分 KV 并开专家并行，decode 节点的 MoE 保持 TP，因为小 batch 下专家并行的通信得不偿失。比较在同样的每用户速度下进行，负载是多轮 agent 请求。成本按设定的 GPU 租价算，投机解码的接受率是校准过的合成曲线；最低延迟一档的首 token 要等近半分钟。

[原文](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · [详细 · Claude](detail-claude.md#b1) · [详细 · Codex](detail-codex.md#b1)

### SGLang 发现 MI355X 上的 FP8 MoE kernel 在 prefill chunk 很大时会把部分输出写成零，DeepSeek V4 Pro 准确率掉到四成 {#b2}

出问题的是专家并行的 FP8 配置：AMD 算子库 AITER 的两阶段 FP8 MoE kernel 在大量 padding 之后会把一部分有效输出写成零，GSM8K 准确率只有约四成，开着 MTP 时不到两成。SGLang 把 prefill chunk 缩到原来的四分之一，准确率回到约 96%。这只是绕开，kernel 本身的缺陷还在查；对吞吐的影响没有测。

[原文](https://github.com/sgl-project/sglang/pull/58733) · [详细 · Codex](detail-codex.md#b5)

### AMD 给 Kimi K3.1 Pro 的 prefill 单开专家并行反而慢约一成，在每张卡上复制共享专家权重后才变快，代价是每卡多占约 20 GiB 显存 {#b3}

这是 [AMD 单 kernel 专家并行 MoE](../2026-12-16/brief.md#b2) 用到实际部署里的后续。只让路由专家走专家并行时，共享专家和一组 latent 投影权重仍按 TP 切分，每个 MoE 层前后都多一轮集合通信。把这两组较小的权重在每张卡上各放一份，prefill 耗时比原先少约一成；路由专家再换成 4-bit 权重和激活的大 batch kernel，共少约 15%。精度影响未单独给出。

[原文](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · [详细 · Claude](detail-claude.md#b4) · [详细 · Codex](detail-codex.md#b4)

### AMD 把各节点的主机内存连成跨节点的 KV 池，高并发下 Kimi K3.1 Pro 六成多的 prefill token 从主机内存取回 {#b4}

同一套部署里，多轮 agent 请求的绝大部分 prefill token 都能命中缓存，但并发一高显存就放不下：最高并发时显存命中只占约三分之一，其余靠每节点约 1.8 TB 的主机内存补上。配套的调度让要新算的 token 少的请求先做，命中主机缓存的请求首 token 延迟降约四分之一。主机内存的成本没有算进每美元 token。

[原文](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · [详细 · Claude](detail-claude.md#b3) · [详细 · Codex](detail-codex.md#b2)

### SGLang 在 MI355X 上把 MoE 模型 Ergo 的专家输出归一化和加权求和并进一个 kernel，这一步快约八倍，端到端吞吐高约 7% {#b5}

原先每个路由专家的输出要先写回显存，再读出来做 RMSNorm 和 top-k 加权求和，8K token 时每层 MoE 这一来一回约 2 GiB 流量；融合后省的就是这部分显存读写。端到端数字来自八卡、32 并发、开着投机解码的随机输入测试，精度未提及。

[原文](https://github.com/sgl-project/sglang/pull/58696) · [详细 · Codex](detail-codex.md#b7)

## 业界要闻

### 美国四个州援引现有法律起诉多家中美前沿 AI 公司，要求在安全得到独立验证前停止训练和发布高风险模型 {#c1}

四州总检察长组成两党联盟在联邦法院起诉，被告包括 OpenAI、Anthropic、Google、Meta 和 DeepSeek 等中国公司。他们没有等新的 AI 立法，而是用“异常危险活动”、过失、公共妨害等已有法律依据，主张风险严重到不必等损害发生。诉求还包括让法院批准的评估人员进驻公司、公开安全事故、至少一成算力用于安全研究。Anthropic 回应称认同独立评估，但不同意诉讼中的主张。

[原文](https://techcrunch.com/2026/12/16/state-ags-say-they-dont-need-new-laws-to-rein-in-frontier-ai/) · [详细 · Claude](detail-claude.md#c1)

### Google 发布网络安全模型 Gemini Titanium，只向审核过的关键基础设施运营方、盟国政府和授权红队开放 {#c2}

它覆盖找漏洞、写利用、渗透测试、打补丁和恶意软件逆向等环节。Google 称五位早期测试者两天内发现了一百多个 0-day，在 Chrome 里找到的已验证漏洞是竞品模型的 5 倍。模型不公开提供，要通过一个新设的更严格的审核档位申请，其中针对网络滥用的限制可以为授权测试调整。

[原文](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-titanium-frontier-cyber-defense/) · [详细 · Claude](detail-claude.md#c2) · [详细 · Codex](detail-codex.md#c2)

### 中方通报称特朗普向习近平表示美国愿意向中国出口更多芯片，美方没有确认 {#c3}

说法来自中国外交部对两人在 G20 峰会后会面的通报，没有说明是扩大已获批芯片的销售，还是放宽对先进 AI 芯片的限制；白宫没有公布自己的会谈纪要。消息出来后 Nvidia、AMD 等芯片股上涨。此前 [Nvidia 暂停向中国发运多款合规芯片](../2026-12-16/brief.md#c1)，一批两党参议员也刚敦促商务部撤销或暂停相关出口许可。

[原文](https://www.forbes.com/sites/siladityaray/2026/12/16/trump-told-xi-he-was-willing-to-export-more-chips-to-china-beijing-says/) · [详细 · Claude](detail-claude.md#c4)

### Google 发布自家第一个全双工语音模型 Gemini Live Duplex 1，说话的同时还能继续听和看 {#c4}

它把输入音频、实时视频和自己的语音输出并成一条连续的流，所以用户随口附和时不会停下，用户说话时会给出“嗯”这样的回应，双方都能打断对方，说话时还能根据摄像头或屏幕上的变化调整回答。目前主要针对英语优化，已可通过 API 接入，延迟数字没有公布。

[原文](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-live-duplex-1/) · [详细 · Claude](detail-claude.md#c5) · [详细 · Codex](detail-codex.md#c1)
