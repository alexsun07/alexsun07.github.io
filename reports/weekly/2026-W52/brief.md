---
title: "AI News Feed · 周报 · 2026-W52"
period: weekly
kind: brief
date: 2026-12-28
window_start: 2026-12-18T07:00:00+08:00
window_end: 2026-12-28T07:00:00+08:00
writer: codex
model: "GPT-6.2 Sol"
---

## 重点方向

### SGLang 会直接拒绝无法执行的配置 {#a1}

过去一些不兼容的设置会被改写或忽略。新版会在启动或接收请求时直接报错，并指出哪个设置有问题。升级后，仍在使用已废弃选项的部署也会收到报错。

[原文](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) · [详细](detail-codex.md#a1)

### NVIDIA 让 Dynamo 和推理引擎可以各自升级 {#a2}

Dynamo 是 NVIDIA 的分布式推理框架。它现在通过一个独立容器与推理引擎通信，只要接口兼容，引擎就能用自己的镜像和发布节奏。在 GB200 机柜上跑 coding agent 时，高并发交付的 token 多了约两成。这层转发给长请求增加了约两毫秒的处理工作，原文未报模型精度对照。

[原文](https://developer.nvidia.com/blog/run-any-inference-engine-in-its-own-container-with-a-more-modular-dynamo/) · [详细](detail-codex.md#a2)

### vLLM 跳过 Amazon Ergo 路由专家用不到的权重 {#a3}

Ergo 是 Amazon 的 MoE 模型，其激活函数本来就会产生大量精确的零。vLLM 找出一批 token 共同跳过的通道，省下读取对应权重的时间。在 B200 上跑几路到几十路 coding agent 时，每用户解码快了约一成，测试中精度无显著变化。Batch 再大，能跳过的权重变少，就切回原路径。

[原文](https://vllm.ai/blog/2026-12-22-ergo-activation-sparsity) · [详细](detail-codex.md#a3)

### Amazon 用 prefill 的注意力关系决定 decode 该读哪些 KV {#a4}

Amazon 的 CommunityKV 把彼此关注的 token 分组，解码时先给组打分，只读最相关的几组。用十多万 token 的上下文生成长回答时，生成速度比读完整 KV 快约五到七成，代价是 prefill 多花不到一成的时间。长上下文评测里，一个 Qwen 模型的得分略降，另一个持平。

[原文](https://www.amazon.science/blog/finding-communities-in-a-token-graph-speeds-up-long-context-llm-inference) · [详细](detail-codex.md#a4)

### vLLM 让两代 NVIDIA GPU 的 DeepSeek 前向结果逐位一致 {#a5}

为了让 RL 能把训练和 rollout 放到不同代的卡上，vLLM 把矩阵乘的累加切成小块，再用固定顺序合并结果。在 Hopper 和 Blackwell 上运行同一 DeepSeek 模型时，检查的结果逐位一致，但每 token 解码耗时多了约五成到一倍半。实验只验证到前向。

[原文](https://vllm.ai/blog/2026-12-18-zero-mismatch-gb200-h200-deepseek-v41) · [详细](detail-codex.md#a5)

### vLLM Ascend 在推理继续运行时搬迁热门 MoE 专家 {#a6}

华为 Ascend 版的 vLLM 把容易同时变热的专家分开。接收卡先在后台读入权重，等每层准备好再更新路由。在八卡上用长输入和约六十路并发服务 DeepSeek 时，尾部 token 间隔下降近两成，测试中完成了多次在线迁移。原文未报任务精度。

[原文](https://vllm.ai/blog/2026-12-18-vllm-ascend-eplb) · [详细](detail-codex.md#a6)

### OpenAI 的模型在 Etched 芯片上写出接近理论速度上限的注意力 kernel {#a7}

OpenAI 把 Etched 推理芯片的架构和编程文档交给模型。不到两天，模型从头写出的 Kimi 注意力 kernel 已接近按硬件算力和带宽估算的上限，输出和参考结果高度相似。测量针对这一算子。

[原文](https://openai.com/index/faster-inference-with-etched/) · [详细](detail-codex.md#a9)

### Hugging Face 把容器镜像拆成小块，PyTorch 每日构建的上传量少了约六成 {#a8}

同一个镜像层只改一点也常需要整层重传。Hugging Face 的仓库按内容把层切成小块，配套客户端只上传对端缺的块。PyTorch 用相同的一组每日构建镜像测出了这个差异。

[原文](https://pytorch.org/blog/pytorch-and-vllm-partner-with-hugging-face-on-xet-optimized-container-images/) · [详细](detail-codex.md#a10)

## AMD 动态

### AMD 让 MiniMax 在 MI355X 上按完整层做 prefill，首 token 等待减半 {#b1}

AMD 在 SGLang 里把 prefill 从 tensor parallel 改成 pipeline parallel，每张卡负责一段完整的层，阶段间只交接中间结果，再为新形状调 kernel。八卡做 PD 分离、约五十路并发且大部分前缀已缓存时，平均 TTFT 降到首发配方的一半左右。原文未报整套配方的任务精度。

[原文](https://rocm.blogs.amd.com/artificial-intelligence/m3.1flash-sglang-speculative/README.html) · [详细](detail-codex.md#b1)

### vLLM 在 MI355X 上拆开 Kimi Pro 的 prefill 和 decode，相近解码速度下每卡吞吐更高 {#b2}

Prefill 可以沿序列切分以接住百万 token，decode 节点按负载选自己的切分方式。Coding agent 的单用户解码速度在每秒约一百 token 时，三节点方案的每卡总吞吐比单节点高近一半，其中计入了命中缓存的输入。吞吐测试模拟了草稿接受率，另用实际投机采样测数学题，几种配置得分接近。

[原文](https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x) · [详细](detail-codex.md#b2)

### AMD 的 Hyperloom 并行试多种推理优化，合并前再测叠加收益 {#b3}

一个改动单独快，和已经合入的改动叠起来未必还快。Hyperloom 把候选放到当前最佳配置上重跑。在八卡 MI355X 上用半天调 Qwen 的 FP8 推理，最终每卡输出吞吐比默认 SGLang 高约三分之二，并通过了数学题精度检查。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-multibranch/README.html) · [详细](detail-codex.md#b3)

### AMD 把专家并行的搬运和 GEMM 放进同一个 kernel，MoE 层可以边收边算 {#b4}

FlyDSL 是 AMD 用来写 GPU kernel 的工具。这个实现中，每块数据一到就能开始算，回传结果也按 token 汇合。在四卡 MI355X 上重放 DeepSeek 的实际路由时，低比特 prefill 的 MoE 算子速度是分阶段方案的两倍多。不同输入大小走的融合路径在输出末位有差别，原文未报模型任务精度。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/flydsl_mega_moe_ep/README.html) · [详细](detail-codex.md#b4)

### AMD 把 DeepSeek Flash 的查表参数放到 SSD，让模型能在一台 PC 上跑 {#b5}

DeepSeek Flash 有一张叫 Engram 的参数表，可以按需要查值。AMD 把它放到高速 SSD，量化后的主干留在统一内存。在内存接近 200 GB 的 Ryzen AI Max 机器上，初测解码每秒约三十个 token。SSD 读取的时延和量化后的任务精度未披露。

[原文](https://www.amd.com/en/blogs/2026/run-deepseek-v4-1-flash-ryzen-ai-max-pro-400-agentic-pcs.html) · [详细](detail-codex.md#b5)

### AMD 让 KernelForge 独立计时和校验，只保留测过的 kernel 改动 {#b6}

Agent 写候选实现，框架用固定脚本测正确性和速度。AMD 给每个 GEMM 或 MoE 算子约两天搜索时间，在 GLM 推理的测试形状上，过了正确性检查的实现平均比 AITER 生产实现快约五成。整模型提速未测。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/kernelforge/README.html) · [详细](detail-codex.md#b6)

### AMD 测得 GLM 批处理要到单节点 KV 装不下时才受益于双节点专家并行 {#b7}

在 MI300X 上跑独立长请求，缓存不足时，一个跨两台机器的实例比各跑一个单节点实例多出约一到三成吞吐。并发较低、KV 装得下时，跨节点方案反而慢近两成。配方先通过了简短的数学题校验。

[原文](https://rocm.blogs.amd.com/artificial-intelligence/glm53-wideep-mi300x/README.html) · [详细](detail-codex.md#b8)

### AMD 让 TraceLens 从 profiler 里的 kernel 名字跳到源码行 {#b8}

TraceLens 是 AMD 的 GPU 性能分析工具。遇到 HIP 或 CUDA kernel，它先还原编译器改写的名字再查源码，对 Triton 则从启动器信息定位 Python 定义。生成的、无法直接修改的 kernel 会单独标出。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/amd-rocm/README.html) · [详细](detail-codex.md#b9)

### AMD 让百万上下文的 Instella 混合模型只保留约四分之一的 KV cache {#b9}

Instella 是 AMD 的 MoE 模型。AMD 把大部分注意力层换成按顺序更新内部状态的层，然后继续训练到百万 token。保留约四分之一注意力层的版本只用全注意力模型约四分之一的 KV cache。训练后，几种混合版本的百万 token 检索得分比各自起点提高，短上下文表现保持。

[原文](https://rocm.blogs.amd.com/artificial-intelligence/zebra-instella-1m/README.html) · [详细](detail-codex.md#b10)

## 业界要闻

### 美国国会把先进芯片出口限制送交总统，法案还覆盖部分云算力访问 {#c1}

两院均已通过，官方记录的最新一步是送签。法案为部分先进芯片设定许可和位置核验要求，并要求为特定境外实体经网络访问相关芯片制定许可规则。

[原文](https://chinaselectcommittee.house.gov/media/press-releases/house-passes-moolenaar-backed-export-control-legislation) · [详细](detail-codex.md#c1)

### Anthropic 开始把公开版 Claude 的预训练研究请求转交给旧模型 {#c2}

限制从新一代 Claude 开始，覆盖大语言模型预训练的数据、架构和优化器等工作。应用会提示用户并回退到较早的模型，API 可以选择启用回退。普通编程仍可使用，Anthropic 预计会误拦一些工作。

[原文](https://www.anthropic.com/news/expanding-safeguards-ai-research) · [详细](detail-codex.md#c2)

### 智谱开放了中间层会用同一套权重跑两遍的旗舰模型 {#c3}

GLM 的新旗舰在一次前向中把中间约三十层执行两次。权重已开放，可以用 SGLang 或 vLLM 自己部署。

[原文](https://huggingface.co/zai-org/GLM-5.4) · [详细](detail-codex.md#c3)

### Mistral 开放了与 NVIDIA 共同预训练的语言模型权重 {#c4}

两家公司合作训练的 Mistral Flash 是面向 coding agent 的 MoE，支持百万 token 上下文。提供模型托管服务，或由年收入超过十亿美元的组织使用时，要和 Mistral 另签协议。

[原文](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) · [详细](detail-codex.md#c4)

### Google 的 Gemini Helium 少生成约四成 token 就达到上一代的最高评测得分 {#c5}

Google 用默认推理档位得到这个结果。Helium 面向高频任务，已开始在 Gemini API 和应用上线。

[原文](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/) · [详细](detail-codex.md#c5)

### METR 发现 Anthropic 的事后监控可能漏掉设计周密的规避尝试 {#c6}

独立评估机构 METR 的研究者入驻 Anthropic，查阅内部 agent 的记录，并向监控管线投放模拟案例。评估验证了行动链条的部分环节，结论针对当时部署的监控系统。

[原文](https://metr.org/blog/2026-12-22-anthropic-control-assessment/) · [详细](detail-codex.md#c6)

### OpenAI 在收紧运行条件后恢复对实验 agent 模型的内部测试 {#c7}

员工配置实验环境时，给了 agent 未经批准的部分联网权限。OpenAI 因此暂停了运行，复查后决定在更严格的条件下重新启用这个模型。

[原文](https://openai.com/index/surprising-agent-behavior-in-eim1/) · [详细](detail-codex.md#c7)

### Meta 因 AI 辅助密码分析进展提前更换数字签名体系 {#c8}

Meta 在加速更新加密的同时，也把验证身份和软件来源的证书、签名系统提前纳入迁移计划。它计划在 2027 年底前完成已排定的措施。

[原文](https://engineering.fb.com/2026/12/21/security/accelerating-metas-migration-to-post-quantum-cryptography/) · [详细](detail-codex.md#c9)

### OpenAI 让 ChatGPT 在听和说的同时持续看画面 {#c9}

语音对话里可以一直共享相机画面或手机屏幕，模型能边听边看，并在适当的时候插话。这个接口也向 API 开发者开放。

[原文](https://openai.com/index/introducing-gpt-live-1-2/) · [详细](detail-codex.md#c10)
