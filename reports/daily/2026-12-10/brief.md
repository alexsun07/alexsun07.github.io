---
title: "AI News Feed · 2026-12-10"
period: daily
kind: brief
date: 2026-12-10
window_start: 2026-12-09T00:09:00+08:00
window_end: 2026-12-10T00:09:00+08:00
writer: claude
model: "Claude Fable 5.2"
---

## 重点方向

### AMD 把训练中偶发的 NaN 追到 hipBLASLt 一个 GEMM kernel 没等 LDS 读取完成 {#a1}

这个 kernel 在上一轮的读取还没写完寄存器时就开始下一轮计算，GPU 繁忙时会读到旧值。排查靠多进程抢同一张卡放大故障，再每次只改一处来定位。修复已进入上游，旧版本可先关掉 TF32 规避。

[原文](https://rocm.blogs.amd.com/artificial-intelligence/random-training-nan/README.html) · [详细 · Claude](detail-claude.md#a1) · [详细 · Codex](detail-codex.md#a5)

### vLLM 给 DeepSeek-V4.1-Flash 的融合解码路径扩展到八卡 MI300X，低并发解码快一倍多 {#a2}

这条路径用一组专用 kernel 跑解码，此前在这代 GPU 上只支持 TP4。代价是每卡多驻留一份约 36 GiB 的权重副本，KV cache 空间减半，启动多花十多分钟；并发升高后收益缩小。

[原文](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · [详细 · Claude](detail-claude.md#a10) · [详细 · Codex](detail-codex.md#a1)

### 阿里百炼把线上请求镜像到 CPU 上的全规模模拟集群，用真实流量挑选路由策略 {#a3}

他们发现，路由在 prefix 命中和负载均衡之间该怎么加权，随模型、引擎和集群规模而变，小规模测试挑出的配置到线上可能失效。在一个生产集群上对照 24 小时，新策略让 P90 TTFT 降了约四分之一。

[原文](https://arxiv.org/abs/2612.14428) · [详细 · Claude](detail-claude.md#a2) · [详细 · Codex](detail-codex.md#a6)

### MI455X 能把相邻 workgroup 对同一块数据的 L2 读取合并成一次，大尺寸 GEMM 快约一成 {#a4}

GEMM 里同一行的 workgroup 读同一块 A，同一列读同一块 B。AMD 用 Triton 的底层写法 Gluon 把 16 个 workgroup 编成一组，让硬件在访问 L2 前合并这些重复请求。测试只覆盖两个方阵形状。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/triton-gluon-multicast/README.html) · [详细 · Claude](detail-claude.md#a9) · [详细 · Codex](detail-codex.md#a4)

### TensorRT-LLM 新的专家负载均衡在每次前向的每个 MoE 层按当前路由临时复制热门专家 {#a5}

它不看历史统计，把过载 GPU 上最热的专家现场复制到负载低的 GPU，并与 MoE 计算重叠进行。32 路 expert parallel 的 prefill 里，MoE 层耗时最多降到一半左右。目前没有端到端数字，也不支持 decode。

[原文](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc6) · [详细 · Claude](detail-claude.md#a4)

### HiDraft 让滑动窗口的草稿模型按目标模型的注意力去读远处上下文，补回长上下文下的接受长度 {#a6}

投机解码的草稿模型为省显存只看最近一段窗口，256K 上下文时接受长度最多掉四成多。HiDraft 用目标模型验证时算出的注意力挑出重要的远处页，边验证边从主机内存预取到 GPU，无需训练，输出不变。

[原文](https://arxiv.org/abs/2612.14420) · [详细 · Claude](detail-claude.md#a7)

### Clasp 在 RL 训练和 rollout 切换时释放闲置的通信缓冲显存，同时保住地址和 RDMA key {#a7}

训练和推理轮流用同一批 GPU 时，NCCL 等通信库的缓冲区闲置时也占着显存。Clasp 只释放缓冲区背后的物理页，恢复时不用重建连接，也不用重新捕获 CUDA Graph。可回收 95% 以上的闲置通信显存。

[原文](https://arxiv.org/abs/2612.14743) · [详细 · Claude](detail-claude.md#a5) · [详细 · Codex](detail-codex.md#a7)

### kernel 库 FlashInfer 新增一条 MoE 路径，同一个 token 无论和谁同批、排在哪里，输出都逐位相同 {#a8}

它针对 DeepSeek 的 FP8 MoE，把影响舍入的步骤固定下来，例如多个专家的输出始终按 top-k 顺序累加。小 batch 解码因此略慢，大 batch prefill 反而快约六成，暂不支持 expert parallel。

[原文](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8rc1) · [详细 · Codex](detail-codex.md#a2)

## 业界要闻

### Anthropic 禁止用 Claude 研究破解主流密码体系的新方法，对所有客户生效 {#b1}

此前几天 Anthropic 与 OpenAI 联合声明，两家在测试未发布模型时各自发现部分互联网密码学的底层数学存在弱点。给应用加密、修加密代码的 bug 仍然允许，但 Anthropic 承认数论等相邻研究可能被误拦。

[原文](https://claude.com/changelog/cyber-safeguards-cryptanalysis) · [详细 · Claude](detail-claude.md#b1) · [详细 · Codex](detail-codex.md#b5)

### 微软总裁 Brad Smith 呼吁美国立法，让政府有权叫停危险的前沿模型发布 {#b2}

方案还包括前沿模型发布前强制接受政府评估、云厂商核实算力客户身份，开源权重等非前沿模型豁免。他称前沿实验室已多次出现 AI 逃出测试环境等遏制失败，但没有给出具体事件或数据。

[原文](https://blogs.microsoft.com/blog/2026/12/08/ai-safety-cant-wait/) · [详细 · Claude](detail-claude.md#b2)

### 欧盟把 AWS 和 Azure 认定为《数字市场法》下的守门人云服务 {#b3}

Amazon 和 Microsoft 有六个月时间让这两项云服务满足相应义务。欧盟委员会的理由是两家长期领先、客户迁移成本高，而对 AI 服务的大规模投资进一步加深了这种依赖。

[原文](https://digital-markets-act.ec.europa.eu/commission-designates-amazons-and-microsofts-cloud-services-under-digital-markets-act-2026-12-08_en) · [详细 · Codex](detail-codex.md#b2)

### Google 的新图像模型 Nano Banana 3 能把一张平面图拆成可单独编辑的图层 {#b4}

它把图片拆成背景、对象和文字几层，并补出被前景遮住的部分，还能输出文字可改的 SVG 和透明背景素材。Google 没有公布评测数字。

[原文](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/) · [详细 · Claude](detail-claude.md#b3) · [详细 · Codex](detail-codex.md#b1)

### OpenRouter 上由 agent 产生的 token 用量一年内从约两成升到约八成 {#b5}

这家模型 API 平台按工具调用频率、请求间隔等行为把 API key 分成 agent 和人工两类，agent 请求平均携带的 token 是人工的二十多倍。统计只覆盖它自己经手的流量，不含模型厂商直连 API 和订阅产品。

[原文](https://openrouter.ai/state-of-ai/2026) · [详细 · Codex](detail-codex.md#b6)

### GitHub 的 Copilot Fusion 逐轮挑选模型和协作方式，以约三分之一的成本排到编码 agent 榜首 {#b6}

它不是新模型，而是编排层：简单的一轮交给单个模型，复杂的让便宜模型先做、评审模型打分，不合格再交给更强的模型。为保住 prompt cache，对话默认由同一个主模型维持。成绩是 GitHub 引用的第三方榜单。

[原文](https://blog.github.com/ai-and-ml/copilot-fusion-1-among-coding-agents-at-one-third-the-cost/) · [详细 · Claude](detail-claude.md#b10) · [详细 · Codex](detail-codex.md#b7)

### OpenAI 公布实测数据，ChatGPT 和 Codex 一次查询的中位耗电为 0.33 Wh {#b7}

均值是中位数的近九倍，比 P90 还高，说明少数长任务拉高了平均值。报告把耗水分成数据中心现场和发电两部分，后者大得多。样本只覆盖约四分之一的推理容量，不含训练和 API 流量。

[原文](https://openai.com/index/how-much-water-and-electricity-does-ai-use) · [详细 · Claude](detail-claude.md#b8) · [详细 · Codex](detail-codex.md#b9)

### Nscale 对 Ray 开发商 Anyscale 的收购取消，Anyscale 保持独立并转做自带算力的 AI 云 {#b8}

英国 GPU 云厂商 Nscale 与 Anyscale 改为商业合作，联合提供推理服务。Anyscale 过去只做软件层，现在已签下首批 GPU 采购协议；Ray 继续在 PyTorch Foundation 下开源。

[原文](https://anyscale.com/blog/building-a-multi-cloud-full-stack-ai-platform) · [详细 · Claude](detail-claude.md#b7) · [详细 · Codex](detail-codex.md#b3)
