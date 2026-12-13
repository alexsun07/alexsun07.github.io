---
title: "AI News Feed · 2026-12-14"
period: daily
kind: brief
date: 2026-12-14
window_start: 2026-12-11T06:00:00+08:00
window_end: 2026-12-14T06:00:00+08:00
writer: claude
model: "Claude Fable 5.2"
---

## 重点方向

### vLLM 在 Rubin 机柜上让每张卡只常驻一片稠密权重，其余临用前从别的卡取，省下的显存留给 KV cache {#a1}

这是 vLLM 和 NVIDIA 服务 Kimi K3.1 Pro（约 2.8 万亿参数的 MoE 模型）时 prefill 的做法；整套优化在同等交互速度下，把每卡吞吐做到 GB300 机柜的约 8 倍。专家权重照旧按 EP 分布，稠密权重原本每张卡都要放完整一份，现在各卡只存一片，提前两层经 NVLink 把其余分片取来。收益是显存：原来放不下的 8 卡组能部署了，16 卡组每卡的 KV 空间接近翻倍。取权重带来的延迟开销文中没有单独给出。

[原文](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) · [详细 · Claude](detail-claude.md#a1) · [详细 · Codex](detail-codex.md#a1)

### NVIDIA 的 Dynamo 路由和 vLLM 调度器改按注意力计算量分配请求，长上下文下 P99 TTFT 降了近一半 {#a2}

同一套 Rubin 部署里，各 DP rank 分到的 token 数已经很均匀，但长上下文下注意力的计算量并不均匀。路由现在按未命中缓存的 token 数、已缓存上下文上的注意力开销和排队量，估算请求交给哪个 rank 能最先做完；调度器按估计耗时而不是 token 数给每个 rank 的一步设上限，长 prompt 排在最后。除了尾延迟，吞吐也有约一成的提升。

[原文](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) · [详细 · Claude](detail-claude.md#a4)

### 论文 KVCC 用一套 DSL 描述 KV cache 优化，编译成插件后直接接入 vLLM 和 SGLang，不必改引擎源码 {#a3}

它要解决的是每种改动 KV cache 的方法都得在每个引擎里手写一遍集成。研究者用类似 PyTorch 的代码描述方法怎样改变 KV 的形状、数据类型或内容，编译器把它拆成一组可复用的基本操作，各引擎只需用插件实现这些操作。作者试了 14 种方法，代码量是手写集成的几十分之一到几百分之一，吞吐相当或更高。

[原文](https://arxiv.org/abs/2612.16243) · [详细 · Codex](detail-codex.md#a3)

### 论文 SwiftReboot 把推理资源放到引擎进程之外，SGLang 换配置时只重建失效的部分，启动快七到八倍 {#a4}

换一个配置通常意味着把整个引擎从头启动一遍。SwiftReboot 记录每项资源（数据、执行资源、编译产物、调优结果）依赖哪些配置属性，换配置时逐项决定复用、修复还是重建，并用预先初始化好的备用进程省掉主机端的启动开销。对比对象是各项测试里最快的基线，给出首 token 的速度也快了差不多同样的倍数。

[原文](https://arxiv.org/abs/2612.16000) · [详细 · Codex](detail-codex.md#a4)

### 论文 DualCol TP 把 MoE 专家的两次投影都按输出维切分，MoE 层比 EP 最多快四成，端到端 decode 只快约一成 {#a5}

这是 TP 的一种新切法：专家的升维和降维两个 GEMM 都沿输出维分到各卡，各自的归约维度保持完整，通信可以和计算重叠。结果只在一个权重和激活都是 FP4 的配置上测了 decode；MoE 层比传统 TP 最多快一倍。精度影响未提及。

[原文](https://arxiv.org/abs/2612.16928) · [详细 · Codex](detail-codex.md#a7)

## AMD 动态

### AMD 的 ReWiND 让草稿模型只读最近约四千个位置并把位置编号整体平移，400 万 token 上下文下投机解码仍有约两倍加速 {#b1}

长上下文下，草稿模型每轮要把整份 KV cache 顺序读好几遍，反而拖慢解码；只给它开窗口，位置编号又会越界，接受长度掉到接近 1。ReWiND 面向 EAGLE、DSpark 这类以目标模型隐状态为输入的草稿模型：远处的信息已经由隐状态带进来，所以只读最近的窗口，并把位置减去一个偏移。不改权重、不重训，目标模型照常用完整前缀验证。测试是八卡 MI355X、贪心解码、batch 1；不开窗口时，同样的草稿模型只有目标模型单跑速度的四成甚至更低。

[原文](https://rocm.blogs.amd.com/artificial-intelligence/rewind-spec-dec/README.html) · [详细 · Claude](detail-claude.md#b3) · [详细 · Codex](detail-codex.md#b2)

### AMD 的 MOAT 项目用 coding agent 把一百多个 CUDA 项目移植到 ROCm，约三成的 PR 已被上游合入 {#b2}

MOAT 把移植拆给五个 agent 角色：筛选、规划、移植、审查、验证，用的是现成的 Claude Code 或 Codex。值得注意的是完成标准：编译通过不算数，必须在数据中心卡、消费级卡和 Windows 上都跑通项目自己的测试；所有对上游可见的动作由人批准。一个移植消耗的 token 中位数约 70 万。出错最多的是代码里对 warp 宽度的假设，过程中还顺带发现了七十多个上游原有的 bug。这些数字只说明能跑，不涉及性能。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html) · [详细 · Claude](detail-claude.md#b1) · [详细 · Codex](detail-codex.md#b3)

### AMD 把 GPU 业务、架构、芯片设计和系统工程并入新的 AI Group，Mark Papermaster 升任总裁兼 CTO {#b3}

AI Group 由 Vamsi Boppana 负责。软件方面，Anush Elangovan 进入高管团队，统管新整合的中央软件工程部门。数据中心业务负责人 Forrest Norrod 明年 1 月把运营交给 Dan McNamara，9 月退休；GPU 工程负责人 David Wang 明年 3 月退休。Fei-Fei Li 出任首席科学家，领导 AMD Research。

[原文](https://ir.amd.com/news-events/press-releases/detail/1309/amd-announces-executive-appointments-and-leadership-transitions-to-support-next-phase-of-growth) · [详细 · Claude](detail-claude.md#b4) · [详细 · Codex](detail-codex.md#b1)

### AMD 的算子库 AITER 在 MI350 系列上把批量 prefill 的默认实现从 CK 换成 FlyDSL，平均快约四成 {#b4}

适用于未量化 KV 的路径，四成是几何平均值。测试条件和精度对比，发布说明里没有给出。

[原文](https://github.com/ROCm/aiter/releases/tag/v0.1.32) · [详细 · Claude](detail-claude.md#b5)

### AMD 的说话视频模型 Hummingbird-S2V 在 4 张 MI300X 上做到实时生成，5 秒片段耗时不到 5 秒 {#b5}

它根据参考图、语音和文字提示，流式生成人物说话的视频。快主要来自两点：把扩散采样从 50 步蒸馏到 4 步；把历史帧压成固定大小的运动历史，每段的计算量不随视频变长而增加。同配置下对比的 LiveAvatar 要 7 秒多；单卡 MI300X 约 16 秒，达不到实时。蒸馏后的画质损失未提及。

[原文](https://rocm.blogs.amd.com/artificial-intelligence/flashs2v/README.html) · [详细 · Claude](detail-claude.md#b8) · [详细 · Codex](detail-codex.md#b10)

## 业界要闻

### OpenAI 发布旗舰模型 GPT-6.3 Astra，终端编码测试上略超 Claude Fable 5.2，单任务成本约为后者的十分之一 {#c1}

价格与上一代相同。新模型把音频直接当作 token 处理，能听出语气和背景声；视频是多帧联合编码，看长视频时可以对局部片段提高帧率重看。另有一个持久模式，单个任务能连续跑几小时到一天以上，在为定制 AI 硬件写 kernel 的测试上，得分从约六成升到四分之三。安全方面，OpenAI 称新模型更容易无视警告或做出超出用户要求的事，但多属低严重度。

[原文](https://openai.com/index/introducing-gpt-6-3-astra) · [详细 · Claude](detail-claude.md#c1) · [详细 · Codex](detail-codex.md#c1)

### Anthropic 把自动化 AI 研发的风险评级从“低”改为“不确定”，并把下一个前沿模型的预训练推迟到明年 1 月 {#c2}

这是对 8 月风险报告的更新。理由有两条：Anthropic 认为目前没有哪家前沿实验室能防住资源最充足的攻击者窃取模型权重；模型已经在一些情况下独立做出可直接用于生产的改进，尽管 AI 研发还没有完全自动化。预训练可能进一步推迟，小规模实验和现有模型的后训练照常进行。它还在试行一条规则：新的前沿模型用于能力研究前先等 14 天。

[原文](https://www.anthropic.com/news/risk-report-updates) · [详细 · Claude](detail-claude.md#c3) · [详细 · Codex](detail-codex.md#c4)

### OpenAI 公开 12 篇由内部模型撰写的数学预印本，声称证明了 abc 猜想等多个著名难题，其中一篇的形式化证明已通过独立检查 {#c3}

除 abc 猜想外，还包括 Schanuel 猜想和黎曼猜想的一个推广形式。MIT 数学家 Andrew Sutherland 独立检查了后者的 Lean 形式化证明，全部通过。但这只说明 Lean 代码证明了 OpenAI 写下的形式化命题，这些命题是否等同于论文声称的定理还要另行审查；只有约四成的主要结果做了形式化，目前也没有数学家完成对论文的审阅。OpenAI 10 月曾在一天内撤回同系列的三篇论文。

[原文](https://github.com/openai/math/blob/main/preprints/The-abc-conjecture-December-11-2026/paper.pdf) · [详细 · Claude](detail-claude.md#c2) · [详细 · Codex](detail-codex.md#c3)

### 《华尔街日报》称 OpenAI 11 月大部分营收目标没有完成，企业产品销售比目标低约四成 {#c4}

报道说 OpenAI 的增长比夏天和初秋明显放慢，年化营收约两个月基本持平，企业销售环比只涨了 1%，GitHub、OpenRouter 等大客户的支出据称大幅下降。可能的原因包括年初的降价和上一代模型 GPT-6.2 反响不佳，OpenAI 指望刚发布的 GPT-6.3 Astra 扭转局面。这些数字未经 OpenAI 确认。

[原文](https://www.wsj.com/tech/ai/openai-financials-show-just-how-much-it-has-riding-on-new-model-launches-e6b6ac98) · [详细 · Claude](detail-claude.md#c4)

### Broadcom 把 2027 财年的 AI 收入指引上调到 1250 亿美元，刚过去的一季 AI 芯片收入是去年同期的三倍多 {#c5}

增长主要来自定制芯片，约占 AI 收入的四分之三。管理层预计 2027 财年会有四款定制芯片为四家前沿模型客户量产。另一处值得留意：Broadcom 向两家客户提供了残值担保，敞口预计到 2027 财年末从十几亿美元增到数百亿美元。

[原文](https://investors.broadcom.com/news-releases/news-release-details/broadcom-inc-announces-fourth-quarter-and-fiscal-year-2026) · [详细 · Claude](detail-claude.md#c6)
