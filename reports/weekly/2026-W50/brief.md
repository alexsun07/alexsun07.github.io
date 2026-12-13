---
title: "AI News Feed · 周报 · 2026-W50"
period: weekly
kind: brief
date: 2026-12-14
window_start: 2026-12-07T07:00:00+08:00
window_end: 2026-12-14T07:00:00+08:00
writer: claude
model: "Claude Fable 5.2"
---

## 重点方向

### vLLM 和 NVIDIA 的 Dynamo 在 Rubin 机柜上服务 Kimi K3.1 Pro，同等交互速度下每卡吞吐约为上一代机柜的 8 倍 {#a1}

这个数字是硬件和整套软件一起换来的，拆不开。Kimi K3.1 Pro 是 Moonshot 的 2.78T 参数 MoE，负载是上下文常超过十万 token 的 agent 请求。软件上最值得记的有两点：prefill 和 decode 各用一套并行布局，并随并发高低切换；prefill 侧每张卡只常驻一片稠密权重，其余临用前从别的卡取，省下的显存留给 KV cache。负责路由的 Dynamo 还改按注意力计算量而不是 token 数分配请求，P99 TTFT 降了近一半。哪些改动已进 vLLM 主线，原文没有说明。

[原文](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) · [详细 · Claude](detail-claude.md#a1) · [详细 · Codex](detail-codex.md#a1)

### Anyscale 自托管 GLM-5.3 时把 KV cache 按 token 位置切到八张卡，单节点缓存容量接近原来的八倍 {#a2}

GLM-5.3 的注意力把 KV 压成各 head 共用的一份，TP 切不开，八张卡各存一份相同的拷贝，长会话互相挤出缓存。Anyscale 打开 vLLM 的 decode context parallel，每张卡只存每条序列的八分之一，解码时各卡算自己那段再合并。40 个长会话的测试里，中位 TTFT 从一两分钟降到几秒；这组对比同时调大了并行序列数，提升不全来自这一项。

[原文](https://anyscale.com/blog/migrating-claude-code-traffic) · [详细 · Claude](detail-claude.md#a2) · [详细 · Codex](detail-codex.md#a5)

### vLLM 让 Zyphra 的扩散语言模型 ZAYA 在一次前向里既验证旧草稿又起草新草稿 {#a3}

ZAYA 用同一套权重先以扩散方式一次起草一段 token，再以自回归方式校验，投机解码不需要另一个草稿模型。vLLM 的实现预先为每种可能的接受长度都算好下一批草稿，校验完直接取用，起草不再单独花一次前向，输出分布与自回归一致。单卡 GB300 上低并发吞吐约为自回归的 2.2 倍，并发越高收益越小。代码仍在合入中。

[原文](https://vllm.ai/blog/2026-12-10-zaya1.5-8b-diffusion) · [详细 · Claude](detail-claude.md#a9) · [详细 · Codex](detail-codex.md#a3)

### 阿里百炼把线上请求镜像到 CPU 上的全规模仿真集群，用真实流量挑选路由策略 {#a4}

最优的路由权重（偏重缓存命中还是负载均衡）随集群规模和模型变化，人工调不过来。百炼把网关请求复制给几个仿真集群，一个跑现行策略，用来检验仿真和生产是否吻合，其余跑候选策略。在一组短请求 prefill 集群上线后，平均 TTFT 降约一成，P90 降约四分之一。只评估过 prefill 集群，模型、引擎或硬件一变就要重新校准。

[原文](https://arxiv.org/abs/2612.14428) · [详细 · Claude](detail-claude.md#a8) · [详细 · Codex](detail-codex.md#a2)

### vLLM 和论文 Clasp 都让 RL 训练与 rollout 轮换时闲置的一方交出显存但保留地址，切回来不用重建 {#a5}

训练和 rollout 轮流用同一批 GPU 时，闲置的一方仍占着显存。vLLM 在休眠后给 worker 做 CUDA checkpoint，把残留状态搬到主机，单卡占用从约 16 GB 降到几 MiB，目前只支持单节点、不带 EP 的 TP。Clasp 针对通信库常驻的缓冲区，只释放物理页，保留虚拟地址和对端看到的 RDMA key，能回收九成五以上，长步骤的 RL 任务吞吐最高约为原来的 2.5 倍。

[原文](https://vllm.ai/blog/2026-12-07-sleep-whole-gpu) · [详细 · Claude](detail-claude.md#a3) · [详细 · Codex](detail-codex.md#a6)

### 论文 HiDraft 让只看滑动窗口的草稿模型按目标模型的注意力去读远处上下文，补回长上下文下的接受长度 {#a6}

草稿模型用滑动窗口是为了省显存和起草时间，代价是看不到远处，论文称 256K 上下文时接受长度最多掉四成多。HiDraft 利用目标模型验证时本来就算出的注意力分数，挑出少量远处的页给草稿模型下一轮读，其余页留在主机内存。不需要训练，输出不变，解码速度最高为纯滑动窗口的 2.6 倍。测试硬件摘要没有给出。

[原文](https://arxiv.org/abs/2612.14420) · [详细 · Claude](detail-claude.md#a6)

### kernel 库 FlashInfer 让低比特 KV 的注意力和 FP8 MoE 也能做到换 batch 后输出逐位相同 {#a7}

需求来自 RL：rollout 用低比特能放下更多 token，训练端要逐位复算 rollout 的概率。做法是先把低比特 KV 精确转成 BF16，再走固定的计算和累加顺序。代价在速度上：MoE 路径的小 batch decode 略慢于现有实现，大 batch prefill 反而快约六成，暂不支持 EP。

[原文](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.7) · [详细 · Claude](detail-claude.md#a5) · [详细 · Codex](detail-codex.md#a9)

### 论文 KVCC 用一套 DSL 描述 KV cache 优化，编译成插件后同时接入 vLLM 和 SGLang {#a8}

同一份方法描述不改引擎源码就能在两个引擎上跑。作者实现了 14 种方法，代码量是手写集成的几十分之一甚至更少，吞吐相当或更高；数字来自论文自己的插件实现。

[原文](https://arxiv.org/abs/2612.16243) · [详细 · Codex](detail-codex.md#a4)

### Meta 和 NVIDIA 用 TorchTitan 在一个 Rubin 机柜上把约 800B 参数 MoE 的每卡训练吞吐做到 GB300 初始基线的 4 倍 {#a9}

其中一半是先在 GB300 上靠软件优化拿到的。两次运行的专家路由条件不同，4 倍里混着硬件、软件和路由三种变化；条件对齐的 MoE 算子微基准里，Rubin 相对 GB300 约 1.8 倍。只测了短时稳态吞吐。

[原文](https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/) · [详细 · Claude](detail-claude.md#a4) · [详细 · Codex](detail-codex.md#a8)

## AMD 动态

### AMD 的 ReWiND 让草稿模型只读最近约四千个位置并平移位置编号，400 万 token 上下文下投机解码仍有约两倍加速 {#b1}

草稿模型读完整上下文太慢，只加窗口又会撞上位置编码表的上限。ReWiND 的依据是这类草稿模型以目标模型的隐状态为输入，远处信息已经在里面，所以只读最近一小段，并把位置编号整体平移以保持窗口内的相对距离。不改权重、不重训，目标模型仍按完整前缀验证。测试在八张 MI355X、batch 1 下进行；不加窗口时，400 万 token 处比不用投机解码还慢。

[原文](https://rocm.blogs.amd.com/artificial-intelligence/rewind-spec-dec/README.html) · [详细 · Claude](detail-claude.md#b4) · [详细 · Codex](detail-codex.md#b3)

### AMD 的 MOAT 项目用 coding agent 把一百多个 CUDA 项目移植到 ROCm，约三成的 PR 已被上游合入 {#b2}

完成标准是项目自己的测试在数据中心卡、消费级卡和 Windows 上都通过，向上游提交由人批准。最常见的错误是代码写死了 warp 宽度，过程中还顺带发现几十个上游潜在 bug。这些数字只说明能跑，不涉及性能。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html) · [详细 · Claude](detail-claude.md#b2) · [详细 · Codex](detail-codex.md#b2)

### AMD 把 GPU 业务、架构、芯片设计和系统工程并入新的 AI Group，Mark Papermaster 升任总裁兼 CTO {#b3}

AI Group 由 Vamsi Boppana 领导；各软件团队合并成中央软件工程部门，由 Anush Elangovan 负责。数据中心负责人 Forrest Norrod 明年 1 月交出运营，9 月退休。

[原文](https://ir.amd.com/news-events/press-releases/detail/1309/amd-announces-executive-appointments-and-leadership-transitions-to-support-next-phase-of-growth) · [详细 · Claude](detail-claude.md#b1) · [详细 · Codex](detail-codex.md#b1)

### AMD 让 4-bit KV cache 能和投机解码叠加使用，收益来自显存而不是计算 {#b4}

做法是把一轮里待验证的几个位置放进同一个 kernel，共读一次 4-bit KV。单卡 MI355X 的 agent 负载回放里，低并发时吞吐与 FP8 KV 持平；高并发时因为缓存能放下更多 token，吞吐高出几个百分点到五成多，token 间隔则变长约两成。每个并发档只跑了一次，精度原文未提。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/spec-decode-ultraquant/README.html) · [详细 · Claude](detail-claude.md#b5) · [详细 · Codex](detail-codex.md#b6)

### vLLM 把 DeepSeek-V4.1-Flash 的融合解码路径扩展到八卡 MI300X，低并发解码快一倍多，但 KV 空间减半 {#b5}

这条把一步解码合进单个 kernel 的路径，此前在 MI300X 上只支持四卡。收益是延迟：并发 1 时每步解码从约 12 ms 降到约 6 ms，并发升高后收益变小。代价是每卡多存约 36 GiB 权重副本，留给 KV cache 的空间降到一半左右。

[原文](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · [详细 · Claude](detail-claude.md#b3) · [详细 · Codex](detail-codex.md#b4)

### CausalFlow 为 AMD Instinct 写的 MoE kernel Petit MegaMoE 让源 GPU 经 xGMI 把激活直接推给专家所在的卡 {#b6}

它把专家并行的通信和计算放在一起设计：对端缓冲区映射成一段连续地址，按小块 token 同步，常驻的 GPU worker 接着做专家计算。八张 MI350X 上跑 DeepSeek V4 Pro，只公布了绝对耗时，没有和其他实现的对照。接入 vLLM 后，打开可中断的 CUDA Graph 让 128 并发下的 TPOT 降约 36%。

[原文](https://rocm.blogs.amd.com/ecosystems-and-partners/petit-megamoe/README.html) · [详细 · Claude](detail-claude.md#b8) · [详细 · Codex](detail-codex.md#b8)

### SGLang 复用一块 2 GiB 的缓冲区分批给历史位置打分，在 MI355X 上跑通 DeepSeek-V4.1-Flash 的百万 token 上下文 {#b7}

显存峰值来自 prefill 时稀疏注意力的索引器给全部历史位置打分，整块算出来每卡可达几十 GiB。SGLang 按 query 行切块，反复用同一块缓冲区，每行仍看完整上下文。收益是省显存，对 prefill 延迟的影响原文没有给出。

[原文](https://www.amd.com/en/blogs/2026/deepseek-v4-1-flash-1m-context-on-amd-instinct-mi355x-gpus.html) · [详细 · Claude](detail-claude.md#b3) · [详细 · Codex](detail-codex.md#b4)

### AMD 把训练中偶发的 NaN 追到 hipBLASLt 和 CK 两个 kernel 里各一处同步错误 {#b8}

前者有时在 LDS 读取完成前就用了寄存器里的旧值，后者复用 LDS 时较快的 wave 会覆盖别人还在读的数据。排查方法是先加大争用把故障放大，再切换代码路径、隔离 kernel，最后只改一条指令验证。修复已进新版 ROCm，但 PyTorch 自带一份 CK，要另行确认。

[原文](https://rocm.blogs.amd.com/artificial-intelligence/random-training-nan/README.html) · [详细 · Claude](detail-claude.md#b6) · [详细 · Codex](detail-codex.md#b10)

### AMD 把训练里节点内 AllGather 的数据搬运交给 GPU 的专用拷贝引擎，不再占用四分之一的计算单元 {#b9}

通信库 RCCL 原本用计算 kernel 搬数据，现在改走拷贝引擎，PyTorch 的 FSDP 已可启用。配套论文测得整体训练吞吐只提高百分之二到五，收益集中在计算与通信重叠的区段。同一周的训练框架论文 DModel 也用拷贝引擎加 RDMA 承担 FSDP 的 all-gather。

[原文](https://rocm.blogs.amd.com/software-tools-optimization/rccl-sdma-pytorch/README.html) · [详细 · Claude](detail-claude.md#b7) · [详细 · Codex](detail-codex.md#b7)

## 业界要闻

### Anthropic 把自动化 AI 研发的风险评级从“低”改为“不确定”，并把下一个前沿模型的预训练推迟到明年 1 月 {#c1}

主要理由是安全：公司认为现有防护挡不住资源最充足的攻击者窃取权重，同时模型已在个别情况下独立做出可直接用于生产的改进。预训练是否继续推迟，取决于权重安全和对齐工作的进展；新前沿模型用于能力研发前，还要试行等待 14 天。

[原文](https://www.anthropic.com/news/risk-report-updates) · [详细 · Claude](detail-claude.md#c2) · [详细 · Codex](detail-codex.md#c3)

### OpenAI 发布旗舰模型 GPT-6.3 Astra，终端编码测试上略超 Claude Fable 5.2，单任务成本约为后者的十分之一 {#c2}

价格与上一版相同。模型原生处理音频和视频；新增的持久模式让单个任务连续工作数小时乃至一天以上，在为定制 AI 硬件写 kernel 的内部测试上，得分从约六成升到约四分之三。数字均由 OpenAI 自己公布。

[原文](https://openai.com/index/introducing-gpt-6-3-astra) · [详细 · Claude](detail-claude.md#c1) · [详细 · Codex](detail-codex.md#c1)

### OpenAI 公开 12 篇由内部模型撰写的数学预印本，声称证明了 abc 猜想等难题，其中扩展黎曼猜想的形式化证明已通过独立检查 {#c3}

MIT 数学家 Andrew Sutherland 的检查只确认 Lean 代码证明了代码里写下的命题，这些命题与论文的主张是否一致还待审查。OpenAI 自己说只有约四成主要结果做了形式化，其余可能有问题。

[原文](https://github.com/openai/math/blob/main/preprints/The-abc-conjecture-December-11-2026/paper.pdf) · [详细 · Claude](detail-claude.md#c3) · [详细 · Codex](detail-codex.md#c2)

### 英国 AISI 测得 Moonshot 的开放权重模型 Kimi K3.1 Pro 在网络攻击靶场上与 Anthropic 的 Claude Mythos 5 相当 {#c4}

英国 AI 安全研究所的结论是，今年 6 月的闭源前沿能力现在已经公开可得：开源落后闭源的时间差没有缩小，但闭源前沿近来跳得快，同样的时间差意味着更强的能力流入开源。靶场没有主动防守，样本量也小。

[原文](https://www.aisi.gov.uk/blog/kimi-k3-1-pro-performs-comparably-to-claude-mythos-5-on-our-new-cyber-ranges) · [详细 · Claude](detail-claude.md#c5)

### NVIDIA 计划向区域云商只提供整机并全程保留所有权，以防芯片被转卖 {#c5}

黄仁勋在提交国会的证词里提出这一做法，起因是美国司法部的起诉书把新加坡云公司 Megaspeed 与向中国转运 GPU 服务器的案件联系起来。区域云商今后要经这一框架才能拿到 Rubin，并接受现场检查、披露最终用户。

[原文](https://www.theverge.com/tech/1054033/jensen-huang-nvidia-house-intelligence-hearing) · [详细 · Claude](detail-claude.md#c7) · [详细 · Codex](detail-codex.md#c4)

### Anthropic 禁止用 Claude 研究破解主流密码体系的新方法，密码学研究者随后联名要求开放模型 {#c6}

禁令对所有客户生效，包括通过安全验证的客户；给应用加密、修加密实现的 bug 仍然允许。研究者的公开信要求 Anthropic 和 OpenAI 在有限的防滥用措施下向学界开放最强的模型，理由是找弱点本来就是设计安全密码系统的一部分。

[原文](https://claude.com/changelog/cyber-safeguards-cryptanalysis) · [详细 · Claude](detail-claude.md#c4) · [详细 · Codex](detail-codex.md#c6)

### NVIDIA 季报披露为算力建设方提供的担保最多要承担 1180 亿美元，并警告合作的云厂商融资出现延迟 {#c7}

同一周，英国 GPU 云厂商 Nscale 因融资没到位，暂停了一个原计划部分供给 Anthropic 的园区，对 Ray 开发商 Anyscale 的收购也告终止。几件事都指向算力建设的融资压力。

[原文](https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000101/nvda-20261025.htm) · [详细 · Claude](detail-claude.md#c8)

### 微软总裁 Brad Smith 呼吁美国立法让政府有权叫停危险的前沿模型发布，加州州长随后签署行政令为紧急停机做准备 {#c8}

微软的建议还包括禁止没有有效人类监督的自主递归自我改进，开放权重等非前沿模型豁免。加州的行政令要求州机构为审议中的前沿 AI 立法准备实施能力，紧急停机权本身仍是立法建议。

[原文](https://blogs.microsoft.com/blog/2026/12/08/ai-safety-cant-wait/) · [详细 · Claude](detail-claude.md#c6)

### 《华尔街日报》称 OpenAI 11 月大部分营收目标没有完成，企业产品销售比目标低约四成 {#c9}

报道称增长比夏秋明显放缓，部分大客户支出大幅下降，OpenAI 寄望新模型扭转局面。数字未经 OpenAI 确认。

[原文](https://www.wsj.com/tech/ai/openai-financials-show-just-how-much-it-has-riding-on-new-model-launches-e6b6ac98) · [详细 · Claude](detail-claude.md#c10)
