---
title: "AI News Feed · 2026-12-10 · 详细报告 · GPT-6.2 Sol"
period: daily
kind: detail
date: 2026-12-10
window_start: 2026-12-09T00:09:00+08:00
window_end: 2026-12-10T00:09:00+08:00
writer: codex
model: "GPT-6.2 Sol"
---

## 重点方向

### vLLM 把 DeepSeek-V4.1-Flash 的融合解码扩展到八卡 MI300X {#a1}

- 来源：[vLLM v0.35.0 发布说明](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · 发布时间 2026-12-08 · 版本发布
- 其他链接：[gfx942 TP8 实现与实验数据](https://github.com/vllm-project/vllm/pull/67540)

vLLM 现在可以在 MI300X 和 MI325X 上以 TP8 为 DeepSeek-V4.1-Flash 启用 `--monokernel`。此前 gfx942 的这条解码路径只支持 TP4。在八张 MI300X 的对照测试里，单并发的中位解码步耗时从 12.50 ms 降到 5.80 ms。

TP8 让每卡只处理 8 个 attention head，内核把它们填充到一个宽度为 16 的 head tile。每个 routed expert 在单卡上的中间维度也从 TP4 的 576 缩到 288，需要对应的 GEMM 路径。每步最多走 42 行，相当于 7 个请求各处理 5 个 DSpark 草稿 token 和 1 个目标 token。超过这个行数时，引擎走常规路径。

PR 用同一模型 checkpoint、2,048 个随机输入 token 和 256 个输出 token 做对照。并发为 4 时，中位步耗时从 16.73 ms 降到 9.81 ms。开启融合路径后，在最大上下文 100 万 token、显存利用率设为 0.9 的启动配置下，内核需要每卡多驻留 35.67 GiB 的权重副本，可分配给 KV cache 的空间从 69.52 GiB 降到 33.82 GiB。PR 的 CUDA Graph 捕获阶段也从 127 秒增至 795 秒，作者将额外时间归因于内核编译。

### FlashInfer 让 DeepSeek block-FP8 MoE 的输出逐位独立于 batch {#a2}

- 来源：[FlashInfer v0.7.8rc1 发布说明](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8rc1) · 发布时间 2026-12-09 · 版本发布
- 其他链接：[BatchInvariantFp8BlockConfig 的实现、数值约定与基准](https://github.com/flashinfer-ai/flashinfer/pull/10256)

FlashInfer 的统一 `MoELayer` 新增 DeepSeek block-FP8 的 batch-invariant 路径。同一个 token 单独运行、换一批邻居，或者在 batch 中换个位置，所得的 BF16 输出按这条路径的约定逐位相同。

MoE 的小 batch 和大 batch 往往使用不同的 GEMM，专家负载也会改变调度。新路径把会影响舍入的步骤固定下来。两层 GEMM 之间的激活重新量化遵循同一条运算链，无论它被融合进 GEMM1 的 epilogue 还是独立执行。多个专家的输出始终按该 token 的 top-k 槽位顺序以 FP32 累加。如此一来，autotuner 可以随 shape 换 tile 和调度，仍保持这套数值约定。实现适用于 SM100、SM103 和 SM107，当前接口会拒绝 expert-parallel 分片。

在 Rubin NVL4 的算子微基准中，按路由 logits 入口、启用 autotune，128 宽 block 的新路径在最多 16 个 token 的 decode 组里，几何平均速度为对应现有后端的 0.93 倍。在至少 4,096 个 token 的 prefill 组里，同口径为 1.62 倍。逐位保证针对新路径及其 CPU 数值模型，其他 FlashInfer MoE 后端的舍入结果可以不同。

### FlashInfer 在 Hopper 上融合了按 top-k 索引读取的 DSA 解码 {#a3}

- 来源：[FlashInfer v0.7.8rc1 发布说明](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8rc1) · 发布时间 2026-12-09 · 版本发布
- 其他链接：[SM90 sparse MLA 路径及最终修订说明](https://github.com/flashinfer-ai/flashinfer/pull/9575)

FlashInfer 加入面向 H100 和 H200 的 DSA sparse MLA 解码内核。上游 indexer 已经选好每个 query 要看的 token，内核按这些索引直接从 Page64 的 `fp8_ds_mla` cache 取数据，在内核内反量化并做 attention。

每个 KV token 含 512 个 FP8 非 RoPE 分量、4 个 FP32 scale 和 64 个 BF16 RoPE 分量。内核将固定长度为 2,048 的索引表切给多个并行块，各自维护 FP32 softmax 状态，再合并部分结果。因果约束由调用方在构造索引时处理。这条专用路径要求每个 query 有 8 个本地 head，整个调用有 1 至 64 行 query。超出专用路径适用条件时，自动模式可转到组合实现，显式选择专用后端则会报出拒绝原因。

PR 作者撤回了早期 H200 测试中约 1.8 倍的提速，因为该测试早于后续数值修复。最终修订相对于原有 H200 后端的性能，原文未说明。

### MI455X 让同一 Shader Engine 内的 GEMM workgroup 合并 L2 读取 {#a4}

- 来源：[AMD ROCm Blog 的 Gluon multicast 实践](https://rocm.blogs.amd.com/software-tools-optimization/triton-gluon-multicast/README.html) · 发布时间 2026-12-08 · 博客

AMD 用 Triton Gluon 改造 AITER 的 BF16 GEMM，让 MI455X 上相邻的 workgroup 共享一段输入传输。改动针对 L2 到 Shader Engine 之间重复发送的 tile，即使这些加载已经命中 L2，仍然有流量可省。

示例把 16 个 workgroup 排成 4×4 的 cluster。每个 workgroup 仍算一个 256×256 的输出 tile，沿 K 维每次前进 64。同一行的四个 workgroup 需要同一个 A tile，同一列的四个需要同一个 B tile。Gluon 布局把这种复用编码进 multicast mask，cluster barrier 让匹配的加载尽量同时发出。硬件可以在访问 L2 前合并请求，由 L2 向该 Shader Engine 发一份，再广播到各 workgroup 各自的 LDS。若每组请求都成功合并，每个 K 步的 L2 到 Shader Engine 输入流量可从 1 MiB 降到 256 KiB。

在 MI455X 上，对照单 workgroup 版本，三维均为 8,192 的 GEMM 从 2,583 升到 2,893 TFLOPS，增幅 12.0%。三维均为 16,384 时增幅为 8.2%。计数器显示 L2 命中次数减少约四分之三，miss 变化很小。收益取决于 tile 的复用程度和请求能否在同一 Shader Engine 内合并，其他 shape 的结果原文未说明。

### AMD 将间歇性训练 NaN 追到 hipBLASLt 的一条 LDS 等待指令 {#a5}

- 来源：[AMD ROCm Blog 的训练 NaN 排查记录](https://rocm.blogs.amd.com/artificial-intelligence/random-training-nan/README.html) · 发布时间 2026-12-09 · 博客

AMD 把一项需要运行数小时才偶发 NaN 的训练故障，缩成约一分钟可运行的 GEMM 复现。最终定位到 hipBLASLt 的一条 TF32 路径。一轮循环末尾发出的 LDS 读取，有时还没写完寄存器，下一轮已经用这些寄存器做 BF16 打包。

排查从保留竞态发生的条件入手。团队先让几个进程共用一张 GPU，提高故障出现的频率，再在同一训练输入上开关 TF32，确认异常随路径切换。接着从调用记录找出对应的预编译 GEMM，单独用同形状、同量级的随机张量验证。最后只改等待阈值做对照。原本的 `s_waitcnt lgkmcnt(2)` 允许仍有 LDS 读取在途，改成 `lgkmcnt(0)` 后，同一个 wave 会等待读取完成。

在五组匹配对照中，原内核 240 万次调用出现 33 次 NaN 或 Inf，修改过的内核 240 万次调用中观察到 0 次，对应单次故障率的 95% 上界为 1.3×10⁻⁶。该变更已进入上游 hipBLASLt，原文未量化更严格等待对吞吐的影响。

### 阿里百炼用线上影子流量验证每个集群的推理调度策略 {#a6}

- 来源：[ShadowSched 论文](https://arxiv.org/abs/2612.14428) · 发布时间 2026-12-09 · 论文
- 其他链接：[论文全文，第 4–6 节](https://arxiv.org/html/2612.14428v1)

ShadowSched 把生产网关收到的请求镜像到几个运行在 CPU 上的全规模模拟集群，用同一批实时流量比较现行路由和候选策略。百炼发现，模型、引擎或集群规模变化后，路由对 prefix 命中与负载均衡应给的权重也会变。按缩小规模的测试集群挑出的配置，到了真实负载下可能失效。

系统先在离线 trace 上搜索参数，只把得分最高的一小批候选送去线上影子验证。影子集群用 CPU 预测 GPU 执行时间，同时模拟网关如何给实例打分、实例如何组 batch、全局 KV cache 如何参与命中。一路影子集群使用现行策略，用来检查模拟的 TTFT 是否与真实生产一致，其他路才运行候选策略。模拟通过后，候选仍可用线上灰度检查。

在 Qwen-Plus short 的 prefill 集群上，系统离线搜索了 212 个配置。作者随后对四个规模相近的生产集群做了 24 小时对照，其中两个保留原配置，两个切换到候选配置。新策略将平均 TTFT 降低 13%，P90 降低 27%。部署证据来自百炼的 prefill 集群，其他服务栈仍需为各自的控制流和内核重新校准模拟器。

### Clasp 释放 RL 阶段之间闲置的通信显存并保留 RDMA 身份 {#a7}

- 来源：[Clasp 论文](https://arxiv.org/abs/2612.14743) · 发布时间 2026-12-09 · 论文
- 其他链接：[论文全文，通信池设计与端到端实验](https://arxiv.org/html/2612.14743v1)

在 rollout 和训练轮流使用同一组 GPU 的 RL 后训练中，闲置阶段的 NCCL 和 DeepEP 通信区也会常驻 HBM。Clasp 在阶段切换时腾出这些缓冲区占用的物理页，下次恢复通信时继续使用原来的 GPU 虚拟地址和对端看到的访问身份。

GPUDirect RDMA 注册会固定 GPU 物理页，重新注册还可能让对端缓存的访问 key 失效。Clasp 为通信组保留地址区间，暂停时解绑物理页和网卡注册。对于 DeepEP 这样的单边通信，它让对端持有一个间接 key，暂停时阻止访问，恢复时在本地把同一个 key 指向新注册的物理页。它还把相邻缓冲区合成大块来分配和注册，减少阶段切换中的重复调用。

论文在 4 节点、32 张 H20、ConnectX-7 网卡的集群上测试，回收了超过 95% 的闲置通信 HBM。Qwen3.5-122B 的多轮 BFCL-v3 GRPO 任务中，按训练 token 除以总步耗时计，吞吐是通信显存常驻基线的 2.49 倍。该任务的每步时间长，完全拆掉并重建通信栈的基线也接近这一吞吐。阶段更短时，Clasp 保留现有通信组和 CUDA Graph 的价值更大。

### StateCake 让并行采样和 beam search 按需复制循环状态 {#a8}

- 来源：[StateCake 论文](https://arxiv.org/abs/2612.14411) · 发布时间 2026-12-09 · 论文
- 其他链接：[论文全文，版本树与实验](https://arxiv.org/html/2612.14411v1)

StateCake 让带固定大小循环状态的模型，在共享同一个前缀后生成多个分支时，只为各分支实际改变的状态付出存储成本。普通 attention 的 KV cache 在生成时追加新块，而循环层会原地改写已有状态。如果分支共用同一块可写缓冲区，一个分支的输出就会改变其他分支看到的状态。

运行时在 GPU 上维护一棵带引用计数的版本树。Sparse Delta Memory 每步只改少量行，分支先读祖先的行，在首次写入时才复制，并通过页表或只存修改项的哈希表定位。Gated DeltaNet 一类稠密更新层会改写整张状态矩阵，StateCake 改为记录每步更新，需要时从 checkpoint 重放。多条分支共享一段长日志时，运行时可把这段折叠为一个供它们复用的 checkpoint。

在 6 层 Sparse Delta Memory 的长上下文检索轨迹上做 beam search 时，记录改动的哈希表让峰值分支状态显存最低约为全量复制的 1/152，并保持逐位一致。稠密模型仍要付出重放或折叠开销。论文的 Gated DeltaNet 并行采样实验里，如果分支之间没有共同生成的 token，全量复制仍是最快方案。

### Allotrope 让不同精度的 KV cache 共用一个存储池和 attention 后端 {#a9}

- 来源：[Allotrope 论文](https://arxiv.org/abs/2612.14202) · 发布时间 2026-12-09 · 论文
- 其他链接：[论文全文，混合格式 attention 与 SLO 对照](https://arxiv.org/html/2612.14202v1)

Allotrope 把混合精度 KV cache 的选位逻辑从存储和 attention 内核中抽出来。在 vLLM 和 SGLang 的原型里，策略只需指定哪些 token、层、head 或 head 内分量保留高精度，后端负责把不同格式混在同一个推理请求中执行。

存储池按固定大小的 slab 分配，每个 slab 当前只放一种格式的页，清空后可改给另一种格式使用。虚拟页表保持引擎所见的逻辑块编号稳定。计算时按格式分组，分别求 attention，再用各组的 log-sum-exp 合并。对 INT2、INT4 等现有原生内核不直接支持的格式，少量 query 走寄存器内反量化的融合解码。query 增多后则分批还原，再调用原生内核摊薄还原成本。

在 4 张 H100 上用 TP4 服务 Llama-3.3-70B，按论文设定的 TTFT 和 TPOT 门槛，要求 90% 的请求同时达标时，表现最好的 Allotrope 策略能承受的会话到达率是 vLLM-FP8 的 1.84 倍。低负载、KV 都能留在池中时，平均延迟与原版 vLLM 接近。也有策略跑输 FP8 基线，作者将其中一个案例归因于 FP16 区段和额外的检索模型压缩了可用 KV 池。

### Odyssey 把 B200 上的扩散编译从整段去噪循环缩到单个 DiT block {#a10}

- 来源：[AWS 与 Odyssey 的 EC2 P6-B200 迁移记录](https://aws.amazon.com/blogs/machine-learning/odysseys-path-to-real-time-world-model-inference-on-amazon-ec2-p6-b200/) · 发布时间 2026-12-08 · 博客

Odyssey 在 B200 上把 Odyssey-2 Max 的 Torch Compile 区域从完整去噪循环缩到单个 DiT block 后，编译用时从 466 秒降到 24 秒。该对照中，推理执行时间保持一致。

团队在 PyTorch 2.9.1 和 CUDA 12.9 下比较三个粒度。整段去噪循环一次性编译是 466 秒，只编译完整模型主体是 191 秒，缩到 DiT block 是 24 秒。较小的图给编译器的工作量更少，但编译区域之间由 eager 路径调度，CPU 可能要发出更多 kernel。AWS 的 profile 显示，这组 Odyssey-2 Max 测试中 GPU 的计算时间足以覆盖这些发射间隙。原文未量化把同样的分块方式用于更小模型时的运行时开销。

## 业界要闻

### Nano Banana 3 可以把一张平面图片拆成可编辑的图层 {#b1}

- 来源：[Google 的 Nano Banana 3 发布公告](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/) · 发布时间 2026-12-08 · 模型发布

Google 的 Nano Banana 3 可以把现有图片拆成背景、对象和文字图层，并补出原先被前景遮住的画面。以一张商品海报为例，移走商品后，背景图层里仍有模型补出的图案，标题和商品也能分别移动。

Gemini API 和 Google Flow 支持请求 SVG，把其中的文字保留为可以直接改写、换样式和移动的元素。模型还可以生成透明背景的素材，供后续合成。Google 宣布在 Gemini、API 和 Flow 等入口开始上线，各入口功能会有差异。原文未公布分层错误率、遮挡补全的评测，或不同类型图片能保留多少可编辑的矢量元素。

### 欧盟将 AWS 和 Azure 列为《数字市场法》的守门人服务 {#b2}

- 来源：[欧盟委员会的指定公告](https://digital-markets-act.ec.europa.eu/commission-designates-amazons-and-microsofts-cloud-services-under-digital-markets-act-2026-12-08_en) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[欧盟委员会完整新闻稿](https://ec.europa.eu/commission/presscorner/detail/en/ip_26_2704)

欧盟委员会将 Amazon 和 Microsoft 指定为云计算服务的守门人，涉及 AWS 和 Azure。两家公司有六个月让相关服务符合《数字市场法》的适用义务。

这次指定经过定性调查。委员会认为，两家云平台在欧盟长期处于领先位置，服务覆盖面和专有功能提高了客户迁移的成本，大规模投资 AI 服务进一步强化了这类依赖。另一项调查仍在进行，委员会正在评估现行义务能否覆盖云市场中限制竞争或有失公平的做法。本次公告未列出两家公司的具体合规方案。

### Anyscale 和 Nscale 终止收购协议，改为合作提供推理服务 {#b3}

- 来源：[Nscale 关于终止收购协议的公告](https://www.nscale.com/press-releases/nscale-and-anyscale-end-acquisition-agreement) · 发布时间 2026-12-09 · 行业动态
- 其他链接：[Anyscale 关于独立经营的公告](https://www.anyscale.com/blog/building-a-multi-cloud-full-stack-ai-platform)

Nscale 和 Anyscale 同意终止 7 月 30 日宣布的收购协议。两家公司将保持独立，并计划经 OpenRouter 提供一项推理服务，由 Anyscale 提供运行平台，Nscale 提供基础设施。

现有客户的合同和支持照常，Anyscale 将继续服务使用其他基础设施供应商的客户。Anyscale 同时确认 Ray 继续在 PyTorch Foundation 下开源。双方未披露终止收购的具体原因，也未给出合作服务的上线时间、模型清单或价格。

### Niantic Spatial 用前馈模型把大型实景重建从数小时缩到半小时级 {#b4}

- 来源：[Niantic Spatial 的 Vega 发布公告](https://www.nianticspatial.com/blog/vega) · 发布时间 2026-12-08 · 模型发布

Vega 从实拍图像预测有实际尺度的三维场景，把逐场景反复优化的工作换成前馈重建。在 Niantic Spatial 公布的 HorizonGS 对照中，五个大型场景在一张 RTX PRO 6000 上平均每个耗时 35 分 3 秒，Spirula 做 50 万次迭代则耗时 9 小时 23 分 5 秒。

Vega 先重建设备测量和模拟需要的几何表面，同时可输出用于新视角渲染的 3D Gaussian splat。后者用许多带位置、透明度和视角相关颜色的三维高斯描述场景，可以呈现树叶透光等细节。几何网格则能直接拿来测量距离或做碰撞检测。HorizonGS 对照里，Vega 的感知差异指标 LPIPS 为 0.191，Spirula 为 0.205，分数越低越好。若再做一次可选细化，Vega 的结果为 0.152，耗时增至 1 小时 59 分 18 秒。公告的这组速度和画质数字来自同一基准，网格在不同材质上的几何误差原文未说明。

### Anthropic 把针对广泛使用密码体系的密码分析纳入 Claude 使用限制 {#b5}

- 来源：[Claude 密码分析防护变更说明](https://claude.com/changelog/cyber-safeguards-cryptanalysis) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[Anthropic 使用政策](https://www.anthropic.com/legal/aup)

Anthropic 修改了 Claude 的使用政策，禁止用 Claude 开发破解广泛部署的密码体系的新方法、改进现有方法，或求解这些体系的安全性所依赖的数学问题。相应防护已在 Claude Opus 5.5、Fable 5.2 和 Mythos 5.2 生效，参加 Cyber Verification Program 的客户也适用。

政策仍允许为应用加入加密和修复加密实现中的缺陷。Anthropic 预计新防护会影响不到 0.006% 的 Opus 会话，并承认与密码分析交叉的数学研究和新密码方案设计可能被误拦。这个百分比是公司的预估，原文未披露上线后的实际误拦率。

### 具有 agent 行为的 API key 占 OpenRouter 11 月 token 用量的 79% {#b6}

- 来源：[OpenRouter State of AI 2026 年度报告](https://openrouter.ai/state-of-ai/2026) · 发布时间 2026-12-08 · 博客

OpenRouter 报告称，在其平台上，具有 agent 行为的 API key，token 用量占比由 2025 年 12 月的 19% 升至 2026 年 11 月的 79%。统计覆盖这 12 个月间约 3.13×10¹⁵ 个 token 和 2,090 亿次请求。

平台用工具调用频率、相邻请求的间隔、每次请求的轮数等七项行为指标给 API key 打分。达到阈值的 key 被划入 agent 类，仍可能有人监督。按这套口径，10 月每次 agent 请求平均携带 86,200 个 token，被归为人类操作的 key 则约为 3,500 个。一个多轮任务会反复把历史、工具返回和前面的工作结果带进新请求，因此请求数和 token 数会给出不同的使用图景。

这些比例描述的是 OpenRouter 自身经手的流量。它的客户构成、模型供给和缓存计量共同决定了统计结果，模型厂商直连 API 和订阅产品的用量原文未覆盖。

### Copilot Fusion 在逐轮分配模型时尽量保留主模型的缓存 {#b7}

- 来源：[GitHub 的 Copilot Fusion 工程说明](https://blog.github.com/ai-and-ml/copilot-fusion-1-among-coding-agents-at-one-third-the-cost/) · 发布时间 2026-12-07 · 产品
- 其他链接：[Artificial Analysis Coding Agent Index](https://artificialanalysis.ai/agents/coding-agents)

GitHub Copilot Fusion 已在所有 Copilot 套餐上线。它可以逐轮为编码任务选择模型和推理强度。为了避免来回切换模型时重新处理整个会话，它通常让同一个主模型继续维护对话，再把审核等可拆出的工作交给其他模型。

短操作通常由单模型完成。较复杂的一轮可以让便宜模型先做、审查模型评分，再把需要返工的结果交给更强模型。另一种流程让其他模型只提供批评，由主模型修订。GitHub 的线上实验中，优先延用主模型后，切换发生在 37% 的轮次，原策略为 52%。

GitHub 引用 12 月 4 日的 Artificial Analysis Coding Agent Index v2.1。按公开 API 价格计入缓存后，Fusion Max 得分 60，单任务费用 \$4.13，Claude Code 搭配 Opus 5.5 Max 得分 58，费用 \$12.61。分数是三套测试的综合结果，实际 Copilot 使用按调用到的各模型计费。

### Theta 从其他神经网络的权重学习可压缩和重建的表示 {#b8}

- 来源：[Weight Space Labs 的 Theta 首次代码发布](https://github.com/weightspacelabs/theta/releases/tag/v1.0.1) · 发布时间 2026-12-08 · 模型发布
- 其他链接：[Theta 技术说明](https://weightspacelabs.ai/theta/)、[Theta-3B 模型卡](https://huggingface.co/weightspacelabs/theta-3B)

Weight Space Labs 放出了 Theta 的代码和权重。最大的 Theta 是一个 30 亿参数模型，训练材料是 5 万个开放权重神经网络的参数张量，训练任务是把这些权重压到隐空间，再解码回原来的网络结构。

Theta 按权重矩阵的行切块，每 256 个权重构成一个 token，保留其张量内位置，并给不同的层提供额外的位置信息。这样一种输入表示可以容纳架构不同的模型。编码后的隐变量可做梯度优化，再解码成一组新权重，因此也能测量隐空间小幅改动能否让重建出来的网络变好。

在作者选取的 ImageNet ResNet-50 上，权重压缩为一半大小再重建，top-1 准确率由原模型的 76.3% 降至 60.4%。在隐空间做 10 步细化后回升到 67.4%。这个结果展示的是特定网络的重建和修整，能否保持大型语言模型的下游能力尚无同等实验证据。

### OpenAI 将推理耗水拆成数据中心用水和发电用水 {#b9}

- 来源：[OpenAI 技术报告 Inference Water and Energy Use](https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf) · 发布时间 2026-12-09 · 论文
- 其他链接：[OpenAI 对报告口径的说明](https://openai.com/index/how-much-water-and-electricity-does-ai-use/)

OpenAI 用 2026 年 7 月的 ChatGPT 和 Codex 请求估算推理资源消耗。一条查询的中位耗电为 0.33 Wh，数据中心现场的中位耗水为 0.002 mL。在可以匹配电网数据的美国站点，产生相应电力的中位耗水为 0.91 mL。

研究抽样了 0.1% 的查询，把一条用户请求发起的多次推理追踪到处理它的服务器，再用逐小时 GPU 测量和设施记录分摊服务器、冷却和闲置设备的成本。发电耗水则按美国站点对应时段及地区的电源结构估算。耗电均值为 2.9 Wh，高于 2.7 Wh 的 P90，反映了少数长任务拉高均值。现场和发电耗水是分别计算的统计中位数，不能直接相加作为典型总耗水。

数据中心样本覆盖 OpenAI 四分之一以上的推理容量，发电耗水仅有美国估计。这组每查询数据也没有把 API 流量、模型训练和硬件制造纳入同一口径。

### 天文学家用 Claude 从公开望远镜档案找到一颗候选矮行星 {#b10}

- 来源：[Nolan Koblischke 在 Anthropic 发布的研究记录](https://www.anthropic.com/research/new-dwarf-planet-hidden-in-public-data) · 发布时间 2026-12-08 · 博客
- 其他链接：[MIT 团队独立巡天的论文](https://arxiv.org/abs/2611.18452)

天文学博士生 Nolan Koblischke 披露，他用 Claude Fable 5.2 从公开的 TESS 影像中找到了一个候选矮行星。这个目标也出现在 MIT 团队独立开展的巡天中，论文把它列为 TESS TNO-2。

银河平面附近的背景恒星密集。Claude 编写程序扣除星光，再按假设的天体轨迹把不同时刻的影像平移叠加。若轨迹猜得对，移动天体的微弱信号会落在一起。它在每片天空尝试最多 25,000 条轨迹，找到信号后又在多个年份的 TESS 数据及地面观测中找回。研究者随后请领域专家协助，按估出的轨道在一张未参与拟合的 Subaru 影像中核对了目标位置，并把测量提交给 Minor Planet Center。

这里公开的新信息是这条由研究者主导、模型执行搜索的独立发现过程。候选矮行星的身份仍基于观测和尺寸估算，尚无正式分类。
