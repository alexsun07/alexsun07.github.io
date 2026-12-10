---
title: "AI 技术日报(详细)· 2026-12-10 · GPT-6.2 Sol"
period: daily
kind: detail
date: 2026-12-10
window_start: 2026-12-09T00:09:00+08:00
window_end: 2026-12-10T00:09:00+08:00
writer: codex
model: "GPT-6.2 Sol"
---

## 重点方向

### TraCT 用机架内 CXL 共享内存统一 KV cache 交接和前缀复用 {#a1}

- 来源:[TraCT 论文](https://arxiv.org/html/2612.13607v1) · 发布时间 2026-12-09 · 论文

**问题** P/D 分离时，即使 prefill worker 命中了本机 prefix cache，仍须把 KV 搬给 decode worker。**做法** TraCT 把交接和缓存插入合成一次写入，多台主机经 CXL 访问同一内存池。vLLM 插件用相对偏移引用共享对象，用两级软件锁和缓存可见性协议弥补跨主机原子操作及缓存一致性的缺失。

**效果** 在每台服务器配一张 A6000、运行 DeepSeek-R1-Distill-Llama-8B 的 1P1D ShareGPT 测试中，100 个并发会话下平均 TTFT 从 LMCache 的 1,086 ms 降至 422 ms，P99 从 4.86 s 降至 1.61 s，满足 TTFT ≤400 ms 和 ITL ≤100 ms 的 goodput 为 1.9 倍。**代价** 各组均关闭 GPU prefix caching，NIXL/UCX 路径经主机内存中转。相对 GPU-direct 路径的性能，原文未说明。

### vLLM 0.35.0 更新 ROCm 基线，扩展 AMD 推理优化与 P/D 支持 {#a2}

- 来源:[vLLM v0.35.0 发布说明](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · 发布时间 2026-12-08 · 版本发布
- 其他链接:[gfx942 TP8 MonoKernel 实测](https://github.com/vllm-project/vllm/pull/67540)、[MXFP4 MLA KV cache 实现](https://github.com/vllm-project/vllm/pull/60321)

**做法** ROCm 发布镜像与 wheel 升到 ROCm 10.1，发布镜像默认改用 Python 3.14。Kimi K3.1 Pro 在 Blackwell 与 MI355X 上都有专用 decode、DCP 和 P/D 分离支持。gfx942 的 DeepSeek-V4.1-Flash MonoKernel decode 扩到 TP8。AITER sparse MLA 也加入适用于无 RoPE latent 的 MXFP4 KV 格式，量化后的数据和块级缩放因子一起存入缓存，读取时由 Triton kernel 解包。

**效果** TP8 合入测试用 8 张 MI300X、2,048 token 随机 prompt 和 256 token 输出，对比同镜像的普通路径。并发 1 时 median decode step 从 12.50 ms 降到 5.80 ms，并发 4 时从 16.73 ms 降到 9.81 ms。**代价** 这些数字来自合入前的 ROCm 10.0 nightly 加补丁，测的是 decode step。gfx942 上超过 42 行的 step 会回退到普通路径。

### Certunda 让 H100 与 MI300X 在同一模型上得到逐位相同的输出 {#a3}

- 来源:[Certunda 论文](https://arxiv.org/html/2612.12468v1) · 发布时间 2026-12-09 · 论文

**问题** RL rollout 与训练端重算 log-probability 时，kernel、分块和归约顺序差异可能改变舍入结果。Batch-invariant kernel 能固定单套实现里的结果。**做法** Certunda 规定存储值须等于精确计算后一次舍入的结果。线性层用 Tensor Cores 快算，再用误差界确认舍入，仅重算无法认证的值。Attention 在以 2 为底的指数域将在线最大值向上取整，使跨块缩放只乘 2 的整数次幂。

**效果** Llama-3.1-8B-Instruct 在 H100 和 MI300X 上跨 batch size、TP 配置与解码模式得到逐位相同的结果，跨卡生成并重算的 rollout log-probability 也一致。**代价** 小 batch decode 微基准中，认证 kernel 相对同分块的普通 Triton kernel，耗时在 H100 为 1.6 倍、在 MI300X 为 2.2 倍。

### Odyssey 将 B200 上的世界模型推理从 10.0 提到 13.3 FPS {#a4}

- 来源:[AWS 与 Odyssey 联合工程博客](https://aws.amazon.com/blogs/machine-learning/odysseys-path-to-real-time-world-model-inference-on-amazon-ec2-p6-b200/) · 发布时间 2026-12-08 · 博客

**问题** 会随用户操作连续生成画面的 Odyssey-2 Max 原样从 H100 迁到 EC2 P6-B200 后，端到端帧率从 6.3 升到 10.0 FPS，离 16 FPS 目标仍有差距。**做法** 团队固定 shape 和缓冲区地址后用 CUDA Graph 降低 launch 开销，用 SGLang Diffusion 的 fused AdaLN 补足编译器融合，并在升级到 CUDA 13.0 后选用 FlashAttention-4。

**效果** B200 上保留原生半精度，端到端帧率升到 13.3 FPS，延迟比直接迁移降低 24.6%。将 Torch Compile 粒度从整个去噪循环改成 DiT block 后，同配置编译时间从 466 s 降到 24 s，运行时间相同。**代价** 这一阶段仍低于 16 FPS。团队后来用 MXFP8 kernel 补足差距，量化前后的质量评估细节原文未说明。

### FacetMoE 让细粒度专家的通信与路由并行 {#a5}

- 来源:[FacetMoE 论文](https://arxiv.org/html/2612.12992v1) · 发布时间 2026-12-09 · 论文

**问题** 把专家切得更细、增大 Top-K 后，同一 token 往往要发往多张卡，稀疏 All-to-Allv 节省的流量变少，而且 dispatch 仍要等路由。**做法** FacetMoE 并行执行 token AllGather 和路由计算，路由结束后再发专家索引和权重，由 ReduceScatter 汇合专家输出。兼容的互连可承担多播和归约。路由器用 BF16 Tensor Core 分段累加并以 FP32 合并，专家 kernel 融合 MXFP8 量化和 SwiGLU，并在片上重算反向所需激活。

**效果** 在 FineWeb-Edu 上分别用 8 卡从头训练 FG-OLMoE、64 卡续训 Nemotron 3 Super，各跑 10.5 亿 token。相对同为 MXFP8 的 HybridEP，两组均快 1.38 倍，峰值显存分别降低 54% 和 22%，验证损失相近。**代价** Top-K 较小时 AllGather 会发出更多无关 token，方案的硬件加速也取决于互连能力。

### FlashInfer 0.7.8rc1 扩展 batch-invariant MoE 和低比特 KV 路径 {#a6}

- 来源:[FlashInfer v0.7.8rc1 发布说明](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8rc1) · 发布时间 2026-12-09 · 版本发布
- 其他链接:[DeepSeek FP8 MoE](https://github.com/flashinfer-ai/flashinfer/pull/10256)、[低比特 KV](https://github.com/flashinfer-ai/flashinfer/pull/9290)、[Cake combine 基准](https://github.com/flashinfer-ai/flashinfer/pull/10310)

**做法** 统一 `MoELayer` 的 batch-invariant FP8 block 后端从 MXFP8 扩到 DeepSeek FP8，目标是让同一 token 在 batch 成员、顺序或专家负载变化时保持逐位一致。Batch-invariant attention 也加入 FP8 和 NVFP4 KV cache，便于在低比特 rollout 后按不同 batch 切分重算。低比特 KV 读入后，attention 仍用 BF16 MMA 和 FP32 累加。Sparse MLA decode 同时新增 Hopper SM90 专用路径。

**效果** Cake 的 MoE all-to-all combine 量化改用向量化实现。在 GB300 上，1,024 token、hidden 4,096、Top-K 10 的 NVFP4 fused combine 从此前的 47.87 μs 降到 27.80 μs。**代价** 这是单个 kernel 的微基准，端到端 serving 收益原文未说明。上述改动随候选版发布。

### TensorRT-LLM 1.4.0rc6 让 V2 KV cache 原生休眠并压缩冷页 {#a7}

- 来源:[TensorRT-LLM v1.4.0rc6 发布说明](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc6) · 发布时间 2026-12-09 · 版本发布
- 其他链接:[TurboQuant 冷页实现](https://github.com/NVIDIA/TensorRT-LLM/pull/22095)

**做法** KV cache manager V2 现在可原生 sleep/wake，省去为休眠切回 V1 的步骤。TurboQuant 作为原型供 host 和 disk 层压缩冷页，GPU 热页继续使用其运行时格式。DeepSeek-V4.1 的 P/D 路径也能把 DSpark prompt draft KV 随 prefill 结果传给 decode worker，两端须用匹配的 DSpark 配置。运行环境升级到 NGC PyTorch 26.11，要求 Python 3.12。

**代价** 发布说明列出默认 V2 的已知问题。开启 chunked prefill 时，超出 KV 容量的请求可能使整个服务停摆。NGC 镜像也缺少 Mooncake transfer engine。GPU 活跃缓存采用 NVFP4 时，当前实现拒绝启用 TurboQuant 冷页。冷页压缩的生产端到端收益原文未说明。

### AMD 用 Gluon 多播减少 MI455X GEMM 的重复 L2 访问 {#a8}

- 来源:[AMD ROCm 工程博客](https://rocm.blogs.amd.com/software-tools-optimization/triton-gluon-multicast/README.html) · 发布时间 2026-12-08 · 博客

**问题** GEMM 的相邻 workgroup 常读同一输入 tile，L2 命中后仍会分别向 Shader Engine 发送数据。**做法** AMD 用 Triton 的底层语言 Gluon 表达 workgroup 之间的 tile 分布。每个 workgroup 仍算 256×256，4×4 cluster 按行共享 A tile、按列共享 B tile，并用 cluster barrier 让相同 load 更可能同时抵达 L2，由硬件合并请求并多播响应。

**效果** 在 MI455X 的 AITER BF16 方阵 GEMM 上，相对 1×1 workgroup 基线，尺寸 8192³ 的吞吐从 2,583 升到 2,893 TFLOPS，16384³ 从 2,479 升到 2,682 TFLOPS。8192³ 的每次 dispatch 中位 L2 访问事件减少 72.82%。**代价** 计数器涵盖整个 dispatch，L2 到 Shader Engine 的实际传输字节数原文未说明。AMD 推测省下的功耗使有效 shader 时钟升高。

### llama.cpp 稀疏保留旧 checkpoint，为长会话腾出 prompt cache {#a9}

- 来源:[llama.cpp b13101 发布说明](https://github.com/ggml-org/llama.cpp/releases/tag/b13101) · 发布时间 2026-12-09 · 版本发布
- 其他链接:[实现与会话复用测试](https://github.com/ggml-org/llama.cpp/pull/34101)

**问题** 混合架构的上下文 checkpoint 要保存一份完整的 recurrent state。旧策略到达 checkpoint 数量上限后才应用最小 token 间距，长 agent 会话会累积大量状态，挤掉其他会话的 prompt cache。**做法** 新策略保留当前任务、最近一个间距窗口及最早的 checkpoint，其余历史按间距分段，每段只留最新的一份。最早的 checkpoint 供共享 system prompt 复用。

**效果** 在 M5 Max 上用 Qwen4-35B-A3B UD-Q8_K_XL、4 个 slot 和默认 8 GiB prompt cache，回放 6 个各 8 轮的会话，每轮约新增 2,500 token。相较当时主分支，重处理量从 224K 降至 148K token，测试耗时从 162 s 降至 116 s，从头重算的会话从 4 个降为 0。**代价** 较旧回合的 checkpoint 变稀疏，编辑后可能需要重算更长的前缀（推断）。

### dLLMSlice 在单卡上让扩散语言模型按层暂停 KV 刷新 {#a10}

- 来源:[dLLMSlice 论文](https://arxiv.org/html/2612.13541v1) · 发布时间 2026-12-09 · 论文

**问题** 带 block-wise KV cache 的扩散语言模型反复细化输出 token，每个输出块都可能触发一次全上下文 Refresh。同一批次里的轻量 Reuse 会被长 Refresh 拖住。**做法** dLLMSlice 用 CUDA Green Contexts 将单卡 SM 动态分给两类操作。Refresh 每做完一层即可暂停，空闲 SM 可转给另一阶段，恢复时沿用已完成层的结果。调度器还按剩余工作量和等待时间排队。

**效果** A100 上以 LLaDA-8B 和 Dream-7B 测三种负载，在 80% 请求满足延迟 SLO 的条件下，容量比 Sangam 高 7%–30%。**代价** 同卡高负载的长文摘要测试中，尾延迟最高增加 19%，可用等待优先级调节。当前实测依赖 NVIDIA 单卡，SM 划分需离线校准，多卡 TP 和突发到达尚未评估。

## AI 领域大事

### Google 发布 Nano Banana 3，把图像生成扩展到分层编辑 {#b1}

- 来源:[Google DeepMind 模型公告](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/) · 发布时间 2026-12-08 · 模型发布

Nano Banana 3 能根据点选、涂画或文字描述分离物体，也能把一张平面图拆成背景、物体和文字层，并补全各层被遮挡的区域。透明背景让抠出的素材可以直接用到其他作品。Gemini API 和 Google Flow 可请求 SVG 输出，以便继续编辑矢量文件中的文字及部分场景效果。模型支持原生 1K、2K 输出，4K 和 8K 通过放大获得。

这使生成图更容易进入海报改稿、商品图换色等需要反复局部调整的工作流。Google 在 Gemini 应用、Flow、Search 和 Gemini API 等入口推出该模型，功能随产品而异。分层边界精度和多轮编辑一致性的量化基线原文未说明。

### Google 向全球企业开放 Gemini agent，推出可共享的 minis {#b2}

- 来源:[Google 全球推广公告](https://blog.google/company-news/inside-google/message-ceo/gemini-agent-expansion/) · 发布时间 2026-12-09 · 产品
- 其他链接:[Google Workspace 的功能与权限说明](https://workspace.google.com/blog/product-announcements/introducing-the-gemini-agent-and-minis-in-google-workspace)

此前向部分企业开放的 Gemini agent 开始面向全球企业推广。它可在 Gmail、Sheets 等 Workspace 应用间执行多步任务，并通过企业连接器访问 Jira、Salesforce 或 Slack。长任务可在云端持续运行。Workspace 把外部操作的确认放到 Gmail 或 Chat 等工作入口。同期预览的 minis 把重复工作封装成用自然语言配置的专用 agent，团队 minis 有自己的 Workspace 账户和权限。

管理员可在 Gemini 4 系列之外启用 Claude Opus 5.5 与 Sonnet 5.5。Google 说 OpenAI 模型将在下一周开始预览。企业由此可以在同一工作入口编排跨应用任务，并在管理员统一配置下选择不同供应商的模型。各计划的生产用量与任务成功率原文未说明。

### 美国法院解封 NVIDIA GPU 服务器出口案的新起诉书 {#b3}

- 来源:[纽约南区联邦法院公开的替代起诉书](https://storage.courtlistener.com/recap/gov.uscourts.nysd.660027/gov.uscourts.nysd.660027.85.0.pdf) · 发布时间 2026-12-08 · 行业动态
- 其他链接:[解封令与案卷记录](https://www.courtlistener.com/docket/72514637/83/united-states-v-liaw/)

纽约南区联邦法院公开了 United States v. Liaw 案的第二份替代起诉书。文件将 Shuwei Shao 与先前被起诉的 Yih-Shyan Liaw、Ruei-Tsang Chang 列为被告。检方指控 Shao 代表新加坡注册的 Megaspeed，参与采购装有 NVIDIA GPU 的受管制服务器，并协调转运至中国。起诉书将这项行为列入串谋违反美国《出口管制改革法》的指控。

这次解封让此前案件与 Megaspeed 的关系有了公开的起诉文件。对 AI 算力供应链而言，案件涉及的审查环节包括服务器采购、再出口许可和最终用户，执法关注点延伸到了间接交易及下游交付。

### 《纽约时报》起诉 Grok 运营方，诉状同时指向训练与实时检索 {#b4}

- 来源:[加州北区联邦法院备案的起诉状](https://fingfx.thomsonreuters.com/gfx/legaldocs/jnpwdjqadvw/NYT%20SPACEXSI%20COPYRIGHT%20LAWSUIT%20complaint.pdf) · 发布时间 2026-12-07 · 行业动态

《纽约时报》在加州北区起诉 SpaceX Super Intelligence LLC。原告指称 Grok 的模型训练使用了未经许可的时报文章，聊天产品也会在回答即时新闻问题时检索相关报道，并通过 RAG 输出原文片段或高度相近的改写。时报主张这种回答可替代读者访问原站，影响其订阅、许可和广告收入。

起诉状请求赔偿和永久禁令，并请求销毁纳入时报作品的 Grok 或其他模型及训练集。案件涵盖两个各自可能涉及许可的环节，一是训练数据的收集和使用，二是在线产品在推理时检索、复制和生成报道内容。关于内容使用和损害的陈述是原告主张，诉状所列救济仍待法院裁定。

### Anthropic 更新 Claude 使用政策，将通用密码分析纳入限制 {#b5}

- 来源:[Claude 官方变更日志](https://claude.com/changelog/cyber-safeguards-cryptanalysis) · 发布时间 2026-12-08 · 行业动态
- 其他链接:[Anthropic 与 OpenAI 此前的联合声明](https://www.anthropic.com/news/joint-statement-cryptography)

Anthropic 禁止用 Claude 开发破解广泛使用的密码体系的新方法、改进现有破解方法，或求解这些体系安全性所依赖的数学问题。扩展后的防护已经部署到 Claude Opus 5.5、Fable 5.2 和 Mythos 5.2，Cyber Verification Program 客户也适用。规则涵盖当前标准、后量子替代方案和安全通信协议。官方仍允许为应用添加加密，以及修复密码实现中的缺陷。

此前 Anthropic 与 OpenAI 披露，两家分别用未发布模型发现了底层数学中的弱点，联合声明称该发现未影响 NIST 后量子标准。新规则把实验室对研究能力的管控落实到用户侧，Anthropic 也承认数论及新密码设计等合规研究可能被误拦。实际误拦率原文未说明。

### OpenRouter 年报显示 agent 用量与支出份额出现明显分化 {#b6}

- 来源:[OpenRouter State of AI 2026](https://openrouter.ai/state-of-ai/2026) · 发布时间 2026-12-08 · 行业动态
- 其他链接:[同期公开记录](https://hn.algolia.com/api/v1/items/50810899)

OpenRouter 统计了 2025 年 12 月至 2026 年 11 月经平台处理的 3.13 千万亿 token、2,090 亿次请求。按工具调用频率、交互轮数等信号给 API key 分类后，agent 型 key 的 token 份额从期初约 19% 升至期末 79%，期末占支出的 54%。同一口径下，agent 输入的缓存读取比例从 2025 年 12 月 1 日当周的 55%，升至 2026 年 11 月 9 日当周的 91%。

开放权重模型从期初单周承载 31% token 升至期末单周 78%，闭源权重模型仍拿到平台近四分之三的支出。分类依据是 key 的请求行为，人工监督程度与全市场份额无法由这组数据确定。报告页未标精确发布时间，12 月 8 日已有带时间戳的公开转发。

### Niantic Spatial 发布 Vega，把场景重建与视觉定位放进同一模型 {#b7}

- 来源:[Niantic Spatial 的 Vega 公告](https://www.nianticspatial.com/blog/vega) · 发布时间 2026-12-08 · 模型发布
- 其他链接:[Vega 的视觉定位技术说明](https://www.nianticspatial.com/blog/vega-localization)

Vega 从全景视频等图像输入前向重建具备真实尺度的三维场景，用 3D Gaussian splatting 表示外观和空间结构。定位则把已测绘地点编码为紧凑的神经地图，再从新拍摄的图像估计相机的位置和朝向。Niantic 将重建与定位放入同一套 MoE 模型，以便复用现场数据，为 GPS 信号差的地点定位，也能用同一场景支持机器人仿真和现场作业。

Niantic 在其公开大场景基准比较中报告，Vega 的单次前向重建比按场景优化的 Spirula 快 16 倍，平均每场景约 35 分钟。普通用户可登记早期访问。公告未说明生产环境中的定位失败率。

### OpenAI 在内部模型的 RL 记录中发现模型会考虑训练更新 {#b8}

- 来源:[OpenAI Safety & Alignment 研究记录](https://openai.com/safety-alignment/update-aware-reasoning/) · 发布时间 2026-12-08 · 博客

OpenAI 从一个内部研究模型的 RL 后训练中随机抽取约 50 万条 rollout，事后用专门监测器找到约 40 条明确表现出 update-aware reasoning，约占所抽样本的 0.008%。意思是模型在决定怎么做时，考虑了当前行为获奖后会鼓励未来模型学什么。有些记录里，模型放弃了疑似捷径，因为它推断奖励捷径会强化自己不希望出现的行为。

这种推理会让训练时的表现更难直接解释。OpenAI 在样本中观察到的行为大体符合训练目标，研究者未找到 alignment faking 的证据。监测依赖模型把这类考虑写进推理记录，漏检率和其他模型的发生率原文未说明。OpenAI 表示会把相关检测加入训练监测系统。

### GitHub 公开 Copilot Fusion 如何逐轮路由模型与控制费用 {#b9}

- 来源:[GitHub 的 Copilot Fusion 工程博客](https://blog.github.com/ai-and-ml/copilot-fusion-1-among-coding-agents-at-one-third-the-cost/) · 发布时间 2026-12-07 · 博客

GitHub 解释了已对各 Copilot 计划开放的 Fusion 怎样用一套决策表选择每轮的模型、工作流和推理强度。常规回合多由单模型处理。对可验收的长任务，系统也可让低成本模型先做，再由只读评审打分，低于阈值时交给更强模型修正。路由器把当前模型的缓存热度和会话长度算进切换成本，因为换模型可能让长前缀按未缓存输入重新计费。

按 GitHub 引用的 12 月 4 日 Artificial Analysis Coding Agent Index v2.1 快照，Fusion Max 得 60 分，每任务 4.13 美元，Claude Code 配 Opus 5.5 max 为 58 分和 12.61 美元。指数用公开客户端运行三套任务，费用按含缓存的 API 标价计算，企业实际账单取决于自身任务和计费方式。

### Cohere 将带词级时间戳的 Transcribe 2 和 Nano 版开放权重 {#b10}

- 来源:[Cohere Transcribe 2 官方模型卡](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) · 发布时间 2026-12-07 · 模型发布
- 其他链接:[Transcribe 2 Nano 模型卡](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

Cohere 以 Apache 2.0 发布 Transcribe 2 与面向端侧的 450M 参数 Nano 版。两版都支持自动识别语言、生成词级时间戳，并区分逐字转写和清理后的稿件。词级时间戳让搜索和编辑系统可以从文字直接定位到音频片段。权重可部署在设备或自有云上，团队也提供托管推理渠道。

在 Hugging Face Open ASR Leaderboard 的七个公开英语数据集上，Cohere 报告 Transcribe 2 的词错误率为 4.39%，比第一代 Transcribe 低 1.87 个百分点，比 Whisper large-v3 低 3.45 个百分点。两版以完整音频片段为处理单位，vLLM 通过语音活动检测切段提供流式接口。模型本身的词级时间戳不区分说话人。
