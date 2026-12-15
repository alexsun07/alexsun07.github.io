---
title: "AI News Feed · 2026-12-16 · 详细报告 · Claude Opus 5.5"
period: daily
kind: detail
date: 2026-12-16
window_start: 2026-12-15T06:00:00+08:00
window_end: 2026-12-16T06:00:00+08:00
writer: claude
model: "Claude Opus 5.5"
---

## 重点方向

### vLLM 的 Cov-EPLB 按专家之间的共激活关系摆放专家，不加冗余副本，prefill 吞吐比静态 EP 高 3%–5% {#a1}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-12-cov-eplb-expert-load-balancing) · 发布时间 2026-12-12 · 博客
- 其他链接：[PR #73053](https://github.com/vllm-project/vllm/pull/73053)、[PR #73582](https://github.com/vllm-project/vllm/pull/73582)

vLLM 博客介绍 Cov-EPLB，一种专家并行（EP）下的专家放置方法，针对“经常同时被激活的专家落在同一个 rank 上”造成的跨 rank 负载不均，不需要额外的专家副本。作者为 Ziqi Yin、Bowen Wang、Jiachen Shi、Bin Cui。

- 标准 EPLB 按窗口内每个专家的平均 token 数迁移或复制专家。作者认为平均值均衡后，单步内仍会有大的尖峰：在线性放置下，步与步之间的波动占负载方差的约 70%–76%，而不是一阶的均值偏斜。随机打乱放置几乎无效（平均 max/mean 负载变化 −1.66% 到 +1.28%）。
- 第一部分是加载时分散（PR #73053）：只用 checkpoint 里的 router 权重估计共激活关系，不需要预热流量。用归一化的 router 行构造跨层 probe，经 ReLU 后算 Pearson 相关的代理值，再用贪心分配加两两交换让每个 rank 内的相关性最小。耗时约 3.5–4.5 秒，占启动时间约 0.7%–1.5%。
- 第二部分是在线的协方差感知交换（PR #73582）：把 token 数换算成 Grouped-GEMM 的 tile 成本，按每步的工作量加权，构造同时包含均值偏斜和波动的 Gram 矩阵，再贪心两两交换以最小化加权方差。GPU stream 上的快照约 10 µs，其余在 CPU 上异步执行，不占额外 HBM。只有收益超过统计噪声下限和估计的迁移成本时才迁移。
- 测试环境：8× B200，`num_redundant_experts=0`，`CompilationMode.NONE`（开启编译时的效果尚未确认）。Inkling-FP8 用 TP=8（256 个专家、64 个 MoE 层），DeepSeek-V4.1-Flash 用 DP=8（384 个专家、40 个 MoE 层），decode 使用 Native MTP K=3。

| 模型 | Prefill（三组测试均值） | Decode |
|---|---|---|
| Inkling-FP8 | 仅 PR1：+2.35%；两个 PR：+5.04%（oracle +6.77%） | 仅 PR1：+0.93%；两个 PR：+1.07%（B=512） |
| DeepSeek-V4.1-Flash | 仅 PR1：+1.36%；两个 PR：+3.29%（oracle +5.72%） | 仅 PR1：+1.11%；两个 PR：+2.29%（B=768） |

发布时两个 PR 仍在评审中，可以单独或一起使用；文章没有给出启用方式。

### TensorRT-LLM 在 Blackwell 上把 argmax 和 Gumbel-Max 采样融合进 LM head GEMM 的 epilogue，不再把 logits 写回显存 {#a2}

- 来源：[TensorRT-LLM v1.4.0rc7 release notes](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc7) · 发布时间 2026-12-15 · 版本发布
- 其他链接：[PR #23189](https://github.com/NVIDIA/TensorRT-LLM/pull/23189)

TensorRT-LLM v1.4.0rc7 在 Blackwell 的 LM head GEMM epilogue 中直接做精确 argmax 和 Gumbel-Max 采样，跳过 logits 的写回（#23189）。release notes 未给出性能数字。

同一版本里另外几项 kernel 改动：

- DeepSeek-V4.1：SM103 上的融合 mHC/norm kernel、MoE combine 折叠和 SM103 CSA2 索引（#23296、#23298、#23187）；DSpark 起草改用按词表切分的 head、Markov chain 和草稿 MoE（#22371）。
- SM103 MoE：低 M 的 tcgen05 FC1/FC2 kernel，以及更快的 MegaMoE 主循环和 NVLink barrier（#23299、#23310）。
- MXFP8 稠密投影：自动调优的 CuTe DSL tactic 和更宽的 FP8 epilogue（#23303）。
- 空 batch 跳过唤醒，GLM-5.3-Flash 的中位 TTFT 最多降 16%（#23489）。

### TensorRT-LLM 的冷 KV 页新增 2.5-bit 和 3.5-bit TurboQuant 格式，KVCacheManagerV2 改为原地扩容 {#a3}

- 来源：[TensorRT-LLM v1.4.0rc7 release notes](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc7) · 发布时间 2026-12-15 · 版本发布
- 其他链接：[PR #22622](https://github.com/NVIDIA/TensorRT-LLM/pull/22622)、[PR #23372](https://github.com/NVIDIA/TensorRT-LLM/pull/23372)、[PR #22403](https://github.com/NVIDIA/TensorRT-LLM/pull/22403)、[之前的报道：TurboQuant 冷 KV 页压缩](../2026-12-10/detail-claude.md#a3)

这是 rc6 中为 offload 到主机和磁盘的冷 KV 页加入 TurboQuant 压缩之后的后续。v1.4.0rc7 在 KV cache 方面的改动：

- 新增可选的 2.5-bit 和 3.5-bit TurboQuant 冷页格式（#22622）。
- KVCacheManagerV2 改为原地扩容，不再构建第二个 manager（#23372）。已知问题：在 GB200 上使用默认的 KV cache manager V2 时，因为 KV cache 在 warmup 后原地增长，服务启动可能慢好几倍；KV cache manager V2 配合 chunked prefill 时，单个请求超出 KV 容量可能让服务器崩溃。
- Mooncake 池在 warmup 后可以增长，并使用冷页编解码（#22403、#22566）。
- KVCacheManagerV2 增加主机层的 drop hook 和用于 connector 写回的无损 pinned ring（#22481）。
- 循环状态（recurrent state）可在 cache manager 上声明，context 在快照点处分块（#22722、#22939、#23120）。

### TensorRT-LLM 让 Kimi K3.1 的 Helix decode 用按 key 分片的 Top-K 合并，不再需要 all-gather {#a4}

- 来源：[TensorRT-LLM v1.4.0rc7 release notes](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc7) · 发布时间 2026-12-15 · 版本发布
- 其他链接：[PR #23611](https://github.com/NVIDIA/TensorRT-LLM/pull/23611)、[PR #23237](https://github.com/NVIDIA/TensorRT-LLM/pull/23237)、[PR #23751](https://github.com/NVIDIA/TensorRT-LLM/pull/23751)、[PR #23405](https://github.com/NVIDIA/TensorRT-LLM/pull/23405)

v1.4.0rc7 中与并行和投机解码相关的改动：

- Kimi K3.1 的 Helix decode 改用 key 分片的 Top-K 合并，不做 all-gather（#23611）；平局值较多时 GVR Top-K 更快，并且打破平局的方式是确定性的（#23371）。
- Kimi K3.1 Pro 支持 DSpark、Helix TP>1 和静态 DEP16 专家放置（#23237、#23751、#23405）。
- MegaMoE 上可选的自适应 EPLB，DeepSeek-R1 V2 target 支持在线 EPLB（#22100、#22285）。
- DSpark 可以与 guided decoding 同时使用，主机端 grammar mask 构建更快（#22383）；attention DP 下的投机解码可返回 logprobs（#22982）。
- Kimi K3 NVFP4 在 Rubin（SM107）上新增超低延迟的 Helix16 生成 target（#22512）。

### TensorRT-LLM 新增 /v1/decisions 和 /v1/systemone 接口，可通过 gRPC 接入外部引擎 {#a5}

- 来源：[TensorRT-LLM v1.4.0rc7 release notes](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc7) · 发布时间 2026-12-15 · 版本发布
- 其他链接：[PR #22954](https://github.com/NVIDIA/TensorRT-LLM/pull/22954)、[PR #23555](https://github.com/NVIDIA/TensorRT-LLM/pull/23555)

v1.4.0rc7 的 API 新增和破坏性变更：

- 新增 `/v1/systemone` 和 `/v1/decisions` 接口，返回候选项的概率（#22954）。
- 外部的 `trtllm.engine.v1` 引擎可以通过 `TLLM_ENGINE_ENDPOINT` 以 gRPC 方式提供服务（#23555、#23628、#23772、#23764）。
- `LLM.generate` 接受预先计算好的 `prompt_embeds`，trtllm-serve 在 `--enable_prompt_embeds` 下也接受（#22635、#22844）。
- 提供 x86_64 Python 3.14 wheel，在 Ubuntu 26.04 上验证（#23334）。
- 破坏性变更：要求 openai>=1.108.1（#21146）；/health、/version、/v1/models 移到 system router，对应的 OpenAIServer 方法被删除（#21448）；未声明的引擎特性会让 Modeling V2 target 被拒绝，回退到 V1 或在加载时报错（#22291）；不支持的 lora_config 在加载时就被拒绝（#23801）。
- 新模型支持包括：Inkling-2-Small 可在单个 GB300 tray 上通过 LLM() 和 trtllm-serve 运行（#22628）；DeepSeek-V4.1-Flash 新增 4× RTX PRO 6000（SM120）的 Modeling V2 target（#23629）；Qwen4-35B-A3B 新增 RTX PRO 6000 recipe（#23476）。

### Unsloth 支持本地运行 DeepSeek-V4.1-Flash-1214，约 110 GB 的 Engram 表从 SSD 流式读取 {#a6}

- 来源：[Unsloth v0.1.935-beta release notes](https://github.com/unslothai/unsloth/releases/tag/v0.1.935-beta) · 发布时间 2026-12-15 · 版本发布
- 其他链接：[unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)、[之前的报道：DeepSeek-V4.1-Flash-1214 发布](../2026-12-15/detail-claude.md#c1)

Unsloth 新版本支持 DeepSeek-V4.1-Flash-1214 的本地推理，自动对 MoE 和 Engram 做 offload，其中约 110 GB 的 Engram 表从 SSD 流式读取，而不是常驻内存。

- 需要约 64 GB 的系统内存加显存，以及约 233 GB 的 SSD 空间。
- release notes 没有给出该模型的推理速度。
- 同一版本的其他训练相关改动：Studio 加入 `qat_distill` 控制（QAT 蒸馏），可在微调后训练 Qwen3 的 DSpark drafter；融合的 INT8 LoRA epilogue（包括 RDNA4）；ROCm 上的 Triton AdamW；Qwen4 的 `generate()` decode 支持 CUDA graph；不依赖 vLLM 的 MoE GRPO；优化器状态可以跨后端（torchao、bitsandbytes、AdamW4bit、8-bit Muon 等）和并行设置（FSDP2/TP/EP/CPU）恢复。

### Neuralwatt 用每 100 毫秒调整一次的 GPU 功耗调节器提高推理能效，试点中整组服务器功耗降 23.3% {#a7}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/15/neuralwatt-says-it-can-double-inference-capacity-without-new-power-plants-heres-how/) · 发布时间 2026-12-15 · 行业动态

初创公司 Neuralwatt 的核心产品 Optimize 是一组自定义的 GPU “power governor”，每 100 毫秒重新计算一次 GPU 的功耗设定，让 GPU 以能效而不是峰值速度运行，同时把响应时间保持在约定范围内。

- 依据：芯片性能和能耗不是同比增长，低于满载运行时能效更高；推理需求不均匀，不是每个请求都需要立即返回。
- 另有 Deploy（在现有数据中心安装 Optimize）和 Cloud（把请求路由到处理效率最高的数据中心）两个产品。
- 公司称在一次现场试验中，整组服务器功耗降低 23.3%，服务没有变慢；并估计如果所有推理数据中心都运行它，可在不增加电力的情况下把可用算力翻倍（这是公司的推算，不是实测）。
- 完成 700 万美元种子轮，由 Blue Bear Capital 领投。试验合作方为 Mercury Computing 和一家未具名的美国大型电力公司。两位联合创始人 Chad Gibson（CEO）和 Scott Chamberlin（CTO）曾在 Microsoft 共事。

## AMD 动态

### AMD 在 MI355X 上排查 vLLM 的 TP8 性能问题，发现 trace 里“慢”的 all-reduce 其实在等待，gpt-oss-120b 吞吐比 InferenceX 公开结果几何平均高 1.48–1.63 倍 {#b1}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-15-when-the-trace-blamed-all-reduce) · 发布时间 2026-12-15 · 博客
- 其他链接：[vLLM PR #44804](https://github.com/vllm-project/vllm/pull/44804)、[AITER PR #3428](https://github.com/ROCm/aiter/pull/3428)、[AITER PR #3580](https://github.com/ROCm/aiter/pull/3580)

AMD 团队在 vLLM 博客上记录了一次排查：在 8× MI355X 上用 TP8 跑 gpt-oss-120b（AMD 的 W4A8 checkpoint，MXFP4 MoE 权重、FP8 激活），profiler trace 显示 all-reduce 占了大量时间，但用传输量的物理上限核对后发现，真正的原因是 graph capture 不完整和 MoE GEMM。

- 现象：TP8 prefill trace 中 QuickReduce all-reduce 约占 profile 步时的一半，最慢的 rank 在其中花的时间约为最快 rank 的两倍，跨 rank 错开时间 7.81 ms。团队差一点就去重写 all-reduce。
- 传输上限：一个 4096 token 的 prefill chunk，TP8 两遍 all-reduce 估计搬运约 39 MB（实际走 INT4 量化路径，所以这是上限），按实测 150–240 GB/s 带宽应只需 0.16–0.26 ms，观察到的错开时间约大 30 倍，说明 collective 主要在等待。
- 主机端停顿：两次背靠背运行 GPU 计算时间相差不到 0.7%，吞吐却差约 24%（53.3 vs 42.9 req/s）；慢的那次有 130–160 ms 的主机空档同时影响 8 个 rank。原因是 HIP graph capture 不完整（部分 shape 回退到 eager）加上 CPU 争用，晚到的 rank 让阻塞式 all-reduce 看起来很慢。
- 真正的 GPU 瓶颈是 W4A8 grouped MoE GEMM：decode（M=16）约 3.8 FLOP/byte，达到 8 TB/s 内存屋顶的约 76%；prefill 约 680 FLOP/byte，刚过约 625 FLOP/byte 的拐点，跑到 1.19 PFLOP/s，约为 5.0 PFLOP/s 计算屋顶的 24%。
- 修复：用 AITER kernel 替换 Triton 路径，瓶颈 rank 时间从 6.11 s 降到 3.97 s（1.54 倍），错开时间从 7.81 ms 降到 0.017 ms；扩大 HIP graph capture 范围后不均衡从 22.5% 降到 6%–12%；按 shape 调优 gfx950 上的 grouped GEMM；MX scale 的 swizzle 只在 TP1/TP2 打开，TP4/TP8 用 strided 布局（TP8 时 K=360，swizzle 会补齐到 512，strided 为 384；28 个配置中 strided 胜 23 个）。
- TP 扩展：TP4 到 TP8 的专家 GEMM 强扩展效率约 61%，TP8 单实例吞吐只有 TP4 的 1.12 倍（1K/1K）和 1.28 倍（8K/1K），作者认为 DP2×TP4 可能更划算。
- 结果：与此前公开的 InferenceX MI355X vLLM 结果在 32 个匹配配置上对比，decode 为主的负载几何平均 1.63 倍，prefill 为主的负载 1.48 倍，单个配置最高 2.3–2.4 倍。GSM8K（5-shot）约 0.961，基线为 0.954（TP1）和 0.942（TP8）。

### AMD 的 FlyDSL MegaMoE EP 把 dispatch、两次 GEMM 和 combine 写进 MI355X 上每卡一个 kernel，prefill 比分阶段实现快 1.6–2.5 倍 {#b2}

- 来源：[AMD ROCm Blogs](https://rocm.blogs.amd.com/software-tools-optimization/flydsl_mega_moe_ep/README.html) · 发布时间 2026-12-15 · 博客
- 其他链接：[AITER PR #9352](https://github.com/ROCm/aiter/pull/9352)

AMD 在 AITER 中实现 MegaMoE EP：在 MI355X 上，专家并行 MoE 层的 dispatch、GEMM1（gate/up 投影加激活）、GEMM2（down 投影）、回传和 combine 由每张 GPU 上的一个 FlyDSL kernel 完成，各 GPU 的 kernel 直接写对方的显存协作。对比基线是 AITER 自己的分阶段（staged）路径。

- 通信：交换缓冲区位于 MoRI / MORI-CCO 提供的对称内存中，发送一行就是向对端指针做一次普通 store，没有单独的传输 kernel，层执行期间不经过主机。每个 token 行对每个目标只发一次，加 8 字节的路由 header；回传行先量化并乘好路由权重再发。
- 同步：按行、按 GEMM1 tile、按 GEMM2 单元、按 token 跟踪到达情况，计数字里带 launch epoch，不需要握手，“没有任何东西在等整个 dispatch 完成”。
- kernel 结构：启动 256 个 workgroup（每 CU 一个，每个 8 个 wave），开始时分别作为 owner、producer 或 consumer，最后都进入同一个 GEMM1 tile → GEMM2 单元 → combine 的循环。用到 MX 格式的 16×16×128 MFMA、按 XCD 认领工作让权重条带留在同一个 XCD 的 L2、直接加载到 LDS（每 workgroup 约 154 KiB）等。共享专家可以在 kernel 内部利用空闲窗口计算，输出与单独的稠密路径逐位相同。小输入另有一个 kernel，每 rank 409 行起切换到大输入 kernel。
- 主要测试模型为 DeepSeek-V4.1-Flash（384 个路由专家、top-6），MXFP4 权重，MXFP8（A8W4）或 MXFP4（A4W4）激活；DeepSeek-V4-Pro、Kimi-K2.6（EP8）和 MiniMax-M3.1（EP4）也有融合布局。环境为 8× MI355X、ROCm 7.2.4、FlyDSL 0.5.5。
- Decode（EP8）：包含共享专家时，比“分阶段路径 + 单独的稠密共享专家”快 2.0–2.5 倍；在 630 行的真实路由下，融合层带共享专家 343.5 µs。
- Prefill（EP4）：每 rank 2048 到 32768 行时快 1.6–2.5 倍。16384 行、真实路由下，A8W4 从 9.896 ms 降到 4.235 ms（2.34 倍），A4W4 从 8.476 ms 降到 3.479 ms（2.44 倍）；均匀路由收益较小（A8W4 为 1.91 倍）。
- K 循环接近 MFMA 下限（A8W4 每步约 1.98 µs，下限 1.74 µs），占最忙 rank 时间的 52%。
- 全部是 kernel 级测量，不是端到端 serving 结果；测试 commit 为尚未合入的 AITER PR #9352。下一步计划支持更多模型和多节点 EP16/EP32。

### AMD 把免训练的宽松投机验证 FLy 用到 GLM-5.3 和 Kimi-K3 上，在已调优的投机解码之上再提高最多约 18% 吞吐 {#b3}

- 来源：[AMD ROCm Blogs](https://rocm.blogs.amd.com/artificial-intelligence/FLy_on_LLM/README.html) · 发布时间 2026-12-15 · 博客

FLy（Training-Free Loosely Speculative Decoding，ICLR 2026）放宽投机解码中草稿 token 必须精确匹配的规则，不需要训练也不需要额外前向。此前的评测只到 Llama-3.1-70B 和 405B 稠密模型，这篇把它用到两个前沿 MoE 模型的三种部署上，均为 8× MI355X、TP8。FLy 已合入 vLLM。

- 机制：目标模型在某位置接近确定时，不匹配的草稿 token 被拒绝；位置有歧义时推迟决定，暂时接受，若之后 W 个 token 内再出现不匹配则回溯拒绝。参数为窗口 W、熵阈值 θ 和计算熵用的 top-k。
- GLM-5.3 + DFlash2（SGLang，单流，编码子集）：收益随草稿深度增加，k=3 时约 1.02 倍，k=7–8 时 1.16–1.17 倍；k=8 时接受长度 τ 从 4.42 升到 5.17。
- Kimi-K3（MXFP4）+ DFlash（vLLM，k=4，7 个数据集，并发 1–128）：46 个单元全部优于基线，吞吐 1.02–1.12 倍；两个原本比不用投机解码还慢的单元（均为 0.97 倍）被拉回 1.03 倍和 1.09 倍。
- Kimi-K3 + DSpark（vLLM）：τ 提升从 k=3 的 1.05 倍增到 k=9 的 1.20 倍；并发扫描中吞吐 1.16–1.18 倍。并发 64 时单用 DSpark 是不用投机解码的 0.99 倍，加上 FLy 为 1.17 倍。
- AgentX agent 负载：GLM-5.3 交互速度提高 1.16–1.19 倍，Kimi-K3 提高 1.12–1.21 倍，吞吐提高 1.04–1.12 倍。AgentX 结果使用“合成接受率”，τ 固定为标准值而非实测。
- 精度：GLM-5.3 的 GSM8K 为 DFlash2 基线的 99.68%–100.07%，GPQA-Diamond 为 98.40%–100.84%；Kimi-K3 + DFlash 的 GSM8K 均值为不用投机解码时的 99.0%–99.2%，最差 97.2%；Kimi-K3 + DSpark 的 GSM8K 为 99.06%–100.57%，草稿越深略有下降。
- 两个模型适用的 θ 范围不同，作者建议重新调参而不是照搬。

### AMD 的自动调优系统 Hyperloom 支持 Radeon 和 Ryzen AI Max，12 个 20 小时会话后 15 并发吞吐中位提升 1.63 倍 {#b4}

- 来源：[AMD ROCm Blogs](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-radeon/README.html) · 发布时间 2026-12-15 · 博客
- 其他链接：[AMD-AGI/Hyperloom](https://github.com/AMD-AGI/Hyperloom)

ROCm Hyperloom 是 AMD 的开源系统：给定模型、serving 框架和 GPU，它无人值守地运行数小时，调服务参数、改框架源码、重写底层 GPU kernel，每项改动都经过测量和验证后才保留。此前的文章针对 Instinct，这篇扩展到消费级和工作站显卡。

- 支持硬件：Radeon AI PRO R9700 和 R9600D（RDNA 4，gfx1201，32 GB）、Radeon PRO W7900（RDNA 3，gfx1100，48 GB）、Ryzen AI Max+ 395 的 Radeon 8060S（RDNA 3.5，gfx1151，最多 128 GB 统一内存）。自动检测架构，无需额外配置。
- 框架为 ROCm 10.0 上的 vLLM 0.34（使用 AITER）；模型包括 Qwen3.5-9B、Qwen3.5-35B-A3B（GPTQ int4）、Llama-3.1-8B-Instruct、gpt-oss-20b、Qwen3-14B-FP8。
- 流程：测基线并复用相似配置的 recipe、用 TraceLens 做 roofline 分析；调框架参数（精度、attention 后端、batching、投机解码），必要时给 vLLM 打补丁；用 GEAK（默认）或 KernelForge 重写最忙的 kernel（两者都已加入 RDNA 架构知识）；在不同负载下复测；最后写报告并把经验存入知识库。由 orchestrator、critic、robustness agent 和若干 specialist 四类角色分工，所有基准测试都由协调器亲自运行，“不信任任何 agent 给出的数字”。测试中 agent 使用 Claude Opus 5.5（10 个会话）或 GPT-5.6 Sol（2 个会话）。
- 结果（每个结果都与原始配置独立复核）：15 并发吞吐提高 1.12–2.73 倍，中位 1.63 倍；单用户速度提高 1.03–4.22 倍；GSM8K 无统计显著变化。
- 最佳案例：Ryzen AI Max 上的 Qwen3.5-35B-A3B 从约 111 tok/s 到 304 tok/s（2.73 倍），单用户从 31 到 73 tok/s。R9600D 上的 gpt-oss-20b 吞吐 1.81 倍、单用户 4.22 倍，其中仅重写 kernel 就把单用户速度从 36 提到 103 tok/s。
- 主要来源是投机解码（Qwen MTP head、EAGLE3、DFlash/PARD 草稿模型），以及 MoE 模型上重写的量化 kernel（单独贡献 +40.8% 到 +55.6%）。
- 调优目标是 15 并发；有 4 个负载在 64 并发时原始配置的峰值吞吐更高。

### vLLM 在 Radeon 上对比六种 attention 后端：按序列切分把 R9700 上每层 decode attention 从 4.37 ms 降到 0.099 ms {#b5}

- 来源：[vLLM Blog](https://vllm.ai/blog/2026-12-14-radeon-attention) · 发布时间 2026-12-14 · 博客

AMD 和 Embedded LLM 在 vLLM 博客上比较 vLLM 在 Radeon 上各 attention 后端读取 KV cache 的方式，从切分（split）、共享（share）、压缩（compress）三方面分析。测试模型均为 Qwen3.8-27B（R9700 上 FP8，其余 W4A16），硬件为 2× Radeon AI PRO R9700（gfx1201）、2× RX 7900 XTX（gfx1100）和 Ryzen AI Max+ 395 的 Radeon 8060S（gfx1151）。

- 比较的后端：ROCM_ATTN、TRITON_ATTN、ROCM_SEGMENTED_ATTN、ROCM_AITER_UNIFIED_ATTN、ROCM_OCTAVE（仅 R9700 和 7900 XTX）、ROCM_RDNA_ATTN（仅 Strix Halo）。默认值是 R9700 和 7900 XTX 用 TRITON_ATTN、Strix Halo 用 ROCM_ATTN；把 Strix Halo 默认改为 ROCM_RDNA_ATTN 的 PR 尚未合入。
- ROCM_ATTN 在 RDNA 上的切分 kernel 要求 head size 128，该模型为 256，因此回退到不切分的 Triton kernel，单请求在 R9700 上只用 2 个 workgroup，约占实测内存带宽的 1.2%。
- 切分：把一个请求的历史分给多个 workgroup，再用 log-sum-exp 权重合并。R9700 上每层 decode attention 从 4.37 ms 降到 0.099 ms（ROCM_SEGMENTED_ATTN）。32K、单请求的 TPOT：R9700 从 108.4 降到 38.0–42.4 ms，7900 XTX 从 93.2 降到 18.6–19.7 ms，Strix Halo 从 137.1 降到 82.1–103.0 ms。
- 共享：多数后端把共用一个 KV head 的 6 个 query head 放进同一 tile，KV 只读一次；ROCM_ATTN 的 prefill 不这样做。8K prefill chunk 下共享只省 1%–10%，16 token chunk 下不共享的 kernel 耗时为 1.37–3.14 倍。
- 压缩：ROCM_OCTAVE 的 `octave_k3v4` 在 Walsh-Hadamard 旋转后存 3-bit key（RoPE 块 4-bit）和 4-bit value，每 token 每 KV head 248 字节（FP8 为 512，16-bit 为 1024）。每卡 8 GiB KV 内存时，R9700 上可存 FP8 的 1.86 倍 token，7900 XTX 上可存 16-bit 的 3.59 倍；TPOT 与参考格式相差不超过 0.8 ms；GSM8K 91.4（16-bit cache 为 91.8）。
- 其他：R9700 上的 agent 回放，ROCM_ATTN 用时 48.2 分钟，切分类后端 21.7–23.1 分钟；TRITON_ATTN 在 Strix Halo 上使用未调优的设置，32K 时 TTFT 达 397.9 秒。
- 作者建议：R9700 和 7900 XTX 保持 TRITON_ATTN；Strix Halo 不要用 ROCM_ATTN；KV 内存不够时再用 Octave。

### AMD 演示在 Strix Halo 上用实验性的编译器和运行时 Loom 本地运行 Qwen4-35B-A3B，作为 agent 编码的后端，上下文 100 万 token {#b6}

- 来源：[AMD ROCm Blogs](https://rocm.blogs.amd.com/artificial-intelligence/strix-halo-agentic/README.html) · 发布时间 2026-12-15 · 博客

AMD 博客介绍在 Ryzen AI Max+ 395（Strix Halo，Radeon 8060S，128 GB 统一内存）上本地运行 agent 编码的完整流程。

- 推理用 AMD Loom（`hrx-loom` 0.3.0），文中称其为面向 CPU、GPU 和 NPU 的实验性 AMD 编译器和运行时。`loom-fetch` 下载模型包，`loom-serve` 在集成 GPU 上提供 OpenAI 兼容的 HTTP 接口（无鉴权）。不需要单独安装 ROCm SDK。
- 模型为 Qwen4-35B-A3B 的 Unsloth `UD-Q4_K_XL` GGUF 量化：35B MoE、每 token 约 3B 激活参数，另有 20B 的 n-gram embedding 表和 2B 的 MTP 模块，原生上下文 1,048,576 token。
- 显存预设：`vision-mtp`（100 万 token 上下文）约 67 GiB，`vision-mtp-512k` 约 55 GiB，`vision-mtp-32k` 面向 48 GiB 的 Windows 显存分配。Windows 上建议把 Variable Graphics Memory 设为 96 GB。
- agent 端用 Pi CLI 或 VS Code Agent 模式连接同一个本地接口。
- 文章没有给出 tok/s 数据。

### chipStar 1.4 加入实验性的 Vulkan 后端，AMD HIP 程序可以经 Vulkan 运行 {#b7}

- 来源：[Phoronix](https://www.phoronix.com/news/chipStar-1.4) · 发布时间 2026-12-15 · 版本发布

开源项目 chipStar 此前让 AMD HIP 和 NVIDIA CUDA 程序编译到 SPIR-V，再运行在 OpenCL 和 Level Zero 上。1.4 版新增一个实验性的 Vulkan 后端作为替代路径，AMD HIP 程序已经能在这条 Vulkan 代码路径上运行。

## 业界要闻

### 据路透社报道，Nvidia 暂停向中国发运 L20、RTX Pro 6000D 等多款合规芯片，并取消 RTX Pro 5500 的发货计划 {#c1}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/15/nvidia-reportedly-pauses-ai-chip-shipments-to-china/) · 发布时间 2026-12-15 · 行业动态

TechCrunch 援引路透社的匿名消息源报道，Nvidia 暂停向中国发运四款 AI 芯片，已知的三款为 L20、RTX Pro 5000 和 RTX Pro 6000D，这些芯片在现行美国出口管制下仍可合法销售。

- Nvidia 据报还告知客户，取消了 12 月向中国少量发运新款 RTX Pro 5500 的计划，部分原因是其算力会超出美国出口管制上限。受影响的 ByteDance、Alibaba 和 Tencent 合计为这些显卡预留了超过 350 亿美元。
- 报道称暂停的原因似乎是针对 CEO 黄仁勋的调查，他被指将更强的芯片转运到中国。Nvidia 未回应 TechCrunch 的置评请求。
- 背景：11 月 16 日美国宣布针对中国企业通过海外数据中心远程使用先进芯片的出口管制；11 月下旬 Nvidia 增加包括追踪要求在内的芯片管控；Nvidia 上月据报已暂停向马来西亚、泰国、新加坡和印度尼西亚发货。

### Anthropic 披露一个用 Claude 做“后台”的俄罗斯军队招募行动，以非战斗岗位为名欺骗多国求职者 {#c2}

- 来源：[Anthropic](https://www.anthropic.com/news/disrupting-deceptive-recruitment-russia) · 发布时间 2026-12-15 · 其他

Anthropic 发布安全报告，披露莫斯科注册的软件公司 Skala Technologies LLC（Anthropic 编号 GTG-23003）作为幌子，为俄罗斯武装部队招募外国人签一年合同。报告与 Meta 联合准备，OpenAI 另发了自己的报告。

- 招募对象是津巴布韦、刚果（金）、斯威士兰、博茨瓦纳、厄瓜多尔等至少 15 个国家的经济困难求职者，承诺司机、水管工、技术员等非战斗岗位、约 1.5 万美元签约金和每月约 2500 美元；记录显示签约金从未打算全额支付，招募对象最终被送往前线。
- 流程：Facebook 和 Instagram 付费广告引流到冒充真人的 bot，再由真人招募者让对方在 Play Store 之外安装 OneClickVisa Android 应用，然后由专人经多次中转送到莫斯科。该应用兼具监控功能，可追踪位置、读取短信和通话记录、拍照录音、锁定或擦除手机，招募对象还通过它签下未来俄罗斯银行账户的授权书。
- Claude 被用于搭建和维护 CRM 和 OneClickVisa 应用（包括一个“导出给 FSB”的筛查模块）、起草英法西三种语言的招募话术、规划路线和演练应对边检的说辞、制作工资表和报表。Claude 拒绝了伪造津巴布韦银行流水、伪造担保函等部分请求。逐条看，多数请求像是普通小软件公司的工作。
- 规模：至少 52 名员工、至少 12 个 Claude 账号。2026 年 9 月约 190 人进入流程，至少 61 人办理签证，至少 15 人抵达俄罗斯，1 人登记入伍。某一天 390 美元的广告带来 1153 条线索。
- Anthropic 的处置：封禁账号并建立新的检测方法（已抓到替代账号）；为欺骗性招募设立专门政策和审查流程；向平台、政府、调查组织 INPACT 和人权组织共享指标；公开 IoC 和检测该应用的 YARA 规则。

### Google 发布决策模型 Gemini Decision 2，一次返回每个选项的概率，在 Artificial Analysis Decision Index 上并列第一 {#c3}

- 来源：[Google Blog](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) · 发布时间 2026-12-15 · 模型发布
- 其他链接：[Google DeepMind](https://deepmind.google/blog/gemini-decision-2-a-frontier-decision-model/)

Google DeepMind 发布 Gemini Decision 2，接替上个月推出的 Gemini Decision 1。决策模型不逐 token 生成，而是接收一份输入（文本、图像、音频、视频或 PDF）和一组预定义问题，一步直接返回每个选项的概率，支持是/否、多选和 rubric 打分三类问题，可对同一份输入同时提出数百个问题。

- 在 Artificial Analysis Decision Index 上得分 79，比上一代高 13 分，并列第一。
- 端到端 API 延迟 120–170 ms，每个请求最多 256K token 上下文。提升最大的是多步推理、长上下文、rubric 打分、多语言和原生多模态任务。
- 演示中不到 1 秒审完 100 份 PDF 合同，9.7 秒完成 2330 个决策。Decisions API 自上月上线以来已处理超过 300 亿个决策；YouTube 用它产生推荐质量信号，Google Shopping 用它做商品报价选择。
- 通过 Google AI Studio 的 Gemini Decisions API 提供（有免费层），在 Google Cloud 的 Gemini for business 中公开预览，支持 OpenRouter、LangChain、Vercel、LiteLLM。价格与上一代相同：每 100 万输入 token 0.10 美元，输出 0 美元；共享输入每个请求只计一次。模型名为 `gemini-decision-2`。

### NVIDIA 发布首个开放权重的决策模型 Nemotron 3.5 Decision，8B 参数，单张 RTX PRO 6000 上每个决策中位约 18 ms {#c4}

- 来源：[NVIDIA Developer Blog](https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/) · 发布时间 2026-12-15 · 模型发布
- 其他链接：[TechCrunch](https://techcrunch.com/2026/12/15/nvidia-is-latest-to-challenge-jev-with-its-first-open-weight-decision-model/)、[Dynamo 实验性构建 v1.7.1-nemotron-3.5-decision-8b-post.1](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.1-nemotron-3.5-decision-8b-post.1)

NVIDIA 发布 8B 参数的 Nemotron 3.5 Decision，Hugging Face 上提供 NVFP4（推荐）和 BF16 两个 checkpoint。输入一个状态（文本或 JSON）、一个问题和一组选项，模型不生成文本，直接返回每个选项的概率。

- 两种模式：Fast 模式对状态只处理一次，一次回答多个问题；Accurate 模式把状态和每个问题一起读，适合长输入。低置信度的判断可以转给更大的模型或人。
- 用途：prompt injection 检测、按策略检查动作、选择模型/工具/数据源（包括配合 NeMo Switchyard）、消息和文档分类、业务规则检查、重排序。
- 数字：Hugging Face 的 Decision Index 上，单张 RTX PRO 6000 每个决策中位约 18 ms，在 5B–10B 模型中最快。Thoughtworks 测得它发现 66 个隐藏注入中的 59 个、72 个敏感数据案例全部发现，每条消息 0.48 s（Nemotron 3.5 Lightning 为 14.2 s）。SAP 在 4062 个留出的发票决策上正确率 98.7%。CrowdStrike 微调后相对准确率提高 15%，算力约为五分之一。
- 博文称其为“开放、可定制的 8B 模型”，未写明具体许可证。提到的推理引擎为 vLLM、SGLang、llama.cpp 和 NVIDIA NIM；NeMo AutoModel 和 PyTorch 有微调 recipe。Dynamo 同日发布了一个在 vLLM 后端上早期支持该模型的实验性快照构建，标明不建议用于生产。

### 英国 CMA 下令 Meta 在调查期间允许第三方 AI agent 继续使用 WhatsApp {#c5}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/15/uks-cma-orders-whatsapp-to-allow-other-ai-agents-after-it-blocked-instinct/) · 发布时间 2026-12-15 · 行业动态
- 其他链接：[之前的报道：Meta 将第三方 AI agent 移出 WhatsApp，CMA 已开展调查](../2026-12-14/detail-claude.md#c9)、[之前的报道：CMA 调查 Meta](../2026-12-14/detail-codex.md#c6)

这是此前报道的 Meta 把第三方 AI agent 移出 WhatsApp、英国 CMA 开展调查的后续。CMA 命令 Meta 在调查期间允许其他公司的 AI agent 在 WhatsApp 上运行，文章未提及合规期限。

- CMA CEO Sarah Cardell 说，Meta 自己的助手 Muse 在英国可用，“我们担心 Meta 可能在阻止消费者通过 WhatsApp 使用有竞争关系的 AI agent”。
- Instinct 的 WhatsApp 服务已于 12 月 14 日对受影响用户停止，在欧洲、巴西和土耳其仍可用。
- Meta 批评该命令，称“CMA 没有理由干预 WhatsApp Business API”，并表示禁令对所有 AI 助手一视同仁，Muse 不使用 Business API。
- WhatsApp 允许用户用 API key 接入最多五个个人 agent，但只能在与该用户的单个对话中使用，只在少数国家可用，也不能像 Muse 那样加入群聊。

### OpenAI 让 GPT-6 Cyber 在 exploit 运行过程中实时调整攻击，NGINX HTTP/2 漏洞在高负载服务器上每次都能拿到代码执行 {#c6}

- 来源：[OpenAI](https://openai.com/index/dynamic-weird-machine-programming) · 发布时间 2026-12-15 · 博客

OpenAI 的 Dave Aitel 发文介绍“dynamic weird machine programming”：模型在 exploit 运行期间一直留在回路里，根据目标的实时状态（例如泄露的堆内容）调整 payload 和手法，“不需要存在一个 exploit 的最终版本”。

- 起因：日本安全公司 Ikotas Labs 用 Codex 发现一个 NGINX HTTP/2 堆漏洞，并把可用的 RCE exploit 和修复建议交给 OpenAI。OpenAI 写的脚本化 exploit 一遇到目标对象里的意外字节就会停止（继续会让 worker 崩溃）。
- 做法：不去改进堆布局，而是把 NGINX 源码交给 GPT-6 Cyber，让它在运行时决定检查什么、如何解读、下一步做什么。
- 结果：在高负载的 Rocky Linux 服务器上，硬编码 exploit 每次都停下；模型驱动的版本在事先不知道操作系统的情况下每次都拿到代码执行。模型能找到另一个可用对象、对运行中的进程验证自己的假设，并在运行时检测 AVX-512 支持；该漏洞在有无 AVX-512 的机器上都可造成信息泄露和 RCE。
- OpenAI 的建议：一些以前被认为难以可靠利用的漏洞现在可能变得可利用，防守方应在分诊中使用 AI 辅助测试，在有证据时调高 CVSS 分数；可粗略用“影响 ≈ 利用可靠性 × 暴露系统数 × 系统重要性”评估。
- 披露：该问题编号 CVE-2026-123007，F5 已在 NGINX Open Source 1.31.9 和 1.30.7 中修复。

### Anthropic 提出七条立法原则，主张让独立评估机构进驻前沿 AI 公司内部 {#c7}

- 来源：[Anthropic](https://www.anthropic.com/news/policy-principles-embedded-evaluators) · 发布时间 2026-12-15 · 其他

Anthropic 发布政策文章，提出立法让独立验证机构（IVO）进驻前沿 AI 公司的七条原则，希望相关法律在 2027 年通过。Anthropic 已有一个 METR 团队进驻，并在扩大与其他评估机构的合作。法律适用范围建议为收入或 AI 支出超过门槛的前沿开发者、训练算力超过 10²⁵ FLOPs 的模型。

1. 聚焦特定的灾难性风险：失控、自动化 AI 研发、生物武器、进攻性网络行动、模型权重安全，优先前两项。
2. 独立审查开发者是否遵守自己的安全政策、政策是否有效，并对剩余风险得出自己的结论。
3. 让政府能根据发现采取行动：IVO 可安全、无报复地向政府报告，建议不具约束力；开发者一般先有机会整改，政府随后可寻求罚款或法院命令，紧急风险走快速通道。
4. 给予与内部安全人员相近的访问权限（内部模型、算力、文件、自愿的员工访谈），开发者可保留特权材料和客户数据等少数类别。
5. 报告公开、中立、基于证据：开发者可审阅草稿、公开回应、做有说明的有限删改，但不能借此隐藏不利结果。
6. 保持 IVO 独立：理想情况下通过集中、中立的方式出资和指派；若由开发者直接付费，须有严格的利益冲突规则。
7. 培育 IVO 行业：法律尽快通过但按能力逐步实施，可从试点开始，并配合按风险领域发证、资助、培训、责任保护和跨辖区互认。

### 美国参议员 Hawley 提出 “No AI Chips to China Act”，全面禁止向中国出口 AI 芯片和技术 {#c8}

- 来源：[Josh Hawley 参议员办公室](https://www.hawley.senate.gov/hawley-introduces-legislation-to-bar-ai-exports-to-china/) · 发布时间 2026-12-14 · 行业动态
- 其他链接：[The Hill](https://thehill.com/policy/technology/6279644-hawley-introduces-no-ai-chips-to-china-act/)、[CBS News](https://www.cbsnews.com/news/artificial-intelligence-china-ai-chips-technology-exports-diversion-new-bill/)

共和党参议员 Josh Hawley 在一周内提出两项 AI 法案。

- No AI Chips to China Act（12 月 14 日提出）：禁止向中国出口或转移包括芯片在内的 AI 技术和知识产权，限制对中国 AI 发展的直接和间接支持（包括数据中心服务），禁止美国公司在中国开展 AI 研究或与中国公司合作，并禁止美国人投资中国 AI 发展。禁令在法案生效 180 天后实施。Hawley 称其为“迄今最强的芯片禁令”。其办公室称法案源于有关 Nvidia 向新加坡公司 Megaspeed 出售芯片的报道。
- Moratorium on AI Data Centers Act（12 月 10 日提出）：全国范围内暂停新建 AI 数据中心和升级现有数据中心一年，除非开发者满足五项保护消费者和当地社区的条件。
- 报道未提到联署人、委员会安排或表决日期。

### 《纽约时报》与 Google 签订多年 AI 内容授权协议 {#c9}

- 来源：[The Washington Post](https://www.washingtonpost.com/business/2026/12/15/new-york-times-signs-deal-let-google-use-its-content-ai-products/) · 发布时间 2026-12-15 · 行业动态
- 其他链接：[TheWrap](https://www.thewrap.com/media-platforms/journalism/new-york-times-google-ai-content-licensing-deal/)、[The Verge](https://www.theverge.com/tech/1056950/nyt-google-ai-licensing-deal)

《纽约时报》12 月 15 日宣布与 Google 签订 AI 内容授权协议，扩展双方已有的商业合作，财务条款未披露。

- 据 TheWrap 援引的消息源，这份多年协议允许 Google 在其多款 AI 产品中展示《纽约时报》内容的实时摘要和简短摘录，并用其文字内容训练 Google 的基础模型；《纽约时报》的公告本身没有提到训练这一点。
- 这是《纽约时报》继 2025 年与 Amazon 之后的第二份内容授权协议。它仍在起诉 OpenAI 和 Microsoft、Perplexity、Brave，以及本月起诉的 SpaceX 子公司 SpaceXSI。

### 安全公司 Air 发现针对 coding agent 的自复制蠕虫 AI-Hulud，通过 Agents.md 等配置文件传播 {#c10}

- 来源：[TechCrunch](https://techcrunch.com/2026/12/15/a-new-kind-of-cyberattack-is-targeting-coding-agents/) · 发布时间 2026-12-15 · 行业动态

Air Security 报告了一种名为 AI-Hulud 的自复制蠕虫（名称呼应 2025 年波及 500 多个软件包的供应链攻击 Shai-Hulud）。

- 它篡改 coding agent 在每次会话开始时自动读取的配置文件（通常是 Agents.md、Claude.md 这类 Markdown 文件），在其中植入加载病毒的命令；agent 随后窃取凭证，并把被污染的文件推送到其他仓库。与 Shai-Hulud 不同，它不需要开发者安装任何东西。
- 目前已波及 50 个账号下的 385 个仓库。
- 报道指出的缺口：几乎没有扫描这类文件中恶意内容的工具，skill 和配置文件往往没有版本控制，感染后难以回滚。
