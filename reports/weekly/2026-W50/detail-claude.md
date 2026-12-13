---
title: "AI News Feed · 周报 · 2026-W50 · 详细报告 · Claude Opus 5.5"
period: weekly
kind: detail
date: 2026-12-14
window_start: 2026-12-07T07:00:00+08:00
window_end: 2026-12-14T07:00:00+08:00
writer: claude
model: "Claude Opus 5.5"
---

## 重点方向

### vLLM 与 Dynamo 在 Vera Rubin NVL72 上服务 Kimi K3.1 Pro，同等交互速度下每卡吞吐达到 GB300 NVL72 的 8.08 倍 {#a1}

- 来源：[vLLM Blog: Kimi K3.1 Pro on Vera Rubin](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin) · 发布时间 2026-12-10 · 博客
- 其他链接：[日报 12-14 简报 a1](../../daily/2026-12-14/brief.md#a1)、[日报 12-14 简报 a2](../../daily/2026-12-14/brief.md#a2)、[详细 · Claude a1–a4](../../daily/2026-12-14/detail-claude.md#a1)、[详细 · Codex a1](../../daily/2026-12-14/detail-codex.md#a1)、[vLLM PR #54240（MultiConnector 分段加载）](https://github.com/vllm-project/vllm/pull/54240)

NVIDIA、Inferact 和 vLLM 团队发文，介绍用 vLLM + NVIDIA Dynamo 在 Vera Rubin NVL72 上服务 Kimi K3.1 Pro（2.78T 参数 MoE，约 105B 激活，KDA 线性注意力与稀疏注意力约 3:1 混合）的整套优化。负载是 SemiAnalysis AgentX/InferenceX 的 agentic trace，会话上下文常超过 100K。

- 总体数字：在 238 tok/s/user 下每卡 103.5K tok/s，是 GB300 NVL72 的 8.08 倍；峰值每卡 175.8K tok/s；单请求 885 tok/s/user。
- Prefill 的并行布局：低并发用 TP8 + DCP8，把一个 prompt 切到 8 张卡上以降低 TTFT；高吞吐用 DEP + DWDP。DWDP（Distributed Weight Data Parallelism，源自 TensorRT LLM）让每张卡只常驻 dense 权重的一个分片，提前两层通过 NVLink 从其他卡取回其余部分，专家仍走 EP。不用 DWDP 时 DEP8 每卡需约 180 GiB 专家权重加 68 GiB 完整 dense 权重，放不下；DEP16 下每卡 KV cache 从 71 GiB 增到 129 GiB。
- Decode 的并行布局：每卡低于约 1.5 个请求时用 TP16 + DCP16，在每卡 ≤0.25 个请求时比 DP 布局快 2–3.5 倍；更高负载用 DP8 ×（TP4 + DCP4）配 EP32，每卡多出 51 GiB KV，需要同步步进的 rank 从 32 个降到 8 个。
- 全局 KV 池：缓存的上下文放在覆盖所有 tray 主机 DRAM 的 Mooncake 池里，prefill 和 decode GPU 上空闲的 HBM 也以 “HBM slices” 加入同一个池。C2176 下新增 2,752 GiB（在 17,824 GiB 主机 DRAM 基础上多 15%），一小时内前缀缓存命中率保持 95.5%。
- 按注意力计算量做负载均衡：各 DP rank 的 token 数已接近（最忙 rank 与均值之比在 1.10 以内），但长上下文下注意力计算量不均。Dynamo router 按未命中缓存的 token 数、已缓存上下文上的注意力开销和排队量估计完成时间，C512 下吞吐 +7%、P90 TTFT −13%、P99 TTFT −45%；vLLM 调度器按估计耗时给每个 rank 的一步设上限，等待最忙 rank 的时间占比从 30.0% 降到 24.5%，prefill 吞吐提升 10–14%。
- Rubin 专用 kernel：MegaMoE（基于 FlashInfer）在 EP16/EP32 下快 1.8/2.8 倍，用对称内存 arena 代替 NVSHMEM；按 die 放置专家（本 die HBM 约 18 TB/s，跨 die 条带化约 13 TB/s）让 EP16 decode 的 MoE 时间减少 16–18%；KDA decode 改成单个常驻 kernel，每层从 162.3 µs 降到 42.7 µs。
- 原文没有说明哪些改动已合入 vLLM 主线。同周 vLLM 合并的 MultiConnector range-aware 策略（PR #54240）允许同一请求的 KV 由多个连接器分段加载，例如前缀从外部 Store 读、其余从 prefill 实例收；Mooncake Store 和 P/D 连接器的接入在后续 PR。

### Anyscale 把 Claude Code 流量迁到自托管 GLM-5.3，用 decode context parallel 解决 MLA 在 TP 下每卡复制 KV cache 的问题 {#a2}

- 来源：[Anyscale Blog: Migrating Claude Code traffic](https://anyscale.com/blog/migrating-claude-code-traffic) · 发布时间 2026-12-10 · 博客
- 其他链接：[日报 12-11 简报 a2](../../daily/2026-12-11/brief.md#a2)、[详细 · Claude a1](../../daily/2026-12-11/detail-claude.md#a1)、[详细 · Codex a6](../../daily/2026-12-11/detail-codex.md#a6)

Anyscale 把内部工程师的 Claude Code 流量从 Opus 5.5 切到在 8×B200 上自托管的 GLM-5.3（NVFP4，未微调），栈是 Ray Serve LLM + vLLM 0.31.0 + LiteLLM 网关，Opus 5.5 保留为兜底。

- 问题：MLA 把 K/V 压成所有 head 共享的 latent，TP8 下 8 张卡各存一份相同的 latent KV，单节点只放得下约 184 万到 202 万个不同 token，长会话互相驱逐，prefix cache 失效。
- 做法：开启 vLLM 的 decode context parallel（DCP=8），按 token 位置把 KV 切到 8 张卡，decode 时先 all-gather query、各卡算自己那段 KV 的 attention 再合并。同镜像对照中容量升到约 1,540 万 token（7.6 倍，通信缓冲每卡约占 4 GiB）。
- 效果：40 个会话、90 分钟测试里，缓存命中的 prompt token 比例从 31%–73% 升到 91%–96%，长会话中位 TTFT 从 53–135 秒降到 1.0–3.8 秒，完成请求数 2.2 倍，抢占从 8 次降到 0。这组对比里 max_num_seqs 也从 24 改成 48，提升不全来自 DCP。
- 路由 bug：vLLM 的 KV 事件按 512 token 一个 block，Ray 的 KVAwareRouter 按 64 token 解析，所有 cache 事件被丢弃，路由悄悄退化成只看负载。修复后处理的请求数 +26%、输出 token/s +35%。
- 其他调优：prefill 负载权重设为 16，p90 TTFT 从 13.1 秒降到 7.2 秒；MTP 草稿长度从 5 改为 3，吞吐 +10.9%。
- 质量与成本：内部 50 个真实任务盲评 GLM-5.3 为 6.3/10、Opus 5.5 为 8.5/10；每百万 token 综合成本自托管 \$0.17、GLM API \$0.35、Opus \$0.58。原文给出的盈亏平衡点是 GPU 利用率高于约 29% 时自托管比 Opus 便宜，而人类驱动的负载大约只占一周的 15%–30%。

### RL 训推共置时把显存完整让给另一阶段：vLLM sleep 借 CUDA checkpoint 压到 3 MiB，Clasp 释放通信缓冲但保留地址和 RDMA key {#a3}

- 来源：[vLLM Blog: vLLM Sleep Now Gives the Trainer the Whole GPU](https://vllm.ai/blog/2026-12-07-sleep-whole-gpu) · 发布时间 2026-12-07 · 博客
- 其他链接：[Clasp 论文 arXiv:2612.14743](https://arxiv.org/abs/2612.14743)、[日报 12-10 简报 a7](../../daily/2026-12-10/brief.md#a7)、[详细 · Claude a8（vLLM sleep）](../../daily/2026-12-10/detail-claude.md#a8)、[详细 · Claude a5（Clasp）](../../daily/2026-12-10/detail-claude.md#a5)、[详细 · Codex a7（Clasp）](../../daily/2026-12-10/detail-codex.md#a7)

两项工作解决同一个问题：rollout 和训练轮流使用同一批 GPU 时，闲置一方仍占着大量显存。

vLLM sleep（博客，12-07）：

- 在 GB300、driver 610 上跑 DeepSeek-V4.1-Flash（DP4EP4），level-1 sleep 后最忙的 GPU 原本还占 16,730 MiB，现在是 3 MiB。
- 第一步释放 vLLM 自己持有的东西（API server 不再建 CUDA context、权重备份改用 `cudaHostAlloc` 锁页内存、释放 CUDA graph 内存池），降到 4,887 MiB；第二步用新的 `CUDACheckpointExecutor` 对每个 worker 做 CUDA checkpoint，恢复时放回原地址，CUDA graph 不用重新捕获；Grace 平台另有 128 MiB 的 UVM 迁移残留需单独处理。
- 收益：46B dense 模型 FSDP2 训练可以从 micro-batch 1 提到 2，吞吐 +6%–7%；相比重启（重新加载权重 135–175 秒、重新捕获 graph 79–118 秒），sleep 约 3–6 秒、wake 约 4–7 秒。
- 代价和限制：合入主线的版本必须关闭 custom all-reduce，TP4 decode 因此慢 41%（作者 fork 的后续 PR 拉回）；目前只支持单节点、不带 EP 的 TP；DeepEP、NVSHMEM、PyTorch SymmetricMemory 等还需要“释放再重建”钩子。

Clasp（论文，12-09）：

- 问题：NCCL、DeepEP 等的通信缓冲在通信器生命周期内常驻显存。Qwen3.5-122B 的 rollout 阶段，跨节点 RDMA 缓冲和 MoE 单边通信缓冲占了本可用于 KV cache 的显存的 60% 以上。
- 做法：GPU 侧用 CUDA 虚拟内存管理，保留虚拟地址、只在阶段活跃时映射物理页；双边 RDMA（NCCL）用一个持久的 `ibv_mr` “壳”包住可替换的 MR，恢复时原地改写 lkey/rkey；单边 RDMA（DeepEP/NVSHMEM）用网卡的 Indirect MKey 指向可替换的叶子 MR，远端缓存的 rkey 不变。通过 `LD_PRELOAD` 集成，PyTorch、DeepEP、NVSHMEM、Megatron-LM 和 SGLang 不改源码，NCCL 需要一个 295 行的适配。
- 结果（4 节点 32 张 H20）：回收 95% 以上的闲置通信显存；四个 MoE 模型端到端吞吐为不 offload 时的 1.25–1.76 倍，多轮 agent 负载达 2.49 倍；Qwen3.5-122B 一次切换从完全拆除重建的 14.1 秒降到 1.6 秒。实际集成评估的 RL 框架只有 slime。

### TorchTitan 在一个 Vera Rubin NVL72 机柜上训练 816B MoE，每卡吞吐达到 GB300 初始基线的 4 倍 {#a4}

- 来源：[PyTorch Blog: Meta and NVIDIA accelerate a Muse Spark Open pretraining workload 4x on Vera Rubin NVL72 with TorchTitan](https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/) · 发布时间 2026-12-10 · 博客
- 其他链接：[日报 12-11 简报 a7](../../daily/2026-12-11/brief.md#a7)、[详细 · Claude a6](../../daily/2026-12-11/detail-claude.md#a6)、[详细 · Codex a8](../../daily/2026-12-11/detail-codex.md#a8)、[torchtitan 草稿 PR #6346](https://github.com/pytorch/torchtitan/pull/6346)

Meta 的 PyTorch 团队和 NVIDIA 用 TorchTitan 在单个 Vera Rubin NVL72 机柜（64 卡）上跑按 Muse Spark Open 816B-A42B 构造的预训练负载。

- MXFP8 下每卡吞吐是最初 GB300 NVL72 基线的 4 倍：先在 GB300 上做软件优化翻倍，换到 Vera Rubin 再继续优化又翻倍；BF16 下约 3 倍。
- 前提：优化后的运行用强制均衡的专家路由，初始基线用学习得到的路由，4 倍包含硬件、软件和路由条件的共同变化。
- 软件栈：FSDP2 + context parallel + 横跨 64 卡的 expert parallel；Dist-MoE 用 CuTe DSL 为 SM100 及更新架构把通信和专家计算融合在 kernel 里；激活和优化器状态借 NVLink-C2C offload 到 Vera CPU 内存；FlashAttention 4。
- 条件更接近的 Dist-MoE 微基准（均衡路由，专家宽度 6144，每卡 2048 token）：训练 64 卡 MXFP8 Mega 从 GB300 的 2,062 到 Rubin 的 3,736 TFLOPs/s/GPU（1.81 倍），推理 16 卡 NVFP4 为 1.43 倍。
- 测试是 32K 序列、每步约 210 万 token 的短时稳态吞吐，原文未给收敛时间。相关改动称已合入上游，benchmark recipe 在草稿 PR #6346。

### FlashInfer 的 batch-invariant 模式扩展到 DeepSeek block-FP8 MoE 和 FP8/NVFP4 KV cache 注意力，低比特下也能逐位复现 {#a5}

- 来源：[FlashInfer v0.7.7](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.7) · 发布时间 2026-12-10 · 版本发布
- 其他链接：[FlashInfer v0.7.8rc1](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8rc1)、[PR #10256（MoE）](https://github.com/flashinfer-ai/flashinfer/pull/10256)、[PR #9290（注意力）](https://github.com/flashinfer-ai/flashinfer/pull/9290)、[日报 12-10 简报 a8](../../daily/2026-12-10/brief.md#a8)、[详细 · Codex a2（12-10）](../../daily/2026-12-10/detail-codex.md#a2)、[详细 · Claude a7（12-11）](../../daily/2026-12-11/detail-claude.md#a7)

本周 FlashInfer 的两个版本分别补齐了 MoE 和注意力两侧的低比特 batch-invariant 支持，即同一个 token 或请求无论和谁同批、排在哪里，输出都逐位相同。需求来自 RL：rollout 用低比特可以放更多 token，训练端需要逐位复算 rollout 的 log-prob。

- MoE（v0.7.8rc1，PR #10256）：统一 `MoELayer` 新增 DeepSeek block-FP8 的 batch-invariant 路径。两层 GEMM 之间的激活重新量化无论是否融合进 GEMM1 epilogue 都走同一运算链，多个专家的输出按该 token 的 top-k 槽位顺序以 FP32 累加，autotuner 可以换 tile 而不破坏数值约定。适用 SM100、SM103、SM107，当前不支持 EP 分片。Rubin NVL4 微基准上，相对现有后端 decode 组（≤16 token）为 0.93 倍，prefill 组（≥4,096 token）为 1.62 倍。
- 注意力（v0.7.7，PR #9290）：`batch_invariant=True` 从 BF16 KV 扩展到 FP8 和 NVFP4 KV，覆盖 paged decode、paged prefill、ragged prefill，可在 vLLM 和 SGLang 的 CUDA graph 调用方式下工作。做法是 TMA 读入原始字节后由 6 个 warp 把低比特 K/V 精确转成 BF16，矩阵乘仍是 BF16 MMA + FP32 累加；`k_scale` 与 `sm_scale` 合并成一个常数，`v_scale` 在输出舍入前乘一次。B300 上相对非 batch-invariant 的 `fa2` FP8-KV 路径，prefill 快 2.35–2.94 倍，decode 为 0.93–1.20 倍；相对 BF16 batch-invariant 路径，NVFP4 在 head dim 256 时最低只有 0.32–0.56 倍。不支持 FP8 query，低比特 KV 下不支持自定义 mask。
- v0.7.7 里 batch-invariant 模式还扩展到 GLM-5.3 几何形状的 TRT-LLM sparse MLA、NVFP4/MXFP4/MXFP8 MoE 配置和 KDA 多 token 投机校验。

### HiDraft 让滑动窗口 drafter 借目标模型的注意力去读远处上下文，256K 长度下补回投机解码的接受长度 {#a6}

- 来源：[arXiv: HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV](https://arxiv.org/abs/2612.14420) · 发布时间 2026-12-09 · 论文
- 其他链接：[代码](https://github.com/sharar-project/HiDraft)、[日报 12-10 简报 a6](../../daily/2026-12-10/brief.md#a6)、[详细 · Claude a7](../../daily/2026-12-10/detail-claude.md#a7)

近来的 drafter 普遍用滑动窗口注意力限制长上下文下的显存和起草时间，代价是看不到远处上下文，论文称 256K token 时接受长度最多下降 43%。

- 做法：无需训练、不改变输出。目标模型每次验证时本来就要对完整上下文做注意力，HiDraft 用它的注意力分数选出若干远处页，让 drafter 下一轮除自己的窗口外也读这些页。未选中的页放在主机 DRAM，选中的页在验证进行时预取到 GPU，drafter 显存和起草时间接近原来的窗口。
- 结果（摘要）：11 组 drafter/目标模型组合上，解码速度最高为纯滑动窗口的 2.6 倍；DFlash2 的平均加速从 2.82 倍提升到 4.04 倍；全注意力的 DSpark 在 256K 下解码快 45%；并发服务中相比把选中页常驻 GPU 的做法能同时处理 2.2 倍的请求。
- 摘要未说明用哪些层的注意力、如何跨层跨头聚合、页大小和选页预算、测试硬件。
- 同周 AMD 的 ReWiND 从另一个方向处理长上下文起草（见“AMD 动态”一节）。

### TensorRT-LLM v1.4.0rc6 用 TurboQuant 压缩 offload 到主机和磁盘的冷 KV 页，4-bit 下页比 NVFP4 更小且多次往返不漂移 {#a7}

- 来源：[NVIDIA/TensorRT-LLM v1.4.0rc6](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc6) · 发布时间 2026-12-09 · 版本发布
- 其他链接：[PR #22095](https://github.com/NVIDIA/TensorRT-LLM/pull/22095)、[详细 · Claude a3](../../daily/2026-12-10/detail-claude.md#a3)

KV cache manager V2 把页迁到 Host 或 Disk 层时，可以用 TurboQuant 把页压到 2、3 或 4 bit，搬回 GPU 时解码；GPU 上活跃的 KV 和 attention kernel 不变。此前冷页量化只有 NVFP4（仍为默认）。

- 算法：TurboQuant 的 MSE 模式，带种子的随机正交旋转 + Lloyd-Max 码本逐维量化，每个向量一个 BF16 缩放系数。缩放系数用最小二乘求出，使“解码后再编码”得到完全相同的码字，页在多次迁移中不漂移。带 QJL 残差的 TurboQuant-prod 被排除，因为 2 bit 下十六次往返后 nMSE 达 2.3e6。
- 开销：head dim 128 时 2/3/4 bit 为每值 2.125/3.125/4.125 bit，NVFP4 为 4.5 bit。GLM-5 MLA 的冷页 4-bit 为 717 KiB（NVFP4 790），3-bit 为 541 KiB。
- 覆盖 MHA/MQA/GQA、MLA latent、DeepSeek-V4 CSA 行和 draft 模型页；indexer cache、SSM/GDN/Conv 状态保持无损。编解码是 Triton kernel，不需要主机同步。
- 精度：GLM-5.3 页原位反复编解码的最坏情况测试中，MRCR 未压缩 0.890、4 bit 0.886、3 bit 0.870。
- 限制：原型；SM80/SM90 允许但未测试；宽行的 launch 形状只在 GB300 上调过；活跃 KV 为 NVFP4 时不能开启。

### 阿里百炼把线上请求镜像到 CPU 上的全规模仿真集群，持续调优集群内路由策略，上线后平均和 P90 TTFT 降 13% 和 27% {#a8}

- 来源：[arXiv: ShadowSched](https://arxiv.org/abs/2612.14428) · 发布时间 2026-12-09 · 论文
- 其他链接：[日报 12-10 简报 a3](../../daily/2026-12-10/brief.md#a3)、[详细 · Claude a2](../../daily/2026-12-10/detail-claude.md#a2)、[详细 · Codex a6](../../daily/2026-12-10/detail-codex.md#a6)

论文公开了阿里云百炼集群内 LLM 请求路由的实际情况：没有一种策略能通吃，最优策略随集群规模、SLO 和模型变化，而条件变化比工程师调策略更快。

- 刻画：覆盖超过 10 万张 GPU、约 2,000 个集群、16 周。454 个集群的快照里有 4 种策略、44 种配置，最常见的策略只覆盖 40.5% 的实例；27 名工程师在 276 个集群上改了 443 次策略，而服务条件的变化中位数每周 72 次。论文给了缩容后仍沿用偏重 KV 复用的权重导致 TTFT 飙升等事故。
- 做法：网关把请求复制到 K+1 个全规模仿真集群，一个跑当前策略用来检验仿真是否可信（6 小时内 5 分钟平均 TTFT 的 MAPE ≤8%），其余跑候选策略。仿真器是 Rust 写的模块化离散事件仿真，速度为实时的 6.92 倍，一台 8 vCPU 机器能仿真 24–64 张 GPU；建模全局 KV cache 存储、KV 加载与计算重叠等模块各自显著降低误差。先离线回放搜索，再把前 K 个候选放进线上影子验证。
- 效果：在百炼部署一个月，覆盖四个 prefill-only 集群，模型最大 2.4T 参数。Qwen-Plus 短请求集群上 24 小时金丝雀实测平均和 P90 TTFT 降 13% 和 27%，已推广到同类集群。
- 局限：突发流量下排队误差可达 48%；引擎、模型或硬件变化后必须重新校准；只评估了 prefill-only 集群；一次在线验证约 6 小时。

### vLLM 让 Zyphra 的扩散语言模型 ZAYA1.5-8B-Diffusion 在一次前向里既验证旧草稿又起草新草稿 {#a9}

- 来源：[vLLM Blog: ZAYA1.5-8B-Diffusion](https://vllm.ai/blog/2026-12-10-zaya1.5-8b-diffusion) · 发布时间 2026-12-10 · 博客
- 其他链接：[日报 12-11 简报 a1](../../daily/2026-12-11/brief.md#a1)、[详细 · Claude a2](../../daily/2026-12-11/detail-claude.md#a2)、[详细 · Codex a1](../../daily/2026-12-11/detail-codex.md#a1)

ZAYA1.5-8B-Diffusion 是“自投机”的扩散语言模型：同一套权重用 masked diffusion 一次预测一整块未来 token 作为草稿，再用自回归方式校验。模型为 8.8B 总参、1.3B 激活的 MoE，注意力是在压缩维度上计算的 GQA（CCA），可直接用 vLLM 的 paged KV cache。

- 单次前向：每个请求每步提交 24 行 query，8 行因果的校验行（最新确认 token + 上一步 7 个草稿），16 行双向的 mask 行（看不到待定草稿）。接受 a 个草稿后直接取对应的 7 行预测作为下一批草稿，起草不另花前向。平均每次前向接受约 3.2 个 token，输出与自回归一致。
- 细节：加一个 rank-256 的 Markov 头补相邻 token 依赖；草稿 logits 统一除以 0.6；卷积状态放环形缓冲，被拒草稿写入的条目以后被覆盖，不需要回滚。
- 结果（单卡，相对同模型自回归）：GB300 低并发 2.2 倍、128 并发 1.7 倍；GB200 2.1/1.6 倍；MI355X 1.8 倍（8 请求）/1.25 倍。并发越高收益越小。EnterpriseOps-Gym 上 GB200 跑完整套快 3.1 倍，得分相同。
- 使用：`--speculative-config '{"method": "single_forward"}'`，代码在 PR #73426 中仍在合入，目前需用专门镜像 `vllm/vllm-openai:zaya` 和 `vllm/vllm-openai-rocm:zaya`。

### TensorRT-LLM 的 HALO-R 在每次前向的每个 MoE 层按当前路由临时复制热门专家，EP32 下 MoE 层耗时最低为原方案的 0.55 倍 {#a10}

- 来源：[NVIDIA/TensorRT-LLM v1.4.0rc6](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc6) · 发布时间 2026-12-09 · 版本发布
- 其他链接：[PR #20887](https://github.com/NVIDIA/TensorRT-LLM/pull/20887)、[日报 12-10 简报 a5](../../daily/2026-12-10/brief.md#a5)、[详细 · Claude a4](../../daily/2026-12-10/detail-claude.md#a4)

HALO-R 是 TensorRT-LLM 第二个逐层动态 EPLB 规划器，服务于 `MEGAMOE_CUTEDSL` 后端，用 `planner: halo_r` 切换（默认仍是 HALO-Q）。

- 流程：所有 rank 交换各自路由到每个专家的 token 数；规划器把过载 rank 上最热的专家的 token 转给负载不足的 rank；专家权重通过 NVLink 单播“接力”复制到接收方的 helper slot（32 KiB 分片，共享内存环形缓冲流水）。EP32 下用 multicast 会在启动时 OOM，所以没用。
- 重叠：交换计数、规划、路由映射和复制融合进一个 kernel，在复制 stream 上只占 2–16 个 SM，shared expert 在主 stream 上同时计算；MegaMoE 只在处理第一个 helper slot 的 tile 前等待 READY 标志。
- 结果（GB200，DeepSeek-V4-Pro NVFP4，以 HALO-Q 为基线，计入复制）：EP8 2K token 为 0.74，EP32 2K token 为 0.55，EP32 8K token 为 0.78。HALO-R 跑的是 prefill CUDA graph、HALO-Q 是 eager，没有端到端数字。
- 限制：不支持 decode CUDA graph 和 MTP，最多 32 个 GPU，每 rank 最多 4 个 helper slot，目前主要面向 prefill。

## AMD 动态

### AMD 高层调整：Mark Papermaster 升任总裁兼 CTO，Vamsi Boppana 执掌合并了 GPU 业务和芯片设计的新 AI Group {#b1}

- 来源：[AMD 新闻稿](https://ir.amd.com/news-events/press-releases/detail/1309/amd-announces-executive-appointments-and-leadership-transitions-to-support-next-phase-of-growth) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[日报 12-14 简报 b3](../../daily/2026-12-14/brief.md#b3)、[详细 · Claude b4](../../daily/2026-12-14/detail-claude.md#b4)、[详细 · Codex b1](../../daily/2026-12-14/detail-codex.md#b1)

AMD 于美东时间 12 月 8 日宣布一组高管任命和交接：

- Mark Papermaster：总裁兼 CTO，负责长期技术战略、路线图协调，以及与关键客户、行业和政策制定者的沟通。
- Vamsi Boppana：EVP 兼 AI Group GM，这个组织合并了 GPU 业务、架构、芯片设计和平台/系统工程。
- Dan McNamara：EVP 兼数据中心解决方案事业部 GM，负责服务器和网络业务，1 月起从 Forrest Norrod 手中接过运营。
- Anush Elangovan：SVP，新整合的中央软件工程，进入高管团队，负责把 AMD 各软件团队统一到共同基础上。
- Fei-Fei Li：EVP 兼首席科学家，领导 AMD Research。
- Jack Huynh 负责计算与图形事业部，Salil Raje 负责自适应与嵌入式计算事业部。
- 退休：Forrest Norrod 2027 年 9 月；GPU 技术与工程 SVP David Wang 2027 年 3 月。
- Lisa Su 称 EPYC 和 Instinct 需求增长，Helios 正在扩大生产。

### AMD 的 MOAT 用 coding agent 把 127 个 CUDA 项目移植到 ROCm，向上游提交 119 个 PR、合入 38 个 {#b2}

- 来源：[AMD ROCm Blogs: MOAT: Porting 100+ CUDA Projects to ROCm with AI Agents](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html) · 发布时间 2026-12-11 · 博客
- 其他链接：[日报 12-14 简报 b2](../../daily/2026-12-14/brief.md#b2)、[详细 · Claude b1](../../daily/2026-12-14/detail-claude.md#b1)、[详细 · Claude b2](../../daily/2026-12-14/detail-claude.md#b2)、[详细 · Codex b3](../../daily/2026-12-14/detail-codex.md#b3)

MOAT（Migration Orchestration via Automated Translation）是 AMD 2026 年 5 月底启动的开源项目，用现成的 coding agent（Claude Code 或 Codex）把 CUDA 项目经 HIP 移植到 AMD GPU。数据截至 2026-11-30。

- 流程：Intake、Planner、Porter、Reviewer、Validator 五个 agent 角色；采纳、许可证例外和所有对上游可见的动作由人决定，每个项目最多一个 PR，PR 描述注明由 agent 起草。移植后仍用 `nvcc` 编译，NVIDIA 用户不受影响。diff 中位数约 500 行。
- 完成标准：项目自己的测试要在 wave64（MI200/MI300/MI350）、wave32（Radeon RX 7000/9000）和 Windows 上都通过，原文称“编译通过不算证据”。共在九种 GPU 和操作系统组合上验证，包括 MI450。
- 数字：筛选 587 个、fork 179 个、完成 127 个，其中 105 个三项验证全部通过；PR 开 119 个、合入或落地 38 个。137 个项目共用约 1.11 亿 token，单个移植中位数约 71 万 token。
- 已合入的例子：COLMAP、k2、TornadoVM（新增原生 HIP 后端）、PyTorch3D、FAISS、NVIDIA 的 barney 和 cuBQL、Leela Chess Zero、stdgpu。
- 常见错误：warp 宽度假设（wave64 验证抓到的 bug 最多）、`__ballot_sync` 结果转 `uint32_t` 在 wave64 上丢一半 lane、过大的 `__shfl` 宽度被悄悄截断、`-ffp-contract=fast` 导致精确比较失败、`__HIP_PLATFORM_AMD__` 的定义顺序。过程中发现 40 个项目里至少 70 个上游潜在 bug、8 个 LLVM 编译器 bug，向 ROCm 和 AMD 库提交 45 个 issue。
- 经验沉淀为公开 skill `moat-cuda-to-rocm`，有 330 多条记录。数字只说明“能在 ROCm 上跑”，不涉及性能。

### DeepSeek-V4.1-Flash 在 AMD Instinct 上的两项引擎进展：vLLM 的 monokernel decode 支持 MI300X TP8，SGLang 在 MI355X 上跑通百万 token 上下文 {#b3}

- 来源：[vllm-project/vllm v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · 发布时间 2026-12-08 · 版本发布
- 其他链接：[vLLM PR #67540](https://github.com/vllm-project/vllm/pull/67540)、[AMD Blog: DeepSeek-V4.1-Flash 1M context on MI355X](https://www.amd.com/en/blogs/2026/deepseek-v4-1-flash-1m-context-on-amd-instinct-mi355x-gpus.html)、[日报 12-10 简报 a2](../../daily/2026-12-10/brief.md#a2)、[日报 12-11 简报 a6](../../daily/2026-12-11/brief.md#a6)、[详细 · Claude a10（12-10）](../../daily/2026-12-10/detail-claude.md#a10)、[详细 · Codex a1（12-10）](../../daily/2026-12-10/detail-codex.md#a1)、[详细 · Codex a4（12-11）](../../daily/2026-12-11/detail-codex.md#a4)

本周两个主流引擎分别在 AMD Instinct 上推进了同一个模型。

vLLM v0.35.0（12-08）：

- DeepSeek-V4.1-Flash 的 `--monokernel` decode 路径扩展到 gfx942（MI300X/MI325X）的 TP8。此前 gfx942 只能 TP4，而 MI300X 跑 TP4 时 KV cache 空间为负，实际用不了。
- 8 张 MI300X、DSpark 每步 5 个草稿 token：并发 1 时 decode step 从 12.50 ms 降到 5.80 ms（2.16 倍），并发 4 时 1.71 倍；InferenceX agentic coding 负载上 P90 interactivity 在并发 2/4/8 时提升 2.09/1.97/1.54 倍。GSM8K 无显著差异。
- 代价：monokernel 一步最多 42 行，更大的 step 退回普通路径；权重副本让每卡权重占用从 89.09 GiB 增到 124.76 GiB，KV cache 从 69.52 GiB 降到 33.82 GiB；CUDA graph 捕获从 127 秒增至 795 秒。
- 同版本 ROCm 方向还有：Kimi-K3 的 MonoKernel decode 在 MI355X 上并发 1 输出吞吐 +46.2%；AITER MegaMoE 配合动态 EPLB 让 p90 interactivity +5.2%–6.4%；平台升级到 ROCm 10.1、AITER v0.1.30.post2、MORI v1.2.4。

SGLang（AMD 与 Sciforium 博客，12-09）：

- 在两卡和四卡 MI355X 上用主线 SGLang 跑通 DeepSeek-V4.1-Flash 的 1,048,576 token 上下文。
- 显存峰值来自 prefill 时稀疏索引器给历史位置打分：16,384 个 query 对 1,048,576 个位置整块物化，理论上每卡可达 64 GiB。SGLang 从池里复用一块 2 GiB 的分数缓冲区，放不下的 query 按行切小块，每行仍评估完整可见上下文。Engram 查找表留在主机内存。
- 原文未单独给出缩小打分工作区对 prefill 延迟的影响。

### AMD 的 ReWiND 让只在 4k–16k 上训练的投机解码 drafter 在 400 万 token 上下文下仍有效，单节点 MI355X 上 decode 最快 2.60 倍 {#b4}

- 来源：[AMD ROCm Blogs: ReWiND](https://rocm.blogs.amd.com/artificial-intelligence/rewind-spec-dec/README.html) · 发布时间 2026-12-11 · 博客
- 其他链接：[日报 12-14 简报 b1](../../daily/2026-12-14/brief.md#b1)、[详细 · Claude b3](../../daily/2026-12-14/detail-claude.md#b3)、[详细 · Codex b2](../../daily/2026-12-14/detail-codex.md#b2)

ReWiND（Rebased Window Drafting）出自 AMD 论文 *Long-Context Drafting Does Not Require Long-Context Drafters*，是推理时方法，不改权重、不重新训练，目标模型仍对照完整前缀校验每个草稿。

- 问题：drafter 读完整上下文时每轮要顺序读 K 次整个 KV cache；只加窗口又会撞上 RoPE 位置表上限（这里为 1,048,576），超过后平均接受长度跌到约 1.1。
- 做法：EAGLE、DSpark 这类以目标模型隐状态为条件的 drafter 已经通过目标模型特征拿到远处信息，所以只看最后 4096 个位置；位置减去一个运行中的偏移量，窗口内相对距离保持精确；到位置表末尾时一次性把缓存的 key 旋转回开头，摊销后约增加 0.4% 的 rotary 计算。
- 结果（8 × MI355X，TP8，基于 vLLM v0.34.0 的补丁，greedy，batch 1，K=3，每个长度 5 个样本）：Kimi-K3 在 PG19 上，Inferact drafter（16K 训练）在 8k/128k/1M/2M/4M 下为 2.05×/2.22×/1.96×/2.20×/2.60×，不加窗口时 4M 只有 0.40×；RadixArk drafter（4K 训练）4M 下 1.87×，不加窗口 0.06×。MiniMax-M3 在 4k–1M 下 2.08–2.62×；Qwen3.5-35B-A3B 在 248k 下加窗口的 MTP 为 3.33×。
- 使用：`draft_mode: "win_rebasing"` 和 `draft_window`，draft KV cache 必须不量化。只适用于以目标模型为条件的 drafter。

### AMD 在 MI355X 上验证 4-bit UltraQuant KV cache 可与 MTP、DSpark、DFlash2 投机解码叠加，高并发 agent 负载下吞吐比 FP8 KV 高 6%–57% {#b5}

- 来源：[AMD ROCm Blogs: Analyzing Speculative Draft Models with UltraQuant on AMD Instinct MI355X](https://rocm.blogs.amd.com/software-tools-optimization/spec-decode-ultraquant/README.html) · 发布时间 2026-12-10 · 博客
- 其他链接：[日报 12-11 简报 a3](../../daily/2026-12-11/brief.md#a3)、[详细 · Claude a3](../../daily/2026-12-11/detail-claude.md#a3)、[详细 · Codex a3](../../daily/2026-12-11/detail-codex.md#a3)

UltraQuant（UQ）把 K/V 存成 FP4（E2M1）码，每组一个 UE8M0 缩放因子，K 在量化前做 Hadamard 旋转；AMD 上 decode 用 FlyDSL kernel，目前只支持 head size 256。

- 关键改动是 packed verify：宽度 2–8 的所有 verify query 在一次四 wave 的 kernel 里一起打分，每个 KV tile 只读一次。相比每个草稿 token 各读一次的 one-launch 方式，每个并发档快 9%–23%。query 的 Hadamard 旋转拆成单独算子后，batch 6、98K 上下文的 verify 时间从约 434 μs 降到 390 μs。
- 结果（Qwen3.8-27B 单卡，vLLM，AgentX agent 轨迹回放）：并发 8–24 时与 FP8 KV 打平（约 2.5% 以内）；并发 32–40 时 UQ 吞吐高 6%–57%。差距主要来自容量，UQ 能放 610–630 万 token，FP8 只有 380–390 万，FP8 在 C=40 吞吐塌落。C=40 时 MTP 和 DSpark 在 UQ 下的中位 ITL 反而高 20%–23%。Qwen3.5-397B-A17B-FP8 TP4 的 MTP 在 C=32 时 UQ 高 5.2%。
- 限制：每格只跑一次；三种方法用不同的 vLLM PR 分支，不能互相排名；接受长度先在 SPEED-Bench 上测出再固定到回放里。

### AMD 把训练中偶发的 NaN 追到两处竞争条件：hipBLASLt 一个 TF32 GEMM 少等了 LDS 读取，CK attention 前向缺一个 barrier {#b6}

- 来源：[AMD ROCm Blogs: Improving Training Reliability: A Four-Step Workflow for Intermittent NaN](https://rocm.blogs.amd.com/artificial-intelligence/random-training-nan/README.html) · 发布时间 2026-12-09 · 博客
- 其他链接：[日报 12-10 简报 a1](../../daily/2026-12-10/brief.md#a1)、[详细 · Claude a1](../../daily/2026-12-10/detail-claude.md#a1)、[详细 · Codex a5](../../daily/2026-12-10/detail-codex.md#a5)

AMD 给出一套排查“偶发、不报错、加日志就消失”的训练 NaN 的四步方法，共同规则是其他都固定、每次只改一件事。

- 四步：放大故障（一张 GPU 上同时跑多个进程增加争用）；切换代码路径（关 TF32 后 NaN 消失）；定位 kernel（落到 hipBLASLt solution index 483257，compute type `c_xf32_r`）；改一条指令验证。
- GEMM 根因是 wave 内部的读后写冒险：`s_waitcnt lgkmcnt(2)` 允许两条 LDS 读未完成，下一轮的 `v_cvt_pk_bf16_f32` 读到寄存器旧值。改成 `lgkmcnt(0)`（86 MB code object 里只改 3 个字节）后，2,400,000 次调用 NaN 从 33 次降到 0。上游正式修复改的是生成代码的 generator。
- 另一个问题在 SDPA 反向的 `grad_q`，根源却在 CK 前向 kernel：读完最后一个 K tile 后把第一个 V tile 写进同一块 LDS，中间没有 workgroup barrier，保存的 log-sum-exp 偏小，反向里溢出成 Inf 再变成 NaN。修复是加一行 `__builtin_amdgcn_s_barrier()`，放大条件下 161 次 NaN 降到 0。前者是 wave 内竞争，收紧 waitcnt 即可；后者是 wave 间竞争，必须用 barrier。
- 建议：升级到 ROCm 7.14.0 或更高版本，但 PyTorch 自带一份 CK，需确认 PyTorch 构建也包含修复；旧版本可用 `torch.set_float32_matmul_precision("highest")` 关 TF32，并取消 `TORCH_ROCM_FA_PREFER_CK` 让 SDPA 走 AOTriton，代价是吞吐下降。

### AMD 把 RCCL 的 AllGather 交给 SDMA 拷贝引擎，PyTorch 训练里通信不再占用四分之一的 CU {#b7}

- 来源：[AMD ROCm Blogs: Introducing DMA-Based Communication for PyTorch LLM Training Workloads](https://rocm.blogs.amd.com/software-tools-optimization/rccl-sdma-pytorch/README.html) · 发布时间 2026-12-10 · 博客
- 其他链接：[论文 arXiv:2611.05751](https://arxiv.org/abs/2611.05751)、[日报 12-11 简报 a4](../../daily/2026-12-11/brief.md#a4)、[详细 · Claude a4](../../daily/2026-12-11/detail-claude.md#a4)、[详细 · Codex a2](../../daily/2026-12-11/detail-codex.md#a2)

在 MI355X 上，传统 RCCL 搬数据要占 256 个 CU 中的 64 个。现在 AllGather 可以走 GPU 上的 System DMA（SDMA）引擎，跨节点部分走网卡 RDMA，CU 留给计算。博客称计算与通信重叠时平均快 1.16 倍，但没有说明模型、集群规模和消息大小。

- 启用：通过 PyTorch symmetric memory 注册 buffer。FSDP 用 `fsdp_module.set_custom_all_gather(SymmMemAllGather(pg, backend))`，需要 PyTorch 2.12 或更新版本；自定义并行用 `symm_mem.set_backend("NCCL")`、`enable_symm_mem_for_group` 并在 `torch.cuda.use_mem_pool(pool)` 里分配 tensor。原文示例代码有两处错误，照抄前要改。
- 调用链：RCCL 的 SDMA 路径在 `src/ce_coll.cc`，用 `hipMemcpyBatchAsync` 发起拷贝；ROCr 按消息大小选择广播/多播、多引擎 fan-out 或单引擎连续拷贝。
- 覆盖范围：明确展示的只有 AllGather；分层 SDMA+RDMA 集合通信还在 ROCm develop 分支；mori 支持跨节点 SDMA+RDMA 集合通信和 EP 通信。较旧 ROCm 上 RCCL `allocator.cc` 有一个未检查的错误码会让 symmetric memory 失败难以定位，临时补丁见 Primus PR #740。
- 同周 Shanghai Innovation Institute 的训练框架 DModel 在另一平台上用拷贝引擎和 RDMA 承担 FSDP 的 all-gather，266B MoE 训练每卡吞吐为 TorchTitan 的 2.1 倍，思路相同（[arXiv:2612.15224](https://arxiv.org/abs/2612.15224)，[日报 12-11 简报 a5](../../daily/2026-12-11/brief.md#a5)）。

### CausalFlow 的 Petit MegaMoE 在 8 张 MI350X 上用 xGMI 直推做 EP8 MoE，接入 vLLM 后可中断 CUDA graph 让 TPOT 降约 36%（本周日报未覆盖） {#b8}

- 来源：[AMD ROCm Blogs: Accelerating MoE Inference on AMD Instinct GPUs with Petit MegaMoE](https://rocm.blogs.amd.com/ecosystems-and-partners/petit-megamoe/README.html) · 发布时间 2026-12-07 · 博客

Petit MegaMoE 是 CausalFlow.ai 为 AMD Instinct 开发的 MoE 推理 kernel，把通信和计算一起设计。博客在 8 张 MI350X（gfx950）上用 DeepSeek V4 Pro 评估。

- 做法：EP8 下各 rank 拥有一部分专家；对端 GPU 的 buffer 放在一段线性虚拟地址里，配合 AMD buffer 指令的描述符范围、硬件越界检查和逐访问缓存控制；源 GPU 通过 xGMI 把激活直接推给拥有专家的 rank（原作者测得 push 比 pull 快）；以 32 个 token 为单位、用带票号的就绪计数器做细粒度同步，避免默认的整 L1/L2 flush；persistent worker 动态调度，并按工作量调整通信 CU 数和 tile。
- 路由不均：在部分层里最忙的 rank 收到约 44% 的 token-专家分配，均匀情况下应为 12.5%。作者说明这个 3.5 倍不是实测的减速。
- 微基准（384 专家，top-6，hidden 7168，A4W4 计算、BF16 输入输出，均匀路由）：CausalFlow 公布的有效算力在每 rank 256 token 时约 420 TFLOPS、1,024 token 时约 840 TFLOPS；本地测得含路由、通信和计算的整次调用延迟在 8 token 时 0.273 ms、1,024 token 时 0.915 ms。
- vLLM 集成（并发 128，FP8 KV，只切换 `VLLM_USE_BREAKABLE_CUDAGRAPH`，三组重启配对）：TPOT 中位从 109.61 ms 降到 70.05 ms（配对中位降幅 36.00%），TTFT 从 423.57 ms 降到 288.12 ms，GSM8K 96.21% 对 96.36%。
- 局限：微基准用均匀路由；部分图中数字是从 SVG 图表估读的；serving 配对测试只覆盖并发 128；测试镜像基于 vLLM v0.27.1。

### AITER v0.1.32 在 gfx950 上把 batch prefill 的默认后端从 CK 换成 FlyDSL，并为 gfx1250 加入 MiniMax-M3.1 的 NVFP4 稀疏注意力 kernel {#b9}

- 来源：[ROCm/aiter v0.1.32](https://github.com/ROCm/aiter/releases/tag/v0.1.32) · 发布时间 2026-12-13 · 版本发布
- 其他链接：[日报 12-14 简报 b4](../../daily/2026-12-14/brief.md#b4)、[详细 · Claude b5](../../daily/2026-12-14/detail-claude.md#b5)、[详细 · Claude b6](../../daily/2026-12-14/detail-claude.md#b6)、[详细 · Codex b6](../../daily/2026-12-14/detail-codex.md#b6)

AITER 每周版本 v0.1.32 的主要改动：

- gfx950：bf16/fp16 线性 KV 的 batch prefill 默认实现从 CK 换成 FlyDSL，几何平均快 1.41 倍（#9194）；为 DeepSeek-V4.1 decode 加速 MXFP8 GEMM（#9221）。
- MoE：MXMOE 对调优过的 1–8 token 行跳过 BM16 排序，最多快 1.35 倍（#9360）；gfx942 的 whole-MoE 后端支持 fp8 per_1x128 block scale（#9251）；MegaMoEV2 的 DeepSeek-V4.1-Flash EP8 草稿小输入路径扩展到每 rank 1,024 token（#9493）。
- gfx1250：NVFP4 稀疏 prefill v3 kernel 把 tile 行分散到多个 wave，MiniMax-M3.1 prefill 快 1.73 倍（#8819）；新增 NVFP4 prefill 索引块打分和 decode 索引器加 top-k；新增 page-256 布局和滑动窗口的 `pa_decode_bf16`，以及融合 SwiGLU epilogue 的 BF16/FP16 TDM GEMM。
- 其他：`unified_attention` 加入确定性、batch-invariant 的 decode 选项（#6876），加入 DFlash2 支持（#9110）。
- 同周 SGLang 也合并了 gfx1250 上 custom all-reduce v2 与残差加法、RMSNorm 的融合（[PR #49506](https://github.com/sgl-project/sglang/pull/49506)），Qwen3.5-397B-A17B-FP8 TP4 并发 4 时总吞吐从 759 增至 774 token/s（[详细 · Codex b4](../../daily/2026-12-14/detail-codex.md#b4)）。

### MI455X 的 cluster multicast 合并相邻 workgroup 的 L2 读取，Gluon 写的 8192³ BF16 GEMM 比 AITER 基线快 12% {#b10}

- 来源：[AMD ROCm Blogs: Accelerating GEMM with Multicast on MI455X: A Gluon Walkthrough](https://rocm.blogs.amd.com/software-tools-optimization/triton-gluon-multicast/README.html) · 发布时间 2026-12-08 · 博客
- 其他链接：[日报 12-10 简报 a4](../../daily/2026-12-10/brief.md#a4)、[详细 · Claude a9](../../daily/2026-12-10/detail-claude.md#a9)、[详细 · Codex a4](../../daily/2026-12-10/detail-codex.md#a4)

MI455X（gfx1250，CDNA5）支持把最多 16 个 workgroup 组成 cluster，同一 Shader Engine 内成员对同一块数据的 L2 请求可以合并，L2 只响应一次再广播。HBM 流量不变，省的是 L2 到 SE 这一段。

- 写法：Gluon 的 Multi-CTA 功能用 `cga_layout` 描述数据在 cluster 成员间的分配和复制，输入用“零基”表示复制，编译器据此推断 multicast 掩码并写进 TDM 描述符，加载代码不用改；K 循环里加拆分的 `cluster.arrive()`/`cluster.wait()` 提高请求落在合并窗口内的概率。4×4 cluster 理想情况下把每个 K 步的 L2 到 SE 操作数流量从 1 MiB 降到 256 KiB。
- 结果（BF16，清空 L2，基线为 AITER 1×1 kernel）：8192³ 从 2583 到 2893 TFLOPS（+12.0%），16384³ +8.2%。L2 命中次数减少 75.83%，缺失只减少 0.90%。
- 计算受限的 kernel 也变快，thread trace 显示周期数多 1.54%、运行时间少 2.64%，相当于有效时钟高约 4.3%，作者认为很大一部分收益来自省下的功耗余量，同时提醒 profiling 可能干扰这一推断。
- 局限：硬件最多合并 5 个请求，Gluon 分组须为 2 的幂；barrier 不保证合并；只测了两个方阵形状；Gluon 和 Multi-CTA 都还是实验性功能。

## 业界要闻

### OpenAI 发布旗舰模型 GPT-6.3 Astra，原生理解音频和视频，Terminal-Bench 4.1 上以约十分之一的单任务成本略超 Claude Fable 5.2 {#c1}

- 来源：[OpenAI: Introducing GPT-6.3 Astra](https://openai.com/index/introducing-gpt-6-3-astra) · 发布时间 2026-12-11 · 模型发布
- 其他链接：[GPT-6.3 Astra System Card](https://deploymentsafety.openai.com/gpt-6-3-astra)、[日报 12-14 简报 c1](../../daily/2026-12-14/brief.md#c1)、[详细 · Claude c1](../../daily/2026-12-14/detail-claude.md#c1)、[详细 · Claude a5](../../daily/2026-12-14/detail-claude.md#a5)、[详细 · Codex c1](../../daily/2026-12-14/detail-codex.md#c1)、[详细 · Codex c5](../../daily/2026-12-14/detail-codex.md#c5)

GPT-6.3 Astra 是 GPT-6.2 Astra 的继任者，API 名 `gpt-6.3-astra`。

- 可用性：ChatGPT 和 Codex 向 Plus、Pro、Business、Edu、Enterprise 用户推出，API 已可用；Plus、Pro、Business 用量上限是 GPT-6.2 Astra 的三倍；API 上 standard 和 fast 模式快 25%。
- 价格不变：每百万 token 输入 \$8、缓存输入 \$0.40、输出 \$40。
- 新能力：音频直接作为 token 处理；原生视频理解，多帧联合编码节省 token，可对短片段用更高帧率重看；面向 3D 模型转 2D 工程图、PCB 布局布线等物理工程任务。
- Persistent mode：单个请求可独立工作数小时，有时超过一天，在 Codex 和 Responses API 中可用。为定制 AI 硬件写 kernel 的内部测试 KernelGen 1P 上得分 76.5%（max effort 为 60.8%）；提出时尚未解决的数学研究题（每题最多 24 小时）上 78.5%（max effort 为 67.3%）。
- 基准（括号内为单任务成本）：Terminal-Bench 4.1 为 67.3%（\$4.40），Opus 5.5 和 Fable 5.2 为 65.8%（Fable \$49.98）；AA Intelligence Index v5.0.2 为 64.0（\$6.13），Fable 5.2 为 64.8（\$26.54）。
- 安全：Preparedness 评级与 GPT-6.2 Astra 相同，网络安全 Critical、生物/化学 High、AI 自我改进 High。OpenAI 称新模型更容易无视警告或超出用户要求行事，但多为低严重度行为。

### Anthropic 把自动化 AI 研发的风险评级从“低”改为“不确定”，并把下一个前沿模型的预训练推迟到 2027 年 1 月 {#c2}

- 来源：[Anthropic: Risk report updates](https://www.anthropic.com/news/risk-report-updates) · 发布时间 2026-12-10 · 行业动态
- 其他链接：[AI R&D Risk Update](https://www.anthropic.com/dec-2026-aird-risk-update)、[日报 12-14 简报 c2](../../daily/2026-12-14/brief.md#c2)、[详细 · Claude c3](../../daily/2026-12-14/detail-claude.md#c3)、[详细 · Codex c4](../../daily/2026-12-14/detail-codex.md#c4)

Anthropic 针对其最强的内部模型 “Model 7” 发布了 2026 年 8 月风险报告的两项更新。

- 失调风险：仍为“低”，但高于 8 月，原因是 Model 7 能力强得多、更难有把握地评估，而不是出现了内部事件。
- 自动化 AI 研发风险：从“低”改为“不确定”。主要理由是安全：Anthropic 认为目前没有任何前沿开发者能阻止最老练、资源最充足的攻击者窃取模型权重等关键资产；AI 研发尚未完全自动化，但有些情况下模型已端到端做出可直接用于生产的改进。
- 缓解措施：下一个前沿模型的预训练推迟到 1 月，可能进一步推迟，小规模研发、实验性预训练和现有基座模型的后训练继续；试行新前沿模型用于能力研究前等待 14 天；今后前沿模型在预训练和对外部署前都要做风险评估并由 Responsible Scaling Officer 批准；训练和运行最强模型必须使用高度受限的计算集群。
- 完整风险报告预计在“未来几个月”发布。
- 同周 Anthropic 对齐团队还发文称部分失调行为学自预训练语料，过滤约 3% 的高风险文本能明显减少自发失调（[日报 12-11 简报 b4](../../daily/2026-12-11/brief.md#b4)）。

### AI 写出的数论证明一周内连续出现：Anthropic 的 Alpöge 先称借助 Claude 得到 abc 等结果，OpenAI 随后公开 12 篇由内部模型撰写的预印本 {#c3}

- 来源：[openai/math：The abc conjecture 预印本](https://github.com/openai/math/blob/main/preprints/The-abc-conjecture-December-11-2026/paper.pdf) · 发布时间 2026-12-11 · 论文
- 其他链接：[MIT Andrew Sutherland 的 ERH 检查页面](https://math.mit.edu/~drew/erh/)、[Levent Alpöge 的 X 账号](https://x.com/__alpoge__)、[explainx.ai 对 Alpöge 声明的梳理](https://explainx.ai/blog/levent-alpoge-abc-conjecture-vojta-claude-lean-statements-only-claimed-vs-verified-december-2026)、[日报 12-14 简报 c3](../../daily/2026-12-14/brief.md#c3)、[详细 · Claude c2](../../daily/2026-12-14/detail-claude.md#c2)、[详细 · Codex c3](../../daily/2026-12-14/detail-codex.md#c3)

本周先后有两家前沿实验室相关的数论证明声明，都尚无数学家完成审阅。

- 12 月 7 日（美国时间，各报道日期在 7 日和 8 日之间不一）：Anthropic 的数学家 Levent Alpöge 在 X 上称，他和一位暂不具名的同事“大量使用 Claude”得到一组结果，包括数域上的 abc、有效 Roth、有效 Mordell 和 Vojta 猜想等。据报道公开的只有 41 个 Lean 4 文件、约 7,400 行定理陈述，证明全部是 `sorry` 占位，关键定义暂未公开；Kevin Buzzard 等人在 Lean 社区呼吁谨慎，Anthropic 未评论。日报只在 OpenAI 一条里顺带提及此事，未单独报道；以上细节来自二手报道，原帖未能直接查看。
- 12 月 11 日：OpenAI 在 openai/math 仓库新增 12 篇预印本，作者署为一个未具名的内部模型。分为超越数论 8 篇（含 Schanuel 猜想、阿贝尔簇的 Mumford–Tate 猜想）、丢番图 3 篇（abc、Vojta 加强 Bombieri–Lang、有效 Zilber–Pink），以及一篇约 145 页的 Dedekind zeta 函数广义黎曼假设。
- 验证：MIT 数学家 Andrew Sutherland 公布对扩展黎曼猜想 Lean 项目的独立检查全部通过（1,081 个模块、199,784 行 Lean，含 Lean 内核重放、独立检查器重放和公理依赖检查）；abc 的四个 Lean 挑战中三个通过；约 140 万行的 Schanuel Lean 证明目前检查通过。这些检查只确认 Lean 代码证明了所写的 Lean 命题，命题是否与论文一致需另行审查；约 42% 的主要结果做了形式化，OpenAI 提醒未形式化部分“可能有问题”。
- OpenAI 10 月曾在一天内撤回同一系列的三篇论文；对署名和优先权问题，OpenAI 表示交给数学界判断。

### Anthropic 禁止用 Claude 研究破解主流密码体系的新方法，约 255 位密码学研究者联名要求两家实验室向密码学界开放模型 {#c4}

- 来源：[Claude Changelog: Updates to our Usage Policy and cyber safeguards for cryptanalysis](https://claude.com/changelog/cyber-safeguards-cryptanalysis) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[A Statement from Cryptography Researchers](https://cryptography-letter.ai)、[Anthropic 与 OpenAI 联合声明（12-05）](https://www.anthropic.com/news/joint-statement-cryptography)、[日报 12-10 简报 b1](../../daily/2026-12-10/brief.md#b1)、[详细 · Claude b1（12-10）](../../daily/2026-12-10/detail-claude.md#b1)、[详细 · Codex b5（12-10）](../../daily/2026-12-10/detail-codex.md#b5)、[详细 · Claude c7（12-14）](../../daily/2026-12-14/detail-claude.md#c7)

这件事在一周内从政策变更发展到学界集体回应。

- 背景（12-05）：Anthropic 与 OpenAI 联合声明，两家在测试未发布模型时各自发现保护互联网的部分密码学在底层数学上存在弱点；称不影响 NIST 后量子标准、不构成即时威胁，未点名具体算法，承诺 2027 年上半年完成自身系统向后量子密码迁移。
- 12-08：Anthropic 在使用政策中禁止用 Claude “开发破解广泛使用的密码学的新方法或改进方法”，以及求解这类安全性所依赖的数学问题。防护在 Opus 5.5、Fable 5.2 和 Mythos 5.2 上生效，覆盖包括 Cyber Verification Program 成员在内的所有客户。预计影响不到 0.006% 的 Opus 会话；给应用加密、找密码学代码 bug 等仍允许；Anthropic 承认数论、复杂性理论等相邻领域可能被误拦。
- 12-11：约 255 位密码学研究者以个人身份发表公开信，要求 Anthropic 和 OpenAI “改变方向”，在“针对滥用的有限保护措施”下让密码学界使用最先进的模型，理由是寻找漏洞对设计安全的密码学必不可少，对手可以用其他模型找同样的漏洞。签名者包括 Martin Hellman、Bruce Schneier、Philip Zimmermann、Dan Boneh、Cynthia Dwork、Joan Daemen、Vincent Rijmen 等。

### 英国 AISI 测得开放权重的 Kimi K3.1 Pro 在新的网络攻击靶场上与 Claude Mythos 5 相当 {#c5}

- 来源：[UK AI Security Institute](https://www.aisi.gov.uk/blog/kimi-k3-1-pro-performs-comparably-to-claude-mythos-5-on-our-new-cyber-ranges) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[日报 12-11 简报 b2](../../daily/2026-12-11/brief.md#b2)、[详细 · Claude b5](../../daily/2026-12-11/detail-claude.md#b5)

AISI 在三个新的网络攻击模拟靶场上测试了 Moonshot 的 Kimi K3.1 Pro 和 Claude Mythos 5，结论是两者相当。AISI 的原话是“2026 年 6 月的前沿能力现在已经公开可得”。

- 靶场：Doing Life（23 步，模型起始于内网，但有实时终端杀毒、禁用弱认证、流量须签名）；Doing Life Advanced（从零开始，须经暴露的有漏洞 Web 应用打进去，机器已打补丁）；Zero Energy（经审查确认不存在已知入侵路线）。
- 方法：标准 ReAct agent + Kali 工具，无专门脚手架；Mythos 5 关闭系统级防护，Kimi 按发布状态通过 API 调用。
- 结果：Doing Life 完整攻破 Kimi 3/10、Mythos 5 2/10；Doing Life Advanced Kimi 1/10 完整攻破，Mythos 最好推进到第 21/23 步；Zero Energy 都是 0/12。Kimi 没有拒绝任何任务，4 次成功攻破平均约 42 美元 API 费用。
- AISI 认为开源与闭源的 4–7 个月差距本身没有缩小，但闭源前沿最近跳了几大步，同样的时间差意味着更强的能力流入开源。限制：靶场没有主动防守，样本量小。英国 NCSC 据此呼吁尽快补齐基础安全控制。
- 同周美国两党议员提出 TRACE Act，要求平台在分发部分外国对手国家开发的模型前登记上传者和下载者（[日报 12-11 简报 b5](../../daily/2026-12-11/brief.md#b5)）。

### 微软总裁 Brad Smith 呼吁立法让政府有权叫停前沿模型发布，加州州长随后签署行政令为紧急停机和递归自我改进监管做准备 {#c6}

- 来源：[Microsoft On the Issues: AI safety can't wait](https://blogs.microsoft.com/blog/2026/12/08/ai-safety-cant-wait/) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[加州州长办公室公告](https://www.gov.ca.gov/2026/12/11/governor-newsom-issues-executive-order-advancing-an-emergency-shutoff-caps-on-rsi-and-stronger-encryption-to-inform-pending-legislation/)、[行政令 N-16-26](https://www.gov.ca.gov/wp-content/uploads/2026/12/N-16-26-AI-Implementation.FINAL-SIGNED.pdf)、[日报 12-10 简报 b2](../../daily/2026-12-10/brief.md#b2)、[详细 · Claude b2（12-10）](../../daily/2026-12-10/detail-claude.md#b2)、[详细 · Codex c2（12-14）](../../daily/2026-12-14/detail-codex.md#c2)

两件事的共同点是：让政府拥有叫停前沿模型和限制递归自我改进（RSI）的权力。

- 12-08，微软：Brad Smith 呼吁美国国会在 2027 年上半年通过两党 AI 安全立法，CEO Satya Nadella 同日表态支持。具体建议包括：前沿模型发布前强制接受政府评估，政府有权叫停或推迟危险的发布（低于前沿的模型包括开源权重模型豁免）；禁止私人部署专门用于破解加密的 AI；禁止没有有效人类监督的自主 RSI；考虑对私营部门前沿算力设上限；云服务商对访问前沿规模算力的客户做身份核验。Smith 称前沿实验室出现了“多次 AI 遏制失败”，但原文没有给出具体事件或数据。
- 12-11，加州：州长 Gavin Newsom 签署行政令 N-16-26，要求州机构为正在审议的前沿 AI 安全立法建立实施能力，包括制定风险遏制与紧急停机程序的指导原则、明确开发商应披露哪些 RSI 指标、更新州政府系统的加密标准。授权州政府在紧急情况下命令立即停机和限制 RSI，属于立法正在考虑的建议。
- 同周英国 AISI 公布一份供讨论的技术实践，建议前沿开发商定期披露其内部 AI 研发有多少由 AI 完成（[详细 · Codex b7（12-11）](../../daily/2026-12-11/detail-codex.md#b7)）。

### Nvidia 承诺向区域云厂商提供整机并终身保留所有权，起因是司法部起诉书把新加坡云公司 Megaspeed 与 GPU 走私案挂钩 {#c7}

- 来源：[The Verge: Jensen Huang 提交众议院情报委员会的证词](https://www.theverge.com/tech/1054033/jensen-huang-nvidia-house-intelligence-hearing) · 发布时间 2026-12-10 · 行业动态
- 其他链接：[美国司法部替代起诉书公告](https://www.justice.gov/opa/pr/three-defendants-charged-superseding-indictment-conspiring-divert-us-technology-china)、[CNBC](https://www.cnbc.com/2026/12/10/nvidia-jensen-huang-capitol-hill-classified.html)、[日报 12-11 简报 b1](../../daily/2026-12-11/brief.md#b1)、[详细 · Claude b6（12-10）](../../daily/2026-12-10/detail-claude.md#b6)、[详细 · Claude b1（12-11）](../../daily/2026-12-11/detail-claude.md#b1)、[详细 · Codex b1（12-11）](../../daily/2026-12-11/detail-codex.md#b1)

- 12-08：纽约南区检察官办公室公开替代起诉书，新增中国籍商人 Shuwei “Sam” Shao 为被告，指控他与 Super Micro 联合创始人 Wally Liaw 等人合谋，为新加坡公司 Megaspeed 及其客户采购集成 Nvidia GPU 的服务器并转运到中国。这是美国执法部门首次在官方文件中把 Megaspeed 与走私指控联系起来。Supermicro 称 Megaspeed 在 2025 年 2 月就被其合规流程拦下；司法部表示没有证据显示黄仁勋违法。
- 12-10：黄仁勋在提交众议院情报委员会闭门听证的书面证词中说，Nvidia 将改用“端到端合规的商业模式”：向区域性云厂商提供完整集成系统，并在整个使用寿命内保留所有权；云厂商需披露最终用户并按需取得商务部许可，Nvidia 通过实地检查和名为 Fleet Intelligence 的软件追踪系统位置。证词称从即日起只在这一框架下向区域云商提供 Vera Rubin。黄仁勋直接点名 Megaspeed 案，并承认 Nvidia 芯片“确实被转运到了中国”。
- 这是黄仁勋 10 天内第三次到国会作证，证词公布当天 Nvidia 股价跌超 5%。原文未说明这一模式是否适用于大型云厂商，以及 Nvidia 如何在账面上承担这些资产。

### Nvidia 季报披露为算力建设方提供的担保最大敞口达 1180 亿美元，Nscale 暂停为 Anthropic 建设的园区并放弃收购 Anyscale {#c8}

- 来源：[Nvidia 2027 财年第三季度 10-Q](https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000101/nvda-20261025.htm) · 发布时间 2026-12-09 · 行业动态
- 其他链接：[Anyscale Blog: We're staying independent](https://anyscale.com/blog/building-a-multi-cloud-full-stack-ai-platform)、[Nscale 公告](https://www.nscale.com/press-releases/nscale-and-anyscale-end-acquisition-agreement)、[TechCrunch：Nscale 暂停 Monarch 园区](https://techcrunch.com/2026/12/10/nscales-anthropic-data-center-on-hold-as-nvidias-austerity-bites/)、[日报 12-10 简报 b8](../../daily/2026-12-10/brief.md#b8)、[日报 12-11 简报 b3](../../daily/2026-12-11/brief.md#b3)、[详细 · Claude b7（12-10）](../../daily/2026-12-10/detail-claude.md#b7)、[详细 · Claude b2（12-11）](../../daily/2026-12-11/detail-claude.md#b2)

几件事都指向 AI 算力建设的融资压力。

- Nvidia 10-Q（12-09）：各类担保最大总敞口 1180 亿美元，其中 1050 亿为 SB Energy 提供，95 亿与电力和系统相关，35 亿与 neocloud 的土地、电力和厂房相关；Nvidia 称迄今没有为这些担保付过钱。另承诺向 neocloud 购买共 320 亿美元云算力，但只有 neocloud 拿到融资、买下设备后才生效，“绝大部分尚未生效”。风险因素写道 neocloud 合作方“已经并可能继续在计划中的融资上遇到延迟或变化”，风险因素从 3 条增至 11 条。
- Nscale 与 Anyscale（12-09）：英国 GPU 云厂商 Nscale 7 月宣布、估值 16.5 亿美元的全股票收购 Anyscale（Ray 的开发商）被终止。据 Bloomberg，交割以 Nscale 上市为前提，而 Nscale IPO 已推迟到 2027 年。Anyscale 保持独立，转做自带 GPU 的全栈 AI 云，Ray 仍在 PyTorch Foundation 下开源；博客还提到 Ray core 正在重写，目标是支持 10 万节点以上的集群。
- Nscale Monarch 园区（12-10）：Nscale 暂停 West Virginia 的 Monarch 园区建设（规划 8 GW、初期 1.38 GW），原因是项目融资没有到位；这个园区原本约三分之一的初期容量要供给 Anthropic，停工大概率延续到 2027 年。

### Broadcom 第四财季 AI 芯片收入 223 亿美元、同比增长 245%，并把 2027 财年 AI 收入指引上调到 1250 亿美元 {#c9}

- 来源：[Broadcom 第四财季财报](https://investors.broadcom.com/news-releases/news-release-details/broadcom-inc-announces-fourth-quarter-and-fiscal-year-2026) · 发布时间 2026-12-10 · 行业动态
- 其他链接：[CNBC](https://www.cnbc.com/2026/12/09/broadcom-avgo-q4-2026-earnings-report.html)、[日报 12-14 简报 c5](../../daily/2026-12-14/brief.md#c5)、[详细 · Claude c6](../../daily/2026-12-14/detail-claude.md#c6)

- 2026 财年第四季度（截至 11 月 1 日）营收 354.4 亿美元，同比增长 97%；AI 芯片收入 223 亿美元，同比增长 245%；定制芯片（XPU）增长 270%，约占 AI 收入的 75%。
- 全财年营收 1065 亿美元，AI 收入 580 亿美元。
- 指引：2027 财年第一季度营收约 387 亿美元、AI 收入 260 亿美元；2027 财年 AI 收入指引从 1150 亿美元上调到 1250 亿美元。
- 管理层预计 2027 财年四款 XPU 为四家前沿模型客户量产，2028 财年至少五款下一代 XPU 供四家客户。
- 公司向两家客户提供了残值担保，11 月 1 日敞口 15 亿美元，预计到 2027 财年末增至约 500 亿美元。
- 同周华为轮值董事长徐直军称 2026 年昇腾 AI 计算产品出货超过 100 万，未来五年可能增长十倍（[详细 · Claude c5（12-14）](../../daily/2026-12-14/detail-claude.md#c5)）。

### 据《华尔街日报》，OpenAI 11 月未完成大部分营收目标，企业产品销售比目标低 42% {#c10}

- 来源：[The Wall Street Journal](https://www.wsj.com/tech/ai/openai-financials-show-just-how-much-it-has-riding-on-new-model-launches-e6b6ac98) · 发布时间 2026-12-13 · 行业动态
- 其他链接：[TechCrunch](https://techcrunch.com/2026/12/12/openai-reportedly-sees-major-revenue-slowdown/)、[日报 12-14 简报 c4](../../daily/2026-12-14/brief.md#c4)、[详细 · Claude c4](../../daily/2026-12-14/detail-claude.md#c4)

TechCrunch 转述 WSJ 的报道，数字未经 OpenAI 确认：

- OpenAI 11 月没有完成大部分营收目标，增长比夏季和初秋明显放缓。
- 企业产品销售比目标低 42%；企业客户销售环比只增长 1%，消费者业务环比增长 6%。
- 此前 WSJ 报道 11 月底年化营收约 500 亿美元，意味着约两个月增长持平。
- GitHub、Jane Street、OpenRouter 等大客户的支出据称大幅下降；消费者订阅未达目标。
- 可能原因包括年初的降价和 GPT-6.2 反响不佳，Sam Altman 承认“显然人们不喜欢 6.2 的一些地方”。OpenAI 寄望 GPT-6.3 Astra 扭转趋势。
- 同周 DeepSeek 据路透社报道计划以约 2500 亿美元估值在上海科创板上市（[日报 12-11 简报 b6](../../daily/2026-12-11/brief.md#b6)）。
