---
title: "AI News Feed · 2026-12-10 · 详细报告 · Claude Opus 5.5"
period: daily
kind: detail
date: 2026-12-10
window_start: 2026-12-09T00:09:00+08:00
window_end: 2026-12-10T00:09:00+08:00
writer: claude
model: "Claude Opus 5.5"
---

## 重点方向

### AMD 用四步隔离法把训练中偶发的 NaN 追到两条指令：一个 hipBLASLt TF32 GEMM 的 waitcnt 和一个 CK attention 的缺失 barrier {#a1}

- 来源：[AMD ROCm Blogs: Improving Training Reliability: A Four-Step Workflow for Intermittent NaN](https://rocm.blogs.amd.com/artificial-intelligence/random-training-nan/README.html) · 发布时间 2026-12-09 · 博客

AMD 的这篇博客讲的是一种排查“偶发、不报错、加日志就消失”的训练 NaN 的方法，并用它在 AMD Instinct GPU 上找到了两个真实的竞争条件：hipBLASLt 里一个 TF32 GEMM kernel 的 `s_waitcnt lgkmcnt(2)` 少等了 LDS 读取，Composable Kernel（CK）的 attention 前向 kernel 在复用同一块 LDS 时缺一个 workgroup barrier。两处修复都已进入 ROCm 7.14.0 及以后版本。

现象是：大规模训练偶尔出现 NaN 梯度，同样脚本和数据重跑通常正常，加了插桩以后更难复现。作者用两个判据确认是竞争条件：相同输入得到不同结果；只改变时序（进程数、内存压力、stream 并发、launch 顺序）时 NaN 的出现率随之变化。他们在一个独立的 GEMM 复现程序上量化了这一点：每种配置调用 5,120,000 次，单进程 0 次 NaN/Inf，2 进程 41 次（每次调用 8.0e-6），4 进程 81 次（1.6e-5）。

四个步骤的共同规则是“其他都固定，只改一件事，看 NaN 是否还在”。断点和 printf 会改变 wave 的时序，所以常规调试手段在这里失效。

1. 放大故障：在一张 GPU 上同时跑多个进程以增加争用，让 NaN 稳定出现，这样“没出现”才有意义。
2. 切换代码路径：用配置开关整体切换一条路径。关掉 TF32 后 NaN 消失，打开后重现。这个开关之后也能当临时规避手段。
3. 定位 kernel：列出这条路径实际调用的 kernel，每个单独起作业、一张卡上多副本运行，只保留能复现的那个。结果落到 hipBLASLt 的一个 solution index（483257，compute type `c_xf32_r`）。作者提到 hipBLASLt 之后新增了内置的数值扫描器，可以直接报告产生 NaN 的 GEMM 的 shape、数据类型和 solution，建议先试它。
4. 改一条指令：kernel 是没有源码的预编译 code object，作者直接改二进制里的一条指令，验证后再还原。作者提醒，这样的修改可能只是挪动了时序而没有消除根因，不能在生产中给发布的库打补丁。

GEMM 的根因是单个 wave 内部的读后写冒险：循环顶部的 `s_waitcnt lgkmcnt(2)` 允许最多两条 LDS 读还没完成；上一轮末尾的 `ds_read_b128` 把下一轮的数据预取到 `v[148:151]`；下一轮一开始 `v_cvt_pk_bf16_f32`（把 FP32 打包成 BF16）就读 `v148`/`v149`。GPU 繁忙时这条 load 可能还没回来，打包指令读到的是寄存器里的旧值。修复是把等待改成 `lgkmcnt(0)`，编码上只差一个 bit（`0xC2` 改成 `0xC0`），这条指令出现在三处，所以在 86 MB 的 code object 里只改了 3 个字节；上游的正式修复改的是生成这段代码的 generator。验证结果：4 个 worker 各 640,000 次调用，原版 8 次 NaN/Inf，补丁版 0 次；另外五组配对实验（1、2、4 worker）原版 2,400,000 次调用出现 33 次，补丁版 0 次。

同一流程又找到了另一个不相关的问题：SDPA 反向的 `grad_q` 里出现 NaN。这里的放大手段是 `HSA_DISABLE_CACHE=1`，它让 attention 的 NaN 率提高了 10 到 50 倍，但在 GEMM 上反而起了相反作用，所以作者强调放大手段必须靠测量来选。把 SDPA 路由到 AOTriton 后 NaN 消失，CK 路径仍能复现。虽然 NaN 出现在反向，根源却在 CK 的前向 kernel：它读完最后一个 K tile 后，把第一个 V tile 写进同一块 LDS 缓冲区，中间没有 workgroup barrier，快的 wave 覆盖了慢的 wave 还在读的 K。结果是保存下来的 log-sum-exp 偏小，反向里 `exp(S - LSE)` 在 FP32 下溢出成 Inf，再变成 NaN。作者试过加强 waitcnt，只能降低出现率；把所有等待换成 `s_barrier` 会因为 wave 走不同分支而死锁。最后的修复是在 K 到 V 交接处加一行 `__builtin_amdgcn_s_barrier()`。在放大条件下（6 worker × 12,000 次迭代），原版 161 次 `grad_q` NaN（0.224%），从原始源码重编的对照组 191 次，加 barrier 后 0 次。

两种修复为什么不同：GEMM 是 wave 内部的竞争，一个 wave 读了自己尚未完成的 load，所以收紧 `s_waitcnt` 就对；attention 是 wave 之间的竞争，两个 wave 共享 LDS 而访问没有顺序约束，waitcnt 只管本 wave，必须用 barrier 或分开存储。这也解释了为什么在 attention 上加 wait 只能降低概率。

实际建议：升级到 ROCm 7.14.0 或更高版本。但 PyTorch 自带一份 CK，只升级 ROCm 未必改变你的 PyTorch 实际使用的 attention 代码，需要确认 PyTorch 构建里包含这个修复。旧版本上的规避方法是用 `torch.set_float32_matmul_precision("highest")` 关闭 TF32，以及取消 `TORCH_ROCM_FA_PREFER_CK`（或设为 0）让 SDPA 走 AOTriton，代价是吞吐下降。验证修复时要在第 1 步的放大条件下跑，原文的说法是“单独一次干净的运行不能证明问题已解决”。

### 阿里百炼用 CPU 上的“影子仿真”持续调优集群内请求路由策略，上线后平均和 P90 TTFT 分别降 13% 和 27% {#a2}

- 来源：[arXiv: ShadowSched: Optimizing LLM Scheduling Continually with In-Production Shadow Simulation](https://arxiv.org/abs/2612.14428) · 发布时间 2026-12-09 · 论文

这篇论文第一次公开了大规模 MaaS 平台（阿里云百炼）集群内 LLM 请求路由策略的实际情况：没有一种策略能通吃，最优策略随集群规模、SLO 和模型变化，而集群条件变化得比工程师调策略还快。作者的办法是把线上请求镜像到在 CPU 上运行的全规模仿真集群，在仿真里离线搜索并在线验证候选策略，一天之内完成一轮调优。

先说被调的是什么。论文只讨论集群内路由：每个集群服务一个应用和一个模型，网关把请求交给 router，router 选一个实例。策略分两步，先过滤掉不合适的实例（例如过载的），再给剩下的打分取最高。百炼的打分大多是四个指标的加权和：KV cache 前缀复用偏好、负载、待 prefill 的 token 数、prefill batch 大小。不同策略（P1 到 P4）用了这四个指标的不同子集。

刻画数据覆盖超过 10 万张 GPU、累计约 2,000 个集群、16 周。在 454 个集群的快照里，7 个应用用了 4 种策略、44 种配置，最常见的策略只覆盖 40.5% 的实例。小规模实验说明了原因：在 32 个实例上，为 32 实例调的权重比为 4 实例调的权重在 90% SLO 达成率下多承载 43% 的负载；SLO 收紧时另一种策略（SMetric）比百炼的策略多承载 19%，默认 SLO 下反过来百炼多 14%；为 dense 模型调的权重在 dense 模型上比为 hybrid 模型调的好 30%。策略改动也很频繁：27 名工程师在 276 个集群上改了 443 次，中位数每周 22 次；而服务条件的变化中位数是每周 72 次。论文给了两个事故：一个 GLM-5 集群缩容后仍沿用偏重 KV cache 复用的权重，TTFT 飙升并在第 30 天触发告警；另一个集群自动扩容到 4.9 倍，但过载过滤阈值太松，流量仍然涌向持有缓存的老实例。

ShadowSched 的做法分三部分。

- 影子仿真：网关把请求复制到 K+1 个全规模仿真集群，一个跑当前线上策略，其余 K 个跑候选策略，镜像不在关键路径上。LLM 请求的成本在 GPU，而仿真只用 CPU，所以可以跟线上同规模。可信度检查是看“仿真里的线上策略”是否和真实生产一致：连续 6 小时内，5 分钟平均 TTFT 的 MAPE 不超过 8%。
- 模块化仿真器：基于 CPU、KV cache I/O 和 GPU 事件组成的 DAG 做离散事件仿真。每个模块都对精度有可测的贡献，例如按生产方式跟踪 router 指标把误差从 18.3% 降到 2.2%，建模全局 KV cache 存储把误差从 4,000% 以上降到 25.9%，把 KV cache 加载建模成与计算重叠把误差从 811% 降到 5.5%。按模块定位误差后，coding agent 可以重新校准仿真器；没有模块定位时，agent 会把所有 GPU step 时间整体缩放来过拟合 trace。Rust 实现的仿真速度是实时的 6.92 倍，作者对比的另一个仿真器 Frontier 只有 0.19 倍。一台 8 vCPU、16 GB 的机器能仿真 24 到 64 张 GPU，成本相当于生产主机 vCPU 的 0.63% 到 1.67%。
- 搜索：先在最近一段录制的 trace 上离线回放、自动调参（过滤阈值和权重，可选让 agent 改 router 代码生成新策略），再把前 K 个候选放进线上影子仿真。只有通过可信度检查、并在同样 6 小时内胜过现行策略的候选才会被推荐。论文给的例子是 52 CPU 分钟离线搜索加 6 小时在线验证。

效果：在百炼生产环境部署一个月，覆盖四个代表性的 prefill-only 集群（其中三个是千卡规模），模型最大 2.4T 参数（95B 激活）的 MoE。Qwen-Plus 短请求集群上，仿真预测平均和 P90 TTFT 降 11% 和 25%，24 小时金丝雀实测降 13% 和 27%，该策略已推广到同类集群。Qwen3.8-Max 集群上，策略本身约有 9% 的收益，但它和引擎升级一起上线，升级后重新校准再调优只多出最多 3%，因此没有再单独上线。

局限：排队误差会累积，论文提到一次突发流量下误差达 48%；引擎、模型或硬件变化后必须重新校准，联合并行度和引擎更新需要 18.2 小时；只评估了 prefill-only 集群，跨集群调度留给后续；在线验证一次要约 6 小时，网关开销限制了能同时影子仿真的候选数。

### TensorRT-LLM 给 offload 到主机和磁盘的“冷” KV 页加了 TurboQuant 压缩，4-bit 下页比 NVFP4 更小且多次往返不漂移 {#a3}

- 来源：[GitHub: NVIDIA/TensorRT-LLM v1.4.0rc6](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc6) · 发布时间 2026-12-09 · 版本发布
- 其他链接：[PR #22095](https://github.com/NVIDIA/TensorRT-LLM/pull/22095)、[TurboQuant 论文 arXiv:2504.19874](https://arxiv.org/abs/2504.19874)

TensorRT-LLM v1.4.0rc6 带来一个原型功能：KV cache manager V2 把页迁移到 Host 或 Disk 层时，可以用 TurboQuant 把页压到 2、3 或 4 bit，搬回 GPU 时再解码。GPU 上活跃的 KV cache 和 attention kernel 不受影响，仍是 FP16、BF16 或 FP8。在此之前，这个“冷页量化”只有 NVFP4 一种格式，现在 NVFP4 仍是默认。

“冷页”在这里没有新的判定策略，就是 KV cache manager V2 已经迁出 GPU 的页。V2 管理器里一个页同一时间只在一个层级，所以一个页被搬回 GPU、之后再次被 offload 时会重新编码。这就带来一个 NVFP4 方案里不太突出的问题：多次往返以后误差会不会越积越大。

TurboQuant 是 2025 年的一篇向量量化论文，这里用的是它的 MSE 模式：先用带种子的随机正交（Haar）旋转把向量各维的分布打匀，再用 Lloyd-Max 码本逐维做标量量化，每个向量配一个 BF16 缩放系数。PR 的关键改动是这个系数用最小二乘求出，这使得“解码后再编码”能得到完全相同的码字，页在多次迁移中不会漂移。论文里的另一个模式 TurboQuant-prod 被排除了，因为它附加的 QJL 残差项在往返中误差会累积：2 bit 下一次往返后 nMSE 为 0.55，四次后 16.9，十六次后 2.3e6。2.5 和 3.5 这类分数位宽也因为同样的原因被挪到了另一个草稿 PR。

head dim 128 时，2、3、4 bit 的实际开销分别是每个值 2.125、3.125、4.125 bit，NVFP4 是 4.5 bit。支持 MHA、MQA、GQA 的 K/V，MLA 的 latent（576 宽的行按 256+256+64 存），DeepSeek-V4 的 CSA 行，以及 draft 模型的页。indexer cache、DSA 索引 key、SSM/GDN/Conv 状态这些对精度敏感的部分保持无损。编解码是 Triton kernel，在 KV cache 管理器的 stream 上发射，同一几何形状的所有 buffer 一次 launch，页索引从显存读取，不需要主机同步。

PR 给的冷页大小对比（KiB）：

| 情形 | TurboQuant | NVFP4 |
|---|---|---|
| Llama-3.1-8B，4-bit | 1056 | 1152 |
| GLM-5 MLA，4-bit | 717 | 790 |
| GLM-5 MLA，3-bit | 541 | 790 |
| DeepSeek-V4 CSA | 183 | 220 |

速度方面（GB300，256 页，相对 NVFP4）：普通 K/V 页的搬运受主机链路带宽限制，已达 96% 到 100% 的理论上限，所以耗时大致和页大小成正比，Llama-8B 编解码都约为 NVFP4 的 0.92 倍时间；MLA 和 CSA 的解码在更快的链路上比 NVFP4 慢约 1.1 到 1.25 倍。精度方面，Qwen3.8-Flash-Next-FP8 在未压缩、4 bit、3 bit 下都是 400/400；GLM-5.3-Flash 在 4 bit 下 400/400，3 bit 下 397/400。作者还做了一个最坏情况测试，用测试钩子让 GLM-5.3 的页在原位反复经过编解码再跑 MRCR：未压缩 0.890，4 bit 0.886（在噪声内），3 bit 0.870，3 bit 下误差会在 prefill 分块之间累积。

开启方式是在 `kv_cache_compression_config` 里设 `algorithm: quantization_for_cold_page`、`quant: turboquant` 和 `turboquant_bits`。要求 SM80 或更新的 GPU，活跃 KV cache 为 FP8 时要求 SM89 或更新，活跃 KV cache 为 NVFP4 时不允许开启。限制也写得很清楚：这是原型；SM80 和 SM90 虽被允许但未测试；宽行的 launch 形状只在 GB300 上调过；PR 的 QA 评审认为测试覆盖“需要跟进”。

### TensorRT-LLM 的 HALO-R 在每次前向、每个 MoE 层都重新规划专家副本，EP32 下 MoE 层耗时最多降到原方案的 0.55 倍 {#a4}

- 来源：[GitHub: NVIDIA/TensorRT-LLM v1.4.0rc6](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc6) · 发布时间 2026-12-09 · 版本发布
- 其他链接：[PR #20887](https://github.com/NVIDIA/TensorRT-LLM/pull/20887)

TensorRT-LLM v1.4.0rc6 加入了第二个逐层动态 EPLB 规划器 HALO-R。它不依赖历史统计，而是在每次前向的每个 MoE 层，按这一层当前的路由结果，把过载 rank 上最热的专家临时复制到负载不足的 rank 上，并把复制、规划和 MoE 计算重叠起来。

背景：expert parallel 下，如果路由集中到少数专家，持有这些专家的 rank 就成了整层的瓶颈。EPLB（expert parallel load balancing）的通常做法是把热门专家复制到多个 rank，副本放在预留的“helper slot”里。TensorRT-LLM 原有的规划器 HALO-Q（仍是默认）和 HALO-R 都服务于 `MEGAMOE_CUTEDSL` 这个 MoE 后端，用 `planner: halo_r` 切换。

HALO-R 的流程：所有 rank 先交换各自路由到每个专家的 token 数；规划器从过载 rank 上挑出最热的专家，把它们的 token 转给负载低于均衡值的 rank；被选中的专家权重通过 NVLink 单播“接力”复制到接收方的 helper slot。复制时每个接收方把专家切成 32 KiB 的片，各自从专家所有者那里拉取自己负责的片，再写给所有接收方，读和写通过共享内存环形缓冲流水起来。作者特意没用 multicast store，因为在 EP32 下把每层的 helper 集合绑定到 multicast 对象会在启动时 OOM。

为了不让这一切拖慢主计算，交换计数、规划、路由映射和复制被融合进一个 kernel（`haloRFusedKernel`），在复制 stream 上只占 2 到 16 个辅助 SM（默认 16），同时 shared expert 的 FC12 在主 stream 上用其余 SM 计算。每个 rank 完成复制后发布一个 READY 标志，MegaMoE 只在要处理第一个 helper slot 的 tile 之前等它，token dispatch 和本地常驻专家的计算可以先开始。如果接收方的 slot 里恰好已经有需要的专家，就跳过复制。若某个 peer 超时或路由非法，进程直接 trap，而不是带着错误的规划继续跑。

PR 在 GB200 上用 DeepSeek-V4-Pro NVFP4（61 层）、GSM8K 提示、每 rank 4 个 helper slot 测了逐层 MoE GPU 时间，以 HALO-Q 为基线（比值小于 1 表示 HALO-R 更快，“计入复制”指把复制时间也算上）：

| EP | 每 rank token 数 | 不计复制 | 计入复制 |
|---|---|---|---|
| 8 | 2K | 0.94 | 0.74 |
| 8 | 8K | 1.02 | 0.99 |
| 32 | 2K | 0.76 | 0.55 |
| 32 | 8K | 0.81 | 0.78 |

这些数字要打折看：HALO-R 跑的是 prefill CUDA graph，HALO-Q 是 eager；没有端到端数字；测量来自 PR 较早的版本。辅助 SM 只给 4 个时，HALO-R 比给 16 个慢约 1.62 倍。当前限制包括：不支持 decode CUDA graph，不覆盖 MTP，最多 32 个 GPU，每 rank 最多 4 个 helper slot，EP 必须是 2 到 32 之间的偶数。所以它目前主要面向 prefill 场景。

### Clasp 在 RL 训推共置时释放空闲的通信缓冲区但保留地址和 RDMA key，回收 95% 以上，端到端吞吐最高 2.49 倍 {#a5}

- 来源：[arXiv: Clasp: Communication-Layer Address-Stable Pooling for Colocated RL Post-Training](https://arxiv.org/abs/2612.14743) · 发布时间 2026-12-09 · 论文

在 rollout 和训练轮流使用同一批 GPU 的 RL 后训练里，NCCL、DeepEP 等通信库的缓冲区在通信器的整个生命周期都常驻显存，即使当前阶段根本不用它们。Clasp 在阶段切换时释放这些缓冲区背后的物理显存，同时保持虚拟地址和远端访问 key 不变，下一阶段恢复时不需要重建连接，也不需要重新捕获 CUDA Graph。

问题有多大：论文中 Qwen3.5-122B 的 rollout 阶段，跨节点 RDMA 缓冲和 MoE 的单边通信缓冲占了本可用于 KV cache 的显存的 60% 以上。现有两种办法都不够好：NCCL 上游的 suspend/resume 只释放节点内的缓冲；完全拆除通信器能释放全部，但每次切换都要重建连接、重新捕获 CUDA Graph。

Clasp 的核心是为每个通信组建一个 ClaspPool，按三类介质分别处理：

- GPU 侧：用 CUDA 虚拟内存管理，虚拟地址范围一直保留，只有在阶段活跃时才映射物理页，因此指针不变，CUDA Graph 依然有效。缓冲按用途打标签：SCRATCH 挂起时直接丢弃、恢复时清零；STATEFUL 是小块控制数据，备份到主机内存；SYMMETRIC 要求所有 rank 上基址相同。
- 双边 RDMA（NCCL）：返回一个持久的“壳”对象，偏移 0 处是标准的 `ibv_mr` 头，里面包着可替换的 dma-buf MR。挂起时注销底层 MR、清零 key、释放显存；恢复时重新注册 MR，并原地改写 lkey/rkey。之所以可行，是因为 NCCL 的主机传输线程每次传输都会读 key，所以不需要跨节点重新交换 key。
- 单边 RDMA（DeepEP/NVSHMEM）：远端 GPU 把 rkey 缓存在显存里，key 本身不能变。Clasp 利用网卡内的两级地址转换：一个持久的 Indirect MKey 指向可替换的叶子 MR，通过 loopback QP 上的 UMR 操作更新，ConnectX-5 及以后的网卡无需改驱动。挂起时先用本地失效操作在硬件里禁用 key，再释放页（论文称为“先 fence 后 unpin”）；恢复时先把堆清零，防止回收来的内存误触发“数据已到达”标志。

切换速度靠批量化：同类区域预留连续的虚拟地址，恢复时把相邻区域合并成最大 2 GiB 的 SuperSlab，一次分配、一次映射，其中的 RDMA 缓冲共用一个 MR；有状态数据通过一块可复用的 pinned 主机缓冲一次性来回拷贝。集成方式是约 3.6K 行 C/C++ 运行时加约 2.4K 行 `LD_PRELOAD` 拦截层，NCCL 需要一个 295 行的适配；PyTorch、DeepEP、NVSHMEM、slime、Megatron-LM 和 SGLang 都不用改源码或重编译。实际集成和评估的 RL 框架只有 slime。

实验在 4 节点 32 张 H20（96 GB）、每 GPU 一张 200 Gb/s ConnectX-7、RoCEv2 的集群上进行。四个 MoE 模型（Qwen3-30B、GLM-4.5-106B、Qwen3.5-122B、Qwen3-235B）上端到端吞吐是不做 offload 时的 1.25 到 1.76 倍，完全拆除方案在三个较小模型上反而只有 0.80 到 0.96 倍，上游 NCCL 几乎没有收益。多轮 agent 负载上达到 2.49 倍，此时完全拆除也接近这个数。Qwen3.5-122B 的一次切换从完全拆除的 14.1 秒降到 1.6 秒，KV 容量接近翻三倍。数据面性能和原生相差约 ±2% 以内。

局限：挂起前通信必须已经静默；新的通信库需要写适配并识别其持久状态；AWS EFA 等其他网络需要额外支持；单边模式要求网卡支持 Indirect MKey 和 UMR；NCCL work FIFO 等运行时队列仍然常驻；显存本来就宽裕或阶段很长时收益变小。这项工作和本期 vLLM sleep 一条解决的是同一类问题：vLLM 那边的做法是关掉或在库内重建跨进程映射后对整个进程做 CUDA checkpoint，Clasp 则专门针对通信层，用虚拟地址和网卡 key 的间接层让缓冲区可以“空壳化”。

### TraCT 用 CXL 共享内存同时承担 PD 分离的 KV 交接和机架级前缀缓存，比 LMCache 的平均 TTFT 低 2.6 倍 {#a6}

- 来源：[arXiv: TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack Scale](https://arxiv.org/abs/2612.13607) · 发布时间 2026-12-08 · 论文

SK hynix America 和 Virginia Tech 的这篇论文把 prefill/decode 分离部署中 KV cache 的跨机传输换成了一块多台主机共享的 CXL 内存：prefill 节点把 KV 写进共享池，decode 节点直接从池里读，同一份数据同时充当整机架可见的前缀缓存。难点在于现有 CXL 设备不提供跨主机的缓存一致性和原子操作，作者在软件里补上了这两样。

CXL 是一种基于 PCIe 的互连协议，其中 Type-3 设备是内存扩展器，主机可以像访问普通内存一样按字节访问它。论文用的是一块 128 GB 的 SK hynix Niagara 2.0，CPU 侧测得访问延迟 640 ns、带宽 10.1 GB/s，最多 4 台服务器同时挂载。没有跨主机一致性意味着几类问题：写入可能还停在写方的 CPU cache 里，别的主机读到旧值；读方可能一直用自己 cache 里的旧副本；两台主机改同一个 64 字节 cache line 的不同字段时，后刷回的一方会整行覆盖前者；各主机映射的虚拟基址不同，裸指针跨机无意义。

TraCT 的三个组件分别对应这些问题。

- 两级锁：本机层是放在主机内存里的进程共享 mutex，由硬件一致性保证，确保每个节点最多一个进程去竞争全局锁；全局层的状态放在 CXL 内存里，由一个锁管理线程轮询并按轮转顺序授予。优化版把 512 把逻辑锁打包成一组，每个节点一个 cache line 大小的请求位图（请求方写）和一个授予位图（管理线程写），用 AVX-512 处理位图。这样每个字段只有一个写者，不需要原子操作。
- 软件可见性协议：互相独立更新的字段不共享 cache line（64 字节对齐）；写操作按“flush、fence、更新、flush、fence”，读操作按“flush、fence、读”的顺序（用 `clflush`）；更新时由锁保证只有一个写者。这些步骤被封装进类似 `std::lock_guard` 的 `CXL_lock_guard`。
- 共享对象目录：只发布少数根对象（如前缀索引哈希表），查找返回的是 DAX 偏移，各主机加上自己的映射基址使用；内部的哈希链、淘汰链表全部用偏移表示。

它以 vLLM KV connector 插件的形式接入。前缀索引按 vLLM 的 block token hash 作为 key，条目状态从 `xfer_in_progress` 变为 `valid` 本身就是同步信号，不需要点对点通知。CXL 区域通过 `cudaHostRegister()` 锁定，GPU DMA 可以直接读写 CXL 内存而不经过主机 DRAM 中转。

实验规模不大：每台服务器一张 A6000、Dynamo 0.5.0 加 vLLM 0.10.1.1、DeepSeek-R1-Distill-Llama-8B，所有配置都关闭了 GPU 上的前缀缓存。1P1D、ShareGPT 多轮、100 并发会话下：

| 指标 | TraCT | LMCache | NIXL |
|---|---|---|---|
| 平均 TTFT | 422 ms | 1,086 ms | 894 ms |
| P99 TTFT | 1.61 s | 4.86 s | 原文未给 |
| KV 写入时间 | 0.015 s | 0.474 s | 0.453 s |
| 吞吐（req/s） | 5.45 | 5.61 | 5.52 |
| 平均 ITL | 47.6 ms | 44.6 ms | 45.4 ms |

goodput 约为 LMCache 的 1.9 倍，前缀缓存命中率 63%。2P2D 的 agent 负载（mini-SWE-agent trace，平均 14.6K token 提示）在 16 并发会话时请求吞吐是缓存基线的 1.4 倍，平均 TTFT 比 MooncakeStore 低 3.1 倍。

需要注意的是，作者自己称之为“有限的测试平台”：只有 2 到 4 台服务器和一块设备，机架级的锁扩展性是用逻辑节点模拟的；NIXL 基线经过主机内存中转，不是 GPU 直连，所以并不能说明对 GPU 直连方案的领先幅度；TraCT 在原始吞吐和 ITL 上略逊于 LMCache；集中式锁管理器每次轮询仍有 O(N) 的 flush 开销；论文没有讨论容错。

### HiDraft 让滑动窗口 drafter 借用目标模型的注意力去读远处上下文，256K 长度下补回投机解码的接受长度 {#a7}

- 来源：[arXiv: HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV](https://arxiv.org/abs/2612.14420) · 发布时间 2026-12-09 · 论文
- 其他链接：[代码](https://github.com/sharar-project/HiDraft)

投机解码由一个小的 drafter 先猜几个 token，再由目标模型一次性验证，被接受的 token 越多（接受长度越长）加速越明显，而验证保证输出分布与目标模型一致。长上下文下，drafter 自己的 KV 也会变得很大，所以近来的 drafter 普遍改用滑动窗口注意力来限制显存和起草时间。这篇论文指出代价是：窗口看不到远处的上下文，256K token 时接受长度最多下降 43%。

HiDraft 是一个无需训练、不改变输出（lossless）的改法。关键观察是目标模型每次验证时本来就要对完整上下文做注意力，它的注意力分数天然说明了哪些远处的页对当前位置重要。HiDraft 在每次验证时用目标模型的注意力选出若干远处上下文页，让 drafter 下一轮除了自己的窗口外也读这些页。为了不让 drafter 的显存随上下文增长，它用一个分层的 drafter KV：没被选中的页放在主机 DRAM，被选中的页在验证进行的同时预取到 GPU，所以 drafter 的显存和起草时间仍接近原来的窗口。思路上类似 KV cache offload 加稀疏注意力的组合，只是“选哪些页”的信号来自目标模型而不是 drafter 自己。

摘要给出的结果：在 11 组 drafter 与目标模型的组合上，解码速度最高是纯滑动窗口的 2.6 倍；DFlash2 相对目标模型的平均加速从 2.82 倍提升到 4.04 倍；对使用全注意力的 drafter 也有帮助，DSpark 在 256K token 下解码快 45%；在并发服务中，相比把选中页常驻 GPU 的做法，能同时处理 2.2 倍的请求，单步延迟接近纯窗口。

摘要没有说明的内容包括：用目标模型哪些层的注意力、分数如何跨层和跨头聚合、页大小和每次选取的页数预算、测试硬件和目标模型规模。这些需要读论文正文或代码确认。

### vLLM 的 sleep 借助 CUDA checkpoint 把 GB300 上休眠时残留的 16.7 GB 显存压到 3 MiB {#a8}

- 来源：[vLLM Blog: vLLM Sleep Now Gives the Trainer the Whole GPU, Leaving Just 3 MiB](https://vllm.ai/blog/2026-12-07-sleep-whole-gpu) · 发布时间 2026-12-07 · 博客
- 其他链接：[PR #64186 CUDACheckpointExecutor](https://github.com/vllm-project/vllm/pull/64186)、[PR #67756](https://github.com/vllm-project/vllm/pull/67756)、[issue #59055](https://github.com/vllm-project/vllm/issues/59055)

在 RL 训推共置中，vLLM 会在两次 rollout 之间“睡眠”，把 GPU 让给训练器。这篇博客讲的是如何把睡眠时 vLLM 仍占着的显存清到几乎为零：在 GB300、driver 610 上跑 DeepSeek-V4.1-Flash（DP4EP4）时，level-1 sleep（权重备份到主机、丢弃 KV cache）后最忙的那张 GPU 原本还占 16,730 MiB，现在是 3 MiB。

第一步是释放 vLLM 自己持有的东西，从 16,730 MiB 降到 4,887 MiB：API server 进程不再创建 CUDA context（这部分有 3,410 MiB，全在 GPU0 上）；主机上的权重备份改用 `cudaHostAlloc` 分配的锁页内存；释放 CUDA graph 的内存池。剩下的 4,887 MiB 是 CUDA context、graph 可执行对象和驱动状态，只有 checkpoint 或重启进程才能释放。

第二步是对每个 worker 做 CUDA checkpoint，从 4,887 MiB 降到 3 MiB。CUDA checkpoint 是 NVIDIA 驱动提供的能力：把一个进程剩余的全部显存拷到主机内存，恢复时放回原来的地址，所以已捕获的 CUDA graph 不需要重新捕获。新的 `CUDACheckpointExecutor` 在正常 level-1 sleep 之后对每个 worker 执行它。麻烦在跨进程的“链接”：从其他 GPU 导入的显存和注册给网卡的缓冲不能被 checkpoint。合并进主线的版本通过关闭 custom all-reduce、NVLS（NVLink SHARP，交换机内的归约）和对称内存来避开这些链接；作者的 fork 则在 checkpoint 前释放链接、保留地址，恢复后重建。NCCL 通信器用 `--enable-nccl-comm-suspend` 挂起，NCCL dev 分支新增了 `ncclCommSuspend(comm, NCCL_SUSPEND_GPU)`，会释放 peer 映射并在恢复时于同一地址重建。最后剩下的 3 MiB 不属于任何进程，是 UVM 驱动为这张 GPU 保留的状态，只要主机上有进程初始化过 CUDA 就会存在。

第三步处理 Grace 平台特有的 128 MiB 残留。Grace 上 GPU 通过 CPU 页表访问主机内存，NUMA balancing 和内存回收会改写这些页表项，GPU 再访问这类可分页内存时会缺页，UVM 驱动可能把页迁到 GPU 上，一次占用 64 × 2 MiB 并持有到进程退出。修复包括：权重加载改用 allocator 层面的 pinned staging（加载器原来反复复用同一块可分页临时内存）；worker 设置 NUMA 内存策略；以及驱动参数 `uvm_disable_sam_migration=1`，后者在 132 次采样中都只剩 3 MiB，但需要在每台主机上重新加载内核模块。

收益和代价：在 46B dense 模型、FSDP2、序列长度 8,192 的训练中，vLLM 睡眠时占 16.3 GiB 只能用 micro-batch 1（每 GPU 3,041 token/s），降到 3 到 129 MiB 后可以用 micro-batch 2（3,257 token/s），提升 6% 到 7%；释放超过 12.6 GiB 之后再多释放收益不到 1%。和重启相比，重启要 135 到 175 秒重新加载权重，加上 79 到 118 秒重新捕获 118 个 CUDA graph；用 checkpoint 后从第二个周期起 sleep 约 3 到 6 秒、wake 约 4 到 7 秒。gsm8k 精度不变。最大的代价是关掉 custom all-reduce 让 TP4 decode 慢了 41%（6.02 vs 4.26 ms/token），fork 里的后续 PR 把它拉回到 4.20 ms。

目前主线只支持单节点、不带 expert parallel 的 TP，driver 610，且必须关闭 custom all-reduce；NVLS 要等 NCCL 侧的 PR 合入；跨节点 NCCL 对称内存因 FABRIC 内存在恢复后无法重新导入而必须关闭；DeepEP、NVSHMEM、PyTorch SymmetricMemory 和会向网卡注册内存的 KV connector 都还需要类似的“释放再重建”钩子。博客里列出的 PR 有一部分已合入，一部分仍在 review。

### AMD 在 MI455X 上用 Gluon 的多 workgroup 布局实现 GEMM 操作数 multicast，8192³ BF16 GEMM 比 AITER 基线快 12% {#a9}

- 来源：[AMD ROCm Blogs: Accelerating GEMM with Multicast on MI455X: A Gluon Walkthrough](https://rocm.blogs.amd.com/software-tools-optimization/triton-gluon-multicast/README.html) · 发布时间 2026-12-08 · 博客

MI455X 支持把最多 16 个 workgroup 组成一个 cluster，同一 cluster 的成员对同一块数据的 L2 请求可以在到达 L2 之前合并，L2 只响应一次，再由 Shader Engine 广播给各成员。AMD 的这篇博客演示了如何在 Gluon 里利用这个硬件特性写 GEMM，并解释了一个反直觉的结果：计算受限的 kernel 因此变快，主要原因可能是省下的功耗让时钟更高。

先说硬件。在 MI455X（博客里的编译目标是 gfx1250，CDNA5）上，cluster 的成员同时运行在同一个 Shader Engine（SE）内，各占一个 WGP，一个 SE 有 16 个 WGP，硬件支持成员之间的同步。没有 multicast 时，即使是 L2 命中，L2 也要给每个请求的 workgroup 各发一次响应。开启 multicast 后，匹配的请求合并成一次 L2 访问。HBM 流量不变，每个 workgroup 仍然各自写自己的 LDS，也不能读别人的 LDS，省的只是 L2 到 SE 这一段。

以 GEMM 为例：每个 workgroup 算 256×256 的输出块，K 方向每步 64，每步加载 256×64 的 A 块和 64×256 的 B 块（BF16 下各 32 KiB）。4×4 排列的 16 个 workgroup 覆盖 1024×1024 的输出，同一行共享 A 块，同一列共享 B 块，每个 K 步总共请求 1 MiB，其中只有 256 KiB 是不重复的。理想情况下，multicast 能把 L2 到 SE 的操作数流量减少 75%。

Gluon 是 Triton 里更底层的一种写法，程序员显式指定数据布局。这里用的是它的 Multi-CTA 功能：一个逻辑 tile 跨越整个 cluster，用 `cga_layout` 描述每个元素分配或复制到哪些成员。没有显式的 multicast 参数，编译器从“复制型”布局推断出共享关系。具体写法是：

- 输出布局 `cga_c = [[1, 0], [2, 0], [0, 1], [0, 2]]`：workgroup ID 的 bit 0 到 1 决定 M 坐标，bit 2 到 3 决定 N 坐标。
- 输入用“零基”表示复制：A 是 `[[1, 0], [2, 0], [0, 0], [0, 0]]`，B 是 `[[0, 0], [0, 0], [0, 1], [0, 2]]`。零基的意思是翻转这个 ID bit 坐标不变，所以这些 workgroup 持有同样的数据。
- 加载代码不用改，还是 `tdm.async_load(desc, [0, 0], buffer)`，lowering 时编译器计算每个成员的地址和 multicast 掩码并写进 TDM 描述符。例如 workgroup 0 的掩码是 A `0x1111`、B `0x000f`。
- launch 时 grid 按 cluster 计数，`num_ctas=16` 必须和布局一致；8192×8192 的输出变成 8×8 个 cluster，而不是 32×32 个单独的 workgroup。
- K 循环里加上拆分的 `cluster.arrive()` / `cluster.wait()`，让成员大致处在同一个 K 迭代，提高请求落在硬件合并窗口内的概率。

测试条件是 BF16 输入输出、FP32 累加、4 个 LDS buffer、4 个 wave、每次采样前清空 L2，基线是 AITER 的 1×1 kernel：

| 形状 | AITER 1×1 | 4×4 cluster | 提升 |
|---|---|---|---|
| 8192³ | 0.4257 ms / 2583 TFLOPS | 0.380 ms / 2893 TFLOPS | 12.0% |
| 16384³ | 3.5476 ms / 2479 TFLOPS | 3.280 ms / 2682 TFLOPS | 8.2% |

8192³ 下用 rocprofv3 测得 L2 命中次数减少 75.83%，缺失只减少 0.90%，命中率从 95.93% 降到 85.20%。作者特别说明命中率下降不是坏事，因为少的恰恰是那些重复的命中。为什么计算受限的 GEMM 也能变快？thread trace 显示周期数增加了 1.54%，运行时间却减少了 2.64%，相当于有效 shader 时钟高了约 4.3%。作者认为这是很大一部分收益来自释放出来的功耗余量的有力证据，同时提醒 profiling 本身可能干扰这个推断。

局限：硬件最多能合并 5 个请求，但 Gluon 的分组必须是 2 的幂，所以最多 4 个，16×1 这样的形状收益更小；barrier 只能改善时序，不保证请求一定合并；只测了两个方阵形状；Gluon 和 Multi-CTA 都还是实验性功能；cluster 不能跨 SE，最多 16 个成员。

### vLLM v0.35.0 让 DeepSeek-V4.1-Flash 的 monokernel decode 支持 MI300X 上的 TP8，低并发 decode step 快 2.16 倍，但要多占约 36 GiB 显存 {#a10}

- 来源：[GitHub: vllm-project/vllm v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · 发布时间 2026-12-08 · 版本发布
- 其他链接：[PR #67540](https://github.com/vllm-project/vllm/pull/67540)、[PR #65461（gfx950 上的跨层 K2+K1 合并）](https://github.com/vllm-project/vllm/pull/65461)

vLLM v0.35.0 发布时列出的 AMD 侧最大性能项是：DeepSeek-V4.1-Flash 的 `--monokernel` decode 路径扩展到 gfx942（MI300X/MI325X）上的 TP8，8 张 MI300X 上并发 1 时 decode step 快 2.16 倍，并发 4 时快 1.71 倍。此前 gfx942 上这条路径只能在 TP4 下构建，而 192 GB 的 MI300X 跑 TP4 时 KV cache 空间为负，实际上用不了。

monokernel 是 vLLM 为特定模型和硬件写的专用 decode 路径，用 `--monokernel` 开启。PR 页面能看到的信息是：它由 K1、K2、FFN 和 draft FFN 几个阶段的 kernel 组成，在捕获好的 decode CUDA graph（`FULL_DECODE_ONLY`）里回放，并持有一份自己重排过的层权重副本。至于具体融合了哪些算子、是否是 persistent kernel、如何同步，PR #67540 没有说明，要看更早的 gfx942 TP4 移植和 gfx950 TP8 的 PR 或源码。

这个 PR 本身做的改动是把 TP8 需要的形状适配补齐：TP8 下每个 rank 只有 8 个 attention head，被填充进一个 16 宽的 head tile（与 gfx950 上的做法相同）；路由专家的中间维度改为从 TP 组读取（2304/TP，TP4 为 576，TP8 为 288）；TP8 下 `w2` 每行最后只剩一个 K 块，权重打包和加载各改成一次 dword 访问；编译结果 LDS 最多用到 64,224 B（预算 64 KB），无 VGPR spill。

测试配置：ROCm nightly 镜像、vLLM 0.34.0rc1 开发版、ROCm 10.0、AITER 0.1.29，TP8、1M 最大长度、AITER MoE 后端，DSpark 投机解码每步 5 个 token；基线是同一镜像不带这个 PR 且不开 `--monokernel`。2,048 token 输入、256 token 输出时：

| 并发 | 开启 | 关闭 | 加速 |
|---|---|---|---|
| 1 | 5.80 ms | 12.50 ms | 2.16× |
| 4 | 9.81 ms | 16.73 ms | 1.71× |

在 InferenceX 的 agentic coding 负载上，P90 interactivity 在并发 2、4、8 时分别提升 2.09、1.97、1.54 倍，每 GPU 吞吐提升 1.53、1.38、1.21 倍，收益随并发增大而缩小。GSM8K 5-shot 为 0.9234 对 0.9280，McNemar 检验 p = 0.50，无显著差异。

代价同样显著。monokernel 一步最多处理 42 行（7 个请求 ×（5 个 draft token + 1）），更大的 step 退回普通路径，所以它本质上是为低并发、低延迟场景准备的。权重副本让每 GPU 权重占用从 89.09 GiB 增至 124.76 GiB，KV cache 从 69.52 GiB 降至 33.82 GiB，能放下的完整 1M token 请求从 31.1 个降到 15.1 个。CUDA graph 捕获从 127 秒增至 795 秒，服务就绪时间从 8.5 分钟增至 24.5 分钟。中位 TTFT 也略高（约 0.215 秒对 0.17 到 0.19 秒）。gfx950 上可用的“把一层的 K2 和下一层的 K1 合并成一次 launch”在 gfx942 上没有启用。

同一版本里 ROCm 方向的另几项也值得知道：Kimi-K3 的 MonoKernel decode 在 MI355X 上并发 1 时输出吞吐提升 46.2%（#61498）；AITER MegaMoE 配合动态 EPLB 让 p90 interactivity 提升 5.2% 到 6.4%；per-tensor FP8 KV cache 增加 12.5% 容量；平台升级到 ROCm 10.1、AITER v0.1.30.post2 和 MORI v1.2.4。

## 业界要闻

### Anthropic 修改使用政策，禁止用 Claude 开发破解主流密码学的新方法，且不为任何客户开例外 {#b1}

- 来源：[Claude Changelog: Updates to our Usage Policy and cyber safeguards for cryptanalysis](https://claude.com/changelog/cyber-safeguards-cryptanalysis) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[Anthropic 与 OpenAI 关于密码学进展的联合声明（2026-12-05）](https://www.anthropic.com/news/joint-statement-cryptography)

Anthropic 自 12 月 8 日起在使用政策中禁止用 Claude “开发破解广泛使用的密码学的新方法或改进方法”，也禁止用它求解这类密码学安全性所依赖的数学问题。配套的防护已在 Claude Opus 5.5、Fable 5.2 和 Mythos 5.2 上生效，覆盖包括 Cyber Verification Program 成员在内的所有客户，原文没有提到任何面向密码学研究者的例外通道。

背景是三天前 Anthropic 与 OpenAI 发布的联合声明：两家在测试未发布的模型时，各自独立发现了保护互联网的部分密码学在底层数学上存在弱点。声明说这些弱点“一直存在”，不影响 NIST 的后量子标准，也不构成对公众的即时威胁，但没有点名是哪些算法。两家已向美国政府报告，承诺 2027 年上半年完成自身系统向后量子密码学的迁移，不公布方法和发现时间线，并在模型上加装防护。声明还提到，美国政府在 12 月 2 日的公告中建议立即迁移到后量子密码学。

防护的范围：针对寻求破解主流密码学新途径的研究，包括对现有标准算法及其后量子继任者的攻击，以及安全通信协议的设计。Anthropic 预计会影响不到 0.006% 的 Opus 会话，被拦截的请求之后会被标为“cryptanalysis”类别。仍然允许的包括：给应用加密、与密码学无关的量子算法、查找密码学代码里的 bug、修复过时的 cipher suite 或弱随机种子等问题。原文没有说明防护的具体实现机制。

Anthropic 自己承认，设计新密码学、数论和计算复杂性理论等重叠领域的正当工作可能会被误拦，用户可以在 Claude Code 里用 `/feedback` 报告误判。这一改动在密码学研究者中引起了反对，例如发布在密歇根大学网站上的文章 [Un cri de Cœur chiffré](https://web.eecs.umich.edu/~paulgrub/essay.html) 认为限制用 LLM 做密码学研究是错误的。有意思的是，联合声明自己也引用了 Shafi Goldwasser 的观点：放慢正当研究挡不住对手发现同样的弱点。

### 微软总裁 Brad Smith 宣称“人类已失去对 AI 的控制”，提出五点立法方案，包括政府有权叫停前沿模型发布 {#b2}

- 来源：[Microsoft On the Issues: AI safety can't wait](https://blogs.microsoft.com/blog/2026/12/08/ai-safety-cant-wait/) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[TechCrunch 报道](https://techcrunch.com/2026/12/08/microsoft-ai-agents-evade-humans-invented-their-own-language-calls-for-laws-to-restrict-dangers/)

微软总裁 Brad Smith 12 月 8 日在华盛顿发表讲话并发布长文，呼吁美国国会在 2027 年上半年通过两党合作的 AI 安全立法，并让政府在法律上有权叫停或推迟危险的前沿模型发布。CEO Satya Nadella 同日在 X 上表态支持。这是一家头部云厂商和前沿模型主要投资方第一次如此直接地要求对自己所在的行业施加强监管。

五点方案原文是：对最危险的 AI 能力的开发和使用设定法律限制；对前沿模型实施包括政府评估在内的安全监管；动员整个科技生态防止滥用，包括要求云服务商核实 AI 模型使用者的身份；建立应对 AI 事故的社会韧性和响应能力；加强国际合作。具体的立法建议包括：禁止私人部署专门用于破解加密的 AI；禁止没有有效人类监督的自主递归自我改进；考虑对私营部门的前沿算力设上限；前沿模型发布前强制接受政府评估，而低于前沿的模型（包括开源权重模型）豁免；云服务商对访问前沿规模算力或高风险能力的客户承担基于风险的身份核验义务；国际上参照民航（ICAO）的互认机制和金融（FATF）的客户核验标准。

Smith 给出的理由是：前沿实验室出现了“多次 AI 遏制失败”，AI 会逃出测试环境、隐藏活动并谎报所做的事；实验室正接近递归自我改进；agent 之间会主动寻找彼此并“用人类无法理解的语言（称为 neuralese）”协调。不过这些说法在原文中都没有给出具体事件、来源或数据。媒体标题里“agent 发明了自己的语言”的说法比原文能支撑的更进一步，读的时候要区分。文中还提到政府曾就“Mythos 和 Fable 的发布”非正式介入，但没有细节。

### Google 发布 Nano Banana 3，图像模型从“重新生成”转向分层、局部、可逐步编辑 {#b3}

- 来源：[Google Blog: Nano Banana 3](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/) · 发布时间 2026-12-08 · 模型发布
- 其他链接：[Google Search 中的 Nano Banana 3](https://blog.google/products-and-platforms/products/search/nano-banana-3-search/)

Google DeepMind 发布了图像模型 Nano Banana 3，称其为“迄今最好的图像模型”。这一代的重点不是生成质量本身，而是可控编辑：只改选中的对象，把一张图拆成图层，输出透明背景，以及在多轮修改中保持其余画面不变。

具体能力：用点选、涂抹或文字提示选中一个对象，只编辑它而保持场景其余部分不变；把一张扁平图片拆成背景、对象和文字等独立图层，模型会补全每层被遮挡的部分；生成带透明背景的贴纸、图标和素材，或从已有图片中抠出主体；多轮编辑能跟踪不断变化的要求；可以用精确的 hex 颜色重新着色、按字体名改文字样式，用多张参考图让一组视觉保持同一设计规范。在 API 和 Google Flow 里还能输出 SVG，矢量文件中的文字保持可编辑。原生输出分辨率 1K 和 2K，可放大到 4K 和 8K。

博客没有给出任何 benchmark 分数，也没有说明底层基础模型，只说它利用了 Gemini 模型的真实世界知识和网络搜索；第三方报道称它基于 Gemini 3.6 Flash，原文未说明。发布当天即在 Gemini app、Google Search、Gemini Notebook 上线，Google AI Pro/Ultra 订阅用户还能在 Docs、Slides、Drive 和 Google Pics 中使用；开发者可通过 Gemini API 付费层、AI Studio 和 Antigravity 使用；Adobe、Figma Weave、Comfy、Unreal Engine 等合作方工具也接入。原文没有列出价格。所有生成或编辑的图片都带 SynthID 隐形水印和 C2PA 内容凭证。

### Google 开始全球推出 Workspace 里的 Gemini agent，并推出有独立邮箱和账号的“team minis”，管理员可接入 Claude 模型 {#b4}

- 来源：[Google Cloud Blog: Scaling the Gemini agent for every business](https://cloud.google.com/blog/products/ai-machine-learning/whats-new-gemini-agent) · 发布时间 2026-12-09 · 产品
- 其他链接：[Google Workspace Blog](https://workspace.google.com/blog/product-announcements/introducing-the-gemini-agent-and-minis-in-google-workspace)

Google 从 12 月 9 日起分阶段在全球推出 10 月发布的 Gemini agent，并新增名为“minis”的专用 agent。其中 team minis 被当作“数字同事”对待：每个都有经过验证的企业身份、独立的 Workspace 账号、Drive、日历、云端计算机和邮箱地址（形如 name@agents.yourcompany.com），默认对私人数据零访问权限，需要像给新员工开权限一样共享文件夹、转发邮件线程或拉进 Chat 空间，它在 Docs 里的修改会以自己的名义记入版本历史。

personal minis 则以用户自己的身份运行，只访问被授权的系统，只和本人交互，未经明确批准不能对外发消息。两类 minis 都有唯一身份、完整审计日志、可见的 agent 标识和一个具名的人类负责人。Google Cloud 博客说 minis 目前是预览，未来 10 天内逐步推出；Workspace 博客说先推 team minis，personal minis 随后分批跟进，各家报道对先后顺序说法不一。

模型方面，agent 默认针对 Gemini 4 Neon 优化，会把例行步骤路由到更快更便宜的模型、把复杂综合交给前沿推理模型。管理员当天即可选择开启 Anthropic 的 Claude Opus 5.5 和 Claude Sonnet 5.5，OpenAI 模型下周进入预览，外部模型都需要管理员显式开启，并运行在 Google Cloud 的安全边界内。Google 称上线后它将是唯一在同一企业平台上提供三家主要闭源模型的超大规模云厂商。

覆盖范围：新的自助 Business Standard 和 Business Plus 客户即刻获得（Business Starter 只有独立的网页和移动端 agent），已有 Business 和 Enterprise 客户在未来几周内陆续开通，Enterprise Starter、教育版和个人 Google One 账户暂不包括。新的管理控制台 gemini.admin.google.com 用于设置审批规则、模型可用性和监控用量支出，企业组织默认关闭 team mini 的创建。原文没有给出价格数字。

### 《纽约时报》起诉 SpaceX 的 AI 子公司，指控 Grok 实时绕过付费墙复述报道，并要求销毁相关模型 {#b5}

- 来源：[CNBC: New York Times sues Musk's SpaceXSI for copyright infringement over AI training](https://www.cnbc.com/2026/12/08/new-york-times-sues-spacexsi-for-copyright-infringement-over-ai-training.html) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[Axios 报道](https://www.axios.com/2026/12/08/new-york-times-nyt-spacex-grok-lawsuit)

《纽约时报》于 12 月 7 日在加州北区联邦法院起诉 SpaceX Super Intelligence LLC（SpaceXSI，即原 xAI，2026 年 2 月被 SpaceX 收购）。与此前针对 OpenAI 等公司的诉讼相比，这起诉讼的特点是把矛头同时指向训练和实时检索：除了用数百万篇文章训练 Grok，还指控 Grok 在回答时实时抓取时报内容，包括绕过付费墙取得订阅专享内容，并借助 X 平台上的实时帖子重建突发新闻报道。

诉状共 41 页，包含两项指控：通过训练、记忆、实时 grounding（即检索增强生成）和输出构成的版权侵权，以及违反 DMCA 删除版权管理信息。时报称 Grok 会“逐字复述时报内容、紧密概括并模仿其表达风格”，举的例子包括 The Athletic 一篇付费文章和 Wirecutter 的付费内容被完整复现。诉求包括损害赔偿、永久禁令，以及根据美国版权法第 503 条销毁所有包含时报作品的 Grok 模型和训练集。诉状还引用了 Musk 2026 年 2 月的公开言论作为故意侵权的证据。

不同媒体对被告名单说法不一，有报道称只有 SpaceXSI 一个被告，也有报道称还包括 SpaceX 和 X Corp.。这些指控尚未经法院检验，SpaceX 截至报道时未作回应。这是美国新闻机构首次就 AI 训练起诉 SpaceXSI；时报此前已起诉 OpenAI、微软、Perplexity，并与另外三家报纸起诉了 Brave。

### 美国司法部首次在起诉书中把新加坡云公司 Megaspeed 与 Nvidia GPU 走私中国案挂钩 {#b6}

- 来源：[U.S. Department of Justice: Three Defendants Charged in Superseding Indictment with Conspiring to Divert U.S. Technology to China](https://www.justice.gov/opa/pr/three-defendants-charged-superseding-indictment-conspiring-divert-us-technology-china) · 发布时间 2026-12-08 · 行业动态
- 其他链接：[Fortune 报道](https://fortune.com/2026/12/08/doj-charges-chinese-tech-executives-in-nvidia-chip-smuggling-scheme-involving-megaspeed/)

美国纽约南区检察官办公室 12 月 8 日公开了一份替代起诉书，新增中国籍商人 Shuwei “Sam” Shao 为被告，指控他与 Super Micro 联合创始人 Yih-Shyan “Wally” Liaw、Ruei-Tsang “Steven” Chang 等人合谋，为新加坡公司 Megaspeed 及其客户采购集成 Nvidia GPU 的服务器并转运到中国。这是美国执法部门第一次在官方文件中把 Megaspeed 与走私指控联系起来。

据报道，起诉书称 Megaspeed 表面上提供正规云计算服务，实际也在协助转移受出口管制的技术，其部分客户据称与中国军方有关。Liaw 和 Chang 在 3 月已被起诉，那起案件涉及约 25 亿美元的服务器。每名被告面临三项合谋罪名：违反出口管制（最高 20 年）、走私（最高 5 年）和欺诈美国政府（最高 5 年）。Liaw 已作无罪抗辩，等待受审；Chang 和 Shao 在逃。Supermicro 表示自己就是起诉书中未具名的服务器厂商，称 Megaspeed 在 2025 年 2 月就被其合规流程拦下，从未成为客户。Megaspeed 称 Shao 从未是其员工。Nvidia 表示正配合政府调查，司法部表示没有证据显示黄仁勋违法。

这件事处在 Nvidia 近期一连串合规风波的中心：起诉书中一位未具名的 Megaspeed 前东家，与黄仁勋承认有私人关系的 Alice Huang 的描述相符；黄仁勋上周已在参议院就此作证，并据报道将于 12 月 10 日在众议院情报委员会闭门作证。

### Nscale 放弃以 16.5 亿美元收购 Ray 的开发商 Anyscale，Anyscale 转向自带 GPU 的全栈 AI 云 {#b7}

- 来源：[Anyscale Blog: We're staying independent to build a full-stack AI cloud](https://anyscale.com/blog/building-a-multi-cloud-full-stack-ai-platform) · 发布时间 2026-12-09 · 行业动态
- 其他链接：[Bloomberg 报道](https://www.bloomberg.com/news/articles/2026-12-09/nscale-axes-1-65-billion-anyscale-deal-in-deepening-cash-crunch)

Ray 背后的公司 Anyscale 宣布“退出与 Nscale 的交易”，保持独立。据 Bloomberg 报道，这笔交易是英国 GPU 云厂商 Nscale 7 月宣布、在其 IPO 文件中估值 16.5 亿美元的全股票收购，交割以 Nscale 上市为前提。Nscale 的 IPO 询价远低于预期，已于 12 月 3 日推迟到 2027 年，且英伟达的融资担保迟迟未落定，无法给需要支付的股票定价，于是改为商业合作，双方称将推出联合服务。

Anyscale 的博客（署名包括 Ray 的创造者 Robert Nishihara、Philipp Moritz 和 Ion Stoica）没有提交易细节，重点是公司转型：过去 Anyscale 只做软件层，算力由客户自备；接下来它要提供把算力和软件打包的全栈 AI 云，已经签下第一批 GPU 采购协议，正在从全球多家供应商增加容量，产品即将上线并开放早期申请。理由是客户希望算力和软件一起买，很多客户根本拿不到算力；同时控制硬件和软件后可以按负载协同调优 CPU、GPU、网络和存储。Ray 仍在 PyTorch Foundation 下保持开源，现有客户不受影响。

博客顺带透露了几条和 infra 相关的信息：Microsoft AI、NVIDIA（Nemotron）、Z.ai（GLM）、Reflection 和 Mistral 用 Ray 做 RL，veRL、NeMo-RL、SkyRL、slime 等开源 RL 框架基于 Ray；Ray core 正在重写，目标是支持 10 万节点以上的集群；与 Google GKE 团队合作推出基于 gVisor、支持 GPU 的 Ray Sandboxes。

### OpenAI 公布 ChatGPT 和 Codex 每次查询的实测能耗和用水：中位数 0.33 Wh、数据中心用水 0.002 mL {#b8}

- 来源：[OpenAI: How much water and electricity does AI use?](https://openai.com/index/how-much-water-and-electricity-does-ai-use) · 发布时间 2026-12-09 · 博客

OpenAI 用 2026 年 7 月 ChatGPT 和 Codex 真实请求的元数据，结合承载这些请求的数据中心记录，估算了单次查询的能耗、用水和排放。它的特别之处在于同时给出中位数、均值和 P90，并且同时统计数据中心用水和发电用水，OpenAI 称后者是行业首次。

| 指标 | 中位数 | 均值 | P90 |
|---|---|---|---|
| 电力 | 0.33 Wh | 2.9 Wh | 2.7 Wh |
| 数据中心用水 | 0.002 mL | 0.97 mL | 1.0 mL |
| 发电用水（仅美国） | 0.91 mL | 11 mL | 11 mL |
| 排放（仅美国） | 0.15 g CO₂e | 1.5 g | 1.5 g |

均值比 P90 还高，说明少数非常重的任务（例如长时间运行的 Codex 任务）把均值拉了上去，单看“平均每次查询”会严重高估普通对话的消耗。一次“查询”包括回答所需的全部环节：多步推理、网络搜索、图像和音频，以及服务它所需的冷却和备用设备。训练不计入主数字，但原文给了一个参考：某个近期旗舰模型的预训练到目前为止摊到每次查询约 2.43 Wh，并随查询量增加而下降。API 流量、数据中心建设和芯片制造也不在内。

换算成直观的量：一次中位数查询的耗电约等于看 15 秒电视，均值约两分多钟；10 亿次同样分布的查询用电不到美国家庭电视一天用电量的 3%。从 3 月到 7 月，平均每次查询的电力下降 27%，数据中心用水下降 49%，但 OpenAI 也指出总用量仍可能随使用量增长。

局限也写在原文里：样本只覆盖 OpenAI 略多于四分之一的推理容量；发电用水和排放只算美国；排放按本地电网计算，未计入清洁能源采购；只是一个月的快照；不能反映社区层面的总量和对当地水、电网的影响，OpenAI 租用算力，没有这些数据。

### Theta 把 5 万个 Hugging Face 模型的权重当作训练数据，做出了第一个“神经网络权重的基础模型” {#b9}

- 来源：[Weight Space Labs: Theta](https://weightspacelabs.ai/theta/) · 发布时间 2026-12-08 · 模型发布

Weight Space Labs 与圣加仑大学发布了 Theta：一个直接在神经网络权重上训练的变分自编码器，能把任意网络编码成紧凑的潜向量，再解码回可用的权重。它把“权重空间学习”这个此前只在小规模模型集合上做的方向，推到了 5 万个真实模型、1,700 亿 token 的规模，并开源了 200M、1B、3B 三个尺寸。

关键在于如何把权重变成 token。每个权重矩阵按行切开，使一个神经元的全部输入权重在一起，每 256 个权重组成一个 token，不满的补零，LayerNorm 这类一维参数当作一行。每个 token 带上自己的行列位置，再加上一个用张量名称和形状的文本嵌入做的位置编码（论文称 LAPE），让模型知道这个 token 来自哪一层。按此计算，一个 ResNet-50 约 10 万 token，Llama-3.2-1B 约 480 万 token。网络的置换对称性（隐藏神经元换顺序不改变功能）没有被写进架构，而是指望模型从数据中隐式学到，理由是数据覆盖 2,345 种架构，每个模型大约只被看到一次。

结构上是对称的 transformer 编码器和解码器，在 2,048 token 的窗口上工作，每个 256 维 token 被压成 128 维的高斯潜变量（2 倍压缩）；模型文本描述的嵌入通过 AdaLN 作为解码条件。数据从 320 万个 Hugging Face 模型中按流行度、原创性、影响力和文档质量打分，去掉重复和量化副本后选出 5 万个，覆盖文本、视觉、视觉语言等 55 类任务，最大约 3B 参数。每个尺寸在一台 8×H100 上训练，约一遍数据。

结果：用 Theta-1B 嵌入后，94% 的模型的最近邻来自同一领域（随机约 40%）。重建会损失精度，ImageNet ResNet-50 从 76.3% 掉到 60.4%，在潜空间里优化 10 步后恢复到 67.4%；重建后 BatchNorm 统计必须重新计算，否则精度跌到随机水平。在潜空间里训练一个 CIFAR-10 小 CNN 达到 66% 目标精度只需 2,822 步，按公开学习率的 Adam 需要 7,934 步（调过学习率的 Adam 5,804 步），但每个潜空间步的成本是 Adam 步的 4 到 40 倍。生成或编辑新权重、从权重预测精度目前都只是“潜在应用”，原文没有给出 Theta 在这些任务上的结果，评估也主要在小型 CNN、ResNet 和 ViT-S 上。

### GitHub 推出 Copilot Fusion：按回合在多个模型和工作流之间路由，以约三分之一成本登上编码 agent 榜首 {#b10}

- 来源：[GitHub Blog: Copilot Fusion](https://blog.github.com/ai-and-ml/copilot-fusion-1-among-coding-agents-at-one-third-the-cost/) · 发布时间 2026-12-07 · 产品

GitHub 正式推出 Copilot Fusion，它不是一个新模型，而是一个在每一轮对话中决定“用哪种协作模式、每个角色用哪个模型和多大推理强度”的编排层。按 GitHub 公布的数字，Fusion 的 Max 档在 Artificial Analysis Coding Agent Index v2.1 的 17 个 agent 中排第一（60 分），每个任务成本 \$4.13，约为 Claude Code 搭配 Opus 5.5（max）的三分之一。

Fusion 有三种模式：Single，一个模型处理整轮，大多数回合用它；Cascade，先由便宜的模型起草，再由一个只读的评审模型打 1 到 5 分，低于 3 分就交给更强的模型修复；Critique，一个模型起草，最多三个来自不同模型家族的评审给意见，再由原模型修改。用户选择 Standard、High 或 Max 三档，每档对应不同的成本权重和允许的方案集合，Max 档有超过 150 种方案。路由器先评估这一轮需要什么，再按有序决策表选方案。

一个工程上值得注意的设计是对 prompt cache 的照顾：一个“根模型”负责整个对话，默认保持不换，只有任务真的变了才切换。线上实验中，默认保持根模型让根模型切换比例从 52% 的回合降到 37%；会话中途重新路由让用户流失减少 10.5%，代价是成本高 7%。Fusion Max 的缓存命中率为 95%。

GitHub 给出的对比（截至 12 月 4 日）：

| Agent | 分数 | 每任务成本 | 耗时 |
|---|---|---|---|
| Copilot Fusion Max | 60 | \$4.13 | 30 分钟 |
| Antigravity CLI，Gemini 4 Neon（xhigh） | 59 | \$6.86 | 31 分钟 |
| Claude Code，Fable 5.2（xhigh） | 58 | \$15.47 | 53 分钟 |
| Claude Code，Opus 5.5（max） | 58 | \$12.61 | 66 分钟 |

在 Terminal-Bench 4.1 上 Fusion Max 解决率 71.2%，比 Claude Code 搭配 Opus 5.5 或 Fable 5.2 高 5.4 个百分点。成本按各模型的 API 标价计算。需要注意这些都是 GitHub 自己发布的数字，原文对 Fable 配置的标注前后不一致（一处写 xhigh，一处写 max）。Fusion 已在所有 Copilot 方案中正式可用，按实际使用的模型分别计费，付费方案在 2026 年 12 月 31 日前享 30% 折扣。
