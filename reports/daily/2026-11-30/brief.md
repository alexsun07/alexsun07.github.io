---
title: "AI 技术简报 · 2026-11-30（示例）"
period: daily
kind: brief
date: 2026-11-30
window_start: 2026-11-29T06:00:00+08:00
window_end: 2026-11-30T06:00:00+08:00
writer: editor
model: "Sample Editor Model"
---

## 重点方向

### 示例推理引擎 Foobar 发布 0.6 版本，调度器从 FIFO 批处理改为按 token 预算的公平调度，P99 TTFT 下降约四分之一 {#a1}

虚构的开源推理引擎 Foobar 重写了请求调度器，`--scheduler=fair` 成为默认选项。作者给出的示例基准里，P99 TTFT 从 420 ms 降到 310 ms，吞吐提升约 18%。旧配置文件不再兼容，升级前需要重新生成。

[原文](https://example.com/foobar/releases/0.6) · [详细 · Sample A](detail-claude.md#a1) · [详细 · Sample B](detail-codex.md#a1)

### 占位模型 Lorem-7 的三种量化方案对比出炉：INT4 加校准在短文本上几乎无损，长文本任务掉点接近三分 {#a2}

一份占位评测比较了 FP16、INT8 与 INT4 三种配置。INT4 加校准把显存占用从 48 GB 压到 14 GB，吞吐提升约 68%。两份详细报告对“掉点是否可接受”的判断并不一致。

[原文](https://example.com/lorem-7/quantization) · [详细 · Sample A](detail-claude.md#a2) · [详细 · Sample B](detail-codex.md#a2)

### 一篇示例论文证明稀疏注意力在保持表达能力的前提下计算量存在 $\Omega(n \log n)$ 的下界，并给出了达到下界的构造 {#a3}

这篇占位论文与前一天提到的 Top-k 路由实现互为补充，一边是工程，一边是理论边界。常数项很大，在 $n < 10^5$ 时不如直接做稠密计算。

[原文](https://example.com/papers/sparse-attention-bound) · [详细 · Sample A](detail-claude.md#a3) · [详细 · Sample B](detail-codex.md#a3) · [昨日相关](../2026-11-29/brief.md#a2)

### 虚构框架 Quux 2.4 把工具调用的参数校验前移到解码阶段，格式错误的 JSON 在生成过程中就会被约束掉 {#a4}

新版本在解码时按工具的 schema 做约束采样，示例数据里工具调用的格式错误率从 3.1% 降到 0.2%。代价是首 token 延迟增加约 15 ms。

[原文](https://example.com/quux/2.4) · [详细 · Sample A](detail-claude.md#a1)

### 示例内核库 Zeta 为注意力算子新增一条融合路径，长上下文场景下单步解码耗时下降约一成 {#a5}

占位项目 Zeta 把注意力与随后的归一化合并成一个算子，减少了一次显存往返。收益集中在 32k 以上的上下文，短上下文基本持平。

[原文](https://example.com/zeta/fused-attention) · [详细 · Sample B](detail-codex.md#a1)

### 占位团队开源端侧小模型 Ipsum-Nano 的第二版，参数量不变的情况下把手机上的生成速度提高到每秒四十个 token 以上 {#a6}

第二版主要改动在词表和激活函数，模型大小仍为 0.5B。作者同时放出了三款示例手机上的实测数据。

[原文](https://example.com/ipsum-nano/v2) · [详细 · Sample A](detail-claude.md#a2)

### 示例评测显示前缀缓存在多轮对话场景下的命中率可以超过八成，但对检索增强类负载几乎没有帮助 {#a7}

命中率取决于请求之间共享前缀的长度。检索增强类请求每次拼接的上下文都不同，缓存基本失效。

[原文](https://example.com/benchmarks/prefix-cache) · [详细 · Sample B](detail-codex.md#a2)

### 虚构编译器项目 Kappa 宣布支持把计算图整体下沉到加速卡，声称可以省掉约三成的调度开销 {#a8}

目前只支持静态形状，动态形状要等下一个版本。示例数据来自单一模型，普适性有待观察。

[原文](https://example.com/kappa/whole-graph)

## AI 领域大事

### 虚构公司 Acme AI 把内部使用的评测套件 acme-eval 以宽松许可证开源，覆盖十二个占位任务集并附带可复现的镜像 {#b1}

每个任务都带有固定随机种子和 Docker 镜像。两份详细报告对它的评价差异较大，其中一份认为近半数任务与已有公开任务重合。

[原文](https://example.com/acme-eval) · [详细 · Sample A](detail-claude.md#b1) · [详细 · Sample B](detail-codex.md#b1)

### 占位厂商公布示例加速卡 X1 的首批单卡基准数据，高并发下的 P99 延迟比上一代低三成左右 {#b2}

数据只覆盖单卡场景，多卡扩展性要等后续披露。厂商表示完整的测试方法会在下月公开。

[原文](https://example.com/x1/benchmarks) · [详细 · Sample A](detail-claude.md#b2) · [详细 · Sample B](detail-codex.md#b2)

### 示例开发者大会公布完整日程，推理系统、评测方法与端侧部署三个分会场最值得关注 {#b3}

大会线上免费，报名已经开放。主题演讲的讲者名单尚未公布。

[原文](https://example.com/devcon-2026) · [详细 · Sample A](detail-claude.md#b3)

### 虚构基金会发布年度开源模型许可证调查：宽松许可证占比首次超过六成，带使用限制的条款明显减少 {#b4}

调查统计了 200 个示例模型。自定义条款的占比从去年的 21% 降到 12%。

[原文](https://example.com/foundation/license-survey)

### 示例标准组织就模型卡片规范草案公开征求意见，要求披露训练数据来源、评测方法和已知局限 {#b5}

征求意见持续到 12 月底。草案对“已知局限”一节给出了最小模板。

[原文](https://example.com/standards/model-card-draft)

### 占位云厂商下调示例推理实例的按量价格，降幅在一成到两成之间，长期预留实例价格不变 {#b6}

新价格下月初生效，适用于全部示例地域。

[原文](https://example.com/cloud/pricing)

### 虚构研究机构公开一套面向长上下文的占位基准 LongSample，最长样本达到一百万 token {#b7}

基准包含检索、摘要和代码三类任务，全部为合成数据。

[原文](https://example.com/longsample) · [详细 · Sample B](detail-codex.md#b1)

### 示例数据集 SampleBench 更新到第二版，新增多语言子集并修正了约百分之三的标注错误 {#b8}

迁移只需要改一行配置，旧版本将继续保留六个月。

[原文](https://example.com/samplebench/v2) · [昨日报道](../2026-11-29/brief.md#b2)

### 本周周报已经发布，汇总了本周三期日报里的重点方向 {#b9}

想快速回顾这一周可以直接看周报。

[第 48 周周报](../../weekly/2026-W48/brief.md)
