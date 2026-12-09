---
title: "AI 技术简报 · 2026-11-29（示例）"
period: daily
kind: brief
date: 2026-11-29
window_start: 2026-11-28T06:00:00+08:00
window_end: 2026-11-29T06:00:00+08:00
writer: editor
model: "Sample Editor Model"
---

> [!NOTE]
> 示例内容：本页所有信息均为虚构，仅用于测试站点模板。

## 重点方向

### 占位框架 Quux 支持流式函数调用 {#a1}

虚构的智能体框架 Quux 在 2.3 版本里加入了流式函数调用：工具参数可以边生成边解析，不必等整段 JSON 结束。对需要长参数的工具（例如写文件），首字节延迟明显下降。

详细：[Sample Model A](detail-claude.md#a1) · [Sample Model B](detail-codex.md#a1)

### 示例项目提出 Top-k 路由的稀疏注意力实现 {#a2}

一个占位项目开源了按内容做 Top-k 路由的稀疏注意力实现，声称在 32k 上下文下把注意力计算量降到原来的 $\frac{1}{8}$。实现细节见[详细报告](detail-claude.md#a2)；它与[前一天的缓存方案](../2026-11-28/brief.md#a1)可以叠加使用。

## AI 领域大事

### 虚构基金会发布年度开源模型许可证调查 {#b1}

一份占位调查统计了 200 个示例模型的许可证分布：宽松许可证占 61%，带使用限制的占 27%，其余为自定义条款。

### 示例数据集 SampleBench 更新到 v2 {#b2}

SampleBench v2 增加了多语言子集，并修正了 v1 中约 3% 的标注错误。迁移说明见 <https://example.com/samplebench/v2>。
