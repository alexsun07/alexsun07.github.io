---
title: "AI 技术详细报告 · 2026-11-29（示例）"
period: daily
kind: detail
date: 2026-11-29
window_start: 2026-11-28T06:00:00+08:00
window_end: 2026-11-29T06:00:00+08:00
writer: claude
model: "Sample Model A"
---

> [!NOTE]
> 示例内容：本页所有信息均为虚构。

## 重点方向

### 占位框架 Quux 支持流式函数调用 {#a1}

流式函数调用的关键是**增量 JSON 解析**。Quux 的做法是维护一个括号栈，每收到一段文本就尝试补全并解析：

```typescript
type ToolCallDelta = { id: string; name?: string; argsDelta: string };

// 示例：把增量参数拼接后尝试解析，失败则继续等待。
export function accumulate(buffer: Map<string, string>, delta: ToolCallDelta): unknown | undefined {
  const text = (buffer.get(delta.id) ?? "") + delta.argsDelta;
  buffer.set(delta.id, text);
  try {
    return JSON.parse(text);
  } catch {
    return undefined; // 还不完整
  }
}
```

状态流转：

```mermaid
stateDiagram-v2
    [*] --> 等待
    等待 --> 解析中: 收到增量
    解析中 --> 解析中: 仍不完整
    解析中 --> 可执行: JSON 完整
    可执行 --> [*]
```

简报条目见[这里](brief.md#a1)。

### 示例项目提出 Top-k 路由的稀疏注意力实现 {#a2}

设查询为 $q_i$，候选键为 $k_j$，路由得分 $s_{ij} = q_i^{\top} W k_j$，每个查询只保留得分最高的 $k$ 个键。计算量从 $O(n^2 d)$ 降到 $O(n k d + n \log n)$。

| 上下文长度 | 稠密注意力 | Top-k 路由（k = 64） | 节省 |
| --: | --: | --: | --: |
| 4k | 1.0× | 0.61× | 39% |
| 16k | 1.0× | 0.22× | 78% |
| 32k | 1.0× | 0.12× | 88% |

第二天的简报里有一篇[相关的理论论文](../2026-11-30/brief.md#a3)。

## AI 领域大事

### 虚构基金会发布年度开源模型许可证调查 {#b1}

```mermaid
pie showData
    title 示例：许可证分布
    "宽松许可证" : 61
    "带使用限制" : 27
    "自定义条款" : 12
```

### 示例数据集 SampleBench 更新到 v2 {#b2}

迁移只需要改一行：

```toml
[dataset]
name = "samplebench"
version = "2.0"   # 原来是 "1.3"
```
