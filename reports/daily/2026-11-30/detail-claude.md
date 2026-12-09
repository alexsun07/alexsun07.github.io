---
title: "AI 技术详细报告 · 2026-11-30（示例）"
period: daily
kind: detail
date: 2026-11-30
window_start: 2026-11-29T06:00:00+08:00
window_end: 2026-11-30T06:00:00+08:00
writer: claude
model: "Sample Model A"
---

> [!IMPORTANT]
> 示例内容：本页用来检查模板对各种 Markdown 元素的渲染效果，所有信息均为虚构。

## 重点方向

### 示例推理引擎 Foobar 发布 0.6：调度器重写 {#a1}

Foobar 0.6 的核心变化是把原来的 FIFO 批处理调度换成了**按 token 预算做公平调度**。旧实现里，一个超长请求会拖慢同一批次里的所有短请求；新实现给每个请求分配预算，超出预算的请求会被切片并让出执行权。*这类设计并不新*，但 Foobar 之前一直没有做。

调度流程如下：

```mermaid
flowchart LR
    A[请求进入] --> B{预算是否充足}
    B -- 是 --> C[加入当前批次]
    B -- 否 --> D[切片并回到队列]
    C --> E[执行一步解码]
    D --> E
    E --> F{生成结束?}
    F -- 否 --> B
    F -- 是 --> G[返回结果]
```

升级时需要改的配置（YAML）：

```yaml
# foobar.yaml — 示例配置
scheduler:
  policy: fair            # 0.5 及以前为 fifo
  token_budget: 4096
  preempt: true
cache:
  prefix: { enabled: true, max_entries: 20000 }
```

服务端入口的一个最小示例（Python）：

```python
from dataclasses import dataclass
from foobar import Engine, FairScheduler  # 虚构的包


@dataclass
class Request:
    prompt: str
    max_tokens: int = 256


async def serve(engine: Engine, requests: list[Request]) -> list[str]:
    """示例代码：用公平调度器跑一批请求，这一行故意写得很长用来检查代码块在手机上的横向滚动表现是否正常。"""
    scheduler = FairScheduler(token_budget=4096, preempt=True)
    return [out.text async for out in engine.generate(requests, scheduler=scheduler)]
```

需要注意的几点：

1. 配置迁移
   - `scheduler.policy` 必须显式填写，旧字段 `batch_mode` 已删除；
   - 嵌套列表的第二层
     - 以及第三层，用来检查缩进。
2. 监控指标改名：`foobar_queue_len` → `foobar_sched_pending`。
3. 回滚方式：设置环境变量 `FOOBAR_SCHEDULER=fifo`，按 <kbd>Ctrl</kbd> + <kbd>C</kbd> 停止后重启即可。

升级检查清单：

- [x] 重新生成配置文件
- [x] 更新监控面板里的指标名
- [ ] 在预发环境跑完一轮压测
- [ ] 确认回滚开关可用

> [!WARNING]
> 示例警告：0.6 的配置文件与 0.5 **不兼容**，直接复用旧文件会在启动时报错。

来源：[示例发布说明](https://example.com/foobar/releases/0.6)，自动链接形式 https://example.com/foobar/changelog 。简报对应条目见[简报 A1](brief.md#a1)。

### 占位模型 Lorem-7 的三种量化方案对比 {#a2}

完整数据如下，表格较宽，用来检查在窄屏上的横向滚动：

| 方案 | 权重位宽 | 激活位宽 | 显存占用 | 吞吐（tok/s） | P50 延迟 | P99 延迟 | 短文本得分 | 长文本得分 | 综合得分 | 备注 |
| :-- | :-: | :-: | --: | --: | --: | --: | --: | --: | --: | :-- |
| FP16（基线） | 16 | 16 | 48.0 GB | 1,820 | 38 ms | 92 ms | 74.2 | 68.6 | 71.4 | 无损基线 |
| INT8 | 8 | 16 | 26.5 GB | 2,410 | 30 ms | 71 ms | 74.0 | 68.2 | 71.1 | 几乎无损 |
| INT4 + 校准 | 4 | 16 | 14.2 GB | 3,050 | 24 ms | 63 ms | 73.9 | 65.7 | 69.8 | 长文本任务下降明显 |
| INT4（无校准） | 4 | 8 | 13.9 GB | 3,120 | 23 ms | 60 ms | 70.3 | 58.1 | 64.2 | 不建议使用 |

量化误差的常见估计方式是比较量化前后输出分布的 KL 散度：

$$
D_{\mathrm{KL}}(P \,\|\, Q) = \sum_{i} P(i)\,\log\frac{P(i)}{Q(i)}
$$

其中 $P$ 为原始模型的输出分布，$Q$ 为量化后的分布。当 $D_{\mathrm{KL}} < 0.01$ 时，示例评测里基本看不出差别。对均匀量化，步长 $\Delta = \frac{x_{\max} - x_{\min}}{2^{b} - 1}$，位宽 $b$ 每减少 1，误差上界大约翻倍。

我的判断：对以短对话为主的场景，INT4 + 校准可以接受；长文档场景应停留在 INT8。

> 示例引用：量化不是免费的午餐，只是把账单换了一种支付方式。
>
> —— 某位并不存在的工程师

### 示例论文：注意力稀疏化的一个复杂度下界 {#a3}

论文的主要结论可以写成一个不等式。设序列长度为 $n$，每个位置允许关注的位置数为 $k$，则要保持论文定义的表达能力，总计算量 $C(n, k)$ 满足：

$$
C(n, k) \;\ge\; c \cdot n \log_2 n, \qquad \text{当 } k = o(\log n) \text{ 时取不到等号。}
$$

矩阵形式的注意力权重（检查矩阵环境的渲染）：

$$
A = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right), \quad
M_{ij} = \begin{cases} 0, & j \in \mathcal{N}(i) \\ -\infty, & \text{otherwise} \end{cases}
$$

#### 证明思路

证明分三步：先把稀疏模式规约到排序网络，再引用排序网络的经典深度下界，最后说明构造可以达到该下界[^sorting]。第二步用到的引理并不新[^lemma]。

#### 局限

下界里的常数 $c$ 很大。按论文附录的数字粗算，$n < 10^5$ 时稠密计算反而更快，所以这更像是一个“理论上不可能更好”的结论，而不是工程指导。

[^sorting]: 示例脚注一：这里的“排序网络”指比较器网络，与具体硬件无关。
[^lemma]: 示例脚注二：可以包含 `行内代码` 和[链接](https://example.com/lemma)，用来检查脚注区域的样式。

## AI 领域大事

### 虚构公司 Acme AI 开源评测套件 acme-eval {#b1}

`acme-eval` 的结构比较清晰，一个任务由数据集、提示模板和打分器三部分组成：

```json
{
  "task": "sample-qa",
  "dataset": { "path": "data/sample-qa.jsonl", "split": "test", "limit": 500 },
  "prompt": "请回答下面的问题：{question}",
  "scorer": { "type": "exact_match", "normalize": true },
  "seed": 20261130
}
```

和上一个版本相比，配置的差异：

```diff
 scorer:
-  type: fuzzy_match
-  threshold: 0.8
+  type: exact_match
+  normalize: true
 seed: 20261130
```

没有指定语言的代码块：

```
$ acme-eval run --suite sample-12 --model ./lorem-7
[ok] sample-qa        71.4
[ok] sample-summarize 68.9
```

<details>
<summary>展开：完整的命令行参数（原生 HTML details 元素）</summary>

- `--suite`：任务集名称
- `--model`：模型路径或服务地址
- `--seed`：随机种子，默认 `20261130`

</details>

### 示例加速卡 X1 公布首批基准数据 {#b2}

本地图片（带标题，渲染为图注）：

![X1 与上一代在不同并发下的 P50 / P99 延迟](media/latency.svg "图 1：示例数据，X1 与上一代在不同并发下的延迟对比")

本地位图（PNG）：

![示例位图](media/sample-photo.png "图 2：一张程序生成的占位位图")

使用绝对地址的图片（不带标题，不显示图注）：

![绝对地址图片示例](https://alexsun07.github.io/daily/2026-11-30/media/latency.svg)

用图片语法引用视频文件，会渲染成播放器：

![示例视频：一段程序生成的动画](media/clip.webm "视频 1：用图片语法引用的本地 WebM 文件")

原生 HTML 的 `<video>` 与 `<audio>` 标签：

<video controls preload="metadata" src="media/clip.webm"></video>

<audio controls preload="none" src="media/tone.wav"></audio>

### 示例开发者大会公布日程 {#b3}

外部视频嵌入会自动变成响应式的 16:9 容器。YouTube：

<iframe width="560" height="315" src="https://www.youtube-nocookie.com/embed/aqz-KE-bpKQ" title="YouTube 嵌入示例" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>

Bilibili：

<iframe src="https://player.bilibili.com/player.html?bvid=BV1GJ411x7h7&autoplay=0" title="Bilibili 嵌入示例" scrolling="no" allowfullscreen></iframe>

日程时间线（另一种 Mermaid 图）：

```mermaid
sequenceDiagram
    participant U as 参会者
    participant S as 报名系统
    participant M as 邮件服务
    U->>S: 提交报名
    S-->>U: 返回确认页
    S->>M: 发送确认邮件
    M-->>U: 邮件送达
```

---

### 本周周报已发布 {#b4}

周报见[第 48 周](../../weekly/2026-W48/brief.md)。另一份详细报告对同一批条目有不同看法，可以对照阅读：[Sample Model B 的报告](detail-codex.md)。

杂项元素检查：<mark>高亮文本</mark>、H<sub>2</sub>O、x<sup>2</sup>、<abbr title="Time To First Token">TTFT</abbr>、一个很长的不可断行字符串 `foobar.scheduler.fair.FairSchedulerWithPreemptionAndPrefixCacheReuse`，以及一个很长的链接 <https://example.com/a/very/long/path/that/should/wrap/properly/on/small/screens/without/breaking/the/layout?with=query&and=more>。
