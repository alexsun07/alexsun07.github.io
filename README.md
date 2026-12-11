# AI News Feed 与 AI Deep Dive

这个仓库是一个静态站点，有两个板块：

- **AI News Feed**：每日、每周、每月、每季的 AI 技术动态简报，在 <https://alexsun07.github.io/ai-feed/>。内容是 `reports/` 下的 Markdown 文件。
- **AI Deep Dive**：把一篇论文或一项技术讲透的长文，带图解和交互，在 <https://alexsun07.github.io/ai-dive/>。内容是 `posts/` 下的 HTML 页面。

推送到 `main` 后，GitHub Actions 会自动构建并发布到 GitHub Pages。`/ai-feed/` 首页始终显示最新一期日报的简报；站点根路径 `/` 是一个列出两个板块的入口页。

## 内容放在哪里

```
reports/
  daily/YYYY-MM-DD/        例如 daily/2026-12-10/
    brief.md               简报
    detail-<writer>.md     零个或多个详细报告，例如 detail-claude.md
    media/                 可选：报告引用的本地图片、视频、音频
  weekly/YYYY-Www/         ISO 周，例如 weekly/2026-W50/
  monthly/YYYY-MM/
  quarterly/YYYY-Qn/       例如 quarterly/2026-Q4/
```

每个文件以 YAML front matter 开头：

```yaml
---
title: "AI News Feed · 2026-12-10"
period: daily              # daily | weekly | monthly | quarterly
kind: brief                # brief | detail
date: 2026-12-10           # 发布日期（UTC+8）
window_start: 2026-12-09T06:00:00+08:00
window_end: 2026-12-10T06:00:00+08:00
writer: claude             # 撰写者；详细报告与文件名 detail-<writer>.md 对应
model: "Claude Opus 5.5"   # 撰写该文件的模型的显示名称
---
```

站点只依赖目录名和文件名来决定页面归属；front matter 用于显示标题、时间窗口和作者，缺失时会退回到合理的默认值，不会让构建失败。

### 页面地址

| 文件 | 页面 |
| :-- | :-- |
| `reports/daily/2026-12-10/brief.md` | `/ai-feed/daily/2026-12-10/` |
| `reports/daily/2026-12-10/detail-claude.md` | `/ai-feed/daily/2026-12-10/detail-claude/` |
| `reports/daily/2026-12-10/media/x.png` | `/ai-feed/daily/2026-12-10/media/x.png` |
| `posts/mflashkv/mflashkv-02-cache.html` | `/ai-dive/mflashkv/mflashkv-02-cache.html` |
| 文章列表 | `/ai-dive/` |
| 最新一期日报简报 | `/ai-feed/` |
| 归档 | `/ai-feed/daily/` `/ai-feed/weekly/` `/ai-feed/monthly/` `/ai-feed/quarterly/` |
| 搜索、订阅 | `/ai-feed/search/` `/ai-feed/feed.xml` |
| 入口页 | `/` |

### 支持的 Markdown

正文是普通的 Markdown，不需要任何站点专用语法：

- CommonMark + GFM：表格、任务列表、删除线、自动链接、脚注；
- 标题锚点：`### 标题 {#a1}` 会生成 `id="a1"`，没有显式 id 的标题自动生成；
- 报告之间的链接直接写相对路径，例如 `[详细](detail-claude.md#a3)`、`[之前的报道](../2026-12-08/brief.md#a2)`，构建时会改写成对应页面地址并保留锚点；
- 代码块语法高亮（围栏代码块标注语言即可）；
- 数学公式：行内 `$…$`，块级 `$$…$$`（构建时用 KaTeX 渲染）；
- Mermaid 图：语言标注为 `mermaid` 的围栏代码块；
- 提示块：`> [!NOTE]`、`> [!TIP]`、`> [!IMPORTANT]`、`> [!WARNING]`、`> [!CAUTION]`；
- 图片：相对路径（`media/x.png`）或绝对地址；写了标题（`![alt](src "标题")`）会显示为图注；
- 视频与音频：图片语法指向 `.mp4` / `.webm` / `.mp3` 等文件时渲染为播放器，也可以直接写 `<video>` / `<audio>`；
- 原生 HTML，包括 `<iframe>` 嵌入（自动变成响应式）。

中文与英文、数字之间如果没有空格，构建时会自动补一个空格（代码和网址不受影响）。正文中的字面美元符号建议写成 `\$`，以免被当作公式分隔符。

## AI Deep Dive 的文章

```
posts/
  <文章名>/                 例如 posts/mflashkv/
    post.yaml              可选：标题、摘要、日期、来源、各页的顺序和标题
    <任意名字>.html         一页或多页完整的、可以单独用浏览器打开的 HTML
    其他文件                图片等，原样发布，保持相对路径
```

`post.yaml` 的写法：

```yaml
title: "MFlashKV：把 KV Cache 搬到 SSD 上"
summary: "一两句话的摘要，显示在文章列表里。"
date: 2026-12-11
sources:
  - label: "论文或报告的名称"
    url: "https://…"          # 可以省略
pages:                        # 省略时按文件名排序，标题取各页的 <title>
  - file: mflashkv-explainer.html
    title: "核心思想：提前两层选块"   # 不带“第一讲”这类序号，序号由站点按顺序加
  - file: mflashkv-02-cache.html
    title: "显存缓存：留什么，丢什么"
```

- 每一页发布在 `/ai-dive/<文章名>/<文件名>`，文件名不变，所以页面之间用相对链接互相跳转不需要改动。`/ai-dive/<文章名>/` 显示第一页。
- **页面内容原样发布**：它自己的 HTML、样式和脚本一个字都不改写，可以用任何写法。构建时只在它的正文周围加上站点的几块东西：页眉（标志、板块链接、样式菜单）、页眉下方放大标志的一条、侧边栏和页脚。它们各自放在 shadow root 里，站点的样式进不到页面里，页面的样式也碰不到它们。为了给侧边栏让出位置，站点只会改页面 `<body>` 的左内边距。
- **侧边栏**列出这篇文章的各页（带序号 1、2、3…），当前页下面是本页的小节目录（取页面里的二级标题 `<h2>`，序号是“页号.节号”，例如 2.3；点击跳转，随滚动高亮）。页眉左上角的按钮可以收起和展开它：宽屏上默认展开并记住读者的选择，窄屏上是盖在页面上的抽屉。它在视觉上刻意做得很弱：没有自己的底色和边线（用的是页面 `<body>` 的背景色），当前项只靠加粗和墨色区分，内容从大标志那一条的下方开始，和正文的开头大致齐平。所以**页面自己不要再放各页之间的导航**（上一讲 / 下一讲、各讲列表）；正文里顺带提到其他页的链接照常可以写。
- **标题怎么写**。侧边栏和文章列表是读者过后查阅的入口，标题要脱离上下文也能看懂：
  - 每一页只有一个标题：页面的 `<h1>`、`post.yaml` 里的 `title`、`<title>` 里用的是同一句话。
  - 页标题和小节标题（`<h2>`）直接说明这一部分讲什么，用正文里的术语，不用比喻，不靠前文才能理解。例如写“SSD 读得慢，选块又定得晚”，不写“书库远，而且书单出得太晚”。
  - 长度控制在 14 个汉字以内（两个英文字母或数字约合一个汉字），侧边栏里才能排成一行。
  - 页面里如果给小节标了序号，用和侧边栏相同的“页号.节号”。
- 页眉、侧边栏、页脚的样式跟随读者选的页面样式；明暗跟随系统。页面本身如果没有写深色模式（样式里没有 `prefers-color-scheme`），它们就固定用浅色。
- 文章页和站点其他页面一样，开头是带完整名称“AI Deep Dive”的大标志（比首页的小一号），页面一滚动就收成“AI Dive”并缩进页眉，回到顶部时反向展开。大标志和页眉里的内容与页面正文的左右边缘对齐：位置取自页面的第一个 `<h1>`（左边缘）和它的父元素（右边缘），所以页面要有一个 `<h1>`，放在正文的版心里。
- 页面之间的切换是淡入淡出，页眉和侧边栏保持不动（浏览器不支持跨页过渡时，新页面整体淡入）。
- 页面里不要引用不随文章一起发布的本地文件。
- 某一篇读取失败时构建会跳过它并给出警告，不影响其他内容。

## 本地构建与预览

需要 Node.js 22.12 或更高版本。

```bash
npm ci          # 安装依赖
npm run dev     # 本地预览：http://localhost:8080/ai-feed/，修改后自动刷新
npm run build   # 构建到 _site/
```

## 目录结构

```
reports/                    AI News Feed 的报告（Markdown 与媒体文件）
posts/                      AI Deep Dive 的文章（HTML 页面）
site/                       页面模板与样式
  _includes/base.njk        页面骨架；`section` 说明页面属于哪个板块（默认是 feed）
  _includes/chrome.njk      页眉和页脚，普通页面和文章页共用
  _includes/article.njk     单篇报告的版式
  _includes/period-card.njk 列表里的一期（卡片）
  _includes/logos.njk       两个板块、四种样式的标志（内联 SVG 轮廓，由字体文件生成，不要手改）
  index.njk                 简报首页（最新日报简报）
  dive-index.njk            AI Deep Dive 的文章列表
  dive-post.njk             文章的每一页：原样输出页面，加上页眉、侧边栏和页脚
  landing.njk               根路径 `/` 的入口页
  report.njk                每个简报 / 详细报告一个页面
  archive.njk               日报 / 周报 / 月报 / 季报归档
  search.njk, search-index.njk, feed.njk, 404.njk
  styles/app.css            样式入口：Tailwind CSS、daisyUI 主题与少量调整
  assets/js/site.js         主题切换、目录高亮、Mermaid 加载
  assets/js/search.js       站内搜索
  assets/js/frame.js        文章页的页眉、侧边栏、页脚：样式菜单、标志的展开收起、与正文对齐、侧边栏开关和小节目录
  assets/favicon.svg        站点图标（SVG）；assets/icons/ 下是 PNG、ICO 和 apple-touch-icon
  assets/logo/              每种样式的标志文件：长名称、短名称、图标（SVG，文字已转成轮廓）
  manifest.njk              Web App Manifest
lib/
  reports.js                扫描 reports/，生成页面、导航、搜索索引和订阅数据
  posts.js                  扫描 posts/，把每个 HTML 页面拆成可以插入页眉页脚的几段
  frame.js                  把编译好的样式表改成能在 shadow root 里使用的版本（frame.css），以及文章页的文档级规则（frame-global.css）
  markdown.js               Markdown 渲染规则
  dates.js                  日期与时间窗口格式化（固定 UTC+8）
  config.js                 两个板块的路径前缀（`/ai-feed`、`/ai-dive`）与站点地址
eleventy.config.js          Eleventy 配置（构建时同时编译样式）
.github/workflows/deploy.yml  构建并发布到 GitHub Pages
```

## 技术栈

- [Eleventy](https://www.11ty.dev/) 负责模板、分页和静态资源；
- [markdown-it](https://github.com/markdown-it/markdown-it) 及少量插件负责 Markdown；[highlight.js](https://highlightjs.org/) 做构建时语法高亮，[KaTeX](https://katex.org/) 做构建时公式渲染；
- 样式基于 [Tailwind CSS](https://tailwindcss.com/)、组件库 [daisyUI](https://daisyui.com/) 和 Tailwind 的 typography 插件：页面由现成组件（导航、卡片、标签页、徽章、按钮、提示框等）拼成，长文排版用 `prose`，浅色 / 深色是两套 daisyUI 主题；
- [Mermaid](https://mermaid.js.org/) 只在包含图表的页面按需加载；
- 字体、样式和脚本全部随站点自托管，页面不请求任何第三方资源（报告里引用的外部图片和视频嵌入除外）。

## 页面样式

页头右侧（明暗切换按钮旁）有一个“样式”菜单，可以在四种样式之间切换，选择会记在浏览器里；每种样式都有浅色和深色。每种样式是一套 daisyUI 主题（配色、圆角、边框）加上自己的标志、标题字体和简报条目的排法，浏览器标签页上的图标也跟着换：

- **暖纸**（默认）：暖色纸底、墨色、一个赤陶色点缀；衬线标题（Newsreader），条目是两栏卡片。标志是九个点，赤陶色的那个跳出格子；
- **报头**：新闻纸底色、粗黑的高对比衬线字（Playfair Display）、红色句点、上下双线；正文也用衬线字，条目排成两栏报纸分栏；
- **终端**：终端窗口的配色、等宽标题（JetBrains Mono）、直角与细边框；标志是提示符加 `ai-feed` 和一个闪烁的光标；
- **色块**：白、黑、红三色，粗的无衬线标题（Inter Tight）、描边和硬阴影；宽屏上条目排成三栏。标志是红色方块里的 AI，对比最强的只有标志和页头，正文区域用的是同一套颜色的柔和版本，卡片被指到时才变成黑色描边和黑色阴影。

两个板块共用这四种样式，标志的图形相同，只是名称不同（AI News Feed / AI Feed，AI Deep Dive / AI Dive）。标志的文字都已转成 SVG 轮廓，显示不依赖字体加载。首页和归档页开头是带完整名称“AI News Feed”的大标志：页面一滚动，News 的字母依次向左收起消失，名称变成“AI Feed”，同时标志缩进页头；回到顶部时反向展开。有页头横线的样式里，横线在标志缩进页头之后才出现，两者不会在途中交叉。终端样式下是逐个字符删除和键入，报头样式下斜体从 News 交给 Feed。
