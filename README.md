# AI News Feed

每日、每周、每月、每季的 AI 技术动态简报，发布在 <https://alexsun07.github.io/ai-feed/>。

这个仓库是一个静态站点：把 Markdown 文件放到 `reports/` 下，推送到 `main`，GitHub Actions 会自动构建并发布到 GitHub Pages。`/ai-feed/` 首页始终显示最新一期日报的简报；站点根路径 `/` 只是一个指向它的简单入口页。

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

## 本地构建与预览

需要 Node.js 22.12 或更高版本。

```bash
npm ci          # 安装依赖
npm run dev     # 本地预览：http://localhost:8080/ai-feed/，修改后自动刷新
npm run build   # 构建到 _site/
```

## 目录结构

```
reports/                    报告内容（Markdown 与媒体文件）
site/                       页面模板与样式
  _includes/base.njk        页面骨架：页头、导航、页脚
  _includes/article.njk     单篇报告的版式
  _includes/period-card.njk 列表里的一期（卡片）
  _includes/logos.njk       四种样式的标志（内联 SVG 轮廓，由字体文件生成，不要手改）
  index.njk                 简报首页（最新日报简报）
  landing.njk               根路径 `/` 的入口页
  report.njk                每个简报 / 详细报告一个页面
  archive.njk               日报 / 周报 / 月报 / 季报归档
  search.njk, search-index.njk, feed.njk, 404.njk
  styles/app.css            样式入口：Tailwind CSS、daisyUI 主题与少量调整
  assets/js/site.js         主题切换、目录高亮、Mermaid 加载
  assets/js/search.js       站内搜索
  assets/favicon.svg        站点图标（SVG）；assets/icons/ 下是 PNG、ICO 和 apple-touch-icon
  assets/logo/              每种样式的标志文件：长名称、短名称、图标（SVG，文字已转成轮廓）
  manifest.njk              Web App Manifest
lib/
  reports.js                扫描 reports/，生成页面、导航、搜索索引和订阅数据
  markdown.js               Markdown 渲染规则
  dates.js                  日期与时间窗口格式化（固定 UTC+8）
  config.js                 站点路径前缀（`/ai-feed`）与站点地址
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

标志的文字都已转成 SVG 轮廓，显示不依赖字体加载。首页和归档页开头是带完整名称“AI News Feed”的大标志：页面一滚动，News 的字母依次向左收起消失，名称变成“AI Feed”，同时标志缩进页头；回到顶部时反向展开。有页头横线的样式里，横线在标志缩进页头之后才出现，两者不会在途中交叉。终端样式下是逐个字符删除和键入，报头样式下斜体从 News 交给 Feed。
