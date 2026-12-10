// Markdown rendering: markdown-it plus a handful of small rules.
//
// Everything a report needs is plain CommonMark/GFM; nothing here requires
// generator-specific syntax in the source files.

import fs from "node:fs";
import path from "node:path";
import MarkdownIt from "markdown-it";
import hljs from "highlight.js";
import katexLib from "katex";
import { imageSize } from "image-size";
import { katex } from "@mdit/plugin-katex";
import { footnote } from "@mdit/plugin-footnote";
import { tasklist } from "@mdit/plugin-tasklist";
import { alert } from "@mdit/plugin-alert";

const VIDEO_EXT = new Set(["mp4", "webm", "mov", "m4v", "ogv"]);
const AUDIO_EXT = new Set(["mp3", "m4a", "ogg", "oga", "wav", "flac", "aac"]);
const ALERT_TITLES = {
  note: "说明",
  tip: "提示",
  important: "重要",
  warning: "警告",
  caution: "注意",
};

const ALERT_STYLES = {
  note: ["alert-info", "text-info"],
  tip: ["alert-success", "text-success"],
  important: ["alert-info", "text-info"],
  warning: ["alert-warning", "text-warning"],
  caution: ["alert-error", "text-error"],
};

const escapeHtml = (s) =>
  String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

// ---------------------------------------------------------------------------
// URL handling
// ---------------------------------------------------------------------------

const isExternal = (href) => /^(?:[a-z][a-z0-9+.-]*:|\/\/)/i.test(href);
const isHttp = (href) => /^(?:https?:)?\/\//i.test(href);

/** `daily/2026-12-10/detail-x.md` -> `/daily/2026-12-10/detail-x/` */
export function pageUrlForFile(rel, prefix = "") {
  const dir = path.posix.dirname(rel);
  const base = path.posix.basename(rel, ".md");
  return base === "brief" ? `${prefix}/${dir}/` : `${prefix}/${dir}/${base}/`;
}

/**
 * Resolve a URL found in a report against the report's own location.
 * Relative links to `.md` files become page URLs (anchor preserved); every
 * other relative URL becomes root-absolute so that the same HTML works on the
 * home page, the period page and in the feed.
 */
export function resolveUrl(href, env) {
  if (!href || !env || !env.dir) return { url: href };
  if (isExternal(href)) return { url: href, external: isHttp(href) };
  if (href.startsWith("#") || href.startsWith("/") || href.startsWith("?")) return { url: href };

  const m = /^([^?#]*)(\?[^#]*)?(#.*)?$/.exec(href);
  const rawPath = m[1];
  const query = m[2] || "";
  const hash = m[3] || "";
  let decoded = rawPath;
  try {
    decoded = decodeURI(rawPath);
  } catch {
    /* keep as written */
  }
  const joined = path.posix.normalize(path.posix.join(env.dir, decoded));
  if (joined.startsWith("..")) {
    env.warn?.(`link escapes the reports tree: ${href}`);
    return { url: href };
  }
  if (/\.md$/i.test(joined)) {
    if (env.known && !env.known.has(joined)) env.warn?.(`link target not found: ${href}`);
    return { url: encodeURI(pageUrlForFile(joined, env.base || "")) + hash, internal: true };
  }
  return { url: encodeURI(`${env.base || ""}/${joined}`) + query + hash, local: joined };
}

const mediaKind = (url) => {
  const clean = String(url).split(/[?#]/)[0];
  const ext = clean.slice(clean.lastIndexOf(".") + 1).toLowerCase();
  if (VIDEO_EXT.has(ext)) return "video";
  if (AUDIO_EXT.has(ext)) return "audio";
  return "image";
};

// ---------------------------------------------------------------------------
// CJK / Latin spacing
// ---------------------------------------------------------------------------

const CJK = "\\u2e80-\\u2fdf\\u3040-\\u30ff\\u3100-\\u312f\\u3400-\\u4dbf\\u4e00-\\u9fff\\uf900-\\ufaff";
const RE_CJK_LATIN = new RegExp(`([${CJK}])([A-Za-z0-9])`, "g");
const RE_LATIN_CJK = new RegExp(`([A-Za-z0-9%])([${CJK}])`, "g");
const RE_CJK_END = new RegExp(`[${CJK}]$`);
const RE_CJK_START = new RegExp(`^[${CJK}]`);
const RE_LATIN_END = /[A-Za-z0-9%]$/;
const RE_LATIN_START = /^[A-Za-z0-9]/;
const RE_OPEN_PUNCT = /[（《〈「『【〔“‘(\[]$/;
const RE_CLOSE_PUNCT = /^[，。、；：！？）》〉」』】〕”’,.;:!?)\]%]/;

/** Insert a space between Han/Kana and adjacent Latin letters or digits. */
export const spaceCjk = (s) => s.replace(RE_CJK_LATIN, "$1 $2").replace(RE_LATIN_CJK, "$1 $2");

function spacingRule(state) {
  for (const block of state.tokens) {
    if (block.type !== "inline" || !block.children) continue;
    let prev = null; // last text token seen
    let prevIsCode = false;
    let opened = false; // an opening tag sits between prev and the current token
    let skip = 0; // inside an autolink: leave the visible URL untouched
    for (const tok of block.children) {
      if (tok.type === "link_open") {
        if (tok.markup === "linkify" || tok.markup === "autolink") skip++;
        opened = true;
        continue;
      }
      if (tok.type === "link_close") {
        if (skip) skip--;
        continue;
      }
      if (tok.type === "text") {
        if (!tok.content) continue;
        if (!skip) tok.content = spaceCjk(tok.content);
        if (prev) {
          const a = prev.content;
          const b = tok.content;
          const need =
            (prevIsCode && RE_CJK_START.test(b)) ||
            (!prevIsCode && RE_CJK_END.test(a) && RE_LATIN_START.test(b)) ||
            (!prevIsCode && RE_LATIN_END.test(a) && RE_CJK_START.test(b));
          if (need) {
            if (opened && !prevIsCode) prev.content += " ";
            else tok.content = " " + tok.content;
          }
        }
        prev = tok;
        prevIsCode = false;
        opened = false;
      } else if (tok.type === "code_inline") {
        if (prev && !prevIsCode && RE_CJK_END.test(prev.content)) prev.content += " ";
        prev = tok;
        prevIsCode = true;
        opened = false;
      } else if (tok.nesting === 1) {
        opened = true;
      } else if (tok.type === "math_inline") {
        // Rendered math is an atomic box, so the browser's rules against
        // starting a line with "，" or ending one with "（" do not reach across
        // it. Pull the adjacent punctuation into the same unbreakable span.
        const i = block.children.indexOf(tok);
        const before = block.children[i - 1];
        const after = block.children[i + 1];
        const meta = { ...(tok.meta || {}) };
        if (before && before.type === "text" && RE_OPEN_PUNCT.test(before.content)) {
          meta.lead = before.content.slice(-1);
          before.content = before.content.slice(0, -1);
        }
        if (after && after.type === "text" && RE_CLOSE_PUNCT.test(after.content)) {
          meta.trail = after.content[0];
          after.content = after.content.slice(1);
        }
        tok.meta = meta;
        prev = null;
        prevIsCode = false;
        opened = false;
      } else if (tok.nesting === 0) {
        // images, breaks, math, raw html: reset the boundary
        prev = null;
        prevIsCode = false;
        opened = false;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Headings: explicit {#id}, generated ids, anchors, outline
// ---------------------------------------------------------------------------

// Component classes come from daisyUI; one colour per section, cycling.
const TONES = [
  { badge: "badge-primary", btn: "btn-primary", status: "status-primary", feature: "bg-primary/10" },
  { badge: "badge-secondary", btn: "btn-secondary", status: "status-secondary", feature: "bg-secondary/10" },
  { badge: "badge-accent", btn: "btn-accent", status: "status-accent", feature: "bg-accent/10" },
];
const toneOf = (sec) => TONES[(Math.max(sec, 1) - 1) % TONES.length];

const RE_HEADING_ID = /\s*\{#([A-Za-z][\w:.-]*)\}\s*$/;
const RE_ITEM_ID = /^[a-z]\d{1,3}$/i;

const slugify = (s) =>
  s
    .trim()
    .toLowerCase()
    .replace(/[\s\u3000]+/g, "-")
    .replace(/[^\p{L}\p{N}_-]+/gu, "")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "");

const inlineText = (children) =>
  (children || [])
    .map((t) => {
      if (t.type === "text" || t.type === "code_inline") return t.content;
      if (t.type === "image") return t.content;
      if (t.type === "softbreak" || t.type === "hardbreak") return " ";
      if (t.type === "math_inline") return t.content;
      return "";
    })
    .join("");

function headingRule(state) {
  const env = state.env || {};
  const tokens = state.tokens;
  const used = new Set();
  const headings = [];

  // A leading H1 duplicates the page title: lift it out of the body.
  const firstOpen = tokens.findIndex((t) => t.type !== "front_matter");
  if (firstOpen >= 0 && tokens[firstOpen].type === "heading_open" && tokens[firstOpen].tag === "h1") {
    env.h1 = inlineText(tokens[firstOpen + 1].children).replace(RE_HEADING_ID, "").trim();
    tokens.splice(firstOpen, 3);
  }

  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i].type !== "heading_open") continue;
    const open = tokens[i];
    const inline = tokens[i + 1];
    const children = inline.children || [];
    let id = null;
    const last = children[children.length - 1];
    if (last && last.type === "text") {
      const m = RE_HEADING_ID.exec(last.content);
      if (m) {
        id = m[1];
        last.content = last.content.replace(RE_HEADING_ID, "");
        if (!last.content) children.pop();
      }
    }
    headings.push({ open, inline, id, explicit: Boolean(id), level: Number(open.tag.slice(1)) });
    if (id) used.add(id);
  }

  let auto = 0;
  let sec = 0;
  let firstItem = false;
  for (const h of headings) {
    const text = inlineText(h.inline.children).trim();
    if (!h.id) {
      const base = slugify(text) || `section-${++auto}`;
      let id = base;
      for (let n = 2; used.has(id); n++) id = `${base}-${n}`;
      h.id = id;
      used.add(id);
    }
    h.open.attrSet("id", h.id);
    h.text = text;

    const brief = env.kind === "brief";
    if (h.level === 2) {
      sec++;
      firstItem = true;
    }
    const tone = toneOf(sec);
    const isItem = h.explicit && RE_ITEM_ID.test(h.id);
    h.open.attrJoin("class", "scroll-mt-4 md:scroll-mt-20");
    if (brief && h.level === 2) {
      h.open.attrJoin("class", "not-prose flex items-center gap-3 font-display text-2xl font-extrabold text-base-content mb-4");
      const dot = new state.Token("html_inline", "", 0);
      dot.content = `<span class="status status-lg ${tone.status}" aria-hidden="true"></span>`;
      h.inline.children.unshift(dot);
    }
    if (brief && h.level === 3) {
      const featured = firstItem && sec > 0;
      firstItem = false;
      h.open.meta = { featured };
      h.open.attrJoin("class", `not-prose font-display font-bold leading-snug text-pretty text-base-content text-lg${featured ? " md:text-2xl md:leading-snug" : ""}`);
    }
    if (isItem) {
      const anchor = new state.Token("html_inline", "", 0);
      const layout = brief ? "flex w-fit mb-2" : "mr-2 align-middle";
      anchor.content = `<a class="item-id badge badge-soft ${tone.badge} badge-sm font-mono font-bold no-underline ${layout}" href="#${escapeHtml(h.id)}" title="本条链接">${escapeHtml(h.id.toUpperCase())}</a>`;
      h.inline.children.unshift(anchor);
    }
  }

  env.headings = headings.map((h) => ({
    id: h.id,
    text: h.text,
    level: h.level,
    item: h.explicit && RE_ITEM_ID.test(h.id),
  }));
}

// ---------------------------------------------------------------------------
// Links, images and raw HTML
// ---------------------------------------------------------------------------

function rewriteRawHtml(html, env) {
  return html.replace(/<[a-zA-Z][^<>]*>/g, (tag) => {
    let out = tag.replace(/\b(src|href|poster)\s*=\s*("([^"]*)"|'([^']*)')/gi, (all, name, _q, dq, sq) => {
      const value = dq ?? sq;
      const { url } = resolveUrl(value, env);
      return `${name}="${escapeHtml(url)}"`;
    });
    if (/^<iframe\b/i.test(out)) {
      const w = /\bwidth\s*=\s*["']?(\d+)["']?/i.exec(out);
      const h = /\bheight\s*=\s*["']?(\d+)["']?/i.exec(out);
      let extra = "";
      if (!/\bloading\s*=/i.test(out)) extra += ' loading="lazy"';
      if (w && h && !/\bstyle\s*=/i.test(out)) extra += ` style="aspect-ratio: ${w[1]} / ${h[1]}"`;
      out = out.replace(/\s*\/?>$/, `${extra}>`);
    }
    return out;
  });
}

function linkRule(state) {
  const env = state.env || {};
  const walk = (tokens) => {
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (tok.type === "html_block" || tok.type === "html_inline") {
        if (!tok.content.startsWith('<a class="item-id"') && !tok.content.startsWith('<a class="anchor"')) {
          tok.content = rewriteRawHtml(tok.content, env);
          if (/<iframe\b/i.test(tok.content)) env.hasEmbed = true;
        }
      } else if (tok.type === "link_open") {
        const r = resolveUrl(tok.attrGet("href"), env);
        tok.attrSet("href", r.url);
        if (r.internal) tok.meta = { ...(tok.meta || {}), internal: true };
        if (r.external) {
          tok.attrSet("target", "_blank");
          tok.attrSet("rel", "noopener noreferrer");
        }
      } else if (tok.type === "image") {
        const r = resolveUrl(tok.attrGet("src"), env);
        tok.attrSet("src", r.url);
        tok.meta = { ...(tok.meta || {}), local: r.local };
      }
      if (tok.children) walk(tok.children);
    }
  };
  walk(state.tokens);
}

/** A paragraph holding nothing but one image/video becomes a <figure>. */
function figureRule(state) {
  const tokens = state.tokens;
  for (let i = 0; i + 2 < tokens.length; i++) {
    if (tokens[i].type !== "paragraph_open" || tokens[i + 1].type !== "inline") continue;
    const kids = (tokens[i + 1].children || []).filter((t) => !(t.type === "text" && !t.content.trim()));
    let img = null;
    if (kids.length === 1 && kids[0].type === "image") img = kids[0];
    else if (kids.length === 3 && kids[0].type === "link_open" && kids[1].type === "image" && kids[2].type === "link_close")
      img = kids[1];
    if (!img) continue;
    tokens[i].tag = "figure";
    tokens[i + 2].tag = "figure";
    tokens[i].attrJoin("class", `media media-${mediaKind(img.attrGet("src"))} text-center`);
    img.meta = { ...(img.meta || {}), figure: true };
  }
}

// ---------------------------------------------------------------------------
// Structure: sections, items and the closing row of links
// ---------------------------------------------------------------------------

const RE_LINK_SEP = /^[\s　·•|｜,，、;；/]*$/;

/**
 * Group the document into sections (H2) and items (H3).
 * In a brief every item becomes a card: title, a short body and, when the
 * item ends with a paragraph made only of links, a row of link buttons.
 * Detail reports keep plain long-form flow; the wrappers only add structure.
 */
function structureRule(state) {
  const brief = (state.env || {}).kind === "brief";
  const src = state.tokens;
  const out = [];
  const html = (content) => {
    const t = new state.Token("html_block", "", 0);
    t.content = content;
    return t;
  };
  let secOpen = false;
  let gridOpen = false;
  let itemOpen = false;
  let bodyOpen = false;
  let secIndex = 0;
  let secHeading = null;
  let secCount = 0;
  let lastPara = -1; // index in `out` of the last top-level paragraph of the current item

  // Returns true when the item's last block is a paragraph of links only.
  const markLinks = () => {
    if (lastPara < 0 || out.length !== lastPara + 3) return false;
    const open = out[lastPara];
    const inline = out[lastPara + 1];
    if (!inline || inline.type !== "inline" || out[lastPara + 2].type !== "paragraph_close") return false;
    const kids = inline.children || [];
    let links = 0;
    let depth = 0;
    for (const k of kids) {
      if (k.type === "link_open") {
        depth++;
        links++;
      } else if (k.type === "link_close") depth--;
      else if (depth === 0 && !(k.type === "text" && RE_LINK_SEP.test(k.content))) return false;
    }
    if (!links) return false;
    const tone = toneOf(secIndex);
    open.attrJoin("class", "item-links not-prose card-actions mt-auto pt-1");
    depth = 0;
    for (const k of kids) {
      if (k.type === "link_open") {
        depth++;
        k.attrJoin(
          "class",
          k.meta?.internal
            ? `btn btn-sm btn-soft ${tone.btn}`
            : "btn btn-sm btn-soft after:-ml-0.5 after:opacity-50 after:content-['↗']",
        );
      } else if (k.type === "link_close") depth--;
      else if (depth === 0 && k.type === "text") k.content = " ";
    }
    return true;
  };
  const closeItem = () => {
    if (!itemOpen) return;
    if (brief) {
      const hasLinks = markLinks();
      if (bodyOpen) {
        if (hasLinks) out.splice(lastPara, 0, html("</div>\n"));
        else out.push(html("</div>\n"));
      }
      out.push(html("</div></article>\n"));
    } else out.push(html("</article>\n"));
    itemOpen = false;
    bodyOpen = false;
    lastPara = -1;
  };
  const closeSec = () => {
    closeItem();
    if (gridOpen) out.push(html("</div>\n"));
    gridOpen = false;
    if (!secOpen) return;
    if (brief && secHeading && secCount) {
      const badge = new state.Token("html_inline", "", 0);
      badge.content = `<span class="badge badge-soft ${toneOf(secIndex).badge} font-mono font-bold">${secCount}</span>`;
      secHeading.children.push(badge);
    }
    if (brief && secHeading) {
      const rule = new state.Token("html_inline", "", 0);
      rule.content = '<span class="h-px flex-1 bg-linear-to-r from-base-content/20 to-transparent" aria-hidden="true"></span>';
      secHeading.children.push(rule);
    }
    out.push(html("</section>\n"));
    secOpen = false;
  };

  for (let i = 0; i < src.length; i++) {
    const tok = src[i];
    const top = tok.level === 0;
    if (top && tok.type === "heading_open" && tok.tag === "h2") {
      closeSec();
      out.push(html(`<section class="sec${brief ? " mt-10" : ""}" data-sec="${++secIndex}">\n`));
      secOpen = true;
      secHeading = src[i + 1];
      secCount = 0;
    } else if (top && tok.type === "heading_open" && tok.tag === "h3") {
      closeItem();
      if (brief) {
        if (!gridOpen) out.push(html('<div class="grid gap-4 md:grid-cols-2 rows:max-w-4xl rows:gap-0 rows:md:grid-cols-1 trio:lg:grid-cols-3">\n'));
        gridOpen = true;
        const look = tok.meta?.featured
          ? `md:col-span-2 rows:md:col-span-1 trio:lg:col-span-3 ${toneOf(secIndex).feature} rows:bg-transparent`
          : "card-border border-base-300 bg-base-100 rows:border-0 rows:bg-transparent";
        const row =
          "reveal transition-[border-color,box-shadow] duration-300 hover:border-primary/40 hover:shadow-lg hover:shadow-primary/10 focus-within:border-primary/40 rows:rounded-none rows:border-b rows:border-base-300 rows:hover:border-base-300 rows:hover:shadow-none";
        out.push(html(`<article class="item card ${look} ${row}"><div class="card-body gap-3 p-5 sm:p-6 rows:px-0">\n`));
      } else out.push(html('<article class="item">\n'));
      itemOpen = true;
      secCount++;
    } else if (top && (tok.type === "footnote_block_open" || (tok.type === "heading_open" && tok.tag === "h1"))) {
      closeSec();
    }
    if (itemOpen && top) {
      if (tok.type === "paragraph_open") lastPara = out.length;
      else if (tok.type !== "paragraph_close") lastPara = -1;
    }
    out.push(tok);
    if (brief && itemOpen && !bodyOpen && top && tok.type === "heading_close" && tok.tag === "h3") {
      out.push(html('<div class="prose max-w-none prose-p:my-2">\n'));
      bodyOpen = true;
    }
  }
  closeSec();
  state.tokens = out;
}

function renderImage(tokens, idx, options, env, self) {
  const tok = tokens[idx];
  const src = tok.attrGet("src") || "";
  const title = tok.attrGet("title");
  const alt = self.renderInlineAsText(tok.children || [], options, env);
  const inFigure = tok.meta?.figure;
  const caption = inFigure && title ? `<figcaption>${escapeHtml(spaceCjk(title))}</figcaption>` : "";
  const titleAttr = !inFigure && title ? ` title="${escapeHtml(title)}"` : "";
  const kind = mediaKind(src);

  if (kind === "video") {
    const label = alt ? ` aria-label="${escapeHtml(alt)}"` : "";
    return `<video class="w-full rounded-lg" controls playsinline preload="metadata" src="${escapeHtml(src)}"${label}${titleAttr}><a href="${escapeHtml(src)}">${escapeHtml(alt || "视频")}</a></video>${caption}`;
  }
  if (kind === "audio") {
    const label = alt ? ` aria-label="${escapeHtml(alt)}"` : "";
    return `<audio class="w-full" controls preload="metadata" src="${escapeHtml(src)}"${label}${titleAttr}><a href="${escapeHtml(src)}">${escapeHtml(alt || "音频")}</a></audio>${caption}`;
  }

  let dims = "";
  if (tok.meta?.local && env?.root) {
    try {
      const { width, height } = imageSize(fs.readFileSync(path.join(env.root, tok.meta.local)));
      if (width && height) dims = ` width="${width}" height="${height}"`;
    } catch {
      env.warn?.(`image not found or unreadable: ${tok.meta.local}`);
    }
  }
  return `<img class="mx-auto rounded-lg" src="${escapeHtml(src)}" alt="${escapeHtml(alt)}"${dims}${titleAttr} loading="lazy" decoding="async">${caption}`;
}

// ---------------------------------------------------------------------------
// Code, diagrams, tables
// ---------------------------------------------------------------------------

function renderCode(content, info, env) {
  const lang = (info || "").trim().split(/\s+/)[0].toLowerCase();
  if (lang === "mermaid") {
    if (env) env.hasMermaid = true;
    return `<pre class="mermaid not-prose my-6 overflow-x-auto text-center text-sm">${escapeHtml(content.trim())}</pre>\n`;
  }
  if (lang === "math") {
    try {
      if (env) env.hasMath = true;
      return `<p class="katex-block overflow-x-auto">${katexLib.renderToString(content, { displayMode: true, throwOnError: false })}</p>\n`;
    } catch {
      /* fall through to plain code */
    }
  }
  let body = escapeHtml(content);
  if (lang && hljs.getLanguage(lang)) {
    try {
      body = hljs.highlight(content, { language: lang, ignoreIllegals: true }).value;
    } catch {
      /* keep escaped source */
    }
  }
  const cls = lang ? `hljs language-${escapeHtml(lang)}` : "hljs";
  return `<pre${lang ? ` data-lang="${escapeHtml(lang)}"` : ""}><code class="${cls}">${body}</code></pre>\n`;
}

// ---------------------------------------------------------------------------
// Plain-text sections (search index, excerpts, word counts)
// ---------------------------------------------------------------------------

function collectSections(tokens) {
  const sections = [{ id: "", title: "", level: 0, text: [] }];
  let current = sections[0];
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok.type === "heading_open" && (tok.tag === "h2" || tok.tag === "h3")) {
      current = {
        id: tok.attrGet("id") || "",
        title: inlineText(tokens[i + 1].children).trim(),
        level: Number(tok.tag.slice(1)),
        text: [],
      };
      sections.push(current);
      i += 2;
      continue;
    }
    if (tok.type === "inline") current.text.push(inlineText(tok.children));
    else if (tok.type === "fence" || tok.type === "code_block") {
      if (!/^mermaid\b/.test(tok.info || "")) current.text.push(tok.content);
    }
  }
  return sections.map((s) => ({ ...s, text: s.text.join(" ").replace(/\s+/g, " ").trim() }));
}

// ---------------------------------------------------------------------------

export function createMarkdown() {
  const md = new MarkdownIt({ html: true, linkify: true, typographer: false, breaks: false });

  md.use(katex, { throwOnError: false, logger: () => "ignore" });
  md.use(footnote);
  md.use(tasklist, {
    containerClass: "task-list list-none pl-0",
    itemClass: "task-list-item",
    checkboxClass: "checkbox checkbox-xs mr-2 align-middle",
  });
  md.use(alert, {
    openRenderer: (tokens, idx) => {
      const name = (/markdown-alert-(\w+)/.exec(tokens[idx].attrGet("class") || "") || [])[1] || "note";
      return `<div role="alert" class="alert alert-soft ${(ALERT_STYLES[name] || ALERT_STYLES.note)[0]} my-5 block text-base-content">\n`;
    },
    closeRenderer: () => "</div>\n",
    titleRenderer: (tokens, idx) => {
      const name = tokens[idx].content.toLowerCase();
      return `<p class="not-prose mb-1 text-sm font-bold ${(ALERT_STYLES[name] || ALERT_STYLES.note)[1]}">${ALERT_TITLES[name] || escapeHtml(tokens[idx].content)}</p>\n`;
    },
  });

  md.core.ruler.push("report_spacing", spacingRule);
  md.core.ruler.push("report_headings", headingRule);
  md.core.ruler.push("report_links", linkRule);
  md.core.ruler.push("report_figures", figureRule);
  md.core.ruler.push("report_structure", structureRule);

  md.renderer.rules.image = renderImage;
  md.renderer.rules.fence = (tokens, idx, _o, env) => renderCode(tokens[idx].content, tokens[idx].info, env);
  md.renderer.rules.code_block = (tokens, idx, _o, env) => renderCode(tokens[idx].content, "", env);
  md.renderer.rules.table_open = () => '<div class="overflow-x-auto"><table class="w-max min-w-full">\n';
  md.renderer.rules.table_close = () => "</table></div>\n";

  // Glue a footnote marker to the word before it so it never starts a line.
  const renderFootnoteRef = md.renderer.rules.footnote_ref;
  if (renderFootnoteRef)
    md.renderer.rules.footnote_ref = (tokens, idx, o, env, self) => "\u2060" + renderFootnoteRef(tokens, idx, o, env, self);

  const renderMathInline = md.renderer.rules.math_inline;
  const renderMathBlock = md.renderer.rules.math_block;
  if (renderMathInline)
    md.renderer.rules.math_inline = (tokens, idx, o, env, self) => {
      if (env) env.hasMath = true;
      const html = renderMathInline(tokens, idx, o, env, self);
      const { lead = "", trail = "" } = tokens[idx].meta || {};
      return lead || trail ? `<span class="whitespace-nowrap">${escapeHtml(lead)}${html}${escapeHtml(trail)}</span>` : html;
    };
  if (renderMathBlock)
    md.renderer.rules.math_block = (tokens, idx, o, env, self) => {
      if (env) env.hasMath = true;
      return renderMathBlock(tokens, idx, o, env, self);
    };

  return md;
}

/**
 * Render one report body.
 * @param {MarkdownIt} md
 * @param {string} source markdown without front matter
 * @param {{dir: string, root: string, known: Set<string>, warn: (m: string) => void}} ctx
 */
export function renderReport(md, source, ctx) {
  const env = { ...ctx };
  const tokens = md.parse(source, env);
  const html = md.renderer.render(tokens, md.options, env);
  return {
    html,
    h1: env.h1 || "",
    headings: env.headings || [],
    sections: collectSections(tokens),
    hasMath: Boolean(env.hasMath),
    hasMermaid: Boolean(env.hasMermaid),
  };
}
