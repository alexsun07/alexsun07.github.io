// Discovers the markdown files placed under reports/ and turns them into the
// data the templates render: periods, pages, search shards and feed entries.
//
// Layout expected under reports/:
//   daily/YYYY-MM-DD/      weekly/YYYY-Www/      monthly/YYYY-MM/      quarterly/YYYY-Qn/
// each holding brief.md, zero or more detail-<writer>.md and an optional media/ folder.

import fs from "node:fs";
import path from "node:path";
import { load as parseYaml } from "js-yaml";
import { createMarkdown, renderReport, pageUrlForFile, spaceCjk } from "./markdown.js";
import {
  parseDay,
  dayString,
  dayLabel,
  weekday,
  isoWeekStart,
  addDays,
  parseInstant,
  isoLocal,
  windowLabel,
} from "./dates.js";

const TYPES = [
  {
    key: "daily",
    label: "日报",
    unit: "天",
    pattern: /^(\d{4})-(\d{1,2})-(\d{1,2})$/,
    describe([y, m, d]) {
      const day = { y, m, d };
      return {
        sort: [y, m, d],
        start: day,
        mark: { big: String(d).padStart(2, "0"), unit: `${m}月`, small: `${y} · ${weekday(day)}` },
        label: `${dayLabel(day)} ${weekday(day)}`,
        short: `${m}月${d}日`,
        sub: weekday(day),
        group: `${y}年${m}月`,
      };
    },
  },
  {
    key: "weekly",
    label: "周报",
    unit: "周",
    pattern: /^(\d{4})-W(\d{1,2})$/i,
    describe([y, w]) {
      const start = isoWeekStart(y, w);
      const end = addDays(start, 6);
      return {
        sort: [y, w],
        start,
        mark: { big: String(w).padStart(2, "0"), unit: "周", small: `${y} · ${dayLabel(start, false)} – ${dayLabel(end, false)}` },
        label: `${y}年 第${w}周`,
        short: `第${w}周`,
        sub: `${dayLabel(start, false)} – ${dayLabel(end, false)}`,
        group: `${y}年`,
      };
    },
  },
  {
    key: "monthly",
    label: "月报",
    unit: "月",
    pattern: /^(\d{4})-(\d{1,2})$/,
    describe([y, m]) {
      return {
        sort: [y, m],
        start: { y, m, d: 1 },
        mark: { big: String(m).padStart(2, "0"), unit: "月", small: String(y) },
        label: `${y}年${m}月`,
        short: `${m}月`,
        sub: "",
        group: `${y}年`,
      };
    },
  },
  {
    key: "quarterly",
    label: "季报",
    unit: "季度",
    pattern: /^(\d{4})-Q([1-4])$/i,
    describe([y, q]) {
      return {
        sort: [y, q],
        start: { y, m: (q - 1) * 3 + 1, d: 1 },
        mark: { big: `Q${q}`, unit: "季度", small: `${y} · ${(q - 1) * 3 + 1}月 – ${q * 3}月` },
        label: `${y}年 第${q}季度`,
        short: `第${q}季度`,
        sub: `${(q - 1) * 3 + 1}月 – ${q * 3}月`,
        group: `${y}年`,
      };
    },
  },
];

const RE_FRONT_MATTER = /^\uFEFF?---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/;

function readReport(abs, warn) {
  const raw = fs.readFileSync(abs, "utf8");
  const m = RE_FRONT_MATTER.exec(raw);
  if (!m) return { data: {}, body: raw.replace(/^\uFEFF/, "") };
  let data = {};
  try {
    const parsed = parseYaml(m[1]);
    if (parsed && typeof parsed === "object") data = parsed;
  } catch (err) {
    warn(`front matter could not be parsed (${err.reason || err.message})`);
  }
  return { data, body: raw.slice(m[0].length) };
}

const str = (v) => (v == null ? "" : String(v).trim());

const countChars = (text) => {
  const cjk = (text.match(/[\u3400-\u9fff\uf900-\ufaff]/g) || []).length;
  const words = (text.match(/[A-Za-z0-9][A-Za-z0-9._'-]*/g) || []).length;
  return cjk + words;
};

const excerpt = (text, n = 160) => (text.length > n ? `${text.slice(0, n).trimEnd()}…` : text);

const compare = (a, b) => {
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    const d = (a[i] ?? 0) - (b[i] ?? 0);
    if (d) return d;
  }
  return 0;
};

export function loadReports(root, { log = console, base = "" } = {}) {
  const md = createMarkdown();
  const warnings = [];

  // Pass 1: discover period folders and their markdown files.
  const found = [];
  const known = new Set();
  for (const type of TYPES) {
    const typeDir = path.join(root, type.key);
    if (!fs.existsSync(typeDir)) continue;
    for (const entry of fs.readdirSync(typeDir, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      const m = type.pattern.exec(entry.name);
      if (!m) {
        warnings.push(`${type.key}/${entry.name}: folder name not recognised, skipped`);
        continue;
      }
      const files = fs
        .readdirSync(path.join(typeDir, entry.name))
        .filter((f) => f === "brief.md" || /^detail-.+\.md$/.test(f))
        .sort();
      if (!files.length) continue;
      const dir = `${type.key}/${entry.name}`;
      for (const f of files) known.add(`${dir}/${f}`);
      found.push({ type, id: entry.name, dir, files, info: type.describe(m.slice(1).map(Number)) });
    }
  }

  // Pass 2: render.
  const periodsByType = Object.fromEntries(TYPES.map((t) => [t.key, []]));
  for (const p of found) {
    const docs = p.files.map((file) => {
      const rel = `${p.dir}/${file}`;
      const warn = (msg) => warnings.push(`${rel}: ${msg}`);
      const { data, body } = readReport(path.join(root, rel), warn);
      const kind = file === "brief.md" ? "brief" : "detail";
      const out = renderReport(md, body, { dir: p.dir, root, known, warn, base, kind });

      const isBrief = file === "brief.md";
      const slug = file.replace(/\.md$/, "");
      const writer = str(data.writer) || (isBrief ? "" : slug.replace(/^detail-/, ""));
      const model = str(data.model);
      const start = parseInstant(data.window_start);
      const end = parseInstant(data.window_end);
      const published = parseDay(data.date) || p.info.start;
      const text = out.sections.map((s) => `${s.title} ${s.text}`).join(" ");
      const chars = countChars(text);
      const items = out.headings.filter((h) => h.item).map((h) => ({ id: h.id, title: spaceCjk(h.text) }));
      // The first item of each section: one line per section in listing previews.
      const leads = [];
      let lead = true;
      for (const h of out.headings) {
        if (h.level === 2) lead = true;
        else if (h.item && lead) {
          leads.push({ id: h.id, title: spaceCjk(h.text) });
          lead = false;
        }
      }
      const fallbackTitle = isBrief ? `${p.type.label} · ${p.id}` : `${p.type.label}详细报告 · ${p.id}`;

      return {
        kind: isBrief ? "brief" : "detail",
        file: rel,
        slug,
        url: pageUrlForFile(rel, base),
        title: str(data.title) || out.h1 || fallbackTitle,
        writer,
        model,
        author: model || writer || slug,
        date: dayString(published),
        updated: end ? isoLocal(end) : `${dayString(published)}T00:00:00+08:00`,
        window: windowLabel(start, end),
        windowStart: start ? isoLocal(start) : "",
        windowEnd: end ? isoLocal(end) : "",
        html: out.html,
        toc: out.headings
          .filter((h) => h.level === 2 || h.level === 3)
          .map((h) => ({ id: h.id, text: spaceCjk(h.text), level: h.level, item: h.item })),
        items,
        leads,
        sections: out.sections,
        excerpt: excerpt(out.sections.map((s) => s.text).filter(Boolean).join(" ")),
        chars,
        minutes: Math.max(1, Math.round(chars / 400)),
        hasMath: out.hasMath,
        hasMermaid: out.hasMermaid,
      };
    });

    const brief = docs.find((d) => d.kind === "brief") || null;
    const details = docs.filter((d) => d.kind === "detail");
    periodsByType[p.type.key].push({
      type: p.type.key,
      typeLabel: p.type.label,
      id: p.id,
      url: `${base}/${p.dir}/`,
      mark: p.info.mark,
      sort: p.info.sort,
      start: dayString(p.info.start),
      label: p.info.label,
      short: p.info.short,
      sub: p.info.sub,
      group: p.info.group,
      brief,
      details,
    });
  }

  // Newest first, then wire up navigation and the page list.
  const pages = [];
  for (const type of TYPES) {
    const list = periodsByType[type.key].sort((a, b) => compare(b.sort, a.sort));
    list.forEach((period, i) => {
      const newer = list[i - 1];
      const older = list[i + 1];
      const tabs = [
        ...(period.brief ? [{ label: "简报", url: period.url, slug: "brief" }] : []),
        ...period.details.map((d) => ({ kicker: "详细", label: d.author, url: d.url, slug: d.slug })),
      ];
      const neighbour = (other, slug) => {
        if (!other) return null;
        const same = other.details.find((d) => d.slug === slug);
        return { url: same ? same.url : other.url, label: other.label, short: other.short };
      };
      const summary = {
        type: period.type,
        typeLabel: period.typeLabel,
        unit: type.unit,
        id: period.id,
        url: period.url,
        label: period.label,
        short: period.short,
        sub: period.sub,
        mark: period.mark,
      };
      period.older = older ? { url: older.url, label: older.label } : null;
      period.newer = newer ? { url: newer.url, label: newer.label } : null;

      const makePage = (doc) => ({
        url: doc ? doc.url : period.url,
        period: summary,
        doc,
        tabs: tabs.map((t) => ({ ...t, current: doc ? t.slug === doc.slug : false })),
        others: doc && doc.kind === "detail" ? period.details.filter((d) => d !== doc).map(linkOf) : period.details.map(linkOf),
        briefUrl: period.brief ? period.url : "",
        older: neighbour(older, doc?.slug),
        newer: neighbour(newer, doc?.slug),
      });
      const linkOf = (d) => ({ url: d.url, author: d.author, writer: d.writer, model: d.model, items: d.items.length, minutes: d.minutes, chars: d.chars });

      period.page = makePage(period.brief);
      pages.push(period.page);
      for (const d of period.details) pages.push(makePage(d));
    });
  }

  const allPeriods = TYPES.flatMap((t) => periodsByType[t.key]);
  const latestDaily = periodsByType.daily.find((p) => p.brief) || null;

  // Search: one shard per month, newest first, one entry per section.
  const shardMap = new Map();
  for (const period of allPeriods) {
    for (const doc of [period.brief, ...period.details].filter(Boolean)) {
      const key = doc.date.slice(0, 7);
      if (!shardMap.has(key)) shardMap.set(key, []);
      const shard = shardMap.get(key);
      for (const s of doc.sections) {
        if (!s.text && !s.title) continue;
        if (s.level === 2 && !s.text) continue;
        shard.push({
          u: doc.url + (s.id ? `#${s.id}` : ""),
          t: spaceCjk(s.title) || doc.title,
          x: s.text,
          d: `${period.typeLabel} · ${period.label}`,
          k: doc.kind === "brief" ? "简报" : `详细 · ${doc.author}`,
          s: doc.date,
        });
      }
    }
  }
  const searchShards = [...shardMap.entries()]
    .sort((a, b) => (a[0] < b[0] ? 1 : -1))
    .map(([id, entries]) => ({
      id,
      count: entries.length,
      json: JSON.stringify(entries.sort((a, b) => (a.s < b.s ? 1 : a.s > b.s ? -1 : 0))),
    }));

  const feed = allPeriods
    .filter((p) => p.brief)
    .sort((a, b) => (a.brief.updated < b.brief.updated ? 1 : -1))
    .slice(0, 30)
    .map((p) => ({ url: p.url, title: p.brief.title, updated: p.brief.updated, html: p.brief.html, summary: p.brief.excerpt }));

  for (const w of warnings) log.warn(`[reports] ${w}`);
  log.log(
    `[reports] ${TYPES.map((t) => `${t.key}: ${periodsByType[t.key].length}`).join(", ")} · ${pages.length} pages · ${warnings.length} warnings`,
  );

  return {
    types: TYPES.map((t) => ({ key: t.key, label: t.label, unit: t.unit, url: `${base}/${t.key}/`, periods: periodsByType[t.key] })),
    pages,
    latestDaily,
    recentDaily: periodsByType.daily.slice(0, 8),
    latest: Object.fromEntries(TYPES.map((t) => [t.key, periodsByType[t.key][0] || null])),
    searchShards,
    searchManifest: JSON.stringify(searchShards.map((s) => ({ id: s.id, count: s.count }))),
    feed,
    warnings,
  };
}
