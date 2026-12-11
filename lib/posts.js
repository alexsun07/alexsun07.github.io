// Long-form posts of the "AI Deep Dive" section.
//
// A post is a folder under posts/ holding one or more complete, standalone HTML
// pages (each opens on its own in a browser) and an optional post.yaml. The pages
// are published as they are: nothing in their markup, styles or scripts is
// rewritten. The site only adds its header and footer around them, inside shadow
// roots, so the site's styles and the page's styles cannot reach each other.

import fs from "node:fs";
import path from "node:path";
import * as yaml from "js-yaml";

const day = (d) => (d instanceof Date ? d.toISOString().slice(0, 10) : String(d || ""));

// Cuts a document at <body …> and </body>, and its head at </head>, so that
// things can be put in between. A file without those tags is treated as a
// fragment: everything is body.
function splitDocument(html) {
  const title = (/<title[^>]*>([\s\S]*?)<\/title>/i.exec(html) || [])[1];
  const open = /<body\b[^>]*>/i.exec(html);
  const close = html.toLowerCase().lastIndexOf("</body>");
  const base = { title: title ? title.trim() : "", hasDark: /prefers-color-scheme/.test(html) };
  if (!open || close < open.index) return { ...base, headBefore: "", headAfter: "", body: html, tail: "" };
  const head = html.slice(0, open.index + open[0].length);
  const cut = head.toLowerCase().lastIndexOf("</head>");
  return {
    ...base,
    headBefore: cut < 0 ? head : head.slice(0, cut),
    headAfter: cut < 0 ? "" : head.slice(cut),
    body: html.slice(open.index + open[0].length, close),
    tail: html.slice(close),
  };
}

export function loadPosts(dir, { base, sectionTitle }) {
  const posts = [];
  if (fs.existsSync(dir)) {
    for (const slug of fs.readdirSync(dir).sort()) {
      const folder = path.join(dir, slug);
      if (!fs.statSync(folder).isDirectory()) continue;
      // One broken post must not stop the rest of the site from building.
      try {
        const metaFile = path.join(folder, "post.yaml");
        const meta = (fs.existsSync(metaFile) && yaml.load(fs.readFileSync(metaFile, "utf8"))) || {};
        const listed = (meta.pages || fs.readdirSync(folder).filter((f) => /\.html?$/i.test(f)).sort()).map((p) => (typeof p === "string" ? { file: p } : p));
        if (!listed.length) throw new Error("no HTML pages");
        const post = { slug, url: `${base}/${slug}/`, summary: meta.summary || "", date: day(meta.date), sources: meta.sources || [], pages: [] };
        for (const [i, p] of listed.entries()) {
          const doc = splitDocument(fs.readFileSync(path.join(folder, p.file), "utf8"));
          const title = p.title || doc.title || p.file;
          const fullTitle = doc.title || title;
          doc.headBefore = /<title[^>]*>[\s\S]*?<\/title>/i.test(doc.headBefore)
            ? doc.headBefore.replace(/(<title[^>]*>)[\s\S]*?(<\/title>)/i, (m, a, b) => `${a}${fullTitle} · ${sectionTitle}${b}`)
            : doc.headBefore;
          post.pages.push({ file: p.file, n: i + 1, title, fullTitle, url: `${base}/${slug}/${p.file}`, doc });
        }
        post.title = meta.title || post.pages[0].fullTitle;
        posts.push(post);
      } catch (err) {
        console.warn(`[dive] skipped posts/${slug}: ${err.message}`);
      }
    }
  }
  posts.sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : a.slug.localeCompare(b.slug)));

  // One output file per page, plus the post's own address showing its first page.
  const pages = [];
  for (const post of posts) {
    post.pages.forEach((page, i) => {
      const entry = { post, page, ...page.doc, permalink: page.url, canonical: page.url, prev: post.pages[i - 1] || null, next: post.pages[i + 1] || null };
      pages.push(entry);
      if (i === 0 && !/^index\.html?$/i.test(page.file)) pages.push({ ...entry, permalink: `${post.url}index.html` });
    });
  }
  console.log(`[dive] ${posts.length} post(s), ${pages.length} page(s)`);
  return { posts, pages };
}
