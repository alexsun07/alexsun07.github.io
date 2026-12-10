// Eleventy drives templating, pagination, asset copying and the dev server.
// Report markdown is loaded and rendered by lib/reports.js (see site/_data/reports.js),
// so the files under reports/ never need any generator-specific syntax.

import { execFileSync } from "node:child_process";
import { BASE, SITE_URL } from "./lib/config.js";

const OUT = BASE.replace(/^\//, ""); // output folder of the briefing site inside _site/

export default function (eleventyConfig) {
  // Styles: Tailwind CSS + daisyUI, compiled from site/styles/app.css on every build.
  eleventyConfig.on("eleventy.before", () => {
    execFileSync(
      process.execPath,
      ["node_modules/@tailwindcss/cli/dist/index.mjs", "-i", "site/styles/app.css", "-o", `_site/${OUT}/assets/css/app.css`, "--minify"],
      { stdio: ["ignore", "ignore", "inherit"] },
    );
  });
  eleventyConfig.addWatchTarget("./site/styles/");

  // Scripts and icons
  eleventyConfig.addPassthroughCopy({ "site/assets": `${OUT}/assets` });
  eleventyConfig.addPassthroughCopy({ "site/assets/icons/favicon.ico": "favicon.ico" });

  // Everything that is not markdown under reports/ (media folders etc.) keeps its path.
  eleventyConfig.addPassthroughCopy({ reports: OUT }, { filter: (file) => !/\.md$/i.test(file) });

  // Self-hosted third-party assets: fonts, KaTeX styles, Mermaid runtime.
  const nm = "node_modules";
  eleventyConfig.addPassthroughCopy({
    [`${nm}/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2`]: `${OUT}/assets/fonts/inter-latin-wght-normal.woff2`,
    [`${nm}/@fontsource-variable/inter/files/inter-latin-wght-italic.woff2`]: `${OUT}/assets/fonts/inter-latin-wght-italic.woff2`,
    [`${nm}/@fontsource-variable/jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2`]:
      `${OUT}/assets/fonts/jetbrains-mono-latin-wght-normal.woff2`,
    // Heading and reading faces of the page styles.
    [`${nm}/@fontsource-variable/newsreader/files/newsreader-latin-opsz-normal.woff2`]: `${OUT}/assets/fonts/newsreader-latin-opsz-normal.woff2`,
    [`${nm}/@fontsource-variable/newsreader/files/newsreader-latin-opsz-italic.woff2`]: `${OUT}/assets/fonts/newsreader-latin-opsz-italic.woff2`,
    [`${nm}/@fontsource-variable/playfair-display/files/playfair-display-latin-wght-normal.woff2`]:
      `${OUT}/assets/fonts/playfair-display-latin-wght-normal.woff2`,
    [`${nm}/@fontsource-variable/playfair-display/files/playfair-display-latin-wght-italic.woff2`]:
      `${OUT}/assets/fonts/playfair-display-latin-wght-italic.woff2`,
    [`${nm}/@fontsource-variable/inter-tight/files/inter-tight-latin-wght-normal.woff2`]: `${OUT}/assets/fonts/inter-tight-latin-wght-normal.woff2`,
    [`${nm}/katex/dist/katex.min.css`]: `${OUT}/assets/vendor/katex/katex.min.css`,
    [`${nm}/mermaid/dist/mermaid.esm.min.mjs`]: `${OUT}/assets/vendor/mermaid/mermaid.esm.min.mjs`,
  });
  eleventyConfig.addPassthroughCopy(
    { [`${nm}/katex/dist/fonts`]: `${OUT}/assets/vendor/katex/fonts` },
    { filter: (file) => /\.woff2$/.test(file) },
  );
  eleventyConfig.addPassthroughCopy(
    { [`${nm}/mermaid/dist/chunks/mermaid.esm.min`]: `${OUT}/assets/vendor/mermaid/chunks/mermaid.esm.min` },
    { filter: (file) => /\.mjs$/.test(file) },
  );

  eleventyConfig.addWatchTarget("./reports/");
  eleventyConfig.addWatchTarget("./lib/");

  eleventyConfig.addGlobalData("site", {
    title: "AI News Feed",
    shortTitle: "AI Feed",
    description: "每日、每周、每月、每季的 AI 技术动态简报。",
    url: SITE_URL,
    base: BASE,
    lang: "zh-CN",
  });

  eleventyConfig.addFilter("absUrl", (url) => (/^https?:\/\//.test(url) ? url : SITE_URL + url));
  eleventyConfig.addFilter("num", (n) => Number(n || 0).toLocaleString("en-US"));
  // Keep dates and period ids ("2026-12-10", "2026-W50") on one line inside titles.
  eleventyConfig.addFilter("nobreak", (text) =>
    String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/\d{4}-(?:\d{1,2}-\d{1,2}|W\d{1,2}|Q[1-4]|\d{1,2})(?!\d)/g, '<span class="nowrap">$&</span>'),
  );
  // Feed readers need absolute URLs and no in-page anchor chrome.
  eleventyConfig.addFilter("feedHtml", (html) =>
    String(html)
      .replace(/<a class="item-id[^>]*>[^<]*<\/a>|<span class="(?:badge|status|h-px)[^>]*>[^<]*<\/span>/g, "")
      .replace(/\b(href|src|poster)="\/(?!\/)/g, `$1="${SITE_URL}/`),
  );

  return {
    dir: { input: "site", includes: "_includes", data: "_data", output: "_site" },
    templateFormats: ["njk"],
    htmlTemplateEngine: "njk",
  };
}
