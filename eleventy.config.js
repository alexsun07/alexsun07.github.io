// Eleventy drives templating, pagination, asset copying and the dev server.
// Report markdown is loaded and rendered by lib/reports.js (see site/_data/reports.js),
// so the files under reports/ never need any generator-specific syntax.

const SITE_URL = (process.env.SITE_URL || "https://alexsun07.github.io").replace(/\/$/, "");

export default function (eleventyConfig) {
  // Theme assets
  eleventyConfig.addPassthroughCopy({ "site/assets": "assets" });

  // Everything that is not markdown under reports/ (media folders etc.) keeps its path.
  eleventyConfig.addPassthroughCopy({ reports: "." }, { filter: (file) => !/\.md$/i.test(file) });

  // Self-hosted third-party assets: fonts, KaTeX styles, Mermaid runtime.
  const nm = "node_modules";
  eleventyConfig.addPassthroughCopy({
    [`${nm}/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2`]: "assets/fonts/inter-latin-wght-normal.woff2",
    [`${nm}/@fontsource-variable/inter/files/inter-latin-wght-italic.woff2`]: "assets/fonts/inter-latin-wght-italic.woff2",
    [`${nm}/@fontsource-variable/jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2`]:
      "assets/fonts/jetbrains-mono-latin-wght-normal.woff2",
    [`${nm}/katex/dist/katex.min.css`]: "assets/vendor/katex/katex.min.css",
    [`${nm}/mermaid/dist/mermaid.esm.min.mjs`]: "assets/vendor/mermaid/mermaid.esm.min.mjs",
  });
  eleventyConfig.addPassthroughCopy(
    { [`${nm}/katex/dist/fonts`]: "assets/vendor/katex/fonts" },
    { filter: (file) => /\.woff2$/.test(file) },
  );
  eleventyConfig.addPassthroughCopy(
    { [`${nm}/mermaid/dist/chunks/mermaid.esm.min`]: "assets/vendor/mermaid/chunks/mermaid.esm.min" },
    { filter: (file) => /\.mjs$/.test(file) },
  );

  eleventyConfig.addWatchTarget("./reports/");
  eleventyConfig.addWatchTarget("./lib/");

  eleventyConfig.addGlobalData("site", {
    title: "AI 技术简报",
    description: "每日、每周、每月、每季的 AI 技术动态简报。",
    url: SITE_URL,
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
      .replace(/<a class="(?:item-id|anchor)"[^>]*>[^<]*<\/a>/g, "")
      .replace(/\b(href|src|poster)="\/(?!\/)/g, `$1="${SITE_URL}/`),
  );

  return {
    dir: { input: "site", includes: "_includes", data: "_data", output: "_site" },
    templateFormats: ["njk"],
    htmlTemplateEngine: "njk",
  };
}
