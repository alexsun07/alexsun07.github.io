// The header and footer around standalone post pages (see site/dive-post.njk).
// They live in shadow roots, one per <ai-frame>; this script gives them the
// style menu. Light or dark follows the system, as the page between them does.
(() => {
  const STYLES = ["paper", "masthead", "terminal", "block"]; // "paper" is the default look
  const assets = new URL("..", document.currentScript.src); // …/assets/
  const dark = window.matchMedia("(prefers-color-scheme: dark)");
  const hosts = [...document.querySelectorAll("ai-frame")].filter((h) => h.shadowRoot);
  const icon = document.querySelector('link[rel="icon"][type="image/svg+xml"]');
  const stored = () => {
    try {
      const s = localStorage.getItem("style");
      return STYLES.includes(s) ? s : "paper";
    } catch {
      return "paper";
    }
  };
  const pickers = [];
  const apply = () => {
    const style = stored();
    for (const host of hosts) {
      const frame = host.shadowRoot.querySelector(".fr");
      const pinned = host.dataset.mode === "light"; // the page has no dark version
      const mode = pinned || !dark.matches ? "light" : "dark";
      if (style === "paper") {
        delete frame.dataset.style;
        if (pinned) frame.dataset.theme = "light";
        else delete frame.dataset.theme;
      } else {
        frame.dataset.style = style;
        frame.dataset.theme = `${style}-${mode}`;
      }
    }
    if (icon) icon.href = new URL(style === "paper" ? "favicon.svg" : `logo/${style}-icon.svg`, assets).href;
    for (const p of pickers) p.querySelectorAll("[data-style-value]").forEach((b) => b.classList.toggle("menu-active", b.dataset.styleValue === style));
  };
  for (const host of hosts) {
    const picker = host.shadowRoot.querySelector("[data-style-picker]");
    if (!picker) continue;
    pickers.push(picker);
    picker.querySelectorAll("[data-style-value]").forEach((b) =>
      b.addEventListener("click", () => {
        try {
          if (b.dataset.styleValue === "paper") localStorage.removeItem("style");
          else localStorage.setItem("style", b.dataset.styleValue);
        } catch {}
        picker.open = false;
        apply();
      }),
    );
    picker.hidden = false;
  }
  document.addEventListener("click", (ev) => {
    const path = ev.composedPath();
    for (const p of pickers) if (p.open && !path.includes(p)) p.open = false;
  });
  dark.addEventListener("change", apply);
  apply();
})();
