// Progressive enhancements only: the pages read fine without this file.
(() => {
  const root = document.documentElement;
  const assets = new URL("..", document.currentScript.src); // …/assets/
  const dark = window.matchMedia("(prefers-color-scheme: dark)");
  const isDark = () => (root.dataset.theme ? root.dataset.theme === "dark" : dark.matches);

  // ---- Theme: follow the system, or pin light / dark --------------------
  const toggle = document.querySelector("[data-theme-toggle]");
  const MODES = ["auto", "light", "dark"];
  const LABELS = { auto: "跟随系统", light: "浅色", dark: "深色" };
  const stored = () => {
    try {
      const v = localStorage.getItem("theme");
      return v === "light" || v === "dark" ? v : "auto";
    } catch {
      return "auto";
    }
  };
  const themeListeners = [];
  const applyTheme = (mode) => {
    if (mode === "auto") delete root.dataset.theme;
    else root.dataset.theme = mode;
    if (toggle) {
      toggle.dataset.mode = mode;
      const label = `主题：${LABELS[mode]}（点击切换）`;
      toggle.title = label;
      toggle.setAttribute("aria-label", label);
      toggle.querySelectorAll("[data-icon]").forEach((icon) => icon.toggleAttribute("hidden", icon.dataset.icon !== mode));
    }
    themeListeners.forEach((fn) => fn());
  };
  if (toggle) {
    toggle.hidden = false;
    toggle.addEventListener("click", () => {
      const next = MODES[(MODES.indexOf(stored()) + 1) % MODES.length];
      try {
        if (next === "auto") localStorage.removeItem("theme");
        else localStorage.setItem("theme", next);
      } catch {}
      applyTheme(next);
    });
  }
  applyTheme(stored());
  dark.addEventListener("change", () => applyTheme(stored()));

  // ---- Table of contents: highlight the section being read ---------------
  const toc = document.querySelector("[data-toc]");
  if (toc && "IntersectionObserver" in window) {
    const links = new Map();
    toc.querySelectorAll("a[href^='#']").forEach((a) => links.set(decodeURIComponent(a.hash.slice(1)), a));
    const headings = [...links.keys()].map((id) => document.getElementById(id)).filter(Boolean);
    let active = null;
    const update = () => {
      let current = headings[0];
      for (const h of headings) {
        if (h.getBoundingClientRect().top <= 120) current = h;
        else break;
      }
      const link = current && links.get(current.id);
      if (link === active) return;
      if (active) active.classList.remove("menu-active");
      if (link) {
        link.classList.add("menu-active");
        if (toc.scrollHeight > toc.clientHeight) link.scrollIntoView({ block: "nearest" });
      }
      active = link;
    };
    let ticking = false;
    window.addEventListener(
      "scroll",
      () => {
        if (ticking) return;
        ticking = true;
        requestAnimationFrame(() => {
          ticking = false;
          update();
        });
      },
      { passive: true },
    );
    update();
  }

  // ---- Deep links: keep "#a3" on screen while late content settles -------
  // Diagrams and images above the target change height after the first paint.
  // Until the reader scrolls, re-align the target whenever that happens.
  let settled = !location.hash;
  ["wheel", "touchmove", "keydown", "mousedown"].forEach((type) =>
    window.addEventListener(type, () => (settled = true), { once: true, passive: true }),
  );
  window.addEventListener("hashchange", () => (settled = true));
  const realign = () => {
    if (settled) return;
    let target = null;
    try {
      target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    } catch {}
    if (target) target.scrollIntoView();
  };
  window.addEventListener("load", realign);

  // ---- Mermaid diagrams (loaded only on pages that contain one) ----------
  const diagrams = [...document.querySelectorAll("pre.mermaid")];
  if (diagrams.length) {
    diagrams.forEach((el) => (el.dataset.src = el.textContent));
    let mermaid = null;
    const render = async () => {
      if (!mermaid) mermaid = (await import(new URL("vendor/mermaid/mermaid.esm.min.mjs", assets).href)).default;
      mermaid.initialize({
        startOnLoad: false,
        securityLevel: "strict",
        theme: isDark() ? "dark" : "default",
        look: "classic",
        fontFamily: getComputedStyle(document.body).fontFamily,
      });
      for (const el of diagrams) {
        el.removeAttribute("data-processed");
        el.textContent = el.dataset.src;
      }
      try {
        await mermaid.run({ nodes: diagrams });
      } catch (err) {
        console.warn("mermaid:", err);
      }
      // Wide diagrams scroll sideways instead of shrinking until the labels are unreadable.
      for (const el of diagrams) {
        const svg = el.querySelector("svg");
        const natural = svg && parseFloat(svg.style.maxWidth);
        if (natural) svg.style.minWidth = `${Math.round(natural * 0.72)}px`;
      }
      realign();
    };
    const start = () => render().catch((err) => console.warn("mermaid:", err));
    if ("requestIdleCallback" in window) requestIdleCallback(start, { timeout: 1500 });
    else setTimeout(start, 200);
    themeListeners.push(() => mermaid && start());
  }
})();
