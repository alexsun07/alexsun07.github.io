// Progressive enhancements only: the pages read fine without this file.
(() => {
  const root = document.documentElement;
  const assets = new URL("..", document.currentScript.src); // …/assets/
  const dark = window.matchMedia("(prefers-color-scheme: dark)");
  const read = (key) => {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  };
  const write = (key, value) => {
    try {
      if (value) localStorage.setItem(key, value);
      else localStorage.removeItem(key);
    } catch {}
  };
  const STYLES = ["indigo", "paper", "mono", "mint"]; // "indigo" is the default look
  const storedStyle = () => (STYLES.includes(read("style")) ? read("style") : "indigo");
  const isDark = () => (stored() === "auto" ? dark.matches : stored() === "dark");

  // ---- Wordmark: tell the CSS how wide "News " is, so "Feed" can close the gap.
  const wm = document.querySelector(".wm");
  if (wm) {
    const measure = () => {
      const news = wm.querySelector(".wm-news");
      const size = parseFloat(getComputedStyle(wm).fontSize);
      if (news && size) wm.style.setProperty("--wm-news", `${(news.offsetWidth / size).toFixed(3)}em`);
    };
    measure();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(measure);
  }

  // ---- Wordmark: where scroll-linked animation is missing, dock it once the
  // page has moved (the CSS turns the class into a short transition).
  if (wm && !(window.CSS && CSS.supports("animation-timeline: scroll()"))) {
    const dock = () => root.classList.toggle("docked", window.scrollY > 24);
    window.addEventListener("scroll", dock, { passive: true });
    dock();
  }

  // ---- Theme: follow the system, or pin light / dark --------------------
  const toggle = document.querySelector("[data-theme-toggle]");
  const MODES = ["auto", "light", "dark"];
  const LABELS = { auto: "跟随系统", light: "浅色", dark: "深色" };
  const stored = () => {
    const v = read("theme");
    return v === "light" || v === "dark" ? v : "auto";
  };
  const themeListeners = [];
  // Cross-fade theme and style changes where the browser can; otherwise switch at once.
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
  const smoothly = (change) => (document.startViewTransition && !calm.matches ? document.startViewTransition(change) : change());
  const applyTheme = (mode) => {
    // The default style uses daisyUI's "light"/"dark" themes and can follow the
    // system on its own; the other styles are "<style>-light" / "<style>-dark".
    const style = storedStyle();
    if (style === "indigo") {
      delete root.dataset.style;
      if (mode === "auto") delete root.dataset.theme;
      else root.dataset.theme = mode;
    } else {
      root.dataset.style = style;
      root.dataset.theme = `${style}-${isDark() ? "dark" : "light"}`;
    }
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
      write("theme", next === "auto" ? "" : next);
      smoothly(() => applyTheme(next));
    });
  }
  applyTheme(stored());
  dark.addEventListener("change", () => applyTheme(stored()));

  // ---- Style menu: pick one of the looks, remembered per browser ----------
  const picker = document.querySelector("[data-style-picker]");
  if (picker) {
    const buttons = [...picker.querySelectorAll("[data-style-value]")];
    const mark = () => buttons.forEach((b) => b.classList.toggle("menu-active", b.dataset.styleValue === storedStyle()));
    buttons.forEach((b) =>
      b.addEventListener("click", () => {
        write("style", b.dataset.styleValue === "indigo" ? "" : b.dataset.styleValue);
        picker.open = false;
        smoothly(() => {
          applyTheme(stored());
          mark();
        });
      }),
    );
    document.addEventListener("click", (ev) => {
      if (picker.open && !picker.contains(ev.target)) picker.open = false;
    });
    mark();
    picker.hidden = false;
  }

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
