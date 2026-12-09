// Progressive enhancements only: the pages read fine without this file.
(() => {
  const root = document.documentElement;
  const assets = new URL("..", document.currentScript.src); // …/assets/
  const dark = window.matchMedia("(prefers-color-scheme: dark)");
  const isDark = () => (root.dataset.theme ? root.dataset.theme === "dark" : dark.matches);
  // Theme tokens are written with light-dark(); resolve one to a concrete colour.
  const probe = document.createElement("i");
  probe.hidden = true;
  const token = (name) => {
    if (!probe.isConnected) document.body.append(probe);
    probe.style.color = `var(${name})`;
    return getComputedStyle(probe).color;
  };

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
    }
    document.querySelectorAll('meta[name="theme-color"]').forEach((m) => (m.content = token("--bg")));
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

  // ---- Temporary style picker: compare the visual directions -------------
  const picker = document.querySelector("[data-style-picker]");
  if (picker) {
    const buttons = [...picker.querySelectorAll("[data-style-value]")];
    const mark = () => buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.styleValue === root.dataset.style)));
    buttons.forEach((b) =>
      b.addEventListener("click", () => {
        root.dataset.style = b.dataset.styleValue;
        try {
          localStorage.setItem("style", b.dataset.styleValue);
        } catch {}
        mark();
        applyTheme(stored());
      }),
    );
    mark();
    picker.hidden = false;
  }

  // ---- Copy buttons on code blocks ---------------------------------------
  if (navigator.clipboard) {
    document.querySelectorAll(".code-block > .code-head").forEach((head) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "code-copy";
      btn.textContent = "复制";
      btn.addEventListener("click", async () => {
        const code = head.parentElement.querySelector("pre");
        try {
          await navigator.clipboard.writeText(code.textContent.replace(/\n$/, ""));
          btn.textContent = "已复制";
        } catch {
          btn.textContent = "复制失败";
        }
        setTimeout(() => (btn.textContent = "复制"), 1600);
      });
      head.append(btn);
    });
  }

  // ---- Table of contents: highlight the section being read ---------------
  const toc = document.querySelector("aside.toc");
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
      if (active) active.classList.remove("is-active");
      if (link) {
        link.classList.add("is-active");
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
      const v = token;
      mermaid.initialize({
        startOnLoad: false,
        securityLevel: "strict",
        theme: "base",
        look: "classic",
        darkMode: isDark(),
        fontFamily: getComputedStyle(document.body).fontFamily,
        flowchart: { nodeSpacing: 34, rankSpacing: 40, padding: 12 },
        themeVariables: {
          darkMode: isDark(),
          background: v("--bg"),
          primaryColor: v("--surface"),
          primaryTextColor: v("--text"),
          primaryBorderColor: v("--border-strong"),
          secondaryColor: v("--accent-soft"),
          secondaryTextColor: v("--text"),
          secondaryBorderColor: v("--accent"),
          tertiaryColor: v("--surface-2"),
          tertiaryTextColor: v("--text"),
          tertiaryBorderColor: v("--border"),
          lineColor: v("--text-3"),
          textColor: v("--text"),
          mainBkg: v("--surface"),
          nodeBorder: v("--border-strong"),
          clusterBkg: v("--surface-2"),
          clusterBorder: v("--border"),
          edgeLabelBackground: v("--bg"),
          noteBkgColor: v("--accent-soft"),
          noteTextColor: v("--text"),
          noteBorderColor: v("--accent"),
          actorBkg: v("--surface"),
          actorBorder: v("--border-strong"),
          signalColor: v("--text-2"),
          signalTextColor: v("--text"),
          labelBoxBkgColor: v("--surface"),
          labelBoxBorderColor: v("--border-strong"),
          fontSize: "15px",
        },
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
