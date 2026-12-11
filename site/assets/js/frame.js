// The header, sidebar and footer around standalone post pages (site/dive-post.njk).
// Each lives in its own shadow root inside an <ai-frame>; this script connects them:
// the style menu, the logo, the alignment with the page, and the sidebar with its
// table of contents.
(() => {
  const STYLES = ["paper", "masthead", "terminal", "block"]; // "paper" is the default look
  const root = document.documentElement;
  const assets = new URL("..", document.currentScript.src); // …/assets/
  const dark = window.matchMedia("(prefers-color-scheme: dark)");
  const hosts = [...document.querySelectorAll("ai-frame")].filter((h) => h.shadowRoot);
  const part = (name) => hosts.find((h) => h.dataset.part === name);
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

  // ---- Page style: the frames follow the reader's choice; light or dark follows
  // the system, as the page between them does.
  const icon = document.querySelector('link[rel="icon"][type="image/svg+xml"]');
  const stored = () => (STYLES.includes(read("style")) ? read("style") : "paper");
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
    // The sidebar takes the page's background colour, which may differ in the dark.
    const page = getComputedStyle(document.body).backgroundColor;
    const sideFrame = part("side") && part("side").shadowRoot.querySelector(".fr");
    if (sideFrame && page && page !== "transparent" && page !== "rgba(0, 0, 0, 0)") sideFrame.style.setProperty("--fr-page", page);
    if (icon) icon.href = new URL(style === "paper" ? "favicon.svg" : `logo/${style}-icon.svg`, assets).href;
    for (const p of pickers) p.querySelectorAll("[data-style-value]").forEach((b) => b.classList.toggle("menu-active", b.dataset.styleValue === style));
  };
  for (const host of hosts) {
    const picker = host.shadowRoot.querySelector("[data-style-picker]");
    if (!picker) continue;
    pickers.push(picker);
    picker.querySelectorAll("[data-style-value]").forEach((b) =>
      b.addEventListener("click", () => {
        write("style", b.dataset.styleValue === "paper" ? "" : b.dataset.styleValue);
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

  // ---- Logo: large and with the long name while the page is at the top; once
  // the page has moved it shortens (class "docked", as on the site's own pages;
  // the CSS does the rest). The slack between the thresholds prevents flicker.
  const header = part("header");
  if (header) {
    const frame = header.shadowRoot.querySelector(".fr");
    const dock = () => {
      const y = window.scrollY;
      if (y > 28) frame.classList.add("docked");
      else if (y < 10) frame.classList.remove("docked");
    };
    window.addEventListener("scroll", dock, { passive: true });
    dock();
  }

  // ---- The header's content and the large logo line up with the page's text
  // column. The inline script in the page measures it (window.__frAlign); it has
  // to be measured again whenever the column may have moved.
  const align = () => window.__frAlign && window.__frAlign();
  const follow = (ms) => {
    const end = performance.now() + ms;
    const step = () => {
      align();
      if (performance.now() < end) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  window.addEventListener("resize", align);
  window.addEventListener("load", align);
  if (window.ResizeObserver) new ResizeObserver(align).observe(document.body);
  align();

  // ---- Sidebar: docked beside the page on wide screens, a drawer over it on narrow ones.
  const side = part("side");
  const toggle = header && header.shadowRoot.querySelector("[data-side-toggle]");
  if (side && toggle) {
    const wide = window.matchMedia("(min-width: 80rem)"); // open unless closed
    const docks = window.matchMedia("(min-width: 64rem)"); // pushes the page instead of covering it
    const scrim = document.body.appendChild(Object.assign(document.createElement("div"), { className: "fr-scrim" }));
    const isOpen = () => root.classList.contains("fr-side-on") || (wide.matches && !root.classList.contains("fr-side-off"));
    const sync = () => {
      const open = isOpen();
      toggle.setAttribute("aria-expanded", open);
      toggle.classList.toggle("btn-active", open);
      side.inert = !open;
      // As a drawer it would lie under the large logo: hide that meanwhile.
      header.shadowRoot.querySelector(".fr").classList.toggle("fr-covered", open && !docks.matches);
    };
    const set = (open, remember = true) => {
      root.classList.toggle("fr-side-on", open);
      root.classList.toggle("fr-side-off", !open);
      if (remember && docks.matches) write("dive-side", open ? "on" : "off");
      sync();
      follow(450); // the page slides over while the sidebar opens or closes
    };
    toggle.addEventListener("click", () => set(!isOpen()));
    scrim.addEventListener("click", () => set(false, false));
    document.addEventListener("keydown", (ev) => ev.key === "Escape" && !docks.matches && isOpen() && set(false, false));
    // Leaving the wide layout with the drawer open would cover the page: close it.
    docks.addEventListener("change", () => (docks.matches ? sync() : set(false, false)));
    wide.addEventListener("change", sync);
    toggle.hidden = false;
    sync();

    // Table of contents of this page: its second-level headings, listed under
    // the current page, following the reader down the page.
    const list = side.shadowRoot.querySelector("[data-toc]");
    const no = list && list.dataset.n ? `${list.dataset.n}.` : "";
    const heads = [...document.querySelectorAll("h2")].filter((h) => h.textContent.trim() && h.getClientRects().length);
    if (list && heads.length > 1) {
      const OFFSET = 76; // clear of the sticky header
      const targets = heads.map((h) => h.closest("section[id]") || h);
      const links = heads.map((h, n) => {
        const target = targets[n];
        const a = Object.assign(document.createElement("a"), { href: target.id ? `#${target.id}` : "#" });
        a.className = "items-baseline gap-2 px-2.5 py-1 text-[0.8125rem] leading-snug text-base-content/55";
        a.appendChild(Object.assign(document.createElement("span"), { className: "font-mono text-[0.6875rem] tabular-nums opacity-70", textContent: `${no}${n + 1}` }));
        a.appendChild(Object.assign(document.createElement("span"), { textContent: h.textContent.trim().replace(/\s+/g, " ") }));
        a.addEventListener("click", (ev) => {
          ev.preventDefault();
          window.scrollTo({ top: target.getBoundingClientRect().top + window.scrollY - OFFSET, behavior: "smooth" });
          if (target.id) history.replaceState(null, "", `#${target.id}`);
          if (!docks.matches) set(false, false);
        });
        list.appendChild(document.createElement("li")).appendChild(a);
        return a;
      });
      list.hidden = false;
      let current = null;
      const spy = () => {
        let i = -1;
        for (const [n, t] of targets.entries()) {
          if (t.getBoundingClientRect().top <= OFFSET + 12) i = n;
          else break;
        }
        // At the very end of the page the last section may never reach the top.
        if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) i = targets.length - 1;
        const link = links[i] || null;
        if (link === current) return;
        for (const [a, on] of [[current, false], [link, true]]) {
          if (!a) continue;
          a.classList.toggle("text-base-content", on);
          a.classList.toggle("font-medium", on);
          a.classList.toggle("text-base-content/55", !on);
        }
        if (link) link.scrollIntoView({ block: "nearest" });
        current = link;
      };
      let ticking = false;
      window.addEventListener(
        "scroll",
        () => {
          if (ticking) return;
          ticking = true;
          requestAnimationFrame(() => {
            ticking = false;
            spy();
          });
        },
        { passive: true },
      );
      spy();
    }
  }
})();
