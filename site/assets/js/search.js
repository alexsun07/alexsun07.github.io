// Client-side search. The index is split into one JSON file per month; shards
// are fetched newest first and only as far back as needed.
(() => {
  const manifest = JSON.parse(document.getElementById("search-manifest").textContent || "[]");
  const input = document.getElementById("q");
  const status = document.getElementById("search-status");
  const list = document.getElementById("search-results");
  const more = document.getElementById("search-more");
  const PAGE = 30;
  const cache = new Map();
  let run = 0;
  let state = null;

  const load = (id) => {
    if (!cache.has(id))
      cache.set(
        id,
        fetch(new URL(`${id}.json`, location.href))
          .then((r) => (r.ok ? r.json() : []))
          .catch(() => []),
      );
    return cache.get(id);
  };

  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const reEsc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

  const highlight = (text, terms) => {
    const re = new RegExp(terms.map(reEsc).join("|"), "gi");
    let out = "";
    let last = 0;
    for (const m of text.matchAll(re)) {
      out += esc(text.slice(last, m.index)) + '<mark class="rounded bg-warning/40 px-0.5 text-inherit">' + esc(m[0]) + "</mark>";
      last = m.index + m[0].length;
    }
    return out + esc(text.slice(last));
  };

  const snippet = (text, terms) => {
    const lower = text.toLowerCase();
    let at = -1;
    for (const t of terms) {
      const i = lower.indexOf(t);
      if (i >= 0 && (at < 0 || i < at)) at = i;
    }
    const start = Math.max(0, at - 40);
    const body = text.slice(start, start + 150);
    return (start > 0 ? "…" : "") + body + (start + 150 < text.length ? "…" : "");
  };

  const renderItem = (e, terms) => {
    const li = document.createElement("li");
li.innerHTML =
      `<a class="card card-border border-base-300 bg-base-100 transition-colors hover:border-primary" href="${esc(e.u)}"><span class="card-body gap-1 p-5">` +
      `<span class="text-xs text-base-content/60 tabular-nums">${esc(e.d)} · ${esc(e.k)}</span>` +
      `<span class="font-bold leading-snug">${highlight(e.t, terms)}</span>` +
      (e.x ? `<span class="text-sm leading-relaxed text-base-content/70">${highlight(snippet(e.x, terms), terms)}</span>` : "") +
      `</span></a>`;
    return li;
  };

  // Scan shards from state.next until PAGE more results are shown or the index is exhausted.
  const advance = async () => {
    const mine = run;
    const s = state;
    let added = 0;
    more.hidden = true;
    while (added < PAGE && (s.pending.length || s.next < manifest.length)) {
      if (!s.pending.length) {
        status.textContent = `正在搜索 ${manifest[s.next].id}…`;
        const entries = await load(manifest[s.next].id);
        if (mine !== run) return;
        s.next++;
        s.pending = entries.filter((e) => {
          const hay = (e.t + " " + e.x).toLowerCase();
          return s.terms.every((t) => hay.includes(t));
        });
      }
      const take = s.pending.splice(0, PAGE - added);
      take.forEach((e) => list.append(renderItem(e, s.terms)));
      added += take.length;
      s.shown += take.length;
    }
    const done = !s.pending.length && s.next >= manifest.length;
    status.textContent = s.shown
      ? `找到 ${s.shown}${done ? "" : "+"} 条结果`
      : "没有找到相关内容，换个关键词试试。";
    more.hidden = done;
  };

  const search = () => {
    run++;
    const q = input.value.trim();
    list.textContent = "";
    more.hidden = true;
    const url = new URL(location.href);
    if (q) url.searchParams.set("q", q);
    else url.searchParams.delete("q");
    history.replaceState(null, "", url);
    if (!q) {
      status.textContent = manifest.length ? "" : "还没有可搜索的内容。";
      return;
    }
    state = { terms: [...new Set(q.toLowerCase().split(/\s+/).filter(Boolean))], next: 0, pending: [], shown: 0 };
    advance();
  };

  let timer = 0;
  input.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(search, 180);
  });
  input.form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    clearTimeout(timer);
    search();
  });
  more.addEventListener("click", advance);

  input.value = new URLSearchParams(location.search).get("q") || "";
  if (input.value) search();
  else if (!manifest.length) status.textContent = "还没有可搜索的内容。";
  if (!("ontouchstart" in window)) input.focus();
})();
