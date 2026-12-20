/* Jabarti web UI — vanilla JS, no build step. Talks to /api/* (SSE for answers). */
(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const el = (tag, attrs = {}, ...kids) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (v !== null && v !== undefined) node.setAttribute(k, v);
    }
    kids.flat().forEach(c => node.append(c));
    return node;
  };
  const NS = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs = {}, text) => {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    return node;
  };

  const MODE_HINTS = {
    closedbook: "Answers from what the model memorised in training. No documents are consulted.",
    rag: "Retrieves three passages from the Egypt-domain corpus and answers from them.",
    compare: "Runs both, one after the other, on the same question.",
  };
  const BRANCH_NAME = { closedbook: "Closed-book", rag: "With sources" };
  const state = { mode: "rag", abort: null, busy: false, results: null, prompts: {} };

  /* ---------------------------------------------------------------- theme + routing */
  const root = document.documentElement;
  const stored = (() => { try { return localStorage.getItem("jabarti-theme"); } catch { return null; } })();
  root.dataset.theme = stored || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  $("#themeBtn").addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("jabarti-theme", root.dataset.theme); } catch { /* private mode */ }
  });

  function route() {
    const view = (location.hash || "#ask").slice(1);
    const name = ["ask", "evidence", "about"].includes(view) ? view : "ask";
    document.querySelectorAll(".view").forEach(v => { v.hidden = v.dataset.view !== name; });
    document.querySelectorAll(".tabs a").forEach(a => {
      if (a.dataset.view === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    if (name === "evidence") renderEvidence();
    window.scrollTo(0, 0);
  }
  addEventListener("hashchange", route);

  /* ---------------------------------------------------------------- health */
  async function refreshHealth() {
    const status = $("#status"), text = $("#statusText");
    try {
      const h = await (await fetch("/api/health")).json();
      $("#mockRibbon").hidden = !h.mock;
      if (h.mock) { status.dataset.state = "mock"; text.textContent = "mock backend"; }
      else {
        const n = Object.values(h.models).filter(Boolean).length;
        status.dataset.state = "ok";
        text.textContent = `${h.device} · ${n} model${n === 1 ? "" : "s"} · ${h.params_m}M params`;
        $("#footMeta").textContent = h.retrieval ? "retrieval index loaded" : "retrieval index missing";
      }
    } catch {
      status.dataset.state = "down"; text.textContent = "backend offline";
    }
  }

  /* ---------------------------------------------------------------- composer */
  const q = $("#question");
  const isArabic = s => {
    const letters = s.match(/\p{L}/gu) || [];
    const arabic = s.match(/[\u0600-\u06FF]/g) || [];
    return letters.length > 0 && arabic.length / letters.length >= 0.2;
  };
  function updateComposer() {
    $("#charCount").textContent = `${q.value.length} / 600`;
    $("#langTag").textContent = q.value.trim() ? (isArabic(q.value) ? "Arabic" : "English") : "—";
  }
  q.addEventListener("input", updateComposer);
  q.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); $("#askForm").requestSubmit(); } });

  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll("#modeGroup button").forEach(b => b.setAttribute("aria-checked", String(b.dataset.mode === mode)));
    $("#modeHint").textContent = MODE_HINTS[mode];
  }
  $("#modeGroup").addEventListener("click", e => { const b = e.target.closest("button"); if (b) setMode(b.dataset.mode); });
  $("#maxTokens").addEventListener("input", e => { $("#maxTokensOut").textContent = e.target.value; });

  async function loadExamples() {
    try {
      const items = await (await fetch("/api/examples")).json();
      const list = $("#exampleList");
      items.forEach(it => {
        const b = el("button", { type: "button" }, el("span", { class: "ex-q", dir: "auto", text: it.question }),
          el("span", { class: "ex-tags", text: `${it.lang === "ar" ? "Arabic" : "English"} · ${it.type}` }));
        b.addEventListener("click", () => { q.value = it.question; updateComposer(); q.focus(); });
        list.append(el("li", {}, b));
      });
    } catch { /* examples are optional */ }
  }

  /* ---------------------------------------------------------------- answering */
  function makeCard(branch) {
    const text = el("div", { class: "answer-text", dir: "auto" });
    const meta = el("div", { class: "answer-meta" });
    const stateEl = el("span", { class: "answer-state", text: "waiting…" });
    const card = el("article", { class: "answer-card", "data-branch": branch, "data-state": "waiting" },
      el("header", { class: "answer-head" }, el("span", { class: `chip ${branch}`, text: BRANCH_NAME[branch] }), stateEl), text, meta);
    return { card, text, meta, stateEl, textNode: document.createTextNode(""), caret: el("span", { class: "caret" }) };
  }

  function renderSources(chunks, ms) {
    const list = $("#sourceList");
    list.replaceChildren();
    chunks.forEach(c => {
      const sim = Math.max(0, Math.min(1, (c.score - 0.6) / 0.4));
      const body = el("div", { class: "src-text clamped", dir: "auto", text: c.text });
      const toggle = el("button", { class: "src-toggle", type: "button", text: "Show full passage" });
      toggle.addEventListener("click", () => {
        const open = body.classList.toggle("clamped") === false;
        toggle.textContent = open ? "Show less" : "Show full passage";
      });
      list.append(el("li", { class: "source" },
        el("span", { class: "src-num", text: String(c.rank) }),
        el("div", {},
          el("div", { class: "src-head" },
            el("span", { class: "sim" }, document.createTextNode(`similarity ${c.score.toFixed(2)}`), el("span", { class: "sim-bar" }, el("i", { style: `width:${Math.round(sim * 100)}%` }))),
            el("span", { text: c.record_id }), el("span", { text: c.language })),
          body, toggle)));
    });
    $("#retrievalMs").textContent = `retrieved in ${ms} ms · what the model saw is clipped to 180 tokens each`;
    $("#sourcesWrap").hidden = false;
  }

  function renderPrompts() {
    const body = $("#promptBody");
    body.replaceChildren();
    Object.entries(state.prompts).forEach(([which, p]) => {
      body.append(el("div", { class: "prompt-block" }, el("h3", { text: `${BRANCH_NAME[which]} · ${p.tokens} tokens` }), el("pre", { text: p.text })));
    });
    $("#promptWrap").hidden = Object.keys(state.prompts).length === 0;
  }

  function setBusy(busy) {
    state.busy = busy;
    $("#askBtn").disabled = busy;
    $("#stopBtn").hidden = !busy;
  }

  async function ask(e) {
    e.preventDefault();
    const question = q.value.trim();
    if (question.length < 2 || state.busy) return;
    const mode = state.mode;
    const branches = mode === "compare" ? ["closedbook", "rag"] : [mode];

    $("#emptyState").hidden = true; $("#results").hidden = false;
    $("#sourcesWrap").hidden = true; $("#promptWrap").hidden = true; state.prompts = {};
    const answers = $("#answers");
    answers.replaceChildren();
    answers.dataset.cols = String(branches.length);
    const cards = {};
    branches.forEach(b => { cards[b] = makeCard(b); answers.append(cards[b].card); });
    setBusy(true);
    state.abort = new AbortController();

    const finish = (b, label) => { const c = cards[b]; if (c) { c.caret.remove(); c.card.dataset.state = label; } };
    try {
      const res = await fetch("/api/ask", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: state.abort.signal,
        body: JSON.stringify({ question, mode, max_new_tokens: +$("#maxTokens").value, repeat_guard: $("#repeatGuard").checked }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
      const reader = res.body.getReader(), decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buffer.indexOf("\n\n")) >= 0) {
          const raw = buffer.slice(0, cut); buffer = buffer.slice(cut + 2);
          if (raw.startsWith("data: ")) handle(JSON.parse(raw.slice(6)), cards);
        }
      }
    } catch (err) {
      if (err.name === "AbortError") { branches.forEach(b => { finish(b, "stopped"); cards[b].stateEl.textContent = "stopped"; }); }
      else showError(err.message, cards);
    } finally {
      setBusy(false); state.abort = null;
    }
  }

  function handle(ev, cards) {
    if (ev.type === "retrieval") renderSources(ev.chunks, ev.ms);
    else if (ev.type === "prompt") { state.prompts[ev.which] = { text: ev.text, tokens: ev.tokens }; renderPrompts(); }
    else if (ev.type === "token") {
      const c = cards[ev.which]; if (!c) return;
      if (c.card.dataset.state !== "streaming") { c.card.dataset.state = "streaming"; c.stateEl.textContent = "writing…"; c.text.append(c.textNode, c.caret); }
      c.textNode.nodeValue = ev.text;
    } else if (ev.type === "done") {
      const c = cards[ev.which]; if (!c) return;
      c.caret.remove(); c.card.dataset.state = "done"; c.stateEl.textContent = "done";
      if (!c.textNode.nodeValue) { c.text.append(c.textNode); c.textNode.nodeValue = "(no answer produced)"; }
      const stop = { eos: "finished on its own", length: "hit the length limit", context: "ran out of context" }[ev.stopped] || ev.stopped;
      c.meta.replaceChildren(el("span", { text: `${ev.tokens} tokens` }), el("span", { text: `${ev.tps} tok/s` }), el("span", { text: `${ev.seconds}s` }), el("span", { text: stop }));
    } else if (ev.type === "error") showError(ev.message, cards);
  }

  function showError(message, cards) {
    Object.values(cards).forEach(c => c.caret.remove());
    const err = makeCard("rag"); err.card.classList.add("error"); err.stateEl.textContent = "error";
    err.card.querySelector(".chip").textContent = "Something went wrong";
    err.text.textContent = message;
    $("#answers").append(err.card);
  }

  $("#askForm").addEventListener("submit", ask);
  $("#stopBtn").addEventListener("click", () => state.abort && state.abort.abort());

  /* ---------------------------------------------------------------- evidence (charts from results.json) */
  const fmt = (n, d = 3) => Number(n).toFixed(d);
  const legend = items => el("div", { class: "legend" }, items.map(([cls, label]) => el("span", {}, el("i", { class: cls, style: "background:currentColor" }), label)));

  function legendSwatch(items) {
    const wrap = el("div", { class: "legend" });
    items.forEach(([color, label]) => wrap.append(el("span", {}, el("i", { style: `background:${color}` }), label)));
    return wrap;
  }

  function groupedBars(groups, seriesNames, max, colors) {
    const labelW = 128, barW = 340, rowH = 15, gap = 14, h = groups.length * (rowH * seriesNames.length + gap) + 6;
    const svg = svgEl("svg", { viewBox: `0 0 ${labelW + barW + 54} ${h}`, role: "img" });
    groups.forEach((g, gi) => {
      const y0 = gi * (rowH * seriesNames.length + gap) + 4;
      svg.append(svgEl("text", { x: labelW - 10, y: y0 + rowH * seriesNames.length / 2 + 4, "text-anchor": "end" }, g.label));
      g.values.forEach((v, si) => {
        const w = Math.max(2, (v / max) * barW), y = y0 + si * rowH;
        svg.append(svgEl("rect", { x: labelW, y, width: w, height: rowH - 3, rx: 2, class: colors[si] }));
        svg.append(svgEl("text", { x: labelW + w + 6, y: y + rowH - 5, class: "val" }, fmt(v)));
      });
    });
    svg.append(svgEl("line", { x1: labelW, x2: labelW, y1: 0, y2: h, class: "axis" }));
    return svg;
  }

  function verticalBars(items, max, unit = "%") {
    const w = 420, h = 190, pad = 34, bw = 56, gap = (w - pad * 2 - bw * items.length) / (items.length - 1 || 1);
    const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h + 28}`, role: "img" });
    [0, 25, 50, 75, 100].forEach(t => {
      const y = h - (t / max) * (h - 18);
      svg.append(svgEl("line", { x1: pad, x2: w - 8, y1: y, y2: y, class: "grid" }));
      svg.append(svgEl("text", { x: pad - 8, y: y + 4, "text-anchor": "end" }, `${t}`));
    });
    items.forEach((it, i) => {
      const x = pad + i * (bw + gap), bh = (it.value / max) * (h - 18);
      svg.append(svgEl("rect", { x, y: h - bh, width: bw, height: bh, rx: 2, class: "b-c" }));
      svg.append(svgEl("text", { x: x + bw / 2, y: h - bh - 6, "text-anchor": "middle", class: "val" }, `${it.value}${unit}`));
      svg.append(svgEl("text", { x: x + bw / 2, y: h + 18, "text-anchor": "middle" }, it.label));
    });
    return svg;
  }

  function hBars(rows, key, max) {
    const labelW = 142, barW = 250, rowH = 24, h = rows.length * rowH + 4;
    const svg = svgEl("svg", { viewBox: `0 0 ${labelW + barW + 50} ${h}`, role: "img" });
    rows.forEach((r, i) => {
      const y = i * rowH + 2, w = Math.max(2, (r[key] / max) * barW), hl = r.name.startsWith("Jabarti");
      svg.append(svgEl("text", { x: labelW - 8, y: y + 14, "text-anchor": "end", style: hl ? "font-weight:600;fill:var(--rubric)" : "" }, r.name.replace(" (this project)", "")));
      svg.append(svgEl("rect", { x: labelW, y: y + 2, width: w, height: 15, rx: 2, class: hl ? "b-hl" : "b-a" }));
      svg.append(svgEl("text", { x: labelW + w + 6, y: y + 14, class: "val" }, r[key].toFixed(2)));
    });
    return svg;
  }

  function rankChart(rows) {
    const w = 420, h = 200, padL = 46, padB = 30, min = 2.30, max = 2.60;
    const x = i => padL + 30 + i * ((w - padL - 60) / (rows.length - 1));
    const y = v => 8 + (1 - (v - min) / (max - min)) * (h - padB - 8);
    const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img" });
    [2.3, 2.4, 2.5, 2.6].forEach(t => {
      svg.append(svgEl("line", { x1: padL, x2: w - 8, y1: y(t), y2: y(t), class: "grid" }));
      svg.append(svgEl("text", { x: padL - 8, y: y(t) + 4, "text-anchor": "end" }, t.toFixed(1)));
    });
    svg.append(svgEl("polyline", { points: rows.map((r, i) => `${x(i)},${y(r.best_eval)}`).join(" "), fill: "none", stroke: "var(--rubric)", "stroke-width": 2 }));
    rows.forEach((r, i) => {
      svg.append(svgEl("circle", { cx: x(i), cy: y(r.best_eval), r: 5, fill: "var(--rubric)" }));
      svg.append(svgEl("text", { x: x(i), y: y(r.best_eval) - 11, "text-anchor": "middle", class: "val" }, fmt(r.best_eval, 3)));
      svg.append(svgEl("text", { x: x(i), y: h - 8, "text-anchor": "middle" }, `r = ${r.r}`));
    });
    return svg;
  }

  function dataTable(head, rows, hlIndex) {
    const t = el("table", { class: "data" }, el("thead", {}, el("tr", {}, head.map(h => el("th", { text: h })))),
      el("tbody", {}, rows.map((r, i) => el("tr", { class: i === hlIndex ? "hl" : "" }, r.map(c => el("td", { text: String(c) }))))));
    return t;
  }

  const chartCard = (title, sub, body, note, wide) => el("article", { class: `card chart${wide ? " wide" : ""}` },
    el("h3", { text: title }), el("p", { class: "sub", text: sub }), body, note ? el("p", { class: "note", text: note }) : "");

  function renderEvidence() {
    if (state.results) return;
    fetch("/api/results").then(r => r.json()).then(R => { state.results = R; drawEvidence(R); })
      .catch(() => { $("#charts").replaceChildren(el("p", { class: "hint", text: "docs/results.json could not be loaded." })); });
  }

  function drawEvidence(R) {
    const rag = R.rag_experiment, ft = R.finetune.base_vs_finetuned, pre = R.pretraining, tok = R.tokenizer, dec = R.decoding;
    const gain = Math.round((1 - rag.overall.rag / rag.overall.closedbook) * 100);
    const tiles = [
      [`${R.model.params_m}M`, "parameters, trained from scratch", false],
      [`${(pre.train_tokens / 1e6).toFixed(0)}M`, `training tokens · ${pre.epochs} epochs`, false],
      [pre.eval_ppl.toFixed(0), `held-out perplexity after pretraining (loss ${pre.eval_loss})`, false],
      [`${ft.base_ppl.toFixed(0)} → ${ft.ft_ppl.toFixed(1)}`, "answer perplexity, base → fine-tuned", true],
      [`−${gain}%`, "answer bits/byte with retrieved sources", true],
      [`${dec.rows[0].loops_pct.toFixed(0)}% → ${dec.rows[1].loops_pct.toFixed(0)}%`, "looping answers after the repeat guard", true],
    ];
    $("#tiles").replaceChildren(...tiles.map(([n, label, accent]) => el("div", { class: "tile" }, el("b", { class: accent ? "accent" : "", text: n }), el("span", { text: label }))));

    const charts = $("#charts"); charts.replaceChildren();

    const types = rag.bits_per_byte_by_type;
    const g1 = el("div", {}, legendSwatch([["var(--rubric)", "Closed-book"], ["var(--nile)", "With sources"]]),
      groupedBars(types.map(t => ({ label: `${t.type} (${t.rows})`, values: [t.closedbook, t.rag] })), ["c", "r"], 0.75, ["b-b", "b-c"]));
    charts.append(chartCard("Sources help most on facts and dates", `Answer bits/byte on ${rag.rows.toLocaleString()} questions from ${rag.heldout_articles.toLocaleString()} unseen articles — lower is better`, g1, rag.caveat));

    const bpb = ft.bits_per_byte;
    const g2 = el("div", {}, legendSwatch([["var(--ink-3)", "Base (pretrained)"], ["var(--rubric)", "Fine-tuned"], ["var(--nile)", "Qwen2.5-0.5B-Instruct, zero-shot"]]),
      groupedBars([["All", "all"], ["Arabic", "ar"], ["English", "en"]].map(([label, k]) => ({ label, values: [bpb[k].base, bpb[k].ft, bpb[k].qwen] })), ["b", "f", "q"], 1.2, ["b-a", "b-b", "b-c"]));
    charts.append(chartCard("Fine-tuning, and a larger baseline", "Answer bits/byte on 6,379 held-out Q&A pairs — a tokenizer-independent measure", g2, ft.qwen_caveat));

    const ab = R.finetune.rank_ablation;
    charts.append(chartCard("LoRA rank mattered more than epochs", `Best held-out answer loss after ${ab.epochs} epochs at each rank`, rankChart(ab.rows), ab.note));

    const rc = R.retrieval.recall;
    charts.append(chartCard("Retrieval finds the right article", `Recall@k over ${R.retrieval.corpus_chunks.toLocaleString()} chunks, ${R.retrieval.questions.toLocaleString()} questions (${R.retrieval.embedder})`,
      verticalBars(["1", "3", "5", "10"].map(k => ({ label: `top-${k}`, value: rc[k] })), 100), R.retrieval.note));

    const g3 = el("div", {}, el("p", { class: "legend", text: "Arabic — tokens per word" }), hBars(tok.rows, "ar_tpw", 6.2),
      el("p", { class: "legend", style: "margin-top:16px", text: "English — tokens per word" }), hBars(tok.rows, "en_tpw", 2.7));
    charts.append(chartCard("A 32k tokenizer that serves both languages", "Fewer tokens per word is better · vocabulary sizes range from 32k to 251k", g3, tok.caveat));

    const dt = dataTable(["Decoding", "Loops", "Ended itself", "Token-F1"], dec.rows.map(r => [r.setting, `${r.loops_pct.toFixed(1)}%`, `${r.eos_pct.toFixed(1)}%`, r.f1.toFixed(1)]), 1);
    charts.append(chartCard("Greedy decoding looped; one rule fixed it", `${dec.n} held-out questions, RAG model`, dt, dec.note));

    $("#limits").replaceChildren(...R.limitations.map(l => el("article", { class: "limit" }, el("h3", { text: l.title }), el("p", { text: l.body }))));
  }

  /* ---------------------------------------------------------------- boot */
  setMode("rag"); updateComposer(); route(); refreshHealth(); loadExamples();
  setInterval(refreshHealth, 20000);
})();
