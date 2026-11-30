// Insights: "is the AI good on MY data?" (model check) + dataset health.
// Charts are hand-written SVG (no chart library): one hover tooltip shared by all marks.

import { api } from "./api.js";
import { $, esc, toast, setCrumbs, fmtDate } from "./ui.js";

const ENGINES = [
  { id: "auto", label: "Auto-label", hint: "what D does: fine-tune / YOLO11 / YOLO-World" },
  { id: "similar", label: "Find similar", hint: "what G does: learnt from your other images (leave-one-out)" },
  { id: "open_vocab", label: "YOLO-World", hint: "text prompts only" },
  { id: "detector", label: "YOLO11", hint: "its own 80 classes only" },
];
const VERDICT = {
  strong: { cls: "good", icon: "✓" }, good: { cls: "good", icon: "✓" },
  fair: { cls: "warning", icon: "!" }, weak: { cls: "critical", icon: "✕" },
  caution: { cls: "warning", icon: "!" }, // ground truth mostly made of this engine's own suggestions
};
const pct = (v, d = 0) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);

// ------------------------------------------------------------------ tooltip
let tip;
function tooltip(html, e) {
  if (!tip) { tip = document.createElement("div"); tip.className = "viz-tip"; document.body.appendChild(tip); }
  if (!html) { tip.style.display = "none"; return; }
  tip.innerHTML = html;
  tip.style.display = "block";
  const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.min(e.clientX + 14, innerWidth - r.width - 8)}px`;
  tip.style.top = `${Math.max(8, e.clientY - r.height - 10)}px`;
}
function bindTips(rootEl) {
  rootEl.querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("mousemove", (e) => tooltip(el.dataset.tip, e));
    el.addEventListener("mouseleave", () => tooltip(null));
  });
}

// ------------------------------------------------------------------ charts
// Horizontal bars, one measure: label column, bar, value. Text never wears the bar colour.
function hbars(rows, { max, fmt = (v) => v, unit = "", dot = false } = {}) {
  if (!rows.length) return `<p class="muted">No data yet.</p>`;
  const m = max ?? Math.max(...rows.map((r) => r.value), 1);
  return `<div class="hbars">${rows.map((r) => `
    <div class="hbar-row" data-tip="<b>${esc(r.label)}</b><br>${esc(r.tip ?? fmt(r.value) + unit)}">
      <span class="hbar-label">${dot ? `<i style="background:${r.color}"></i>` : ""}${esc(r.label)}</span>
      <span class="hbar-track"><span class="hbar-fill" style="width:${Math.max(0, Math.min(100, (100 * r.value) / m))}%"></span></span>
      <span class="hbar-val">${fmt(r.value)}${unit}</span>
    </div>`).join("")}</div>`;
}

// Vertical columns for small distributions (box sizes, objects per image).
function columns(obj, { caption = "" } = {}) {
  const entries = Object.entries(obj);
  const m = Math.max(...entries.map(([, v]) => v), 1);
  const total = entries.reduce((s, [, v]) => s + v, 0) || 1;
  return `<div class="cols">${entries.map(([k, v]) => `
    <div class="col" data-tip="<b>${esc(k)}</b><br>${v} (${pct(v / total)})">
      <span class="col-val">${v}</span>
      <span class="col-bar"><span style="height:${(100 * v) / m}%"></span></span>
      <span class="col-label">${esc(k)}</span>
    </div>`).join("")}</div>${caption ? `<p class="viz-caption">${caption}</p>` : ""}`;
}

// Precision / recall / F1 over the confidence threshold, with the recommended threshold marked.
function sweepChart(sweep, best) {
  const W = 560, H = 230, L = 40, R = 70, T = 12, B = 34;
  const x = (t) => L + ((t - 0.05) / 0.9) * (W - L - R);
  const y = (v) => T + (1 - v) * (H - T - B);
  const series = [
    { key: "precision", label: "Precision", cls: "s1" },
    { key: "recall", label: "Recall", cls: "s2" },
    { key: "f1", label: "F1", cls: "s3" },
  ];
  const grid = [0, 0.25, 0.5, 0.75, 1].map((v) =>
    `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text class="axis" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v * 100}%</text>`).join("");
  const xt = [0.1, 0.3, 0.5, 0.7, 0.9].map((t) => `<text class="axis" x="${x(t)}" y="${H - B + 16}" text-anchor="middle">${t.toFixed(1)}</text>`).join("");
  // Direct labels at the line ends, pushed apart so they never overlap (lines often end together at 0).
  const last = sweep[sweep.length - 1];
  const ends = series.map((s) => ({ s, y: y(last[s.key]) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 14);
  const over = ends[ends.length - 1].y - (H - B);
  if (over > 0) ends.forEach((e) => { e.y -= over; });
  const lines = series.map((s) => `<polyline class="ln ${s.cls}" points="${sweep.map((p) => `${x(p.threshold).toFixed(1)},${y(p[s.key]).toFixed(1)}`).join(" ")}"/>`).join("")
    + ends.map((e) => `<text class="dlabel" x="${W - R + 6}" y="${e.y + 4}">${e.s.label}</text>`).join("");
  const bx = x(best.threshold);
  return `<div class="viz-legend">${series.map((s) => `<span><i class="sw ${s.cls}"></i>${s.label}</span>`).join("")}
      <span><i class="sw best"></i>recommended threshold</span></div>
    <svg class="viz sweep" viewBox="0 0 ${W} ${H}" role="img" aria-label="Precision, recall and F1 by confidence threshold">
      ${grid}${xt}
      <text class="axis" x="${(L + W - R) / 2}" y="${H - 2}" text-anchor="middle">confidence threshold (editor slider)</text>
      <line class="best" x1="${bx}" x2="${bx}" y1="${T}" y2="${H - B}"/>
      ${lines}
      <circle class="mk s3" cx="${bx}" cy="${y(best.f1)}" r="4.5"/>
      <line class="xhair" x1="0" x2="0" y1="${T}" y2="${H - B}" style="display:none"/>
      <rect class="hit" x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}"/>
    </svg>`;
}
function bindSweep(el, sweep) {
  const svg = el.querySelector("svg.sweep");
  if (!svg) return;
  const hit = svg.querySelector(".hit"), xh = svg.querySelector(".xhair");
  hit.addEventListener("mousemove", (e) => {
    const r = hit.getBoundingClientRect();
    const t = 0.05 + ((e.clientX - r.left) / r.width) * 0.9;
    const p = sweep.reduce((a, b) => (Math.abs(b.threshold - t) < Math.abs(a.threshold - t) ? b : a));
    const px = hit.x.baseVal.value + ((p.threshold - 0.05) / 0.9) * hit.width.baseVal.value;
    xh.setAttribute("x1", px); xh.setAttribute("x2", px); xh.style.display = "";
    tooltip(`<b>threshold ${p.threshold.toFixed(2)}</b><br>precision ${pct(p.precision)}<br>recall ${pct(p.recall)}<br>F1 ${pct(p.f1)}<br><span class="muted">${p.tp} correct · ${p.fp} wrong · ${p.fn} missed</span>`, e);
  });
  hit.addEventListener("mouseleave", () => { xh.style.display = "none"; tooltip(null); });
}

function tile(value, label, sub = "") {
  return `<div class="tile"><div class="tile-val">${value}</div><div class="tile-label">${label}</div>${sub ? `<div class="tile-sub">${sub}</div>` : ""}</div>`;
}

// ------------------------------------------------------------------ view
export async function renderInsights(root, pid) {
  const project = await api.getProject(pid);
  setCrumbs([{ href: "#/", text: "Projects" }, { href: `#/project/${pid}`, text: project.name }, { text: "Insights" }]);
  let engine = localStorage.getItem(`check-engine:${pid}`) || "auto";
  let timer = null;

  root.innerHTML = `
  <div class="page"><div class="page-inner">
    <div class="page-head">
      <div><h1>Insights</h1><p>Is the AI good on <b>your</b> images, and is the dataset ready to export?</p></div>
      <div class="spacer"></div>
      <a class="btn" href="#/project/${pid}">← Project</a>
    </div>

    <section class="card insight-card">
      <div class="row wrap"><h2 class="bracket">Model check</h2><span class="spacer"></span>
        <div class="seg" id="engines">${ENGINES.map((e) => `<button data-e="${e.id}" title="${esc(e.hint)}">${e.label}</button>`).join("")}</div>
        <button class="btn primary" id="run-check">Run check</button></div>
      <p class="muted small">Your images marked <b>done</b> are the ground truth. The selected AI labels them again, exactly as in the editor, and is scored against your labels (match = same class and IoU ≥ 0.5). Nothing leaks: Find similar never sees the image it is scored on, and a fine-tuned model is only scored on images it was not trained on.</p>
      <div id="check-body"></div>
    </section>

    <section class="card insight-card">
      <h2 class="bracket">Dataset health</h2>
      <div id="health-body"><span class="muted">loading…</span></div>
    </section>
  </div></div>`;

  // ---------------------------------------------------------------- model check
  function renderEngineSel() {
    $("#engines").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.e === engine));
  }
  $("#engines").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    engine = b.dataset.e;
    localStorage.setItem(`check-engine:${pid}`, engine);
    renderEngineSel();
    refresh();
  });
  $("#run-check").onclick = async () => {
    try { await api.startModelCheck(pid, engine); poll(); } catch (e) { toast(e.message, "info", 6000); }
  };

  function renderCheck(s) {
    const body = $("#check-body");
    const r = s.results?.[engine];
    const running = s.status === "running";
    $("#run-check").disabled = running;
    let html = "";
    if (running) {
      html += `<div class="check-run"><div class="spinner"></div> Checking ${s.engine} on ${s.done || 0} / ${s.total || "…"} images…
        <div class="progress"><div style="width:${s.total ? (100 * s.done) / s.total : 3}%"></div></div></div>`;
    } else if (s.status === "failed" && s.engine === engine) {
      html += `<p class="status-msg critical"><b>✕ Check failed:</b> ${esc(s.message)}</p>`;
    }
    if (!r) {
      body.innerHTML = html + (running ? "" : `<div class="empty-state">No result for <b>${esc(ENGINES.find((e) => e.id === engine).label)}</b> yet. Mark at least 3 verified images as done, then press <b>Run check</b>.</div>`);
      return;
    }
    const v = VERDICT[r.verdict.level];
    const e = r.effort;
    html += `
      <div class="verdict ${v.cls}"><span class="v-icon" aria-hidden="true">${v.icon}</span>
        <div><b>${esc(r.verdict.title)}</b><br><span>${esc(r.verdict.advice)}</span></div></div>
      ${r.provenance ? `<p class="muted small">Ground truth: ${r.provenance.total} verified boxes · ${r.provenance.by_hand} drawn by hand · ${r.provenance.from_this_engine} were this engine's own accepted suggestions.</p>` : ""}
      <div class="tiles">
        ${tile(pct(r.map50, 1), "AP50", `mean over ${r.per_class.length} classes, all thresholds`)}
        ${tile(pct(r.best.f1), "F1", `at threshold ${r.best.threshold.toFixed(2)}`)}
        ${tile(pct(r.best.precision), "Precision", "of all suggestions, right")}
        ${tile(pct(r.best.recall), "Recall", "of all objects, found")}
        ${tile(e.time_saved_pct > 0 ? `${e.time_saved_pct}%` : "0%", "Time saved (estimate)", e.time_saved_pct > 0 && e.speedup ? `${e.speedup}× faster · typical action times` : "no saving yet")}
      </div>
      <div class="insight-grid">
        <div><h3>Where to set the confidence slider</h3>${sweepChart(r.sweep, r.best)}
          <p class="viz-caption">Higher thresholds hide wrong suggestions (precision ↑) but also correct ones (recall ↓). The marked value maximises F1. Use it as the editor's <i>Min. confidence</i>.</p></div>
        <div><h3>Per class · AP50</h3>${hbars(r.per_class.map((c) => ({ label: c.class, value: c.ap50,
            tip: `AP50 ${pct(c.ap50, 1)} · ${c.n_gt} objects<br>precision ${pct(c.precision)} · recall ${pct(c.recall)}` })), { max: 1, fmt: (x) => pct(x) })}
          <p class="viz-caption">Weakest classes first: these need Find similar, more labels or fine-tuning. AP50 above is the mean of these bars, so classes with one or two objects weigh as much as large ones; precision and recall count every object.${r.engine === "similar" && r.per_class.some((c) => c.n_gt <= 1) ? ` ${r.per_class.filter((c) => c.n_gt <= 1).length} classes have only one verified object: Find similar never uses the image it scores, so it has no example of them and they score 0.` : ""}</p>
          <h3 style="margin-top:16px">Effort for these ${r.n_objects} objects</h3>
          ${hbars([{ label: "Draw all by hand", value: e.manual_s }, { label: "Review AI suggestions", value: e.assisted_s }], { fmt: (x) => Math.round(x), unit: " s" })}
          <p class="viz-caption">${e.accepted} accepted · ${e.adjusted} adjusted · ${e.deleted} deleted · ${e.drawn} drawn by hand (counted from your images). Seconds are an estimate from typical action times in the literature: draw ${e.costs_s.draw} s, verify ${e.costs_s.verify} s, adjust ${e.costs_s.adjust} s, delete ${e.costs_s.delete} s. Your measured times are in the project's Effort panel.</p></div>
      </div>
      ${r.failures.some((f) => f.fp + f.fn) ? `<h3>Hardest images</h3><div class="fail-strip">${r.failures.filter((f) => f.fp + f.fn).map((f) => `
        <a class="fail" href="#/annotate/${pid}/${f.image_id}" title="${esc(f.file)}">
          <img loading="lazy" src="${api.thumbUrl(f.image_id)}" alt=""><span><b class="fp">${f.fp}</b> wrong · <b class="fn">${f.fn}</b> missed</span></a>`).join("")}</div>` : ""}
      <p class="muted small">${r.n_images} images · ${r.n_objects} objects · engine ${esc(r.engine_used)} · ${r.ms_per_image} ms/image${r.note ? ` · ${esc(r.note)}` : ""} · ${fmtDate(r.finished_at)}</p>`;
    body.innerHTML = html;
    bindTips(body);
    bindSweep(body, r.sweep);
  }

  let last = null;
  function refresh() { if (last) renderCheck(last); }
  async function poll() {
    clearTimeout(timer);
    last = await api.modelCheck(pid);
    renderCheck(last);
    if (last.status === "running") timer = setTimeout(poll, 1000);
  }

  // ---------------------------------------------------------------- health
  async function renderHealth() {
    const h = await api.datasetHealth(pid);
    const st = h.status, n = h.images || 1;
    const seg = (k, label) => `<span class="st-seg ${k}" style="flex:${st[k] || 0}" data-tip="<b>${label}</b><br>${st[k]} images (${pct(st[k] / n)})"></span>`;
    const src = Object.entries(h.sources).sort((a, b) => b[1] - a[1]);
    const SRC = { manual: "Drawn by hand", detector: "YOLO11", open_vocab: "YOLO-World", visual_prompt: "Find similar", segmenter: "SAM", finetuned: "Fine-tuned" };
    $("#health-body").innerHTML = `
      <div class="tiles">
        ${tile(h.images, "Images", `${st.done} done`)}
        ${tile(h.objects, "Verified objects", h.pending_suggestions ? `${h.pending_suggestions} suggestions unreviewed` : "all reviewed")}
        ${tile(h.classes.length, "Classes", "defined by you")}
        ${tile(h.ai_share == null ? "–" : pct(h.ai_share), "Made with AI", "verified objects proposed by a model")}
      </div>
      <h3>Progress</h3>
      <div class="st-bar">${seg("done", "Done")}${seg("in_progress", "In progress")}${seg("new", "New")}</div>
      <div class="viz-legend"><span><i class="sw st done"></i>done ${st.done}</span><span><i class="sw st in_progress"></i>in progress ${st.in_progress}</span><span><i class="sw st new"></i>new ${st.new}</span></div>
      <div class="insight-grid three">
        <div><h3>Objects per class</h3>${hbars(h.classes.map((c) => ({ label: c.name, value: c.objects, color: c.color,
            tip: `${c.objects} objects on ${c.images} images` })), { dot: true })}</div>
        <div><h3>Box size <span class="muted">(share of image)</span></h3>${columns(h.box_sizes, { caption: "tiny &lt;1% · small 1–5% · medium 5–25% · large &gt;25%" })}</div>
        <div><h3>Objects per image</h3>${columns(h.objects_per_image)}</div>
      </div>
      ${src.length ? `<h3>Where the verified labels came from</h3>${hbars(src.map(([k, v]) => ({ label: SRC[k] || k, value: v, tip: `${v} objects (${pct(v / h.objects)})` })))}` : ""}
      <h3>Checks before export</h3>
      ${h.warnings.length ? `<ul class="checks">${h.warnings.map((w) => `<li class="warning"><span aria-hidden="true">!</span>${esc(w)}</li>`).join("")}</ul>`
        : `<ul class="checks"><li class="good"><span aria-hidden="true">✓</span>No problems found.</li></ul>`}`;
    bindTips($("#health-body"));
  }

  renderEngineSel();
  await Promise.all([poll(), renderHealth()]);
  return () => { clearTimeout(timer); tooltip(null); };
}
