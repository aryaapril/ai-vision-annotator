// SPA entry: hash router + projects list + project dashboard.

import { api } from "./api.js";
import { renderEditor } from "./editor.js";
import { renderInsights } from "./insights.js";
import { $, esc, toast, setCrumbs, fmtDate } from "./ui.js";

const root = $("#app");
let cleanup = null;

// replace:true updates the URL without a history entry (and without firing
// hashchange); silent:true additionally skips re-rendering (editor paging).
function nav(hash, { replace = false, silent = false } = {}) {
  if (location.hash === hash) return;
  if (replace) {
    history.replaceState(null, "", hash);
    if (!silent) route();
  } else {
    location.hash = hash;
  }
}

async function route() {
  if (cleanup) { const c = cleanup; cleanup = null; await c(); }
  const h = location.hash || "#/";
  let m;
  try {
    if ((m = h.match(/^#\/annotate\/(\d+)\/(\d+)/))) {
      cleanup = await renderEditor(root, Number(m[1]), Number(m[2]), nav);
    } else if ((m = h.match(/^#\/insights\/(\d+)/))) {
      cleanup = await renderInsights(root, Number(m[1]));
    } else if ((m = h.match(/^#\/project\/(\d+)/))) {
      cleanup = await renderProject(Number(m[1]));
    } else {
      cleanup = await renderProjects();
    }
  } catch (e) {
    console.error(e);
    root.innerHTML = `<div class="page"><div class="page-inner empty">
      <h2>Something went wrong</h2><p>${esc(e.message)}</p><a href="#/">Back to projects</a></div></div>`;
  }
}

// ======================================================================= projects
async function renderProjects() {
  setCrumbs([{ text: "Projects" }]);
  const projects = await api.listProjects();
  const tot = projects.reduce((a, p) => ({ img: a.img + p.num_images, obj: a.obj + p.num_annotations,
    pend: a.pend + (p.num_pending || 0) }), { img: 0, obj: 0, pend: 0 });
  root.innerHTML = `
  <div class="page"><div class="page-inner">
    <section class="hero">
      <div class="hero-text">
        <div class="eyebrow">AI-assisted image annotation</div>
        <h1>Label any image.<br><span class="grad">The AI draws, you decide.</span></h1>
        <p>Your classes, any image domain. Pretrained detectors suggest boxes, <b>Find similar</b> learns a new class
          from one example, SAM turns a click into a mask, and fine-tuning adapts the model to your project. Every
          suggestion stays a suggestion until you accept it.</p>
        <div class="row">
          <button class="btn primary big" id="new-btn">+ New project</button>
          ${projects.length ? `<span class="muted hero-stats">${projects.length} project${projects.length > 1 ? "s" : ""} ·
            ${tot.img} images · ${tot.obj} verified objects${tot.pend ? ` · <span class="warn-text">${tot.pend} to review</span>` : ""}</span>` : ""}
        </div>
      </div>
      ${heroArt()}
    </section>
    <ol class="flow">
      <li><b>1 · Upload</b><span>images or a .zip, any domain</span></li>
      <li><b>2 · AI suggests</b><span>YOLO11 · YOLO-World · Find similar</span></li>
      <li><b>3 · You verify</b><span>accept, fix, or click with SAM</span></li>
      <li><b>4 · Export</b><span>COCO · YOLO · VOC, with images</span></li>
    </ol>
    <div class="page-head" style="margin-top:28px">
      <div><h2 style="margin:0">Projects</h2><p>Each project is one dataset with its own classes.</p></div>
    </div>
    <form class="card hidden" id="new-form" style="margin-bottom:16px">
      <h2>New project</h2>
      <label class="field"><span>Name</span><input type="text" name="name" required maxlength="200" placeholder="e.g. Street scenes"></label>
      <label class="field"><span>Classes (comma separated). Any names you like. Names the pretrained YOLO11 already knows use it; every other name is found by open-vocabulary YOLO-World. For classes text can't describe, use "Find similar" in the editor.</span>
        <input type="text" name="classes" placeholder="person, car, bicycle, helmet"></label>
      <label class="field"><span>Description (optional)</span><textarea name="description" rows="2"></textarea></label>
      <div class="row"><button class="btn primary">Create</button><button type="button" class="btn ghost" id="cancel-new">Cancel</button></div>
    </form>
    ${projects.length ? `<div class="project-grid">${projects.map(projectCard).join("")}</div>`
      : `<div class="card empty"><h2>No projects yet</h2><p>Create a project, upload images and let the AI pre-label them.</p></div>`}
  </div></div>`;

  const form = $("#new-form");
  $("#new-btn").onclick = () => {
    form.classList.remove("hidden");
    form.scrollIntoView({ behavior: "smooth", block: "center" });
    form.name.focus({ preventScroll: true });
  };
  $("#cancel-new").onclick = () => form.classList.add("hidden");
  form.onsubmit = async (e) => {
    e.preventDefault();
    const classes = form.classes.value.split(",").map((s) => s.trim()).filter(Boolean);
    try {
      const p = await api.createProject({ name: form.name.value, description: form.description.value, classes });
      nav(`#/project/${p.id}`);
    } catch (err) { toast(err.message, "error"); }
  };
  root.querySelectorAll(".project-card").forEach((el) => { el.onclick = () => nav(`#/project/${el.dataset.id}`); });
  return null;
}

// Animated illustration: AI suggestions (dashed) appear, then turn solid when verified.
function heroArt() {
  return `<div class="hero-art" aria-hidden="true">
    <svg viewBox="0 0 360 240" role="img">
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="var(--hero-sky-1)"/><stop offset="1" stop-color="var(--hero-sky-2)"/>
        </linearGradient>
      </defs>
      <rect x="0" y="0" width="360" height="240" rx="14" fill="url(#sky)"/>
      <circle cx="292" cy="52" r="20" fill="var(--hero-sun)"/>
      <path d="M0 176 Q90 150 180 170 T360 160 V240 H0Z" fill="var(--hero-ground)"/>
      <!-- simple shapes: a tree, an animal, a sign -->
      <rect x="52" y="104" width="10" height="62" fill="var(--hero-ink)"/>
      <circle cx="57" cy="96" r="28" fill="var(--hero-leaf)"/>
      <ellipse cx="190" cy="170" rx="48" ry="24" fill="var(--hero-ink)"/>
      <circle cx="238" cy="152" r="14" fill="var(--hero-ink)"/>
      <rect x="160" y="186" width="7" height="22" fill="var(--hero-ink)"/><rect x="210" y="186" width="7" height="22" fill="var(--hero-ink)"/>
      <rect x="296" y="128" width="34" height="24" rx="3" fill="var(--hero-sign)"/><rect x="311" y="152" width="4" height="40" fill="var(--hero-ink)"/>
      <g class="hb hb1"><rect x="20" y="62" width="76" height="110" rx="3"/><text x="24" y="56">tree 0.91</text></g>
      <g class="hb hb2"><rect x="134" y="132" width="126" height="80" rx="3"/><text x="138" y="126">animal 0.87</text></g>
      <g class="hb hb3"><rect x="290" y="122" width="46" height="74" rx="3"/><text x="270" y="116">sign 0.64</text></g>
      <g class="cursor"><path d="M0 0 L0 16 L4.5 12 L8 19 L10.5 18 L7 11 L13 11 Z"/></g>
    </svg>
    <div class="hero-legend"><span><i class="dash"></i>AI suggestion</span><span><i class="solid"></i>verified by you</span></div>
  </div>`;
}

function projectCard(p) {
  const pct = p.num_images ? Math.round((100 * p.num_done) / p.num_images) : 0;
  const covers = (p.cover_image_ids || []).slice(0, 4);
  return `<div class="card project-card" data-id="${p.id}">
    <div class="cover cover-${Math.max(covers.length, 1)}">${covers.length
      ? covers.map((id) => `<img loading="lazy" src="${api.thumbUrl(id)}" alt="">`).join("")
      : `<div class="cover-empty">no images yet</div>`}
      <div class="cover-badges">
        ${p.detector_weights ? `<span class="cover-badge ft" title="This project uses its own fine-tuned model">fine-tuned</span>` : ""}
        ${p.num_pending ? `<span class="cover-badge" title="AI suggestions waiting for review">${p.num_pending} to review</span>` : ""}
      </div>
    </div>
    <h2>${esc(p.name)}</h2>
    <div class="class-pills">${p.classes.map((c) => `<span class="pill"><i style="background:${c.color}"></i>${esc(c.name)}</span>`).join("") || '<span class="muted">no classes</span>'}</div>
    <div class="progress"><div style="width:${pct}%"></div></div>
    <div class="row muted" style="font-size:12px"><span>${p.num_done}/${p.num_images} images done</span><span class="spacer"></span><span>${p.num_annotations} objects</span></div>
  </div>`;
}

// ======================================================================= project dashboard
async function renderProject(pid) {
  let project = await api.getProject(pid);
  let order = api.getOrder(pid);
  let images = await api.listImages(pid, order);
  let filter = "all";
  let pollTimer = null;
  let rankTimer = null;
  setCrumbs([{ href: "#/", text: "Projects" }, { text: project.name }]);

  root.innerHTML = `
  <div class="page"><div class="page-inner">
    <div class="page-head">
      <div><h1 id="p-name"></h1><p id="p-desc"></p></div>
      <div class="spacer"></div>
      <button class="btn danger ghost small" id="del-project">Delete project</button>
      <a class="btn" href="#/insights/${pid}" title="Model check (is the AI good on your images?) and dataset health">Insights</a>
      <button class="btn primary" id="annotate">Start annotating →</button>
    </div>
    <div class="dash">
      <div>
        <div class="card">
          <div class="dropzone" id="drop">
            <input type="file" id="file-input" multiple accept="image/*,.zip" hidden>
            <strong>Drop images or a .zip here</strong> or click to browse<br>
            <span style="font-size:12px">JPG, PNG, BMP, WEBP, TIFF · EXIF rotation is applied automatically</span>
          </div>
          <div class="thumb-toolbar">
            <div class="seg" id="filter">
              <button data-f="all" class="on">All</button><button data-f="new">New</button>
              <button data-f="in_progress">In progress</button><button data-f="done">Done</button>
            </div>
            <span class="spacer"></span>
            <span class="muted" id="img-count"></span>
          </div>
          <div class="thumb-grid" id="thumbs"></div>
        </div>
      </div>

      <div class="dash-side">
        <div class="card">
          <h3>Classes</h3>
          <ul class="class-list" id="class-list"></ul>
          <form class="row" id="add-class"><input type="text" id="new-class" placeholder="Add class…" maxlength="100"><button class="btn small">Add</button></form>
        </div>

        <div class="card">
          <h3>Labelling order</h3>
          <div class="seg" id="order" style="margin-bottom:8px">
            <button data-o="upload">Upload order</button>
            <button data-o="uncertainty" title="Active learning: images the model is most unsure about come first">Most informative first</button>
          </div>
          <p class="muted" style="font-size:12px;margin:0 0 8px">Active learning ranks unlabelled images by the model's uncertainty (entropy of its detections). The idea: labelling those first should teach the model more per image. In our evaluation (African Wildlife) it was no better than upload order, so it is optional. Re-ranked automatically after each fine-tuning.</p>
          <button class="btn block" id="rank-btn">Rank images now</button>
          <div class="muted" style="font-size:12px;margin-top:6px" id="rank-status"></div>
        </div>

        <div class="card">
          <h3>Export</h3>
          <label class="field"><span>Format</span>
            <select id="exp-format">
              <option value="coco">COCO JSON (boxes + polygons)</option>
              <option value="yolo">YOLO detection (txt)</option>
              <option value="yolo-seg">YOLO segmentation (txt)</option>
              <option value="voc">Pascal VOC (xml)</option>
            </select></label>
          <label class="check"><input type="checkbox" id="exp-done"> only images marked done</label>
          <label class="check" style="margin:6px 0 12px"><input type="checkbox" id="exp-pending"> include unreviewed AI suggestions</label>
          <a class="btn primary block" id="exp-btn" download>Download .zip (images + labels)</a>
        </div>

        <div class="card">
          <h3>Effort: manual vs AI-assisted</h3>
          <div id="stats"><span class="muted">loading…</span></div>
          <div class="row" style="margin-top:10px">
            <label class="field" style="margin:0;flex:1"><span>Annotator name (for the study log)</span>
              <input type="text" id="annotator" maxlength="100"></label>
          </div>
          <a class="btn small" style="margin-top:8px" id="csv-btn">Download session log (.csv)</a>
        </div>

        <div class="card">
          <h3>Fine-tune detector on this project</h3>
          <p class="muted" style="font-size:12px;margin-top:0">Trains YOLO11 on images marked <b>done</b> (min. 8). The result becomes the default engine for this project, so suggestions improve as you label.</p>
          <div class="row"><label class="field" style="margin:0;flex:1"><span>Epochs</span><input type="number" id="ft-epochs" value="50" min="1" max="300"></label></div>
          <button class="btn block" style="margin-top:8px" id="ft-start">Start fine-tuning</button>
          <div id="ft-active" class="muted" style="font-size:12px;margin-top:8px"></div>
          <ul class="runs" id="ft-runs"></ul>
        </div>
      </div>
    </div>
  </div></div>`;

  // ---------------------------------------------------------------- header
  function renderHead() {
    $("#p-name").textContent = project.name;
    $("#p-desc").textContent = project.description || `${project.num_images} images · ${project.num_done} done · ${project.num_annotations} objects`;
  }

  // ---------------------------------------------------------------- thumbnails
  function renderThumbs() {
    const list = filter === "all" ? images : images.filter((i) => i.status === filter);
    $("#img-count").textContent = `${list.length} image${list.length === 1 ? "" : "s"}`;
    $("#thumbs").innerHTML = list.length ? list.map((i) => `
      <div class="thumb" data-id="${i.id}" title="${esc(i.original_name)} (${i.width}×${i.height})">
        <img loading="lazy" src="${api.thumbUrl(i.id)}" alt="">
        <button class="del" data-del="${i.id}" title="Delete image">×</button>
        <div class="meta"><span class="dot ${i.status}"></span><span class="name">${esc(i.original_name)}</span>
          ${order === "uncertainty" && i.uncertainty != null && i.status !== "done" ? `<span title="model uncertainty (bits)" style="color:var(--warn)">H ${i.uncertainty.toFixed(1)}</span>` : ""}
          <span>${i.num_annotations}${i.num_pending ? `+${i.num_pending}?` : ""}</span></div>
      </div>`).join("") : `<div class="empty" style="grid-column:1/-1">No images${filter === "all" ? " yet" : " with this status"}.</div>`;
  }
  $("#thumbs").addEventListener("click", async (e) => {
    const del = e.target.closest("[data-del]");
    if (del) {
      e.stopPropagation();
      if (!confirm("Delete this image and its annotations?")) return;
      await api.deleteImage(Number(del.dataset.del));
      images = images.filter((i) => i.id !== Number(del.dataset.del));
      renderThumbs();
      return;
    }
    const t = e.target.closest(".thumb");
    if (t) nav(`#/annotate/${pid}/${t.dataset.id}`);
  });
  $("#filter").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    filter = b.dataset.f;
    $("#filter").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    renderThumbs();
  });

  // ---------------------------------------------------------------- upload
  const drop = $("#drop"), input = $("#file-input");
  drop.onclick = () => input.click();
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); upload([...e.dataTransfer.files]); };
  input.onchange = () => { upload([...input.files]); input.value = ""; };

  async function upload(files) {
    if (!files.length) return;
    // Send in chunks so huge selections do not become one giant request.
    const CHUNK = 20;
    let ok = 0;
    const errors = [];
    drop.innerHTML = `<div class="row" style="justify-content:center"><div class="spinner"></div> Uploading ${files.length} file(s)…</div>`;
    for (let i = 0; i < files.length; i += CHUNK) {
      try {
        const r = await api.uploadImages(pid, files.slice(i, i + CHUNK));
        ok += r.created.length;
        errors.push(...r.errors);
      } catch (e) { errors.push({ file: `batch ${i / CHUNK + 1}`, error: e.message }); }
    }
    drop.innerHTML = `<strong>Drop images or a .zip here</strong> or click to browse<br><span style="font-size:12px">JPG, PNG, BMP, WEBP, TIFF · EXIF rotation is applied automatically</span>`;
    drop.appendChild(input);
    if (ok) toast(`Uploaded ${ok} image${ok === 1 ? "" : "s"}`, "ok");
    if (errors.length) toast(`${errors.length} file(s) skipped: ${errors.slice(0, 3).map((e) => `${e.file} (${e.error})`).join("; ")}`, "error", 8000);
    images = await api.listImages(pid, order);
    project = await api.getProject(pid);
    renderHead();
    renderThumbs();
  }

  // ---------------------------------------------------------------- classes
  function renderClasses() {
    $("#class-list").innerHTML = project.classes.map((c) => `
      <li data-cid="${c.id}">
        <input type="color" value="${c.color}" title="Colour">
        <input type="text" class="name" value="${esc(c.name)}" maxlength="100">
        <button class="btn ghost small danger" data-act="del" title="Delete class and its objects">×</button>
      </li>`).join("") || '<li class="muted">No classes yet</li>';
  }
  $("#class-list").addEventListener("change", async (e) => {
    const li = e.target.closest("li[data-cid]");
    if (!li) return;
    const name = li.querySelector(".name").value.trim();
    const color = li.querySelector("input[type=color]").value;
    try {
      await api.updateClass(pid, Number(li.dataset.cid), name, color);
      project = await api.getProject(pid);
    } catch (err) { toast(err.message, "error"); renderClasses(); }
  });
  $("#class-list").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-act=del]");
    if (!b) return;
    const li = b.closest("li");
    if (!confirm("Delete this class? All objects with this class are deleted too.")) return;
    await api.deleteClass(pid, Number(li.dataset.cid));
    project = await api.getProject(pid);
    renderClasses();
  });
  $("#add-class").onsubmit = async (e) => {
    e.preventDefault();
    const name = $("#new-class").value.trim();
    if (!name) return;
    try {
      await api.addClass(pid, name);
      $("#new-class").value = "";
      project = await api.getProject(pid);
      renderClasses();
    } catch (err) { toast(err.message, "error"); }
  };

  // ---------------------------------------------------------------- export
  function updateExportLink() {
    $("#exp-btn").href = api.exportUrl(pid, $("#exp-format").value, $("#exp-pending").checked, $("#exp-done").checked);
  }
  ["exp-format", "exp-pending", "exp-done"].forEach((id) => { $(`#${id}`).onchange = updateExportLink; });
  updateExportLink();

  // ---------------------------------------------------------------- stats
  async function renderStats() {
    const s = await api.stats(pid);
    const m = s.manual, a = s.assisted;
    const row = (label, key, unit = "") => `<tr><th>${label}</th><td>${m[key] ?? "–"}${m[key] != null ? unit : ""}</td><td>${a[key] ?? "–"}${a[key] != null ? unit : ""}</td></tr>`;
    $("#stats").innerHTML = `
      ${s.speedup ? `<div class="row" style="margin-bottom:8px"><span class="big-number">${s.speedup.time_per_object}×</span>
        <span class="muted">faster per object<br>${s.speedup.time_saved_pct}% time saved</span></div>` : ""}
      <table class="stats">
        <tr><th></th><th>Manual</th><th>Assisted</th></tr>
        ${row("Images", "images")}${row("Objects", "objects")}
        ${row("Seconds / object", "seconds_per_object", " s")}${row("Seconds / image (median)", "seconds_per_image_median", " s")}
        ${row("Clicks / object", "clicks_per_object")}${row("Actions / object", "actions_per_object")}
        <tr><th>AI acceptance rate</th><td>–</td><td>${a.ai_acceptance_rate != null ? Math.round(a.ai_acceptance_rate * 100) + "%" : "–"}</td></tr>
      </table>
      ${!s.speedup ? '<p class="muted" style="font-size:12px">Annotate some images in <b>Manual</b> and some in <b>AI-assisted</b> mode (toggle in the editor) to see the comparison.</p>' : ""}`;
  }
  const ann = $("#annotator");
  ann.value = localStorage.getItem("annotator") || "";
  ann.onchange = () => localStorage.setItem("annotator", ann.value.trim());
  $("#csv-btn").href = api.sessionsCsvUrl(pid);

  // ---------------------------------------------------------------- fine-tuning
  async function renderRuns() {
    const runs = await api.listFinetune(pid);
    project = await api.getProject(pid);
    const active = project.detector_weights;
    $("#ft-active").innerHTML = active
      ? `Active: <b>fine-tuned model</b> <button class="btn ghost small" id="ft-off">use generic models</button>`
      : "Active: generic pretrained models";
    $("#ft-off")?.addEventListener("click", async () => { await api.deactivateFinetune(pid); renderRuns(); });
    $("#ft-runs").innerHTML = runs.map((r) => {
      const map50 = r.metrics["metrics/mAP50(B)"], map = r.metrics["metrics/mAP50-95(B)"];
      const isActive = active && r.weights_path === active;
      return `<li>
        <div class="row"><b>Run #${r.id}</b><span class="chip ${r.status === "done" ? "ok" : r.status === "failed" ? "" : "warn"}">${r.status}</span>
          ${isActive ? '<span class="chip accent">active</span>' : ""}<span class="spacer"></span>
          ${r.status === "done" && !isActive ? `<button class="btn small" data-activate="${r.id}">activate</button>` : ""}</div>
        <div class="muted">${r.num_images} images · ${r.epochs} epochs · ${r.freeze ? "backbone frozen" : "full network"} · ${esc(r.base_model)} · ${fmtDate(r.created_at)}</div>
        ${r.status === "running" ? `<div class="progress" style="margin-top:6px"><div style="width:${Math.round(r.progress * 100)}%"></div></div>` : ""}
        ${map50 != null ? `<div class="mono">val mAP50 ${(map50 * 100).toFixed(1)} · mAP50-95 ${(map * 100).toFixed(1)}</div>` : ""}
        ${r.message && r.status === "failed" ? `<div style="color:var(--danger)">${esc(r.message)}</div>` : ""}
      </li>`;
    }).join("");
    const running = runs.some((r) => r.status === "running" || r.status === "queued");
    $("#ft-start").disabled = running;
    clearTimeout(pollTimer);
    if (running) pollTimer = setTimeout(renderRuns, 3000);
  }
  $("#ft-runs").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-activate]");
    if (!b) return;
    await api.activateFinetune(pid, Number(b.dataset.activate));
    renderRuns();
  });
  $("#ft-start").onclick = async () => {
    try {
      await api.startFinetune(pid, { epochs: Number($("#ft-epochs").value) || 50 });
      toast("Fine-tuning started", "ok");
    } catch (e) { toast(e.message, "error", 6000); }
    renderRuns();
  };

  // ---------------------------------------------------------------- active learning
  function renderOrder() {
    $("#order").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.o === order));
  }
  $("#order").addEventListener("click", async (e) => {
    const b = e.target.closest("button");
    if (!b || b.dataset.o === order) return;
    order = b.dataset.o;
    api.setOrder(pid, order);
    renderOrder();
    images = await api.listImages(pid, order);
    renderThumbs();
    if (order === "uncertainty" && !images.some((i) => i.uncertainty != null)) {
      toast("Images are not ranked yet — press “Rank images now”", "info");
    }
  });
  async function pollRank() {
    const s = await api.rankStatus(pid);
    const el = $("#rank-status");
    clearTimeout(rankTimer);
    if (s.status === "running") {
      el.textContent = `Ranking… ${s.done}/${s.total} images`;
      $("#rank-btn").disabled = true;
      rankTimer = setTimeout(pollRank, 1500);
      return;
    }
    $("#rank-btn").disabled = false;
    if (s.status === "done") {
      el.textContent = `Ranked ${s.total - (s.failed || 0)} images (${s.engine} engine).`;
      images = await api.listImages(pid, order);
      renderThumbs();
    } else if (s.status === "failed") {
      el.textContent = `Ranking failed: ${s.message}`;
    } else {
      const n = images.filter((i) => i.uncertainty != null).length;
      el.textContent = n ? `${n} images have a score.` : "Not ranked yet.";
    }
  }
  $("#rank-btn").onclick = async () => {
    try {
      await api.startRank(pid);
      if (order !== "uncertainty") {
        order = "uncertainty";
        api.setOrder(pid, order);
        renderOrder();
      }
      pollRank();
    } catch (e) { toast(e.message, "error"); }
  };

  // ---------------------------------------------------------------- misc
  $("#annotate").onclick = () => {
    if (!images.length) { toast("Upload some images first", "error"); return; }
    const next = images.find((i) => i.status !== "done") || images[0];
    nav(`#/annotate/${pid}/${next.id}`);
  };
  $("#del-project").onclick = async () => {
    if (!confirm(`Delete project "${project.name}" with all images and annotations? This cannot be undone.`)) return;
    await api.deleteProject(pid);
    nav("#/");
  };

  renderHead();
  renderThumbs();
  renderClasses();
  renderOrder();
  pollRank().catch(() => {});
  renderStats().catch(() => {});
  renderRuns().catch(() => {});
  return () => { clearTimeout(pollTimer); clearTimeout(rankTimer); };
}

// ======================================================================= boot
async function refreshAiStatus() {
  const el = $("#ai-status");
  try {
    const s = await api.aiStatus();
    el.textContent = s.gpu ? `AI: ${s.gpu}` : "AI: CPU";
    el.className = `chip ${s.gpu ? "ok" : "accent"}`;
    el.title = `Device ${s.device}\nDetector ${s.models.detector}\nOpen-vocab ${s.models.open_vocab}\nSegmenter ${s.models.segmenter}\nFind similar ${s.models.visual_prompt}\nLoaded: ${s.loaded.join(", ") || "none yet (load on first use)"}`;
  } catch {
    el.textContent = "AI: offline";
    el.className = "chip warn";
  }
}

$("#help-btn").onclick = () => $("#help-dialog").showModal();
$("#help-dialog").addEventListener("close", () => {
  const wanted = $("#help-dialog").returnValue === "tour";
  $("#help-dialog").returnValue = ""; // closing with Esc later must not replay the tour
  if (!wanted) return;
  if (location.hash.startsWith("#/annotate/")) window.dispatchEvent(new Event("editor-tour"));
  else toast("Open an image in the editor to see the tour", "info");
});
$("#theme-btn").onclick = () => {
  const t = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  document.documentElement.dataset.theme = t;
  localStorage.setItem("theme", t);
};
window.addEventListener("keydown", (e) => {
  if (e.key === "?" && !["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) $("#help-dialog").showModal();
});
window.addEventListener("hashchange", route);
refreshAiStatus();
setInterval(refreshAiStatus, 30000);
route();
