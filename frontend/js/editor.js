// Annotation editor page: wires the canvas, the AI endpoints, autosave,
// undo/redo, keyboard shortcuts and the effort tracker together.

import { api } from "./api.js";
import { AnnotCanvas, polygonBBox } from "./canvas.js";
import { Tracker } from "./tracker.js";
import { $, esc, toast, setCrumbs, debounce } from "./ui.js";
import { EDITOR_TOUR, startTour, tourSeen } from "./tour.js";

const ICONS = {
  select: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 3l14 8-6 2-3 6z"/></svg>',
  box: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="5" width="16" height="14" rx="1"/></svg>',
  polygon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3l8 6-3 11H7L4 9z"/></svg>',
  smart: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2v4M12 18v4M2 12h4M18 12h4M5 5l2.5 2.5M16.5 16.5L19 19M5 19l2.5-2.5M16.5 7.5L19 5"/><circle cx="12" cy="12" r="3"/></svg>',
  fit: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>',
  undo: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 14L4 9l5-5"/><path d="M4 9h11a5 5 0 010 10h-3"/></svg>',
  redo: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M15 14l5-5-5-5"/><path d="M20 9H9a5 5 0 000 10h3"/></svg>',
};

const SRC_LABEL = { manual: "manual", detector: "YOLO", open_vocab: "YOLO-W", segmenter: "SAM", finetuned: "FT", visual_prompt: "YOLOE" };
const PREFS_KEY = "editorPrefs";

// Default confidence threshold 0.15 = the effort-optimal value found by
// eval/simulate_effort.py on COCO val2017 (YOLO11n and YOLO11x).
const DEFAULT_PREFS = { mode: "assisted", autoLabel: true, withMasks: false, engine: "auto", threshold: 0.15 };

function loadPrefs() {
  try {
    return { ...DEFAULT_PREFS, ...JSON.parse(localStorage.getItem(PREFS_KEY) || "{}") };
  } catch { return { ...DEFAULT_PREFS }; }
}

export async function renderEditor(root, pid, iid, nav) {
  const prefs = loadPrefs();
  const savePrefs = () => localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));

  // Image order follows the project's labelling-order setting (upload order or active learning).
  const [project, images] = await Promise.all([api.getProject(pid), api.listImages(pid, api.getOrder(pid))]);
  if (!images.length) { nav(`#/project/${pid}`); return () => {}; }
  let index = Math.max(0, images.findIndex((i) => i.id === iid));

  root.innerHTML = `
  <div class="editor">
    <div class="ed-top">
      <button class="btn ghost small" id="back" title="Back to project">← Project</button>
      <button class="btn small" id="prev" title="Previous image (←)">‹</button>
      <span class="mono muted" id="pos"></span>
      <button class="btn small" id="next" title="Next image (→)">›</button>
      <span class="title" id="img-name"></span>
      <span class="chip" id="img-status"></span>
      <div class="spacer"></div>
      <div class="seg" title="Manual mode disables all AI help (used for the effort comparison)">
        <button data-mode="manual">Manual</button>
        <button data-mode="assisted">AI-assisted</button>
      </div>
      <span class="chip mono" id="timer" title="Active annotation time on this image">⏱ 0.0 s</span>
      <span class="save-state" id="save-state">saved</span>
      <button class="btn ok" id="done" title="Mark done and go to next image (Ctrl+Enter)">✓ Done &amp; next</button>
    </div>

    <div class="ed-tools">
      <button class="tool" data-tool="select" title="Select / edit (V)">${ICONS.select}<span class="k">V</span></button>
      <button class="tool" data-tool="box" title="Box (B)">${ICONS.box}<span class="k">B</span></button>
      <button class="tool" data-tool="polygon" title="Polygon (P)">${ICONS.polygon}<span class="k">P</span></button>
      <button class="tool ai-tool" data-tool="smart" title="Smart segment with SAM (S)">${ICONS.smart}<span class="k">S</span></button>
      <div class="tool-sep"></div>
      <button class="tool" id="fit" title="Fit (F)">${ICONS.fit}</button>
      <button class="tool" id="undo" title="Undo (Ctrl+Z)">${ICONS.undo}</button>
      <button class="tool" id="redo" title="Redo (Ctrl+Y)">${ICONS.redo}</button>
    </div>

    <div class="ed-canvas-wrap loading" id="canvas-wrap">
      <div class="busy-overlay hidden" id="busy"><div class="spinner"></div><span id="busy-text"></span></div>
    </div>

    <aside class="ed-side">
      <section class="panel" id="ai-panel">
        <h3>AI assist</h3>
        <button class="btn primary block" id="detect">Auto-label image <span class="kbd-hint">D</span></button>
        <button class="btn block" id="similar" style="margin-top:6px" title="Draw or select one box, then find every object that looks like it, here and learnt from your other labelled images. Works for classes that can't be named in text.">Find similar <span class="kbd-hint">G</span></button>
        <div class="row" style="margin-top:8px">
          <select id="engine" title="Which model proposes boxes. Auto picks the best model per class: YOLO11 for its 80 everyday classes, YOLO-World for any other name, your fine-tuned model once you have trained one. The other options exist to compare models.">
            <option value="auto">Engine: auto (recommended)</option>
            <option value="detector">Only YOLO11 (80 everyday classes)</option>
            <option value="open_vocab">Only YOLO-World (any class name)</option>
            <option value="finetuned">Fine-tuned on this project</option>
          </select>
        </div>
        <div class="row wrap" style="margin-top:8px; gap:12px">
          <label class="check" title="Run auto-label automatically on images without annotations"><input type="checkbox" id="auto-label"> on open</label>
          <label class="check" title="Also produce masks with SAM for each detection"><input type="checkbox" id="with-masks"> with masks</label>
        </div>
        <div class="threshold-row" title="Hide suggestions below this confidence">
          <span>Min. confidence</span>
          <input type="range" id="threshold" min="0.05" max="0.95" step="0.05">
          <output id="threshold-val"></output>
        </div>
        <div class="row" style="margin-top:8px">
          <button class="btn small" id="accept-all" title="Accept all visible suggestions (Shift+A)">Accept all</button>
          <button class="btn small danger" id="reject-all" title="Reject all suggestions (Shift+X)">Reject all</button>
          <button class="btn small" id="seg-all" title="Turn every box into a SAM mask">Boxes → masks</button>
        </div>
        <div class="ai-info" id="ai-info"></div>
        <div class="also-seen hidden" id="also-seen"></div>
        <div class="learn" id="learn"></div>
      </section>

      <section class="panel">
        <h3>Classes <span class="count">1–9</span></h3>
        <div class="cls-btns" id="classes"></div>
        <form class="row" id="add-class" style="margin-top:6px">
          <input type="text" placeholder="New class…" id="new-class" maxlength="100">
          <button class="btn small">Add</button>
        </form>
      </section>

      <section class="panel" style="flex:1">
        <h3>Objects <span class="count" id="obj-count"></span></h3>
        <ul class="ann-list" id="anns"></ul>
      </section>
    </aside>

    <div class="ed-status">
      <span class="hint" id="hint"></span>
      <span class="mono" id="cursor"></span>
      <span class="mono" id="zoom"></span>
    </div>
  </div>`;

  // ------------------------------------------------------------------ state
  let classes = project.classes.slice();
  let activeClass = classes[0]?.id ?? null;
  let image = null;      // ImageOut
  let anns = [];         // working copy with uid
  let uidSeq = 1;
  let undo = [], redo = [];
  let dirty = false, saving = false, saveAgain = false;
  let destroyed = false;
  const tracker = new Tracker();

  const canvas = new AnnotCanvas($("#canvas-wrap", root), {
    beforeChange: pushUndo,
    changed: onChanged,
    create: onCreate,
    select: () => renderAnnList(),
    smartPrompt: onSmartPrompt,
    cursor: (x, y) => { $("#cursor", root).textContent = `${Math.round(x)}, ${Math.round(y)}`; },
    view: (s) => { $("#zoom", root).textContent = `${Math.round(s * 100)}%`; },
    hint: (t) => { $("#hint", root).textContent = t; },
    activity: () => tracker.click(),
  });
  canvas.setClasses(classes);
  canvas.setThreshold(prefs.threshold);

  // ------------------------------------------------------------------ helpers
  const isAssisted = () => prefs.mode === "assisted";
  const clsById = (id) => classes.find((c) => c.id === id);
  const snapshot = () => JSON.stringify({ anns, sel: canvas.selected });

  function pushUndo() {
    undo.push(snapshot());
    if (undo.length > 200) undo.shift();
    redo = [];
  }
  function restore(snap) {
    const s = JSON.parse(snap);
    anns = s.anns;
    canvas.setAnnotations(anns);
    canvas.selected = anns.some((a) => a.uid === s.sel) ? s.sel : null;
    markDirty();
  }
  function doUndo() { if (undo.length) { redo.push(snapshot()); restore(undo.pop()); tracker.count("edited"); } }
  function doRedo() { if (redo.length) { undo.push(snapshot()); restore(redo.pop()); } }

  function busy(text) {
    $("#busy", root).classList.toggle("hidden", !text);
    $("#busy-text", root).textContent = text || "";
  }

  function fromServer(a) {
    return { uid: uidSeq++, class_id: a.class_id, kind: a.kind, bbox: a.bbox, polygon: a.polygon || [], score: a.score, source: a.source, status: a.status };
  }
  function toServer(a) {
    return { class_id: a.class_id, kind: a.kind, bbox: a.bbox, polygon: a.kind === "polygon" ? a.polygon : [], score: a.score, source: a.source, status: a.status };
  }

  async function ensureClass(label) {
    const existing = classes.find((c) => c.name.toLowerCase() === label.toLowerCase());
    if (existing) return existing.id;
    const c = await api.addClass(pid, label);
    classes.push(c);
    canvas.setClasses(classes);
    renderClasses();
    return c.id;
  }

  async function acceptAnn(a) {
    if (a.status !== "pending") return;
    if (a.class_id == null && a.label) a.class_id = await ensureClass(a.label);
    a.status = "accepted";
    tracker.count("ai_accepted");
  }

  // ------------------------------------------------------------------ saving
  function markDirty() {
    dirty = true;
    setSaveState("dirty");
    renderAnnList();
    canvas.redraw();
    scheduleSave();
  }
  const scheduleSave = debounce(() => save(), 600);

  async function save() {
    if (!image || !dirty) return;
    if (saving) { saveAgain = true; return; }
    saving = true;
    dirty = false;
    setSaveState("saving");
    const imgId = image.id;
    try {
      await api.putAnnotations(imgId, anns.map(toServer));
      if (image && image.id === imgId && image.status === "new" && anns.length) {
        image.status = "in_progress";
        renderHeader();
      }
      setSaveState(dirty ? "dirty" : "saved");
    } catch (e) {
      dirty = true;
      setSaveState("error");
      toast(`Save failed: ${e.message}`, "error");
    } finally {
      saving = false;
      if (saveAgain) { saveAgain = false; save(); }
    }
  }

  function setSaveState(s) {
    const el = $("#save-state", root);
    el.className = `save-state ${s === "saved" ? "" : s}`;
    el.textContent = { saved: "saved", dirty: "unsaved…", saving: "saving…", error: "save failed" }[s];
  }

  // ------------------------------------------------------------------ canvas callbacks
  function onCreate({ kind, bbox, polygon, source }) {
    pushUndo();
    if (activeClass == null && classes.length) activeClass = classes[0].id;
    if (activeClass == null) toast("Tip: add a class on the right so new objects get a label", "info");
    const a = { uid: uidSeq++, class_id: activeClass, kind, bbox, polygon: polygon || [], score: null, source, status: "accepted" };
    anns.push(a);
    tracker.count("created");
    canvas.select(a.uid);
    markDirty();
  }

  function onChanged(kind, a) {
    if (kind === "edit") {
      if (a.status === "pending") acceptAnn(a);
      tracker.count("edited");
    }
    markDirty();
  }

  // Serialise SAM calls: while one is in flight keep only the newest prompt.
  let smartInflight = false, smartQueued = null;
  async function onSmartPrompt(prompt) {
    if (smartInflight) { smartQueued = prompt; return; }
    smartInflight = true;
    const imgId = image.id;
    try {
      const r = await api.segment(imgId, { points: prompt.points, labels: prompt.labels, box: prompt.box });
      if (image?.id !== imgId) return;
      canvas.setSmartPreview(r.polygon.length ? r.polygon : null, r.score);
      $("#ai-info", root).textContent = `SAM ${r.model} · ${r.inference_ms} ms · score ${(r.score * 100).toFixed(0)}%`;
    } catch (e) {
      canvas.setSmartBusy(false);
      toast(`Segmentation failed: ${e.message}`, "error");
    } finally {
      smartInflight = false;
      if (smartQueued) { const q = smartQueued; smartQueued = null; onSmartPrompt(q); }
    }
  }

  // ------------------------------------------------------------------ AI actions
  async function runDetect({ auto = false } = {}) {
    if (!isAssisted() || !image) return;
    const imgId = image.id;
    busy(auto ? "Auto-labelling…" : "Detecting objects…");
    try {
      const r = await api.detect(imgId, { engine: prefs.engine, conf: 0.05, with_masks: prefs.withMasks });
      if (image?.id !== imgId) return;
      pushUndo();
      // Re-running replaces earlier unreviewed suggestions; skip ones that duplicate accepted objects.
      anns = anns.filter((a) => a.status !== "pending");
      const m = mergeSuggestions(r.suggestions);
      const unm = r.unmapped_labels.length ? ` · ignored: ${r.unmapped_labels.slice(0, 4).join(", ")}` : "";
      $("#ai-info", root).textContent = `${r.engine} · ${r.model} · ${r.device} · ${r.inference_ms} ms · ${resultText(m)}${unm}`;
      const added = m.added;
      renderAlsoSeen(r.also_seen || {});
      if (!classes.length && added) toast("No classes yet: accepting a suggestion creates its class automatically", "info");
    } catch (e) {
      toast(`Auto-label failed: ${e.message}`, "error");
    } finally {
      busy(null);
    }
  }

  // Objects the detector recognised that are not project classes: one click adds the class and re-runs.
  function renderAlsoSeen(seen) {
    const el = $("#also-seen", root);
    const entries = Object.entries(seen).filter(([n]) => !classes.some((c) => c.name.toLowerCase() === n.toLowerCase()));
    if (!entries.length) { el.innerHTML = ""; el.classList.add("hidden"); return; }
    el.classList.remove("hidden");
    el.innerHTML = `<div class="also-title">Also in this image (not your classes):</div>` + entries.map(([n, k]) =>
      `<button class="chip" data-name="${esc(n)}" title="Add &quot;${esc(n)}&quot; as a class and label it">+ ${esc(n)}${k > 1 ? ` ×${k}` : ""}</button>`).join("");
  }
  $("#also-seen", root).addEventListener("click", async (e) => {
    const b = e.target.closest(".chip");
    if (!b) return;
    try {
      activeClass = await ensureClass(b.dataset.name);
      renderClasses();
      toast(`Class "${b.dataset.name}" added`, "info");
      runDetect();
    } catch (err) { toast(err.message, "error"); }
  });

  // Add suggestions as pending objects, skipping any that duplicate an existing object of the same class.
  function mergeSuggestions(suggestions) {
    const before = anns.filter((a) => a.status === "pending" && canvas.isVisible(a)).length;
    const existing = anns.slice();
    let added = 0;
    for (const s of suggestions) {
      if (existing.some((a) => a.class_id === s.class_id && iou(a.bbox, s.bbox) > 0.7)) continue;
      const kind = s.polygon && s.polygon.length ? "polygon" : "bbox";
      anns.push({ uid: uidSeq++, class_id: s.class_id, label: s.label, kind, bbox: s.bbox, polygon: s.polygon || [], score: s.score, source: s.source, status: "pending" });
      added++;
    }
    canvas.setAnnotations(anns);
    const after = anns.filter((a) => a.status === "pending" && canvas.isVisible(a)).length;
    const shown = Math.max(0, after - before);
    tracker.count("ai_suggested", shown);
    markDirty();
    return { added, shown, dupes: suggestions.length - added };
  }

  // "3 new · 1 already on the image · 2 below the confidence slider": says what really happened.
  function resultText(m) {
    const parts = [`${m.shown} new suggestion${m.shown === 1 ? "" : "s"}`];
    if (m.dupes) parts.push(`${m.dupes} already on the image`);
    if (m.added > m.shown) parts.push(`${m.added - m.shown} below the confidence slider`);
    return parts.join(" · ");
  }

  // Find similar: the user's own boxes are the prompt (YOLOE visual prompts), so it works for classes
  // that text can't describe. Uses the selected box's class, else every class that has an example.
  async function runSimilar() {
    if (!isAssisted() || !image) return;
    const imgId = image.id;
    // The selected box (accepted or still a suggestion) picks the class to search for; only accepted
    // boxes serve as visual examples, so unverified AI output never teaches the model.
    const sel = anns.find((x) => x.uid === canvas.selected && x.class_id != null);
    const examples = anns.filter((a) => a.status !== "pending" && a.class_id != null).map((a) => ({ class_id: a.class_id, bbox: a.bbox }));
    const body = { examples, conf: 0.05, with_masks: prefs.withMasks };
    if (sel) body.class_ids = [sel.class_id];
    busy("Finding similar objects…");
    try {
      const r = await api.similar(imgId, body);
      if (image?.id !== imgId) return;
      pushUndo();
      // Replace earlier find-similar suggestions of the same classes; keep other pending suggestions.
      const target = new Set(r.suggestions.map((s) => s.class_id).concat(body.class_ids || []));
      anns = anns.filter((a) => !(a.status === "pending" && a.source === "visual_prompt" && (!body.class_ids || target.has(a.class_id))));
      const m = mergeSuggestions(r.suggestions);
      const refs = r.reference_images ? ` · learnt from ${r.reference_images} other image${r.reference_images > 1 ? "s" : ""}` : "";
      $("#ai-info", root).textContent = `find similar · ${r.model} · ${r.device} · ${r.inference_ms} ms · ${resultText(m)}${refs}`;
      if (!m.shown) toast(m.dupes
        ? "Find similar found nothing new: those objects are already on the image."
        : "Find similar found nothing new. Find similar helps most for classes auto-label misses; accepted boxes on more images make it stronger.", "info");
    } catch (e) {
      toast(e.status === 409 ? "Find similar needs one verified example: accept a box (A) or draw one (B), select it, then press G." : `Find similar failed: ${e.message}`, e.status === 409 ? "info" : "error");
    } finally {
      busy(null);
    }
  }

  async function acceptAll() {
    const pend = anns.filter((a) => a.status === "pending");
    if (!pend.length) return;
    pushUndo();
    for (const a of pend) if (canvas.isVisible(a)) await acceptAnn(a);
    anns = anns.filter((a) => a.status !== "pending"); // hidden low-confidence ones are discarded
    canvas.setAnnotations(anns);
    markDirty();
  }

  function rejectAll() {
    const pend = anns.filter((a) => a.status === "pending");
    if (!pend.length) return;
    pushUndo();
    tracker.count("ai_rejected", pend.filter((a) => canvas.isVisible(a)).length);
    anns = anns.filter((a) => a.status !== "pending");
    canvas.setAnnotations(anns);
    markDirty();
  }

  async function boxToMask(targets) {
    if (!isAssisted() || !targets.length) return;
    const imgId = image.id;
    busy(`Segmenting ${targets.length} object${targets.length > 1 ? "s" : ""}…`);
    try {
      const r = await api.boxesToMasks(imgId, targets.map((a) => a.bbox));
      if (image?.id !== imgId) return;
      pushUndo();
      targets.forEach((a, i) => {
        const rings = r.polygons[i];
        if (!rings || !rings.length) return;
        a.kind = "polygon";
        a.polygon = rings;
        a.bbox = polygonBBox(rings);
      });
      tracker.count("edited", targets.length);
      $("#ai-info", root).textContent = `SAM ${r.model} · ${targets.length} masks · ${r.inference_ms} ms`;
      markDirty();
    } catch (e) {
      toast(`Segmentation failed: ${e.message}`, "error");
    } finally {
      busy(null);
    }
  }

  function deleteSelected() {
    const a = anns.find((x) => x.uid === canvas.selected);
    if (!a) return;
    pushUndo();
    anns = anns.filter((x) => x !== a);
    tracker.count(a.status === "pending" ? "ai_rejected" : "deleted");
    canvas.setAnnotations(anns);
    markDirty();
  }

  async function setClassOfSelected(cid) {
    activeClass = cid;
    const a = anns.find((x) => x.uid === canvas.selected);
    if (a && a.class_id !== cid) {
      pushUndo();
      if (a.status === "pending") { a.status = "accepted"; tracker.count("ai_accepted"); }
      a.class_id = cid;
      tracker.count("edited");
      markDirty();
    }
    renderClasses();
  }

  function cycleSelection(dir) {
    const vis = canvas.visibleAnns();
    if (!vis.length) return;
    const order = [
      ...vis.filter((a) => a.status === "pending").sort((p, q) => (q.score ?? 0) - (p.score ?? 0)),
      ...vis.filter((a) => a.status !== "pending"),
    ];
    let i = order.findIndex((a) => a.uid === canvas.selected);
    i = i < 0 ? (dir > 0 ? 0 : order.length - 1) : (i + dir + order.length) % order.length;
    canvas.select(order[i].uid);
    canvas.reveal(order[i].uid);
    scrollAnnIntoView();
  }

  // ------------------------------------------------------------------ image loading / navigation
  async function finishVisit() {
    const out = tracker.stop(anns.filter((a) => a.status === "accepted").length);
    await save();
    if (out) api.logSession(out.imageId, out.payload).catch(() => {});
  }

  async function loadImage(i) {
    index = i;
    image = images[index];
    nav(`#/annotate/${pid}/${image.id}`, { replace: true, silent: true });
    $("#canvas-wrap", root).classList.add("loading");
    canvas.setImage(null);
    canvas.cancel();
    // Never show (or let a key press edit and auto-save) the previous image's objects while this one loads.
    anns = [];
    canvas.setAnnotations(anns);
    dirty = false;
    renderAnnList();
    undo = []; redo = [];
    renderHeader();
    renderAlsoSeen({});
    $("#ai-info", root).textContent = ""; // never show the previous image's result

    const [img, list] = await Promise.all([loadHtmlImage(api.imageUrl(image.id)), api.getAnnotations(image.id)]);
    if (destroyed || images[index] !== image) return;
    anns = list.map(fromServer);
    canvas.setImage(img);
    canvas.setAnnotations(anns);
    $("#canvas-wrap", root).classList.remove("loading");
    dirty = false;
    setSaveState("saved");
    renderAnnList();
    tracker.start(image.id, prefs.mode);

    if (isAssisted()) {
      api.precompute(image.id).catch(() => {});
      if (prefs.autoLabel && anns.length === 0) runDetect({ auto: true });
    }
    // Prefetch the next image file (browser cache) for instant navigation.
    const nxt = images[index + 1];
    if (nxt) new Image().src = api.imageUrl(nxt.id);
  }

  async function go(delta) {
    const j = index + delta;
    if (j < 0 || j >= images.length) return;
    await finishVisit();
    await loadImage(j);
  }

  async function doneAndNext() {
    if (!image) return;
    // Pending suggestions still visible after review are accepted; hidden ones dropped.
    const pend = anns.filter((a) => a.status === "pending");
    if (pend.length) {
      for (const a of pend) if (canvas.isVisible(a)) await acceptAnn(a);
      anns = anns.filter((a) => a.status !== "pending");
      canvas.setAnnotations(anns);
      dirty = true;
    }
    await finishVisit();
    try {
      await api.setImageStatus(image.id, "done");
      image.status = "done";
    } catch (e) { toast(`Could not mark done: ${e.message}`, "error"); }
    // Next image that is not done yet, else simply the next one.
    let j = images.findIndex((im, k) => k > index && im.status !== "done");
    if (j < 0) j = images.findIndex((im) => im.status !== "done");
    if (j < 0) {
      toast("All images are done 🎉 — export them from the project page", "ok");
      tracker.start(image.id, prefs.mode);
      renderHeader();
      return;
    }
    await loadImage(j);
  }

  // ------------------------------------------------------------------ rendering
  function renderHeader() {
    $("#pos", root).textContent = `${index + 1} / ${images.length}`;
    $("#img-name", root).textContent = image.original_name;
    $("#img-name", root).title = image.original_name;
    const st = $("#img-status", root);
    st.textContent = image.status.replace("_", " ");
    st.className = `chip ${image.status === "done" ? "ok" : image.status === "in_progress" ? "warn" : ""}`;
    $("#prev", root).disabled = index === 0;
    $("#next", root).disabled = index === images.length - 1;
    renderLearn();
    setCrumbs([{ href: `#/project/${pid}`, text: project.name }, { text: image.original_name }]);
  }

  // Human-in-the-loop progress: done images teach Find similar now and unlock fine-tuning at 8
  // (MIN_IMAGES in app/services/finetune.py).
  function renderLearn() {
    const FT_MIN = 8;
    const done = images.filter((im) => im.status === "done").length;
    const el = $("#learn", root);
    if (project.detector_weights) {
      el.innerHTML = `<b>Your fine-tuned model is active.</b> ${done} done images · retrain on the <a href="#/project/${pid}">project page</a> to include your newest labels.`;
      return;
    }
    const pct = Math.min(100, Math.round((100 * done) / FT_MIN));
    el.innerHTML = `<div class="learn-head"><span>Teaching the AI</span><span class="mono">${Math.min(done, FT_MIN)} / ${FT_MIN}</span></div>
      <div class="progress"><div style="width:${pct}%"></div></div>
      <div class="muted">${done >= FT_MIN
        ? `Ready: <a href="#/project/${pid}">fine-tune your own model</a> on the project page.`
        : `Done images already guide Find similar; at ${FT_MIN} you can fine-tune your own model.`}</div>`;
  }

  function renderMode() {
    root.querySelectorAll(".seg button").forEach((b) => b.classList.toggle("on", b.dataset.mode === prefs.mode));
    $("#ai-panel", root).classList.toggle("ai-disabled", !isAssisted());
    root.querySelectorAll(".ai-tool").forEach((b) => { b.disabled = !isAssisted(); });
    if (!isAssisted() && canvas.tool === "smart") setTool("select");
  }

  function renderClasses() {
    $("#classes", root).innerHTML = classes.length
      ? classes.map((c, i) => `
        <button class="cls-btn ${c.id === activeClass ? "on" : ""}" data-cid="${c.id}">
          <i style="background:${c.color}"></i><span class="n">${esc(c.name)}</span><span class="k">${i < 9 ? i + 1 : ""}</span>
        </button>`).join("")
      : `<div class="muted" style="font-size:12px">No classes yet.</div>`;
  }

  function renderAnnList() {
    const vis = canvas.visibleAnns();
    const nPend = vis.filter((a) => a.status === "pending").length;
    $("#obj-count", root).textContent = nPend ? `${vis.length} · ${nPend} to review` : `${vis.length}`;
    $("#anns", root).innerHTML = vis.map((a) => {
      const c = clsById(a.class_id);
      const name = c ? c.name : a.label ? `${a.label}?` : "unlabelled";
      return `<li class="ann-item ${a.uid === canvas.selected ? "sel" : ""} ${a.status === "pending" ? "pending" : ""}" data-uid="${a.uid}">
        <i style="background:${c ? c.color : "#9aa3b5"}"></i>
        <span class="n">${esc(name)}</span>
        <span class="src">${a.kind === "polygon" ? "▲" : "□"} ${SRC_LABEL[a.source] || a.source}</span>
        ${a.status === "pending" ? `<span class="score">${Math.round((a.score ?? 0) * 100)}%</span><button data-act="accept" title="Accept (A)">✓</button>` : ""}
        <button data-act="delete" title="Delete (Del)">×</button>
      </li>`;
    }).join("");
  }

  function scrollAnnIntoView() {
    root.querySelector(`.ann-item[data-uid="${canvas.selected}"]`)?.scrollIntoView({ block: "nearest" });
  }

  function setTool(t) {
    canvas.setTool(t);
    root.querySelectorAll(".tool[data-tool]").forEach((b) => b.classList.toggle("on", b.dataset.tool === t));
  }

  // ------------------------------------------------------------------ UI events
  root.querySelectorAll(".tool[data-tool]").forEach((b) => b.addEventListener("click", () => setTool(b.dataset.tool)));
  $("#fit", root).onclick = () => canvas.fit();
  $("#undo", root).onclick = doUndo;
  $("#redo", root).onclick = doRedo;
  $("#back", root).onclick = () => nav(`#/project/${pid}`);
  $("#prev", root).onclick = () => go(-1);
  $("#next", root).onclick = () => go(1);
  $("#done", root).onclick = doneAndNext;
  $("#detect", root).onclick = () => runDetect();
  $("#similar", root).onclick = () => runSimilar();
  $("#accept-all", root).onclick = acceptAll;
  $("#reject-all", root).onclick = rejectAll;
  $("#seg-all", root).onclick = () => boxToMask(canvas.visibleAnns().filter((a) => a.kind === "bbox"));

  root.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", async () => {
    if (prefs.mode === b.dataset.mode) return;
    // A mode switch starts a new measured session so the two modes never mix.
    const out = tracker.stop(anns.filter((a) => a.status === "accepted").length);
    if (out) api.logSession(out.imageId, out.payload).catch(() => {});
    prefs.mode = b.dataset.mode;
    savePrefs();
    renderMode();
    tracker.start(image.id, prefs.mode);
    if (isAssisted()) api.precompute(image.id).catch(() => {});
  }));

  const engineSel = $("#engine", root);
  // The fine-tuned engine exists only after a fine-tuning run on the project page.
  const ftOpt = engineSel.querySelector('option[value="finetuned"]');
  ftOpt.disabled = !project.detector_weights;
  if (ftOpt.disabled) ftOpt.textContent = "Fine-tuned model (fine-tune on the project page first)";
  if (ftOpt.disabled && prefs.engine === "finetuned") prefs.engine = "auto";
  engineSel.value = prefs.engine;
  engineSel.onchange = () => { prefs.engine = engineSel.value; savePrefs(); };
  const autoCb = $("#auto-label", root);
  autoCb.checked = prefs.autoLabel;
  autoCb.onchange = () => { prefs.autoLabel = autoCb.checked; savePrefs(); };
  const maskCb = $("#with-masks", root);
  maskCb.checked = prefs.withMasks;
  maskCb.onchange = () => { prefs.withMasks = maskCb.checked; savePrefs(); };
  const thr = $("#threshold", root);
  thr.value = prefs.threshold;
  $("#threshold-val", root).textContent = Number(prefs.threshold).toFixed(2);
  thr.oninput = () => {
    prefs.threshold = Number(thr.value);
    $("#threshold-val", root).textContent = prefs.threshold.toFixed(2);
    canvas.setThreshold(prefs.threshold);
    renderAnnList();
  };
  thr.onchange = savePrefs;

  $("#classes", root).addEventListener("click", (e) => {
    const b = e.target.closest(".cls-btn");
    if (b) setClassOfSelected(Number(b.dataset.cid));
  });
  $("#add-class", root).addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("#new-class", root);
    const name = input.value.trim();
    if (!name) return;
    try {
      const c = await api.addClass(pid, name);
      classes.push(c);
      activeClass = c.id;
      canvas.setClasses(classes);
      renderClasses();
      input.value = "";
      // A new class changes what the AI looks for: re-label so it can be suggested right away
      // (replaces only unreviewed suggestions; accepted objects stay).
      if (isAssisted()) {
        toast(`Class "${c.name}" added: re-labelling this image`, "info");
        runDetect();
      }
    } catch (err) { toast(err.message, "error"); }
  });

  $("#anns", root).addEventListener("click", async (e) => {
    const li = e.target.closest(".ann-item");
    if (!li) return;
    const uid = Number(li.dataset.uid);
    const act = e.target.closest("button")?.dataset.act;
    canvas.select(uid);
    if (act === "delete") deleteSelected();
    else if (act === "accept") {
      const a = anns.find((x) => x.uid === uid);
      pushUndo();
      await acceptAnn(a);
      markDirty();
    } else canvas.reveal(uid);
  });
  $("#anns", root).addEventListener("mouseover", (e) => {
    const li = e.target.closest(".ann-item");
    const uid = li ? Number(li.dataset.uid) : null;
    if (canvas.hover !== uid) { canvas.hover = uid; canvas.redraw(); }
  });

  root.addEventListener("pointerdown", (e) => { if (!e.target.closest("canvas")) tracker.click(); });

  async function onKey(e) {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
      if (e.key === "Escape") document.activeElement.blur();
      return;
    }
    if (document.querySelector("dialog[open]")) return;
    tracker.key();
    const k = e.key;
    const ctrl = e.ctrlKey || e.metaKey;

    if (k === " ") { canvas.spaceDown = true; canvas._updateCursor(); e.preventDefault(); return; }
    if (ctrl && k === "Enter") { e.preventDefault(); doneAndNext(); return; }
    if (ctrl && (k === "z" || k === "Z")) { e.preventDefault(); e.shiftKey ? doRedo() : doUndo(); return; }
    if (ctrl && (k === "y" || k === "Y")) { e.preventDefault(); doRedo(); return; }
    if (ctrl) return;

    switch (k) {
      case "Escape":
        if (!canvas.cancel()) canvas.select(null);
        break;
      case "Enter":
        canvas.commit();
        break;
      case "Delete":
      case "Backspace":
        e.preventDefault();
        if (!canvas.removeLastPoint()) deleteSelected();
        break;
      case "v": case "V": setTool("select"); break;
      case "b": case "B": setTool("box"); break;
      case "p": case "P": setTool("polygon"); break;
      case "s": case "S": if (isAssisted()) setTool("smart"); break;
      case "f": case "F": canvas.fit(); break;
      case "d": case "D": runDetect(); break;
      case "g": case "G": runSimilar(); break;
      case "a":
        { const a = anns.find((x) => x.uid === canvas.selected);
          if (a && a.status === "pending") { pushUndo(); await acceptAnn(a); markDirty(); cycleSelection(1); } }
        break;
      case "A": acceptAll(); break;
      case "X": rejectAll(); break;
      case "m": case "M":
        { const a = anns.find((x) => x.uid === canvas.selected);
          if (a && a.kind === "bbox") boxToMask([a]); }
        break;
      case "Tab": e.preventDefault(); cycleSelection(e.shiftKey ? -1 : 1); break;
      case "ArrowLeft": go(-1); break;
      case "ArrowRight": go(1); break;
      case "+": case "=": canvas.zoomBy(1.25); break;
      case "-": canvas.zoomBy(0.8); break;
      default:
        if (/^[1-9]$/.test(k)) {
          const c = classes[Number(k) - 1];
          if (c) setClassOfSelected(c.id);
        }
    }
  }
  function onKeyUp(e) {
    if (e.key === " ") { canvas.spaceDown = false; canvas._updateCursor(); }
  }
  const timerInt = setInterval(() => { $("#timer", root).textContent = `⏱ ${tracker.activeSeconds.toFixed(1)} s`; }, 250);
  const onUnload = () => {
    const out = tracker.stop(anns.filter((a) => a.status === "accepted").length);
    if (out) navigator.sendBeacon?.(`api/images/${out.imageId}/sessions`, new Blob([JSON.stringify(out.payload)], { type: "application/json" }));
  };
  window.addEventListener("keydown", onKey);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("beforeunload", onUnload);

  // ------------------------------------------------------------------ start
  renderClasses();
  renderMode();
  setTool("select");
  await loadImage(index);
  // Guided tour: automatically on the first visit, again from the help dialog ("editor-tour" event).
  const onTour = () => startTour(EDITOR_TOUR, root);
  window.addEventListener("editor-tour", onTour);
  if (!tourSeen()) setTimeout(onTour, 400);

  return async function cleanup() {
    destroyed = true;
    window.removeEventListener("editor-tour", onTour);
    window.removeEventListener("keydown", onKey);
    window.removeEventListener("keyup", onKeyUp);
    window.removeEventListener("beforeunload", onUnload);
    clearInterval(timerInt);
    await finishVisit();
    canvas.destroy();
  };
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const u = a[2] * a[3] + b[2] * b[3] - inter;
  return u > 0 ? inter / u : 0;
}

function loadHtmlImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("image failed to load"));
    img.src = src;
  });
}
