// Guided tour: a spotlight on the real controls with a short explanation per step.
// Shown once automatically (remembered in localStorage) and on demand from the help dialog.

const SEEN_KEY = "tourSeen:editor:v1";

export const EDITOR_TOUR = [
  { sel: "#canvas-wrap", title: "1 · The AI draws first",
    text: "Dashed boxes are AI suggestions with their confidence. Solid boxes are verified by you. Nothing counts until you accept it." },
  { sel: "#anns", title: "2 · You decide",
    text: "Review the suggestions: <kbd>Tab</kbd> next, <kbd>A</kbd> accept, <kbd>Del</kbd> reject. Drag a corner to fix a box, or click a class to relabel it." },
  { sel: "#classes", title: "3 · Your own classes",
    text: "Any names, any image domain. Adding a class re-labels the image. Keys <kbd>1</kbd>–<kbd>9</kbd> set the class of the selected box." },
  { sel: "#ai-panel", title: "4 · More AI help",
    text: "<b>Auto-label</b> (<kbd>D</kbd>) runs the detectors. <b>Find similar</b> (<kbd>G</kbd>) learns from one box you accepted, for things a name can't describe. <kbd>S</kbd> outlines an object with one click (SAM)." },
  { sel: "#learn", title: "5 · It learns from you",
    text: "<kbd>Ctrl</kbd>+<kbd>Enter</kbd> marks an image done. Done images teach Find similar right away, and from 8 of them you can fine-tune your own model on the project page." },
];

export function tourSeen() {
  return localStorage.getItem(SEEN_KEY) === "1";
}

export function startTour(steps, root = document) {
  let i = 0;
  const overlay = document.createElement("div");
  overlay.className = "tour";
  overlay.innerHTML = `<div class="tour-spot"></div>
    <div class="tour-card" role="dialog" aria-live="polite">
      <div class="tour-title"></div><div class="tour-text"></div>
      <div class="row tour-nav"><span class="muted tour-count"></span><span class="spacer"></span>
        <button class="btn ghost small" data-t="skip">Skip</button>
        <button class="btn small" data-t="back">Back</button>
        <button class="btn primary small" data-t="next">Next</button></div>
    </div>`;
  document.body.appendChild(overlay);
  const spot = overlay.querySelector(".tour-spot");
  const card = overlay.querySelector(".tour-card");

  function place() {
    const s = steps[i];
    const el = root.querySelector(s.sel);
    overlay.querySelector(".tour-title").textContent = s.title;
    overlay.querySelector(".tour-text").innerHTML = s.text;
    overlay.querySelector(".tour-count").textContent = `${i + 1} / ${steps.length}`;
    overlay.querySelector('[data-t="back"]').disabled = i === 0;
    overlay.querySelector('[data-t="next"]').textContent = i === steps.length - 1 ? "Start labelling" : "Next";
    const r = el ? el.getBoundingClientRect() : { left: innerWidth / 2, top: innerHeight / 2, width: 0, height: 0 };
    const pad = 6;
    Object.assign(spot.style, { left: `${r.left - pad}px`, top: `${r.top - pad}px`,
      width: `${r.width + 2 * pad}px`, height: `${r.height + 2 * pad}px` });
    // Card next to the target: right of it if there is room, else left, else below.
    const cw = 320, ch = card.offsetHeight || 160, m = 14;
    let x = r.left + r.width + m, y = Math.max(m, Math.min(r.top, innerHeight - ch - m));
    if (x + cw > innerWidth - m) x = r.left - cw - m;
    if (x < m) { x = Math.max(m, Math.min(r.left, innerWidth - cw - m)); y = Math.min(r.top + r.height + m, innerHeight - ch - m); }
    Object.assign(card.style, { left: `${x}px`, top: `${y}px`, width: `${cw}px` });
  }

  function close() {
    localStorage.setItem(SEEN_KEY, "1");
    window.removeEventListener("keydown", onKey, true);
    window.removeEventListener("resize", place);
    overlay.remove();
  }
  function go(d) {
    if (i + d >= steps.length) return close();
    i = Math.max(0, i + d);
    place();
  }
  // Capture phase: while the tour is open, keys drive the tour and never reach the editor.
  function onKey(e) {
    e.stopImmediatePropagation();
    e.preventDefault();
    if (e.key === "Escape") close();
    else if (e.key === "ArrowRight" || e.key === "Enter") go(1);
    else if (e.key === "ArrowLeft") go(-1);
  }
  overlay.addEventListener("click", (e) => {
    const t = e.target.closest("[data-t]")?.dataset.t;
    if (t === "skip") close();
    else if (t === "back") go(-1);
    else if (t === "next") go(1);
  });
  window.addEventListener("keydown", onKey, true);
  window.addEventListener("resize", place);
  place();
  requestAnimationFrame(place); // card height is known after the first layout
}
