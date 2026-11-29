// Annotation canvas: rendering + pointer interaction for all drawing tools.
//
// Coordinates: annotations are stored in *image pixels*. The view transform maps
// image -> screen as  screen = image * scale + offset.  All hit-testing happens
// in image space with tolerances converted from screen pixels.

const HANDLE_PX = 7;          // half-size of resize handles on screen
const VERTEX_PX = 6;          // vertex hit radius on screen
const MIN_BOX_PX = 3;         // minimum box size in image px
const DRAG_THRESHOLD_PX = 4;  // movement before a click becomes a drag

export const TOOLS = ["select", "box", "polygon", "smart"];

const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
const HANDLE_CURSOR = { nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize", n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize" };

function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

// Black or white text, whichever has the higher WCAG contrast on the given background colour.
function textOn(hex) {
  const n = parseInt(hex.slice(1), 16);
  const lin = (c) => { c /= 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
  const L = 0.2126 * lin((n >> 16) & 255) + 0.7152 * lin((n >> 8) & 255) + 0.0722 * lin(n & 255);
  return (L + 0.05) / 0.05 >= 1.05 / (L + 0.05) ? "#0b0d12" : "#ffffff";
}

function pointInRing(x, y, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function distToSegment(px, py, [ax, ay], [bx, by]) {
  const dx = bx - ax, dy = by - ay;
  const len2 = dx * dx + dy * dy;
  let t = len2 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

export function polygonBBox(rings) {
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
  for (const r of rings) for (const [x, y] of r) {
    if (x < x1) x1 = x; if (y < y1) y1 = y; if (x > x2) x2 = x; if (y > y2) y2 = y;
  }
  return [x1, y1, x2 - x1, y2 - y1];
}

export class AnnotCanvas {
  /**
   * @param {HTMLElement} wrap container element
   * @param {object} cb callbacks: beforeChange(), changed(kind, ann, info), select(uid),
   *                    smartPrompt({points, labels, box}), cursor(x, y), view(scale), hint(text)
   */
  constructor(wrap, cb) {
    this.wrap = wrap;
    this.cb = cb;
    this.canvas = document.createElement("canvas");
    wrap.appendChild(this.canvas);
    this.ctx = this.canvas.getContext("2d");

    this.image = null;
    this.anns = [];
    this.classes = new Map(); // id -> {name, color}
    this.threshold = 0;
    this.selected = null;
    this.hover = null;
    this.tool = "select";
    this.view = { scale: 1, ox: 0, oy: 0 };
    this.spaceDown = false;
    this.drag = null;
    this.draft = null;   // polygon being drawn: [[x,y], ...]
    this.boxDraft = null; // {x1,y1,x2,y2}
    this.smart = this._emptySmart();
    this.mouse = { x: 0, y: 0, ix: 0, iy: 0, inside: false };
    this._dirty = true;

    new ResizeObserver(() => this._resize()).observe(wrap);
    this._bind();
    const loop = () => {
      if (this._dirty) { this._dirty = false; this._render(); }
      this._raf = requestAnimationFrame(loop);
    };
    loop();
  }

  destroy() {
    cancelAnimationFrame(this._raf);
    this._unbind?.();
    this.canvas.remove();
  }

  // ---------------------------------------------------------------- public API
  setImage(img) { this.image = img; this.fit(); }
  setAnnotations(anns) { this.anns = anns; this.selected = null; this.hover = null; this.redraw(); }
  setClasses(list) { this.classes = new Map(list.map((c) => [c.id, c])); this.redraw(); }
  setThreshold(t) { this.threshold = t; this.redraw(); }
  redraw() { this._dirty = true; }

  setTool(tool) {
    if (!TOOLS.includes(tool)) return;
    this.cancel();
    this.tool = tool;
    this._updateCursor();
    this._hint();
    this.redraw();
  }

  isVisible(a) {
    return !(a.status === "pending" && (a.score ?? 1) < this.threshold);
  }
  visibleAnns() { return this.anns.filter((a) => this.isVisible(a)); }

  select(uid) {
    this.selected = uid;
    this.cb.select?.(uid);
    this.redraw();
  }

  /** Centre the given annotation if it is outside the viewport. */
  reveal(uid) {
    const a = this.anns.find((x) => x.uid === uid);
    if (!a) return;
    const [x, y, w, h] = a.bbox;
    const { scale, ox, oy } = this.view;
    const sx1 = x * scale + ox, sy1 = y * scale + oy, sx2 = (x + w) * scale + ox, sy2 = (y + h) * scale + oy;
    if (sx1 < 0 || sy1 < 0 || sx2 > this.cw || sy2 > this.ch) {
      this.view.ox = this.cw / 2 - (x + w / 2) * scale;
      this.view.oy = this.ch / 2 - (y + h / 2) * scale;
      this.redraw();
    }
  }

  fit() {
    if (!this.image) return;
    const pad = 24;
    const s = Math.min((this.cw - pad * 2) / this.image.width, (this.ch - pad * 2) / this.image.height);
    this.view.scale = Math.max(0.02, s);
    this.view.ox = (this.cw - this.image.width * this.view.scale) / 2;
    this.view.oy = (this.ch - this.image.height * this.view.scale) / 2;
    this.cb.view?.(this.view.scale);
    this.redraw();
  }

  zoomBy(factor, sx = this.cw / 2, sy = this.ch / 2) {
    const s = Math.min(40, Math.max(0.02, this.view.scale * factor));
    const f = s / this.view.scale;
    this.view.ox = sx - (sx - this.view.ox) * f;
    this.view.oy = sy - (sy - this.view.oy) * f;
    this.view.scale = s;
    this.cb.view?.(s);
    this.redraw();
  }

  /** Esc: cancel whatever is in progress; returns true if something was cancelled. */
  cancel() {
    let did = false;
    if (this.draft) { this.draft = null; did = true; }
    if (this.boxDraft) { this.boxDraft = null; did = true; }
    if (this.smart.points.length || this.smart.box || this.smart.preview) { this.smart = this._emptySmart(); did = true; }
    this.drag = null;
    this.redraw();
    this._hint();
    return did;
  }

  get drawing() {
    return !!(this.draft || this.boxDraft || this.smart.points.length || this.smart.box);
  }

  removeLastPoint() {
    if (this.draft && this.draft.length) {
      this.draft.pop();
      if (!this.draft.length) this.draft = null;
      this.redraw();
      return true;
    }
    if (this.smart.points.length) {
      this.smart.points.pop();
      this.smart.labels.pop();
      this._smartRequest();
      return true;
    }
    return false;
  }

  /** Enter: close polygon or accept smart preview. Returns true if handled. */
  commit() {
    if (this.tool === "polygon" && this.draft && this.draft.length >= 3) {
      const ring = this.draft;
      this.draft = null;
      this.cb.create({ kind: "polygon", polygon: [ring], bbox: polygonBBox([ring]), source: "manual" });
      this._hint();
      return true;
    }
    if (this.tool === "smart" && this.smart.preview && this.smart.preview.length) {
      const rings = this.smart.preview;
      const score = this.smart.score;
      this.smart = this._emptySmart();
      this.cb.create({ kind: "polygon", polygon: rings, bbox: polygonBBox(rings), source: "segmenter", aiScore: score });
      this._hint();
      return true;
    }
    return false;
  }

  setSmartPreview(rings, score) {
    this.smart.preview = rings;
    this.smart.score = score;
    this.smart.busy = false;
    this.redraw();
    this._hint();
  }
  setSmartBusy(b) { this.smart.busy = b; this.redraw(); }

  // ---------------------------------------------------------------- geometry
  toImg(sx, sy) { return [(sx - this.view.ox) / this.view.scale, (sy - this.view.oy) / this.view.scale]; }
  toScr(ix, iy) { return [ix * this.view.scale + this.view.ox, iy * this.view.scale + this.view.oy]; }
  clampImg(x, y) {
    if (!this.image) return [x, y];
    return [Math.max(0, Math.min(this.image.width, x)), Math.max(0, Math.min(this.image.height, y))];
  }

  _emptySmart() { return { points: [], labels: [], box: null, preview: null, score: null, busy: false }; }

  _annAt(ix, iy) {
    const tol = VERTEX_PX / this.view.scale;
    const hits = [];
    for (const a of this.visibleAnns()) {
      const [x, y, w, h] = a.bbox;
      if (ix < x - tol || iy < y - tol || ix > x + w + tol || iy > y + h + tol) continue;
      let inside;
      if (a.kind === "polygon") {
        inside = a.polygon.some((r) => pointInRing(ix, iy, r));
      } else {
        inside = true;
      }
      if (inside) hits.push(a);
    }
    if (!hits.length) return null;
    // Prefer the current selection, then the smallest object (nested objects stay clickable).
    const sel = hits.find((a) => a.uid === this.selected);
    if (sel) return sel;
    hits.sort((p, q) => p.bbox[2] * p.bbox[3] - q.bbox[2] * q.bbox[3]);
    return hits[0];
  }

  _handleAt(sx, sy, a) {
    if (!a) return null;
    if (a.kind === "bbox") {
      const [x, y, w, h] = a.bbox;
      const pts = this._boxHandlePts(x, y, w, h);
      for (const name of HANDLES) {
        const [hx, hy] = this.toScr(...pts[name]);
        if (Math.abs(sx - hx) <= HANDLE_PX && Math.abs(sy - hy) <= HANDLE_PX) return { type: "box", name };
      }
    } else {
      for (let r = 0; r < a.polygon.length; r++) {
        for (let i = 0; i < a.polygon[r].length; i++) {
          const [vx, vy] = this.toScr(...a.polygon[r][i]);
          if (Math.hypot(sx - vx, sy - vy) <= VERTEX_PX) return { type: "vertex", r, i };
        }
      }
    }
    return null;
  }

  _boxHandlePts(x, y, w, h) {
    return {
      nw: [x, y], n: [x + w / 2, y], ne: [x + w, y], e: [x + w, y + h / 2],
      se: [x + w, y + h], s: [x + w / 2, y + h], sw: [x, y + h], w: [x, y + h / 2],
    };
  }

  // ---------------------------------------------------------------- events
  _bind() {
    const c = this.canvas;
    const on = (el, ev, fn, opts) => { el.addEventListener(ev, fn, opts); return () => el.removeEventListener(ev, fn, opts); };
    const offs = [
      on(c, "pointerdown", (e) => this._down(e)),
      on(window, "pointermove", (e) => this._move(e)),
      on(window, "pointerup", (e) => this._up(e)),
      on(c, "dblclick", (e) => this._dbl(e)),
      on(c, "wheel", (e) => this._wheel(e), { passive: false }),
      on(c, "contextmenu", (e) => e.preventDefault()),
      on(c, "pointerleave", () => { this.mouse.inside = false; this.redraw(); }),
      on(c, "pointerenter", () => { this.mouse.inside = true; }),
    ];
    this._unbind = () => offs.forEach((f) => f());
  }

  _evPos(e) {
    const r = this.canvas.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    const [ix, iy] = this.toImg(sx, sy);
    return { sx, sy, ix, iy };
  }

  _down(e) {
    if (!this.image) return;
    this.canvas.setPointerCapture?.(e.pointerId);
    const p = this._evPos(e);
    this.cb.activity?.(e);

    // Pan: middle button, space+drag
    if (e.button === 1 || (e.button === 0 && this.spaceDown)) {
      this.drag = { type: "pan", sx: p.sx, sy: p.sy, ox: this.view.ox, oy: this.view.oy };
      this.canvas.style.cursor = "grabbing";
      e.preventDefault();
      return;
    }

    if (this.tool === "smart") {
      // left = positive, right / alt = negative; drag = box prompt
      const negative = e.button === 2 || e.altKey;
      this.drag = { type: "smart", sx: p.sx, sy: p.sy, ix: p.ix, iy: p.iy, negative, moved: false };
      return;
    }

    if (e.button !== 0) return;

    if (this.tool === "box") {
      const [x, y] = this.clampImg(p.ix, p.iy);
      this.boxDraft = { x1: x, y1: y, x2: x, y2: y };
      this.drag = { type: "draw-box" };
      return;
    }

    if (this.tool === "polygon") {
      const [x, y] = this.clampImg(p.ix, p.iy);
      if (!this.draft) {
        this.draft = [[x, y]];
      } else {
        const [fx, fy] = this.toScr(...this.draft[0]);
        if (this.draft.length >= 3 && Math.hypot(p.sx - fx, p.sy - fy) <= VERTEX_PX * 1.5) {
          this.commit();
          return;
        }
        this.draft.push([x, y]);
      }
      this._hint();
      this.redraw();
      return;
    }

    // select tool
    const selAnn = this.anns.find((a) => a.uid === this.selected);
    const handle = selAnn && this.isVisible(selAnn) ? this._handleAt(p.sx, p.sy, selAnn) : null;
    if (handle) {
      if (handle.type === "vertex" && e.altKey) {
        const ring = selAnn.polygon[handle.r];
        if (ring.length > 3) {
          this.cb.beforeChange();
          ring.splice(handle.i, 1);
          selAnn.bbox = polygonBBox(selAnn.polygon);
          this.cb.changed("edit", selAnn);
          this.redraw();
        }
        return;
      }
      this.drag = { type: handle.type === "box" ? "resize" : "vertex", handle, ann: selAnn, start: p, snap: false };
      return;
    }
    const hit = this._annAt(p.ix, p.iy);
    if (hit) {
      if (hit.uid !== this.selected) this.select(hit.uid);
      this.drag = { type: "move", ann: hit, start: p, last: p, snap: false };
      return;
    }
    if (this.selected != null) this.select(null);
    this.drag = { type: "pan", sx: p.sx, sy: p.sy, ox: this.view.ox, oy: this.view.oy };
  }

  _move(e) {
    if (!this.image) return;
    const p = this._evPos(e);
    this.mouse = { ...p, inside: this.mouse.inside };
    this.cb.cursor?.(p.ix, p.iy);
    const d = this.drag;

    if (!d) {
      if (this.tool === "select" && this.mouse.inside) {
        const hit = this._annAt(p.ix, p.iy);
        const uid = hit ? hit.uid : null;
        if (uid !== this.hover) { this.hover = uid; this.redraw(); }
        this._updateCursor(p);
      }
      if (this.draft || this.tool === "smart") this.redraw();
      return;
    }

    if (d.type === "pan") {
      this.view.ox = d.ox + (p.sx - d.sx);
      this.view.oy = d.oy + (p.sy - d.sy);
      this.redraw();
      return;
    }
    if (d.type === "smart") {
      if (Math.hypot(p.sx - d.sx, p.sy - d.sy) > DRAG_THRESHOLD_PX && !d.negative) d.moved = true;
      if (d.moved) {
        const [x1, y1] = this.clampImg(d.ix, d.iy), [x2, y2] = this.clampImg(p.ix, p.iy);
        this.boxDraft = { x1, y1, x2, y2 };
        this.redraw();
      }
      return;
    }
    if (d.type === "draw-box") {
      const [x, y] = this.clampImg(p.ix, p.iy);
      this.boxDraft.x2 = x;
      this.boxDraft.y2 = y;
      this.redraw();
      return;
    }

    // Edits of an existing annotation: snapshot for undo once the drag really starts.
    if (!d.snap) {
      if (Math.hypot(p.sx - d.start.sx, p.sy - d.start.sy) < DRAG_THRESHOLD_PX) return;
      this.cb.beforeChange();
      d.snap = true;
      d.origBox = [...d.ann.bbox];
      d.origPoly = d.ann.polygon.map((r) => r.map((pt) => [...pt]));
    }
    const a = d.ann;
    if (d.type === "move") {
      let dx = p.ix - d.start.ix, dy = p.iy - d.start.iy;
      const [x, y, w, h] = d.origBox;
      dx = Math.max(-x, Math.min(this.image.width - (x + w), dx));
      dy = Math.max(-y, Math.min(this.image.height - (y + h), dy));
      a.bbox = [x + dx, y + dy, w, h];
      if (a.kind === "polygon") a.polygon = d.origPoly.map((r) => r.map(([px, py]) => [px + dx, py + dy]));
    } else if (d.type === "resize") {
      let [x, y, w, h] = d.origBox;
      let x1 = x, y1 = y, x2 = x + w, y2 = y + h;
      const [ix, iy] = this.clampImg(p.ix, p.iy);
      const n = d.handle.name;
      if (n.includes("w")) x1 = ix;
      if (n.includes("e")) x2 = ix;
      if (n.includes("n")) y1 = iy;
      if (n.includes("s")) y2 = iy;
      a.bbox = [Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1)];
    } else if (d.type === "vertex") {
      const [ix, iy] = this.clampImg(p.ix, p.iy);
      a.polygon[d.handle.r][d.handle.i] = [ix, iy];
      a.bbox = polygonBBox(a.polygon);
    }
    this.redraw();
  }

  _up(e) {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    const p = this._evPos(e);

    if (d.type === "pan") { this._updateCursor(p); return; }

    if (d.type === "draw-box") {
      const b = this.boxDraft;
      this.boxDraft = null;
      const x = Math.min(b.x1, b.x2), y = Math.min(b.y1, b.y2);
      const w = Math.abs(b.x2 - b.x1), h = Math.abs(b.y2 - b.y1);
      if (w >= MIN_BOX_PX && h >= MIN_BOX_PX) this.cb.create({ kind: "bbox", bbox: [x, y, w, h], polygon: [], source: "manual" });
      this.redraw();
      return;
    }

    if (d.type === "smart") {
      if (d.moved && this.boxDraft) {
        const b = this.boxDraft;
        this.boxDraft = null;
        const box = [Math.min(b.x1, b.x2), Math.min(b.y1, b.y2), Math.max(b.x1, b.x2), Math.max(b.y1, b.y2)];
        if (box[2] - box[0] >= MIN_BOX_PX && box[3] - box[1] >= MIN_BOX_PX) this.smart.box = box;
      } else {
        const [x, y] = this.clampImg(p.ix, p.iy);
        this.smart.points.push([x, y]);
        this.smart.labels.push(d.negative ? 0 : 1);
      }
      this._smartRequest();
      return;
    }

    if (d.snap) {
      const a = d.ann;
      if (a.bbox[2] < MIN_BOX_PX || a.bbox[3] < MIN_BOX_PX) {
        a.bbox = d.origBox;
        a.polygon = d.origPoly;
      }
      this.cb.changed("edit", a);
    }
    this.redraw();
  }

  _dbl(e) {
    if (this.tool === "polygon" && this.draft) {
      // the dblclick's second pointerdown already added a duplicate point
      if (this.draft.length > 3) this.draft.pop();
      this.commit();
      return;
    }
    if (this.tool !== "select") return;
    const a = this.anns.find((x) => x.uid === this.selected);
    if (!a || a.kind !== "polygon") return;
    const p = this._evPos(e);
    const tol = VERTEX_PX * 1.5 / this.view.scale;
    for (const ring of a.polygon) {
      for (let i = 0; i < ring.length; i++) {
        const j = (i + 1) % ring.length;
        if (distToSegment(p.ix, p.iy, ring[i], ring[j]) <= tol) {
          this.cb.beforeChange();
          ring.splice(j, 0, [p.ix, p.iy]);
          this.cb.changed("edit", a);
          this.redraw();
          return;
        }
      }
    }
  }

  _wheel(e) {
    e.preventDefault();
    const p = this._evPos(e);
    const factor = Math.pow(1.0015, -e.deltaY * (e.deltaMode === 1 ? 30 : 1));
    this.zoomBy(factor, p.sx, p.sy);
  }

  _smartRequest() {
    if (!this.smart.points.length && !this.smart.box) {
      this.smart.preview = null;
      this.redraw();
      this._hint();
      return;
    }
    this.smart.busy = true;
    this.redraw();
    this._hint();
    this.cb.smartPrompt({ points: this.smart.points, labels: this.smart.labels, box: this.smart.box });
  }

  _updateCursor(p) {
    const c = this.canvas;
    if (this.spaceDown) { c.style.cursor = "grab"; return; }
    if (this.tool === "box" || this.tool === "polygon" || this.tool === "smart") { c.style.cursor = "crosshair"; return; }
    if (p) {
      const sel = this.anns.find((a) => a.uid === this.selected);
      const h = sel && this.isVisible(sel) ? this._handleAt(p.sx, p.sy, sel) : null;
      if (h) { c.style.cursor = h.type === "box" ? HANDLE_CURSOR[h.name] : "pointer"; return; }
      if (this.hover != null) { c.style.cursor = "move"; return; }
    }
    c.style.cursor = "default";
  }

  _hint() {
    const H = {
      select: "Click an object to select · drag to move · drag handles to resize · drag empty space to pan",
      box: "Drag to draw a box",
      polygon: this.draft
        ? `${this.draft.length} points · click first point / Enter / double-click to close · Backspace removes last point · Esc cancels`
        : "Click to place polygon points",
      smart: this.smart.preview
        ? "Enter accepts the mask · add clicks to refine (right-click excludes) · Esc clears"
        : this.smart.busy ? "Segmenting…" : "Click an object (right-click = exclude) or drag a box around it",
    };
    this.cb.hint?.(H[this.tool]);
  }

  // ---------------------------------------------------------------- rendering
  _resize() {
    const r = this.wrap.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const first = !this.cw;
    this.cw = r.width;
    this.ch = r.height;
    this.canvas.width = Math.round(r.width * dpr);
    this.canvas.height = Math.round(r.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (first && this.image) this.fit();
    this.redraw();
  }

  _render() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.cw, this.ch);
    if (!this.image) return;
    const { scale, ox, oy } = this.view;

    ctx.save();
    ctx.imageSmoothingEnabled = scale < 2;
    ctx.drawImage(this.image, ox, oy, this.image.width * scale, this.image.height * scale);
    ctx.restore();

    const vis = this.visibleAnns();
    this._labels = []; // label tags placed so far in this frame (avoid stacking them on top of each other)
    // non-selected first, selected on top
    for (const a of vis) if (a.uid !== this.selected) this._drawAnn(a, false);
    const sel = vis.find((a) => a.uid === this.selected);
    if (sel) this._drawAnn(sel, true);

    this._drawDrafts();
  }

  _color(a) {
    const c = this.classes.get(a.class_id);
    return c ? c.color : "#9aa3b5";
  }

  _path(a) {
    const ctx = this.ctx;
    ctx.beginPath();
    if (a.kind === "polygon") {
      for (const ring of a.polygon) {
        ring.forEach(([x, y], i) => {
          const [sx, sy] = this.toScr(x, y);
          i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy);
        });
        ctx.closePath();
      }
    } else {
      const [x, y, w, h] = a.bbox;
      const [sx, sy] = this.toScr(x, y);
      ctx.rect(sx, sy, w * this.view.scale, h * this.view.scale);
    }
  }

  // Label tag position for a box at screen (sx, sy) with screen height bh: above the box, else inside its top,
  // else below it, else shifted right of the label it collides with. Two suggestions on the same object
  // (e.g. from two models) then stay readable instead of hiding each other.
  _placeLabel(sx, sy, bh, tw) {
    const H = 16;
    const hit = (x, y) => this._labels.some((r) => x < r.x + r.w && x + tw > r.x && y < r.y + H && y + H > r.y);
    const cands = [sy - H, sy + 1, sy + bh - H - 1, sy + bh + 1].filter((y) => y >= 0 && y + H <= this.ch);
    let pos = null;
    for (const y of cands.length ? cands : [Math.max(0, sy)]) if (!hit(sx, y)) { pos = [sx, y]; break; }
    if (!pos) {
      const y = cands[0] ?? Math.max(0, sy);
      let x = sx;
      for (let i = 0; i < 6 && hit(x, y); i++) {
        const r = this._labels.find((q) => x < q.x + q.w && x + tw > q.x && y < q.y + H && y + H > q.y);
        x = r.x + r.w + 2;
      }
      pos = [x, y];
    }
    this._labels.push({ x: pos[0], y: pos[1], w: tw });
    return pos;
  }

  _drawAnn(a, selected) {
    const ctx = this.ctx;
    const color = this._color(a);
    const pending = a.status === "pending";
    const hovered = a.uid === this.hover;
    ctx.save();
    this._path(a);
    ctx.fillStyle = hexA(color, selected ? 0.3 : hovered ? 0.25 : a.kind === "polygon" ? 0.18 : 0.06);
    ctx.fill("evenodd");
    ctx.lineWidth = selected ? 2.5 : 1.75;
    ctx.strokeStyle = color;
    if (pending) ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // label tag
    const [x, y] = a.bbox;
    const [sx, sy] = this.toScr(x, y);
    const cls = this.classes.get(a.class_id);
    let text = cls ? cls.name : a.label || "unlabelled";
    if (pending && a.score != null) text += ` ${(a.score * 100).toFixed(0)}%`;
    ctx.font = "600 11px system-ui, sans-serif";
    // Readable with any class colour: suggestions = light text on a dark tag with a colour swatch;
    // accepted = tag in the class colour with black or white text, whichever contrasts more.
    const sw = pending ? 8 : 0; // swatch width
    const tw = ctx.measureText(text).width + 8 + sw;
    const [tx, ty] = this._placeLabel(sx, sy, a.bbox[3] * this.view.scale, tw);
    ctx.fillStyle = pending ? "rgba(15,18,24,.88)" : color;
    ctx.fillRect(tx, ty, tw, 16);
    if (pending) {
      ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.strokeRect(tx + 0.5, ty + 0.5, tw - 1, 15);
      ctx.fillStyle = color; ctx.fillRect(tx + 3, ty + 4, 6, 8);
    }
    ctx.fillStyle = pending ? "#f2f4f8" : textOn(color);
    ctx.fillText(text, tx + 4 + sw, ty + 12);

    if (selected && this.tool === "select") {
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = "#0b0d12";
      ctx.lineWidth = 1;
      if (a.kind === "bbox") {
        const [bx, by, bw, bh] = a.bbox;
        const pts = this._boxHandlePts(bx, by, bw, bh);
        for (const n of HANDLES) {
          const [hx, hy] = this.toScr(...pts[n]);
          ctx.fillRect(hx - 4, hy - 4, 8, 8);
          ctx.strokeRect(hx - 4, hy - 4, 8, 8);
        }
      } else {
        for (const ring of a.polygon) for (const pt of ring) {
          const [vx, vy] = this.toScr(...pt);
          ctx.beginPath();
          ctx.arc(vx, vy, 3.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
    }
    ctx.restore();
  }

  _drawDrafts() {
    const ctx = this.ctx;
    ctx.save();
    if (this.boxDraft) {
      const b = this.boxDraft;
      const [x1, y1] = this.toScr(Math.min(b.x1, b.x2), Math.min(b.y1, b.y2));
      const [x2, y2] = this.toScr(Math.max(b.x1, b.x2), Math.max(b.y1, b.y2));
      ctx.strokeStyle = this.tool === "smart" ? "#42d4f4" : "#fff";
      ctx.setLineDash([5, 3]);
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.setLineDash([]);
    }
    if (this.draft) {
      ctx.strokeStyle = "#fff";
      ctx.fillStyle = "rgba(255,255,255,.1)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      this.draft.forEach((pt, i) => { const [sx, sy] = this.toScr(...pt); i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy); });
      if (this.mouse.inside) ctx.lineTo(this.mouse.sx, this.mouse.sy);
      ctx.stroke();
      ctx.fill();
      this.draft.forEach((pt, i) => {
        const [sx, sy] = this.toScr(...pt);
        ctx.beginPath();
        ctx.arc(sx, sy, i === 0 ? 5 : 3, 0, Math.PI * 2);
        ctx.fillStyle = i === 0 ? "#33c481" : "#fff";
        ctx.fill();
      });
    }
    if (this.tool === "smart") {
      const s = this.smart;
      if (s.preview) {
        ctx.beginPath();
        for (const ring of s.preview) {
          ring.forEach(([x, y], i) => { const [sx, sy] = this.toScr(x, y); i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy); });
          ctx.closePath();
        }
        ctx.fillStyle = "rgba(66,212,244,.28)";
        ctx.fill("evenodd");
        ctx.strokeStyle = "#42d4f4";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      if (s.box) {
        const [x1, y1] = this.toScr(s.box[0], s.box[1]);
        const [x2, y2] = this.toScr(s.box[2], s.box[3]);
        ctx.strokeStyle = "#42d4f4";
        ctx.setLineDash([5, 3]);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.setLineDash([]);
      }
      s.points.forEach(([x, y], i) => {
        const [sx, sy] = this.toScr(x, y);
        ctx.beginPath();
        ctx.arc(sx, sy, 6, 0, Math.PI * 2);
        ctx.fillStyle = s.labels[i] ? "#33c481" : "#f2555a";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#fff";
        ctx.stroke();
      });
      if (s.busy && this.mouse.inside) {
        ctx.fillStyle = "#42d4f4";
        ctx.font = "12px system-ui";
        ctx.fillText("segmenting…", this.mouse.sx + 12, this.mouse.sy - 10);
      }
    }
    ctx.restore();
  }
}
