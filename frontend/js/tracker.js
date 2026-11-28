// Interaction tracker: measures annotation effort per image visit.
//
// "Active time" only advances while the tab is visible AND the user interacted
// within the last IDLE_MS, so coffee breaks do not inflate the numbers. The
// counters are posted to /api/images/{id}/sessions when the user leaves the
// image, and feed the manual-vs-assisted effort study.

const IDLE_MS = 30_000;
const TICK_MS = 250;

export class Tracker {
  constructor() {
    this.session = null;
    this._timer = null;
    this._onVis = () => { this._last = performance.now(); };
    document.addEventListener("visibilitychange", this._onVis);
  }

  start(imageId, mode) {
    this.session = {
      imageId,
      mode,
      started_at: new Date().toISOString(),
      active_ms: 0,
      clicks: 0,
      keystrokes: 0,
      created: 0,
      edited: 0,
      deleted: 0,
      ai_suggested: 0,
      ai_accepted: 0,
      ai_rejected: 0,
    };
    this._last = performance.now();
    this._prev = performance.now();
    clearInterval(this._timer);
    this._timer = setInterval(() => this._tick(), TICK_MS);
  }

  _tick() {
    const now = performance.now();
    const s = this.session;
    if (s && !document.hidden && now - this._last < IDLE_MS) s.active_ms += now - this._prev;
    this._prev = now;
  }

  activity() { this._last = performance.now(); }
  click() { if (this.session) { this.session.clicks++; this.activity(); } }
  key() { if (this.session) { this.session.keystrokes++; this.activity(); } }
  count(field, n = 1) { if (this.session && n) this.session[field] += n; }

  get activeSeconds() { return this.session ? this.session.active_ms / 1000 : 0; }

  /** Finish the visit; returns the payload or null when nothing happened. */
  stop(finalObjects) {
    clearInterval(this._timer);
    this._tick();
    const s = this.session;
    this.session = null;
    if (!s) return null;
    const didWork = s.created + s.edited + s.deleted + s.ai_accepted + s.ai_rejected > 0;
    if (!didWork && s.active_ms < 2000) return null;
    return {
      imageId: s.imageId,
      payload: {
        mode: s.mode,
        started_at: s.started_at,
        ended_at: new Date().toISOString(),
        active_seconds: Math.round(s.active_ms) / 1000,
        clicks: s.clicks,
        keystrokes: s.keystrokes,
        created: s.created,
        edited: s.edited,
        deleted: s.deleted,
        ai_suggested: s.ai_suggested,
        ai_accepted: s.ai_accepted,
        ai_rejected: s.ai_rejected,
        final_objects: finalObjects,
        annotator: localStorage.getItem("annotator") || "",
      },
    };
  }
}
