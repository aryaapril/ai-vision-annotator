// Thin fetch wrapper around the REST API.

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function request(method, url, body, { raw = false } = {}) {
  const opts = { method, headers: {} };
  if (body instanceof FormData) {
    opts.body = body;
  } else if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(url, opts);
  } catch (e) {
    throw new ApiError(0, "Server not reachable");
  }
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const j = await res.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch { /* not json */ }
    throw new ApiError(res.status, msg);
  }
  if (raw) return res;
  if (res.status === 204) return null;
  return res.json();
}

const get = (u) => request("GET", u);
const post = (u, b) => request("POST", u, b ?? {});
const put = (u, b) => request("PUT", u, b);
const patch = (u, b) => request("PATCH", u, b);
const del = (u) => request("DELETE", u);

export const api = {
  aiStatus: () => get("api/ai/status"),

  listProjects: () => get("api/projects"),
  createProject: (body) => post("api/projects", body),
  getProject: (id) => get(`api/projects/${id}`),
  deleteProject: (id) => del(`api/projects/${id}`),

  addClass: (pid, name, color) => post(`api/projects/${pid}/classes`, { name, color }),
  updateClass: (pid, cid, name, color) => patch(`api/projects/${pid}/classes/${cid}`, { name, color }),
  deleteClass: (pid, cid) => del(`api/projects/${pid}/classes/${cid}`),

  listImages: (pid, order = "upload") => get(`api/projects/${pid}/images?order=${order}`),
  startRank: (pid) => post(`api/projects/${pid}/rank`, { engine: "auto" }),
  rankStatus: (pid) => get(`api/projects/${pid}/rank`),
  getOrder: (pid) => localStorage.getItem(`order:${pid}`) || "upload",
  setOrder: (pid, order) => localStorage.setItem(`order:${pid}`, order),
  uploadImages: (pid, files) => {
    const fd = new FormData();
    for (const f of files) fd.append("files", f, f.name);
    return post(`api/projects/${pid}/images`, fd);
  },
  setImageStatus: (iid, status) => patch(`api/images/${iid}`, { status }),
  deleteImage: (iid) => del(`api/images/${iid}`),
  // "?r=2": responses from before the ETag fix were cached for 24 h under the bare URL, and SQLite reuses
  // the ids of deleted images, so those entries could show another project's picture. A new URL never
  // matches them; the server now makes the browser revalidate every image (ETag = unique file name).
  imageUrl: (iid) => `api/images/${iid}/file?r=2`,
  thumbUrl: (iid) => `api/images/${iid}/thumb?r=2`,

  getAnnotations: (iid) => get(`api/images/${iid}/annotations`),
  putAnnotations: (iid, annotations) => put(`api/images/${iid}/annotations`, { annotations }),
  logSession: (iid, s) => post(`api/images/${iid}/sessions`, s),

  detect: (iid, body) => post(`api/images/${iid}/ai/detect`, body),
  similar: (iid, body) => post(`api/images/${iid}/ai/similar`, body),
  datasetHealth: (pid) => get(`api/projects/${pid}/health`),
  startModelCheck: (pid, engine) => post(`api/projects/${pid}/model-check`, { engine }),
  modelCheck: (pid) => get(`api/projects/${pid}/model-check`),
  segment: (iid, body) => post(`api/images/${iid}/ai/segment`, body),
  boxesToMasks: (iid, boxes) => post(`api/images/${iid}/ai/boxes-to-masks`, { boxes }),
  precompute: (iid) => post(`api/images/${iid}/ai/precompute`),

  stats: (pid) => get(`api/projects/${pid}/stats`),
  sessionsCsvUrl: (pid) => `api/projects/${pid}/sessions.csv`,
  exportUrl: (pid, format, includePending, onlyDone) =>
    `api/projects/${pid}/export?format=${format}&include_pending=${includePending}&only_done=${onlyDone}`,

  listFinetune: (pid) => get(`api/projects/${pid}/finetune`),
  startFinetune: (pid, body) => post(`api/projects/${pid}/finetune`, body),
  activateFinetune: (pid, rid) => post(`api/projects/${pid}/finetune/${rid}/activate`),
  deactivateFinetune: (pid) => del(`api/projects/${pid}/finetune/active`),
};
