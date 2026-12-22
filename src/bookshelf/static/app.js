import { outlineEditor } from "./editor.js";
const OTHER = "other", NOT_A_BOOK = "not_a_book", POLL_MS = 1500, NOTICE_MS = 5000, LOCATE_MS = 10000, SCALE = 1000;
const view = document.getElementById("view"), notice = document.getElementById("notice"), queueStrip = document.getElementById("queue");
const pct = p => p == null ? "" : p > 0.99 ? ">99%" : p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`;
const LANES = { find: ["Outlining", "photo"], read: ["Reading", "book"], identify: ["Looking up", "book"] };
const HOME = "home", PLACE_CHOICES = 4, QUEUE_SHOWN = 4, MAP_ZOOM = 17;
let config, uploading, queueTimer, timer, noticeTimer, visit = 0, shown = [], outdated = false;
let version = new URL(import.meta.url).searchParams.get("v");

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node && key !== "list") node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.flat().filter(c => c != null));
  return node;
}
const fill = (node, ...children) => node.replaceChildren(...children.flat().filter(c => c != null));
const localTime = iso => new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
function svg(tag, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  return node;
}
function say(text) {
  notice.textContent = text;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { notice.textContent = ""; }, NOTICE_MS);
}
async function api(path, body) {
  const form = body instanceof FormData;
  const response = await fetch(`/api/${path}`, body === undefined ? { headers: { "X-Bookshelf-Version": version ?? "" } } : {
    method: "POST", body: form ? body : JSON.stringify(body),
    headers: { "X-Bookshelf": "1", ...(form ? {} : { "Content-Type": "application/json" }) } });
  const current = response.headers.get("X-Bookshelf-Version");
  version ??= current;
  if (current && current !== version) outdated = sessionStorage.getItem("reloadedFor") !== current && current;
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`);
  return data;
}
function reload() {
  sessionStorage.setItem("reloadedFor", outdated); // once per version, so a mismatch cannot loop
  location.reload();
}
const attempt = action => async event => {
  event?.preventDefault?.();
  try { await action(event); } catch (error) { say(error.message); }
};
const filePicker = (label, onchange, props = {}, className = "button") =>
  el("label", { className }, label, el("input", { type: "file", accept: "image/*", ...props, onchange: attempt(onchange) }));
const upload = file => { const form = new FormData(); form.append("file", file); return form; };

const whenText = t => t.precision === "unknown" ? "Time unknown"
  : t.precision === "exact" ? t.taken_at.slice(0, 16).replace("T", " ") : t.taken_at;
const whereText = l => l.place_name || (l.latitude == null ? "Place unknown" : `${l.latitude.toFixed(4)}, ${l.longitude.toFixed(4)}`);
const SOURCES = { file: "from photo", device: "from device", upload: "from upload" };
const sourceText = row => SOURCES[row.origin] ?? "by you";
const metresText = m => m < 1000 ? `${Math.round(m)}m` : `${+(m / 1000).toFixed(1)}km`;
const nearText = l => l.latitude == null ? "" : `${l.latitude.toFixed(4)}, ${l.longitude.toFixed(4)}${l.accuracy_m ? ` ~${metresText(l.accuracy_m)}` : ""}`;
const pointText = l => `${nearText(l)}, ${sourceText(l)}`;
const placeText = l => [l.place_name || "Not named", l.place_type !== "unknown" && !l.place_name.toLowerCase().includes(l.place_type) && l.place_type].filter(Boolean).join(" · ");
const mapLink = l => el("a", { target: "_blank", rel: "noreferrer",
  href: `https://www.openstreetmap.org/?mlat=${l.latitude}&mlon=${l.longitude}#map=${MAP_ZOOM}/${l.latitude}/${l.longitude}` }, "Show on map");
const currentPosition = () => new Promise(resolve => window.isSecureContext && navigator.geolocation
  ? navigator.geolocation.getCurrentPosition(p => resolve(p.coords), () => resolve(null), { enableHighAccuracy: true, timeout: LOCATE_MS })
  : resolve(null));
async function assumeHere(photoId) {
  const here = await currentPosition();
  if (here) await api(`photos/${photoId}/location`, { latitude: here.latitude, longitude: here.longitude, accuracy_m: here.accuracy, source: "device" });
}
const minutes = s => s < 60 ? "less than a minute left" : `about ${Math.round(s / 60)} min left`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
function jobText(job) {
  if (job.stage === "waiting") return job.ahead ? `Waiting for ${plural(job.ahead, "photo")} ahead` : "Starting";
  if (job.stage === "load") return "Starting the model";
  if (job.stage === "find") return "Outlining books";
  if (job.stage === "match") return "Comparing with other photos";
  return `${job.stage === "read" ? "Reading" : "Looking up"} book ${Math.min(job.done + 1, job.total)} of ${job.total}`;
}
function jobBar(job) {
  const bar = el("progress", { max: 1, "aria-label": jobText(job) });
  if (job.total) bar.value = job.done / job.total;
  return bar;
}
const jobPanel = job => el("section", { className: "working" },
  el("div", { className: "row" }, el("span", { className: "spinner", "aria-hidden": "true" }), el("strong", {}, `${jobText(job)}…`),
    job.seconds_left != null ? el("span", { className: "soft" }, minutes(job.seconds_left)) : null),
  jobBar(job));

// The strip at the top of every page: what is uploading, being outlined, read and looked up.
function lane({ stage, done, total, uncounted }) {
  const [label, unit] = LANES[stage], more = uncounted && stage !== "find" ? "+" : "";
  const all = stage === "find" ? total + uncounted : total;
  const text = all ? `${done} of ${all}${more} ${unit}s` : "waiting";
  return el("div", { className: `lane ${all && done === all && !more ? "done" : ""}` }, el("span", {}, label),
    el("progress", { max: all || 1, value: done, "aria-label": `${label}: ${text}` }), el("span", { className: "soft" }, text));
}
function queueItem(photo) {
  const share = photo.stage === "find" || !photo.total ? 0 : photo.done / photo.total;
  return el("a", { href: `#/photo/${photo.id}`, className: `queued ${photo.stage === "waiting" ? "" : "now"}`, "aria-label": `Photo ${photo.id}: ${jobText(photo)}` },
    el("img", { src: `/api/images/${photo.id}?thumb=true`, alt: "" }), el("progress", { max: 1, value: share, "aria-hidden": "true" }));
}
async function watchQueue() {
  clearTimeout(queueTimer);
  let queue;
  try { queue = await api("queue"); } catch { queueTimer = setTimeout(watchQueue, POLL_MS); return; }
  const parts = [];
  if (uploading) parts.push(el("div", { className: "row uploading" }, el("img", { src: uploading.preview, alt: "", onerror: e => e.target.remove() }),
    el("div", { className: "grow" }, el("strong", {}, `Uploading photo ${uploading.done + 1} of ${uploading.total}…`),
      el("progress", { max: uploading.total, value: uploading.done, "aria-label": "Upload progress" }), el("div", { className: "soft" }, "Keep this page open until it finishes."))));
  if (queue.active) parts.push(el("div", { className: "lanes" }, queue.lanes.filter(l => l.total || l.uncounted).map(lane)),
    el("div", { className: "row" }, queue.photos.slice(0, QUEUE_SHOWN).map(queueItem),
      queue.photos.length > QUEUE_SHOWN ? el("span", { className: "soft" }, `+${queue.photos.length - QUEUE_SHOWN} waiting`) : null, queue.seconds_left ? el("span", { className: "soft" }, minutes(queue.seconds_left)) : null),
    queue.second_looks ? el("p", { className: "soft" }, `A slower, better reader is checking unsure books in ${plural(queue.second_looks, "photo")}. New photos go first.`) : null);
  queueStrip.replaceChildren(...parts);
  if (queue.active || uploading) queueTimer = setTimeout(watchQueue, POLL_MS);
}

async function addPhotos(event) {
  const files = [...event.target.files], from = visit, failed = [], added = [];
  if (!files.length || uploading) { if (uploading) say("Still uploading the last photos"); return; }
  uploading = { total: files.length, done: 0 };
  for (const file of files) {
    uploading.preview = URL.createObjectURL(file);
    watchQueue();
    try {
      const photo = await api("photos", upload(file));
      added.push(photo.id);
      if (photo.duplicate) say(`${file.name} is already here`);
      if (photo.needs_location) await assumeHere(photo.id);
    } catch (error) { failed.push(`${file.name}: ${error.message}`); }
    URL.revokeObjectURL(uploading.preview);
    uploading.done += 1;
  }
  uploading = null;
  event.target.value = "";
  watchQueue();
  if (failed.length) say(`Not uploaded: ${failed.join("; ")}`);
  if (!added.length) return;
  // Someone who has moved on to another page meanwhile is left there.
  if (from === visit) location.hash = added.length === 1 ? `#/photo/${added[0]}` : `#/added/${added.join(",")}`;
  else if (!failed.length) say(`${plural(added.length, "photo")} added`);
}
const addButtons = primary => [
  filePicker(primary, addPhotos, { capture: "environment" }, "button primary"), filePicker("Choose photos", addPhotos, { multiple: true })];

const DIRECTIONS = { left: "further left", right: "further right", top: "higher up", bottom: "lower down" };
// Says what another photo would gain, not what to do: one may not be possible.
function advice(photos) {
  if (photos.some(p => p.job?.active && !p.books.length)) return "The next photo can be added now. Photos that overlap by about a third are joined, so a book cut off in one can be read from the other.";
  const [photo, side, count] = photos.flatMap(p => Object.entries(p.cut_sides).map(([side, n]) => [p, side, n])).sort((a, b) => b[2] - a[2])[0];
  if (!count) return "Every book here is seen whole. Closer photos make small or faint titles easier to read.";
  return `${plural(count, "book")} ${count === 1 ? "is" : "are"} cut off at the ${side}${photos.length > 1 ? ` of photo ${photo.id}` : ""}. A photo ${DIRECTIONS[side]}, overlapping this one by about a third, would show ${count === 1 ? "it" : "them"} whole.`;
}
function placeQuestion(photos, places) {
  const unplaced = photos.filter(p => !p.location.place_name);
  // Places nearby if any are known, or else the ones there are.
  const near = unplaced.flatMap(p => p.nearby_places).sort((a, b) => a.metres - b.metres).filter((p, i, all) => all.findIndex(q => q.name === p.name) === i);
  if (near.length) places = near;
  if (!unplaced.length || !places.length) return null;
  return el("div", { className: "row" }, el("span", {}, "Where is this?"), places.slice(0, PLACE_CHOICES).map(place => el("button", { onclick: attempt(async () => {
    for (const { id, location: l } of unplaced) await api(`photos/${id}/location`, { place_name: place.name, place_type: place.type,
      latitude: l.latitude, longitude: l.longitude, accuracy_m: l.accuracy_m, source: "user" });
    await render(); say(`Saved: ${place.name}`); }) }, place.name)));
}
function nextCard(photos, places) {
  const unsure = photos.flatMap(p => p.books.filter(b => b.answer == null && !(bookName(b).p >= config.sure)).map(b => [p.id, b.id]));
  const busy = photos.some(p => p.job?.active);
  return el("section", { className: "next" }, el("h2", {}, "Next"), el("p", {}, advice(photos)), el("div", { className: "row" }, addButtons("Take next photo"),
    !busy && unsure.length ? el("button", { onclick: () => { location.hash = `#/photo/${unsure[0].join("/")}`; } }, `Check ${plural(unsure.length, "unsure book")}`) : null),
    placeQuestion(photos, places));
}
function bookName(book, busy) {
  const better = book.answer ? null : book.better;  // what a person said about this book beats another photo of it
  const best = better?.work ?? book.works[0], clearer = better ? `clearer in photo ${better.photo_id}` : "";
  if (best && best.candidate !== OTHER) return { title: best.title, detail: [best.detail, clearer].filter(Boolean).join(" · "), p: best.p };
  const text = book.read?.title || book.read?.text;
  if (busy && !best) return { title: text || "Book found", detail: book.read ? "Not looked up yet" : "Not read yet", p: null };
  return { title: text ? `Unknown: “${text}”` : "Unknown book", detail: "", p: null };
}

function photoCard(p) {
  return el("a", { className: "card", href: `#/photo/${p.id}` },
    el("img", { src: `/api/images/${p.id}?thumb=true`, alt: `Photo ${p.id}`, loading: "lazy" }),
    el("div", {}, el("strong", {}, p.job?.active ? jobText(p.job) : p.job?.error ? "Stopped: open to retry" : plural(p.book_count, "book")),
      p.job?.active && p.job.stage !== "waiting" ? jobBar(p.job) : null,
      el("div", { className: "soft" }, p.job?.seconds_left != null ? minutes(p.job.seconds_left) : `${whenText(p.time)} · ${whereText(p.location)}`),
      p.overlaps.length ? el("div", { className: "soft" }, `Same shelf as ${overlapNames(p)}`) : null));
}
const overlapNames = p => p.overlaps.map(o => `photo ${o.photo_id}`).join(", ");
async function photosView() {
  const grid = el("div", { className: "grid" });
  const refresh = async () => {
    const photos = await api("photos");
    if (!grid.isConnected) return;
    grid.replaceChildren(...photos.length ? photos.map(photoCard) : [el("p", {}, "No photos yet. Add one of a shelf, a stack or a single book.")]);
    if (photos.some(p => p.job?.active)) poll(refresh);
  };
  fill(view, el("h1", {}, "Photos"), el("div", { className: "row" }, addButtons("Take photo")), grid);
  await refresh();
}
// Where several photos arrive together: what happened to each, and what to do next.
async function addedView(ids) {
  const grid = el("div", { className: "grid" }), next = el("div"), heading = el("h1"), places = await api("places");
  const refresh = async () => {
    const photos = await Promise.all(ids.map(id => api(`photos/${id}`)));
    if (!grid.isConnected) return;
    heading.textContent = `${plural(photos.length, "photo")} added`;
    next.replaceChildren(nextCard(photos, places));
    grid.replaceChildren(...photos.map(photoCard));
    if (photos.some(p => p.job?.active)) poll(refresh);
  };
  fill(view, heading, next, grid);
  await refresh();
}

async function booksView() {
  const list = (await api("books")).map(entry => ({ ...entry, n: bookName(entry.book) }));
  const items = el("ol", { className: "books" });
  const show = filter => items.replaceChildren(...list.filter(x => `${x.n.title} ${x.n.detail}`.toLowerCase().includes(filter.toLowerCase()))
    .map(({ photo_id, book, n, location: where, time, photos, copies }) => el("li", {}, el("button", { onclick: () => { location.hash = `#/photo/${photo_id}/${book.id}`; } },
      el("span", {}, n.title, copies > 1 ? el("strong", {}, ` · ${copies} copies`) : null,
        el("div", { className: "soft" }, [n.detail, whereText(where), whenText(time), photos > 1 && `in ${photos} photos`].filter(Boolean).join(" · "))),
      el("span", { className: "pct" }, pct(n.p))))));
  fill(view, el("h1", {}, plural(list.length, "book")),
    el("p", { className: "soft" }, "Magazines and other publications count as books. One seen in several overlapping photos is listed once. Extra copies are counted only at places marked as home."),
    el("input", { type: "search", placeholder: "Filter by title or author", "aria-label": "Filter books", oninput: e => show(e.target.value) }), items);
  show("");
}

function timeForm(photo) {
  const types = { exact: "datetime-local", day: "date", month: "month", year: "number", unknown: "hidden" };
  const precision = el("select", { "aria-label": "Time precision" }, Object.keys(types).map(k => el("option", { value: k }, k)));
  const value = el("input", { "aria-label": "Time taken" });
  const sync = () => { value.type = types[precision.value]; value.hidden = precision.value === "unknown"; };
  precision.value = photo.time.precision; sync();
  const shown = value.value = photo.time.precision === "exact" ? photo.time.taken_at.slice(0, 16) : photo.time.taken_at || "";
  precision.onchange = () => { value.value = ""; sync(); };
  return el("form", { className: "row", onsubmit: attempt(async () => {
    await api(`photos/${photo.id}/time`, { precision: precision.value, taken_at: precision.value === "unknown" ? ""
      : precision.value === photo.time.precision && value.value === shown ? photo.time.taken_at : value.value });
    await render(); }) }, precision, value, el("button", {}, "Save time"));
}
async function placeForm(photo) {
  const l = photo.location, places = await api("places");
  const name = el("input", { placeholder: "Place name", "aria-label": "Place name", list: "places", value: l.place_name });
  const type = el("select", { "aria-label": "Place type" }, ["unknown", "home", "street library", "bookshop", "public library"].map(t => el("option", { value: t }, t)));
  type.value = l.place_type;
  name.onchange = () => { type.value = places.find(p => p.name === name.value)?.type ?? type.value; };
  const number = (label, value) => el("input", { type: "number", step: "any", placeholder: label, "aria-label": label, value: value ?? "" });
  const lat = number("Latitude", l.latitude), lon = number("Longitude", l.longitude);
  const samePoint = () => lat.value === String(l.latitude ?? "") && lon.value === String(l.longitude ?? "");
  let accuracy = l.accuracy_m, source = "user";
  const here = !window.isSecureContext ? null : el("button", { type: "button", onclick: () => navigator.geolocation.getCurrentPosition(({ coords }) => { lat.value = coords.latitude; lon.value = coords.longitude; accuracy = coords.accuracy; source = "device"; },
      () => say("Location not available. You can leave it unknown."), { enableHighAccuracy: true }) }, "Use where I am now");
  lat.oninput = lon.oninput = () => { accuracy = samePoint() ? l.accuracy_m : null; source = "user"; };
  const clear = el("button", { type: "button", onclick: () => { name.value = lat.value = lon.value = ""; type.value = "unknown"; accuracy = null; source = "user"; } }, "Clear");
  const choices = found => found.map(p => el("button", { type: "button", onclick: () => { name.value = p.name; type.value = p.type; name.focus(); } },
    p.metres == null ? p.name : `${p.name} · ${metresText(p.metres)}`));
  const suggestions = el("div", { className: "row" }, photo.nearby_places.length ? el("span", { className: "soft" }, "Your places nearby:") : null, choices(photo.nearby_places));
  const fromMap = l.latitude == null ? null : el("div", { className: "row" }, el("button", { type: "button", onclick: attempt(async e => {
    const row = e.target.parentNode;
    row.replaceChildren("Asking the map…");
    try { const found = await api(`photos/${photo.id}/map-names`, {}); row.replaceChildren(el("span", { className: "soft" }, found.length ? "From the map:" : "The map has no names here."), ...choices(found)); }
    catch (error) { row.replaceChildren(el("span", { className: "warn" }, error.message)); }
  }) }, "Suggest names from the map"), el("span", { className: "soft" }, "Sends the saved coordinates to OpenStreetMap"));
  return el("div", {}, suggestions, fromMap, el("form", { className: "row", autocomplete: "off", onsubmit: attempt(async () => {
    await api(`photos/${photo.id}/location`, { place_name: name.value, place_type: type.value, accuracy_m: accuracy, source,
      latitude: lat.value === "" ? null : +lat.value, longitude: lon.value === "" ? null : +lon.value });
    await render(); }) }, name, el("datalist", { id: "places" }, places.map(p => el("option", { value: p.name }))), type, lat, lon, here, clear, el("button", {}, "Save place")));
}

// Every value a photo's time or place has had, newest first. Using an old one again adds an entry; nothing is removed.
function history(photo) {
  const list = (title, rows, path, describe, body) => {
    const lines = rows.map(describe), kept = rows.map((row, i) => [row, lines[i]]).filter(([, line], i) => !i || String(line) !== String(lines[i - 1])).reverse();
    return kept.length < 2 ? null : [el("h2", {}, title), el("ul", { className: "history" }, kept.map(([row, line], i) => el("li", {},
      el("div", {}, line.map(text => el("div", {}, text)), el("div", { className: "soft" }, `${row === rows[0] ? "Added with the photo" : "Changed"} ${localTime(row.created_at)}`)),
      i ? el("button", { type: "button", onclick: attempt(async () => { await api(`photos/${photo.id}/${path}`, body(row)); await render(); say("Changed back. The later entry is kept."); }) }, "Use this again")
        : el("span", { className: "soft" }, "Current"))))];
  };
  const times = list("Earlier times", photo.time_history, "time", t => [whenText(t), ...t.taken_at ? [sourceText(t)] : []],
    t => ({ precision: t.precision, taken_at: t.taken_at ?? "" }));
  const places = list("Earlier places", photo.location_history, "location",
    l => [placeText(l), l.latitude == null ? "No coordinates" : pointText(l)],
    ({ place_name, place_type, latitude, longitude, accuracy_m }) => ({ place_name, place_type, latitude, longitude, accuracy_m }));
  return times || places ? el("details", { className: "editor" }, el("summary", { className: "button" }, "Edit history"), times, places) : null;
}

const middleOf = quad => [0, 1].map(i => quad.reduce((sum, p) => sum + p[i], 0) / quad.length);
function shapeLikeNeighbour(books, x, y) {
  const distance = b => { const [mx, my] = middleOf(b.quad); return Math.hypot(mx - x, my - y); };
  const near = [...books].sort((a, b) => distance(a) - distance(b))[0]?.quad ?? [[0, 0], [60, 0], [60, 300], [0, 300]];
  const [mx, my] = middleOf(near);
  return near.map(([px, py]) => [px - mx + x, py - my + y].map(v => Math.min(SCALE, Math.max(0, v))));
}

async function photoView(id, bookId) {
  const [photo, book, places] = await Promise.all([api(`photos/${id}`), bookId ? api(`sightings/${bookId}`) : null, api("places")]);
  if (book && book.photo_id !== +id) throw new Error("That book is in another photo");
  const model = el("select", { "aria-label": "Model" }, config.models.map(m => el("option", { value: m.name, disabled: !m.available }, m.available ? m.name : `${m.name} (not installed)`)));
  model.value = config.default_model;
  const run = (stages, sighting_id) => attempt(async () => { await api(`photos/${id}/run`, { model: model.value, stages, sighting_id }); await render(); });
  const overlay = svg("svg", { viewBox: `0 0 ${SCALE} ${SCALE}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  const drawOutlines = (books, busy) => overlay.replaceChildren(...(book && !books.some(b => b.id === book.id) ? [...books, book] : books).map(b => {
    const sure = bookName(b, busy).p >= config.sure;
    const rect = svg("path", { d: (b.shape ?? [b.quad]).map(ring => `M${ring.map(p => p.join(",")).join("L")}Z`).join(""), "fill-rule": "evenodd", class: `${sure ? "sure" : "unsure"} ${b.id === +bookId ? "on" : ""}` });
    rect.addEventListener("click", () => { location.hash = `#/photo/${id}/${b.id}`; });
    return rect;
  }));
  const frame = el("div", { className: "photo" }, el("img", { src: `/api/images/${id}`, alt: `Photo ${id}` }), overlay);
  const side = el("div", { className: "chosen" });
  const edit = (quad, save) => {
    const others = photo.books.map(b => b.quad).filter(q => q !== quad);
    side.replaceChildren(outlineEditor({ el, svg, photo, quad, others, oncancel: render, onconfirm: q => attempt(() => save(q))() }));
    side.scrollIntoView({ block: "start" });
  };
  const readAgain = async sighting_id => { await api(`photos/${id}/run`, { model: model.value, stages: ["read", "identify"], sighting_id }); };
  // Outline something not found: a missed book, or whatever is in front of the one being looked at.
  const addMissed = behind => {
    say(behind ? "Tap the middle of what is in front" : "Tap roughly where the missing book is");
    frame.classList.add("drawing"); frame.scrollIntoView({ block: "nearest" });
    overlay.addEventListener("click", e => {
      e.stopPropagation(); frame.classList.remove("drawing");
      const r = overlay.getBoundingClientRect();
      const at = [(e.clientX - r.left) / r.width * SCALE, (e.clientY - r.top) / r.height * SCALE];
      edit(shapeLikeNeighbour(photo.books, ...at), async quad => {
        const added = await api(`photos/${id}/sightings`, { quad });
        if (behind) await api(`sightings/${behind}/covered`, { sighting_id: added.id, covers: true });
        await readAgain(added.id);
        if (!behind) { location.hash = `#/photo/${id}/${added.id}`; return; }
        await readAgain(behind); await render(); say("Cut out. Reading what still shows.");
      });
    }, { capture: true, once: true });
  };
  const job = photo.job, busy = !!job?.active;
  const editor = el("details", { className: "editor" }, el("summary", { className: "button" }, "Edit time and place"),
    el("h2", {}, "Time taken"), timeForm(photo), el("h2", {}, "Place"), await placeForm(photo),
    el("p", { className: "soft" }, "A rough name is fine, such as “Berlin bookshop”. The coordinates tell places with the same name apart."));
  const status = el("div"), next = el("div"), count = el("h2"), list = el("ol", { className: "books" }), cut = el("details"), background = el("details"), objects = el("details");
  const entries = (books, busy) => books.map(b => { const n = bookName(b, busy);
      return el("li", {}, el("button", { "aria-current": String(b.id === +bookId), onclick: () => { location.hash = `#/photo/${id}/${b.id}`; } },
        el("span", {}, b.is_book < 0.5 && b.is_book != null ? b.thing ? `${b.thing[0].toUpperCase()}${b.thing.slice(1)}` : `${b.answer === NOT_A_BOOK ? "Not" : "Probably not"} a book: ${n.title}` : n.title,
          el("div", { className: "soft" }, [n.detail, b.answer && "answered by you"].filter(Boolean).join(" · "))),
        el("span", { className: "pct" }, pct(n.p)))); });
  // Shops stock several of a title. Only at home does each copy matter.
  const onePerTitle = books => {
    if (photo.location.place_type === HOME) return books;
    const titles = new Set();
    return books.filter(b => {
      const work = b.better?.work ?? b.works[0], sure = work?.p >= config.sure && work.candidate !== OTHER;
      const repeat = sure && titles.has(work.candidate) && b.id !== +bookId;
      if (sure) titles.add(work.candidate);
      return !repeat;
    });
  };
  const showNext = latest => next.replaceChildren(...book ? [] : [nextCard([latest], places), ...overlapPanel(latest)]);
  const leftOut = (part, books, summary, why, busy) => {
    part.hidden = !books.length;
    part.replaceChildren(el("summary", {}, summary), el("p", { className: "soft" }, `${why}, so left out. Correct one to include it.`),
      el("ol", { className: "books" }, entries(books, busy)));
  };
  const showBooks = ({ books, things, partial, background: blurred }, busy) => {
    count.textContent = `${plural(books.length, "book")} in this photo`;
    list.replaceChildren(...entries(onePerTitle(books), busy));
    leftOut(cut, partial, `${plural(partial.length, "piece")} cut off by the photo's edge`, "Usually books on another shelf", busy);
    leftOut(background, blurred, `${blurred.length} in the background`, "Not what this photo is of", busy);
    leftOut(objects, things, `${plural(things.length, "thing")} that ${things.length === 1 ? "isn’t a book" : "aren’t books"}`, "Signs, posters and the like", busy);
    if (!frame.classList.contains("drawing")) drawOutlines(books, busy);
  };
  // While a job runs, update only the progress and results, so nothing being typed, drawn or chosen is lost.
  const follow = async () => {
    const latest = await api(`photos/${id}`), running = latest.job?.active;
    if (!status.isConnected) return;
    if (running) { status.replaceChildren(jobPanel(latest.job)); showBooks(latest, true); if (!isEditing()) showNext(latest); poll(follow); }
    else if (isEditing()) status.replaceChildren(el("section", { className: "working" }, el("p", {}, "Finished. "), el("button", { className: "primary", onclick: render }, "Show results")));
    else { await render(); say(latest.job?.error ? "Processing stopped" : `Finished: ${plural(latest.books.length, "book")} found. Tap any book to check or correct it.`); }
  };
  fill(view, el("h1", {}, `Photo ${id}`),
    job?.error ? el("p", { className: "warn" }, `Processing stopped: ${job.error}. Press “Outline and read again” to retry.`) : null,
    el("div", { className: "split" },
      el("div", { className: "stick" }, frame, status),
      el("div", {}, side, next, count, list, objects, cut, background,
        el("div", { className: "row" }, el("button", { onclick: () => addMissed() }, "Add a missed book"), model,
          el("button", { disabled: busy, onclick: run(["find", "read", "identify"]), title: "Outlines and reads every book again. Your corrections are kept." }, "Outline and read again")),
        el("dl", { className: "facts" },
          el("dt", {}, "Taken"), el("dd", {}, whenText(photo.time), photo.time.taken_at ? el("div", { className: "soft" }, sourceText(photo.time)) : null),
          el("dt", {}, "Place"), el("dd", {}, photo.location.place_name ? placeText(photo.location) : photo.location.latitude == null ? "Unknown" : "Not named yet",
            photo.location.place_name ? el("div", { className: "soft" }, "named by you") : null,
            photo.location.latitude == null ? null : el("div", { className: "soft" }, pointText(photo.location), el("div", {}, mapLink(photo.location))))),
        editor, history(photo))));
  if (book) {
    const at = photo.books.findIndex(b => b.id === book.id), go = step => { const next = photo.books[at + step]; return el("button", { disabled: !next, onclick: () => { location.hash = `#/photo/${id}/${next.id}`; } }, step < 0 ? "Previous book" : "Next book"); };
    const adjust = () => edit(photo.books[at]?.quad ?? book.quad, async quad => {
      await api(`sightings/${book.id}/outline`, { quad });
      await readAgain(book.id); await render(); say("Outline confirmed. Reading it again.");
    });
    side.replaceChildren(el("div", { className: "row" }, go(-1), go(1)), bookPanel(book, { busy: busy || book.job?.active, adjust, addInFront: () => addMissed(book.id), again: attempt(async () => { await readAgain(book.id); await render(); }) }));
  }
  showBooks(photo, busy);
  showNext(photo);
  if (!busy && book?.job?.active) {
    const followBook = async () => {
      const latest = await api(`sightings/${book.id}`);
      if (!side.isConnected) return;
      if (latest.job?.active || isEditing()) poll(followBook); else { await render(); if (latest.job?.error) say(`Reading stopped: ${latest.job.error}`); }
    };
    poll(followBook);
  }
  if (busy) { status.replaceChildren(jobPanel(job)); poll(follow); }
}

function overlapPanel(photo) {
  return photo.overlaps.map(({ photo_id, books }) => el("section", { className: "overlap" },
    el("a", { href: `#/photo/${photo_id}` }, el("img", { src: `/api/images/${photo_id}?thumb=true`, alt: `Photo ${photo_id}` })),
    el("div", {}, el("strong", {}, `Same shelf as photo ${photo_id}`), el("div", { className: "soft" }, `${plural(books, "book")} in both, counted once.`),
      el("button", { onclick: attempt(async () => { await api(`photos/${photo.id}/different-shelf`, { photo_id }); await render(); say("Kept as separate shelves"); }) }, "Not the same shelf"))));
}

const TRAIL = {
  outline: () => "outlined it", text: v => `read “${v.text || "nothing"}”${v.design ? ` (${v.design})` : ""}`,
  isbn: v => `gave ISBN ${v.isbn}`, is_book: v => v.is_book === "yes" ? "called it a publication" : "called it not a publication", answer_cleared: () => "cleared the answer", covered_by: () => "said what is in front of it" };
function trailItem(e) {
  const person = e.source.startsWith("user:");
  const what = TRAIL[e.type]?.(e.value) ?? `${e.polarity > 0 ? "support" : "reject"}${person ? "" : "s"} ${e.label ? `“${e.label}”` : "none of these"}${e.type === "edition" ? " (edition)" : ""}`;
  const facts = [`#${e.id}`, e.based_on && `based on #${e.based_on}`, e.method, e.raw_score != null && `raw score ${e.raw_score}`,
    e.duration_s != null && `${e.duration_s}s`, e.crop_hash && `crop ${e.crop_hash.slice(0, 8)}`, localTime(e.created_at)];
  return el("li", {}, `${person ? "You" : e.model ?? e.source} ${what}`, el("div", { className: "soft" }, facts.filter(Boolean).join(" · ")));
}
const THINGS = ["poster", "photo", "sign", "bookend", "something else"];
function bookPanel(book, { busy, adjust, again, addInFront }) {
  const vote = body => attempt(async () => { await api(`sightings/${book.id}/verdict`, { suggestion_visible: book.works.length > 1, ...body }); await render(); });
  // A filled dot is always the person's answer, and a percentage always how sure the app is. Buttons are only for actions.
  const answered = (id, body) => attempt(async () => {
    try { await api(`sightings/${book.id}/${id}`, body); say(id === "clear" ? "Answer cleared" : "Answer saved"); }
    finally { await render(); view.querySelector(".answers input:checked")?.focus({ preventScroll: true }); }
  });
  const option = (value, label, detail, sure, body) => { const p = book.answer === NOT_A_BOOK ? null : sure; return el("label", { className: "answer" },
    el("input", { type: "radio", name: "answer", checked: book.answer === value, onchange: answered("verdict", { suggestion_visible: book.works.length > 1, ...body }) }),
    el("span", { className: "grow" }, label, detail ? el("div", { className: "soft" }, detail) : null,
      p == null ? null : el("meter", { min: 0, max: 1, value: p, "aria-hidden": "true" })), el("span", { className: "pct" }, pct(p))); };
  const titles = book.works.filter(c => c.candidate !== OTHER), other = book.works.find(c => c.candidate === OTHER);
  const answers = el("fieldset", { className: "answers" }, el("legend", {}, "What is this?"),
    el("p", { className: "soft" }, book.answer ? "The filled dot is your answer. " : "You haven’t answered yet. ", book.answer === NOT_A_BOOK ? "" : `Percentages are how sure the app is${book.answer ? ", counting your answer" : ""}. They are not yet checked against real accuracy.`),
    titles.map(c => option(c.candidate, c.title, c.detail, c.p, { kind: "work", work_id: +c.candidate })),
    option(OTHER, titles.length ? "A book or magazine, but none of these or I can’t tell" : "A book or magazine, but I can’t tell which", "", titles.length ? other?.p : null, { kind: "work", cannot_tell: true }),
    option(NOT_A_BOOK, "Not a book or magazine", "", null, { kind: "is_book", is_book: "no" }),
    book.answer === NOT_A_BOOK ? el("div", { className: "kinds", role: "radiogroup", "aria-label": "What is it, then?" }, THINGS.map(thing => el("label", {},
      el("input", { type: "radio", name: "thing", checked: book.thing === thing, onchange: answered("verdict", { kind: "is_book", is_book: "no", thing }) }), thing[0].toUpperCase() + thing.slice(1)))) : null,
    book.answer ? el("button", { type: "button", onclick: answered("clear", {}) }, "Clear my answer") : null);
  const cover = other => el("label", { className: "answer" }, el("input", { type: "checkbox", checked: book.covers.includes(other.id), disabled: busy, onchange: attempt(async e => {
    await api(`sightings/${book.id}/covered`, { sighting_id: other.id, covers: e.target.checked });
    await again(); }) }), el("img", { src: `/api/sightings/${other.id}/crop`, alt: "", loading: "lazy" }), el("span", { className: "grow" }, other.thing ?? bookName(other).title));
  const inFront = el("details", { className: "live", open: book.covers.length > 0 }, el("summary", {}, book.covers.length ? "Partly hidden" : "Is something in front of it?"),
    el("p", { className: "soft" }, "Outline the whole book as if nothing hid it, then tick what is in front. That part is cut out."),
    book.touching.map(cover), el("button", { type: "button", disabled: busy, onclick: addInFront }, "Outline something else in front"));
  const results = el("div");
  const title = el("input", { placeholder: "Title", "aria-label": "Title", required: true, value: book.read?.title ?? "" });
  const author = el("input", { placeholder: "Author", "aria-label": "Author", value: book.read?.author ?? "" });
  const issue = el("input", { placeholder: "Issue, for a magazine", "aria-label": "Issue, for a magazine", value: book.read?.issue ?? "" });
  const search = attempt(async () => {
    results.replaceChildren("Searching…");
    const own = el("button", { onclick: vote({ kind: "work", title: title.value, authors: author.value, issue: issue.value }) }, "Use what I typed");
    try {
      const found = await api(`search?${new URLSearchParams({ title: title.value, author: author.value })}`);
      results.replaceChildren(...found.map(d => { const authors = (d.author_name ?? []).join(", ");
        return el("div", { className: "candidate row" }, el("span", {}, d.title, el("div", { className: "soft" }, [authors, d.first_publish_year].filter(Boolean).join(" · "))),
          el("button", { onclick: vote({ kind: "work", work_key: d.key, title: d.title, authors }) }, "This one")); }), own);
    } catch (error) { results.replaceChildren(el("p", { className: "warn" }, error.message), own); }
  });
  const isbn = el("input", { placeholder: "ISBN", "aria-label": "ISBN", inputMode: "numeric", required: true });
  const scanned = async result => { await render(); say(result.message); };
  return el("section", {}, el("h1", {}, bookName(book).title),
    book.also_in.length ? el("p", { className: "soft" }, `Also in ${book.also_in.map(p => `photo ${p}`).join(", ")}. `,
      book.better ? el("a", { href: `#/photo/${book.better.photo_id}/${book.better.sighting_id}` }, `See it in photo ${book.better.photo_id}, where it is clearer`) : null) : null,
    el("img", { className: "crop", src: `/api/sightings/${book.id}/crop?${[...book.quad.flat(), ...book.covers]}`, alt: "Crop of this book" }),
    book.read ? el("p", { className: "soft" }, `Reads: ${book.read.text || "nothing legible"}`) : null,
    book.job?.active ? el("div", { className: "row" }, el("span", { className: "spinner", "aria-hidden": "true" }), jobText(book.job)) : null,
    book.errors.length ? el("p", { className: "warn" }, `Last problem: ${book.errors.at(-1).error}`) : null,
    answers,
    book.editions.filter(e => e.candidate !== OTHER).map(e => el("p", {}, `Edition: ${e.title}, ${e.detail} (${pct(e.p)})`)),
    el("details", {}, el("summary", {}, "It’s another title: search for it"), el("form", { className: "row", onsubmit: search }, title, author, issue, el("button", {}, "Search")), results),
    el("details", {}, el("summary", {}, "Add ISBN or barcode"),
      el("form", { className: "row", onsubmit: attempt(async () => scanned(await api(`sightings/${book.id}/isbn`, { isbn: isbn.value }))) }, isbn, el("button", {}, "Save ISBN")),
      filePicker("Photograph barcode", async e => scanned(await api(`sightings/${book.id}/barcode`, upload(e.target.files[0]))), { capture: "environment" })),
    el("div", { className: "row" }, el("button", { onclick: adjust }, "Adjust outline"), el("button", { disabled: busy, onclick: again }, "Read again")), inFront,
    el("details", {}, el("summary", {}, `Why? ${book.trail.length} pieces of evidence`), el("ol", { className: "trail" }, book.trail.map(trailItem)),
      el("h2", {}, "How the belief changed"), el("ol", { className: "trail" }, book.history.map(h =>
        el("li", {}, h.candidates.map(c => `${c.candidate === OTHER ? "None of these" : c.title} ${pct(c.p)}`).join(", "))))));
}

const isEditing = () => !!(document.activeElement?.matches("input:not([type=radio], [type=checkbox]), select") || uploading || document.querySelector(".drawing, .zoom, details[open]:not(.live)"));
function poll(update) {
  clearTimeout(timer);
  const mine = visit;
  timer = setTimeout(async () => {
    if (mine !== visit) return;
    try {
      await update();
      if (outdated && mine === visit && !isEditing()) reload();
    }
    catch { if (mine === visit) { say("Can’t connect. Trying again…"); poll(update); } }
  }, POLL_MS);
}
async function render() {
  const mine = ++visit, scroll = window.scrollY;
  clearTimeout(timer);
  const [page, id, bookId] = location.hash.replace(/^#\//, "").split("/");
  try {
    config ??= await api("config");
    if (mine !== visit) return;
    if (page === "photo") await photoView(id, bookId); else if (page === "books") await booksView();
    else if (page === "added") await addedView(id.split(",")); else await photosView();
    watchQueue();
    const samePage = shown[0] === page && shown[1] === id, newBook = bookId && shown[2] !== bookId;
    shown = [page, id, bookId];
    window.scrollTo(0, samePage ? scroll : 0);
    if (newBook) document.querySelector(".chosen")?.scrollIntoView({ block: "nearest" });
    if (outdated && mine === visit) reload();
  } catch (error) {
    // The app was updated while this page was open: load the new page instead of showing an error.
    if (outdated) { reload(); return; }
    fill(view, el("p", { className: "warn" }, error.message), el("button", { onclick: render }, "Try again")); }
}
window.addEventListener("hashchange", render);
render();
