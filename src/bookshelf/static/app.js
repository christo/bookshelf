import { outlineEditor } from "./editor.js";
const OTHER = "other", SURE = 0.8, POLL_MS = 1500, NOTICE_MS = 5000, LOCATE_MS = 10000, SCALE = 1000;
const view = document.getElementById("view"), notice = document.getElementById("notice");
const pct = p => p == null ? "" : p > 0.99 ? ">99%" : p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`;
const STEPS = { find: "Outline books", read: "Read them", identify: "Look them up" };
let config, timer, noticeTimer, visit = 0, shown = [], outdated = false;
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
const SOURCES = { file: "saved in the photo file when it was taken", device: "from this device’s location",
  upload: "assumed from when you uploaded it" };
const sourceText = row => SOURCES[row.source] ?? "entered by you";
const nearText = l => l.latitude == null ? "" : `${l.latitude.toFixed(4)}, ${l.longitude.toFixed(4)}${l.accuracy_m ? `, within about ${Math.round(l.accuracy_m)} m` : ""}`;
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
  return `${job.stage === "read" ? "Reading" : "Looking up"} book ${Math.min(job.done + 1, job.total)} of ${job.total}`;
}
function jobBar(job) {
  const bar = el("progress", { max: 1, "aria-label": jobText(job) });
  if (job.total) bar.value = job.done / job.total;
  return bar;
}
function jobPanel(job) {
  const at = job.stages.indexOf(job.stage);
  return el("section", { className: "working" },
    el("div", { className: "row" }, el("span", { className: "spinner", "aria-hidden": "true" }), el("strong", {}, `${jobText(job)}…`),
      el("span", { className: "soft" }, job.seconds_left != null ? minutes(job.seconds_left) : "Usually a minute or two for one shelf, longer if crowded")),
    jobBar(job),
    el("ol", { className: "steps" }, job.stages.map((s, i) => el("li", { className: i < at ? "done" : i === at ? "now" : "" }, `${i < at ? "✓ " : ""}${STEPS[s]}`))),
    el("p", {}, "Nothing to do yet. You can leave this page or close your phone, as long as the laptop stays awake."),
    el("p", { className: "soft" }, "Books appear below as they are read. If you like, add the time and place while you wait."));
}
function bookName(book, busy) {
  const best = book.works[0];
  if (best && best.candidate !== OTHER) return { title: best.title, detail: best.detail, p: best.p };
  const text = book.read?.title || book.read?.text;
  if (busy && !best) return { title: text || "Book found", detail: book.read ? "Not looked up yet" : "Not read yet", p: null };
  return { title: text ? `Unknown: “${text}”` : "Unknown book", detail: "", p: null };
}

async function photosView() {
  const status = el("div"), grid = el("div", { className: "grid" });
  let uploading = false;
  const add = async event => {
    const files = [...event.target.files];
    if (!files.length) return;
    uploading = true;
    poll(refresh);
    const failed = [];
    let last;
    for (const [i, file] of files.entries()) {
      status.replaceChildren(el("section", { className: "working uploading" },
        el("div", { className: "row" }, el("span", { className: "spinner", "aria-hidden": "true" }), el("strong", {}, `Uploading photo ${i + 1} of ${files.length}…`)),
        el("progress", { max: files.length, value: i, "aria-label": "Upload progress" }), el("p", {}, "Keep this page open until the upload finishes.")));
      try { last = await api("photos", upload(file)); if (last.needs_location) await assumeHere(last.id); if (last.duplicate) say(`${file.name} is already here`); }
      catch (error) { failed.push(`${file.name}: ${error.message}`); }
    }
    uploading = false;
    event.target.value = "";
    if (failed.length) say(`Not uploaded: ${failed.join("; ")}`);
    if (files.length === 1 && last && view.contains(grid)) location.hash = `#/photo/${last.id}`;
    else await refresh();
  };
  const refresh = async () => {
    const photos = await api("photos"), active = photos.filter(p => p.job?.active);
    if (!grid.isConnected) return;
    grid.replaceChildren(...photos.length ? photos.map(p => el("a", { className: "card", href: `#/photo/${p.id}` },
      el("img", { src: `/api/images/${p.id}?thumb=true`, alt: `Photo ${p.id}`, loading: "lazy" }),
      el("div", {}, el("strong", {}, p.job?.active ? jobText(p.job) : p.job?.error ? "Stopped: open to retry" : plural(p.book_count, "book")),
        p.job?.active && p.job.stage !== "waiting" ? jobBar(p.job) : null,
        el("div", { className: "soft" }, p.job?.seconds_left != null ? minutes(p.job.seconds_left) : `${whenText(p.time)} · ${whereText(p.location)}`))))
      : [el("p", {}, "No photos yet. Add one of a shelf, a stack or a single book.")]);
    if (!uploading) status.replaceChildren(...active.length ? [el("section", { className: "working" },
      el("div", { className: "row" }, el("span", { className: "spinner", "aria-hidden": "true" }), el("strong", {}, `Working through ${plural(active.length, "photo")}, one at a time`)),
      el("p", {}, "Nothing to do yet. You can add more photos, open one to see its progress, or come back later."))] : []);
    if (active.length || uploading) poll(refresh);
  };
  fill(view, el("h1", {}, "Photos"),
    el("div", { className: "row" }, filePicker("Add photos", add, { multiple: true }, "button primary"),
      filePicker("Take photo", add, { capture: "environment" })),
    config.lookup ? el("p", { className: "soft" }, `Photos stay on the laptop. Text read from spines is sent to Open Library${config.google ? " and Google Books" : ""} to look up titles.`) : null,
    status, grid);
  await refresh();
}

async function booksView() {
  const photos = await Promise.all((await api("photos")).map(p => api(`photos/${p.id}`)));
  const list = photos.flatMap(p => p.books.filter(b => b.is_book == null || b.is_book >= 0.5).map(b => ({ p, b, n: bookName(b) })));
  const items = el("ol", { className: "books" });
  const show = filter => items.replaceChildren(...list.filter(x => `${x.n.title} ${x.n.detail}`.toLowerCase().includes(filter.toLowerCase()))
    .map(({ p, b, n }) => el("li", {}, el("button", { onclick: () => { location.hash = `#/photo/${p.id}/${b.id}`; } },
      el("span", {}, n.title, el("div", { className: "soft" }, [n.detail, whereText(p.location), whenText(p.time)].filter(Boolean).join(" · "))),
      el("span", { className: "pct" }, pct(n.p))))));
  fill(view, el("h1", {}, `${list.length} books seen`),
    el("p", { className: "soft" }, "One entry per spine per photo. The same book in two photos is listed twice until photo matching is built."),
    el("input", { type: "search", placeholder: "Filter by title or author", "aria-label": "Filter books", oninput: e => show(e.target.value) }), items);
  show("");
}

function timeForm(photo) {
  const types = { exact: "datetime-local", day: "date", month: "month", year: "number", unknown: "hidden" };
  const precision = el("select", { "aria-label": "Time precision" }, Object.keys(types).map(k => el("option", { value: k }, k)));
  const value = el("input", { "aria-label": "Time taken" });
  const sync = () => { value.type = types[precision.value]; value.hidden = precision.value === "unknown"; };
  precision.value = photo.time.precision; sync();
  value.value = photo.time.precision === "exact" ? photo.time.taken_at.slice(0, 16) : photo.time.taken_at || "";
  precision.onchange = () => { value.value = ""; sync(); };
  return el("form", { className: "row", onsubmit: attempt(async () => {
    await api(`photos/${photo.id}/time`, { precision: precision.value, taken_at: precision.value === "unknown" ? "" : value.value });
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
  let accuracy = l.accuracy_m, source = "user";
  const here = !window.isSecureContext ? null : el("button", { type: "button", onclick: () => navigator.geolocation.getCurrentPosition(({ coords }) => { lat.value = coords.latitude; lon.value = coords.longitude; accuracy = coords.accuracy; source = "device"; },
      () => say("Location not available. You can leave it unknown."), { enableHighAccuracy: true }) }, "Use where I am now");
  lat.oninput = lon.oninput = () => { accuracy = null; source = "user"; };
  const clear = el("button", { type: "button", onclick: () => { name.value = lat.value = lon.value = ""; type.value = "unknown"; accuracy = null; source = "user"; } }, "Clear");
  return el("form", { className: "row", autocomplete: "off", onsubmit: attempt(async () => {
    await api(`photos/${photo.id}/location`, { place_name: name.value, place_type: type.value, accuracy_m: accuracy, source,
      latitude: lat.value === "" ? null : +lat.value, longitude: lon.value === "" ? null : +lon.value });
    await render(); }) }, name, el("datalist", { id: "places" }, places.map(p => el("option", { value: p.name }))), type, lat, lon, here, clear, el("button", {}, "Save place"));
}

const middleOf = quad => [0, 1].map(i => quad.reduce((sum, p) => sum + p[i], 0) / quad.length);
function shapeLikeNeighbour(books, x, y) {
  const distance = b => { const [mx, my] = middleOf(b.quad); return Math.hypot(mx - x, my - y); };
  const near = [...books].sort((a, b) => distance(a) - distance(b))[0]?.quad ?? [[0, 0], [60, 0], [60, 300], [0, 300]];
  const [mx, my] = middleOf(near);
  return near.map(([px, py]) => [px - mx + x, py - my + y].map(v => Math.min(SCALE, Math.max(0, v))));
}

async function photoView(id, bookId) {
  const [photo, book] = await Promise.all([api(`photos/${id}`), bookId ? api(`sightings/${bookId}`) : null]);
  if (book && book.photo_id !== +id) throw new Error("That book is in another photo");
  const model = el("select", { "aria-label": "Model" }, config.models.map(m => el("option", { value: m.name, disabled: !m.available }, m.available ? m.name : `${m.name} (not installed)`)));
  model.value = config.default_model;
  const run = (stages, sighting_id) => attempt(async () => { await api(`photos/${id}/run`, { model: model.value, stages, sighting_id }); await render(); });
  const overlay = svg("svg", { viewBox: `0 0 ${SCALE} ${SCALE}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  const drawOutlines = (books, busy) => overlay.replaceChildren(...books.map(b => {
    const sure = bookName(b, busy).p >= SURE;
    const rect = svg("polygon", { points: b.quad.map(p => p.join(",")).join(" "), class: `${sure ? "sure" : "unsure"} ${b.id === +bookId ? "on" : ""}` });
    rect.addEventListener("click", () => { location.hash = `#/photo/${id}/${b.id}`; });
    return rect;
  }));
  const frame = el("div", { className: "photo" }, el("img", { src: `/api/images/${id}`, alt: `Photo ${id}` }), overlay);
  const side = el("div");
  const edit = (quad, save) => {
    const others = photo.books.map(b => b.quad).filter(q => q !== quad);
    side.replaceChildren(outlineEditor({ el, svg, photo, quad, others, oncancel: render, onconfirm: q => attempt(() => save(q))() }));
    side.scrollIntoView({ block: "start" });
  };
  const readAgain = async sighting_id => { await api(`photos/${id}/run`, { model: model.value, stages: ["read", "identify"], sighting_id }); };
  const addMissed = () => {
    say("Tap roughly where the missing book is");
    frame.classList.add("drawing"); frame.scrollIntoView({ block: "nearest" });
    overlay.addEventListener("click", e => {
      e.stopPropagation(); frame.classList.remove("drawing");
      const r = overlay.getBoundingClientRect();
      const at = [(e.clientX - r.left) / r.width * SCALE, (e.clientY - r.top) / r.height * SCALE];
      edit(shapeLikeNeighbour(photo.books, ...at), async quad => {
        const added = await api(`photos/${id}/sightings`, { quad });
        await readAgain(added.id);
        location.hash = `#/photo/${id}/${added.id}`;
      });
    }, { capture: true, once: true });
  };
  const job = photo.job, busy = !!job?.active;
  const editor = el("details", { className: "editor" }, el("summary", { className: "button" }, "Edit time and place"),
    el("h2", {}, "Time taken"), timeForm(photo), el("h2", {}, "Place"), await placeForm(photo),
    el("p", { className: "soft" }, `Earlier values are kept: ${plural(photo.time_history.length - 1, "time")}, ${plural(photo.location_history.length - 1, "place")}.`));
  const status = el("div"), count = el("h2"), list = el("ol", { className: "books" }), cut = el("details");
  const entries = (books, busy) => books.map(b => { const n = bookName(b, busy);
      return el("li", {}, el("button", { "aria-current": String(b.id === +bookId), onclick: () => { location.hash = `#/photo/${id}/${b.id}`; } },
        el("span", {}, b.is_book < 0.5 && b.is_book != null ? `Probably not a book: ${n.title}` : n.title, el("div", { className: "soft" }, n.detail)),
        el("span", { className: "pct" }, pct(n.p)))); });
  const showBooks = (books, partial, busy) => {
    count.textContent = `${plural(books.length, "book")} in this photo`;
    list.replaceChildren(...entries(books, busy));
    cut.hidden = !partial.length;
    cut.replaceChildren(el("summary", {}, `${plural(partial.length, "piece")} cut off by the photo's edge`),
      el("p", { className: "soft" }, "Usually books on another shelf, so they are left out. Correct one to include it."),
      el("ol", { className: "books" }, entries(partial, busy)));
    if (!frame.classList.contains("drawing")) drawOutlines(books, busy);
  };
  // While a job runs, update only the progress and results, so nothing being typed, drawn or chosen is lost.
  const follow = async () => {
    const latest = await api(`photos/${id}`), running = latest.job?.active;
    if (!status.isConnected) return;
    if (running) { status.replaceChildren(jobPanel(latest.job)); showBooks(latest.books, latest.partial, true); poll(follow); }
    else if (isEditing()) status.replaceChildren(el("section", { className: "working" }, el("p", {}, "Finished. "), el("button", { className: "primary", onclick: render }, "Show results")));
    else { await render(); say(latest.job?.error ? "Processing stopped" : `Finished: ${plural(latest.books.length, "book")} found. Tap any book to check or correct it.`); }
  };
  fill(view, el("h1", {}, `Photo ${id}`), el("dl", { className: "facts" },
      el("dt", {}, "Taken"), el("dd", {}, whenText(photo.time), photo.time.taken_at ? el("div", { className: "soft" }, sourceText(photo.time)) : null),
      el("dt", {}, "Place"), el("dd", {}, photo.location.place_name || (photo.location.latitude == null ? "Unknown" : "Not named yet"),
        photo.location.latitude == null ? null : el("div", { className: "soft" }, `${nearText(photo.location)} (${sourceText(photo.location)})`))),
    editor,
    job?.error ? el("p", { className: "warn" }, `Processing stopped: ${job.error}. Press “Outline and read again” to retry.`) : null, status,
    el("div", { className: "split" },
      el("div", { className: "stick" }, frame,
        el("div", { className: "row" }, el("button", { onclick: addMissed }, "Add a missed book"), model,
          el("button", { disabled: busy, onclick: run(["find", "read", "identify"]), title: "Outlines and reads every book again. Your corrections are kept." }, "Outline and read again"))),
      el("div", {}, side, count, list, cut)));
  if (book) {
    const at = photo.books.findIndex(b => b.id === book.id), go = step => { const next = photo.books[at + step]; return el("button", { disabled: !next, onclick: () => { location.hash = `#/photo/${id}/${next.id}`; } }, step < 0 ? "Previous book" : "Next book"); };
    const adjust = () => edit(photo.books[at]?.quad ?? book.quad, async quad => {
      await api(`sightings/${book.id}/outline`, { quad });
      await readAgain(book.id); await render(); say("Outline confirmed. Reading it again.");
    });
    side.replaceChildren(el("div", { className: "row" }, go(-1), go(1)), bookPanel(book, { busy: busy || book.job?.active, adjust, again: attempt(async () => { await readAgain(book.id); await render(); }) }));
  }
  showBooks(photo.books, photo.partial, busy);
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

const TRAIL = {
  outline: () => "outlined it", text: v => `read “${v.text || "nothing"}”${v.design ? ` (${v.design})` : ""}`,
  isbn: v => `gave ISBN ${v.isbn}`, is_book: v => v.is_book === "yes" ? "called it a book" : "called it not a book" };
function trailItem(e) {
  const person = e.source.startsWith("user:");
  const what = TRAIL[e.type]?.(e.value) ?? `${e.polarity > 0 ? "support" : "reject"}${person ? "" : "s"} ${e.label ? `“${e.label}”` : "none of these"}${e.type === "edition" ? " (edition)" : ""}`;
  const facts = [`#${e.id}`, e.based_on && `based on #${e.based_on}`, e.method, e.raw_score != null && `raw score ${e.raw_score}`,
    e.duration_s != null && `${e.duration_s}s`, e.crop_hash && `crop ${e.crop_hash.slice(0, 8)}`, localTime(e.created_at)];
  return el("li", {}, `${person ? "You" : e.model ?? e.source} ${what}`, el("div", { className: "soft" }, facts.filter(Boolean).join(" · ")));
}
function bookPanel(book, { busy, adjust, again }) {
  const vote = body => attempt(async () => { await api(`sightings/${book.id}/verdict`, { suggestion_visible: book.works.length > 1, ...body }); await render(); });
  const results = el("div");
  const title = el("input", { placeholder: "Title", "aria-label": "Title", required: true, value: book.read?.title ?? "" });
  const author = el("input", { placeholder: "Author", "aria-label": "Author", value: book.read?.author ?? "" });
  const search = attempt(async () => {
    results.replaceChildren("Searching…");
    const own = el("button", { onclick: vote({ kind: "work", title: title.value, authors: author.value }) }, "Use what I typed");
    try {
      const found = await api(`search?${new URLSearchParams({ title: title.value, author: author.value })}`);
      results.replaceChildren(...found.map(d => { const authors = (d.author_name ?? []).join(", ");
        return el("div", { className: "candidate row" }, el("span", {}, d.title, el("div", { className: "soft" }, [authors, d.first_publish_year].filter(Boolean).join(" · "))),
          el("button", { onclick: vote({ kind: "work", work_key: d.key, title: d.title, authors }) }, "This one")); }), own);
    } catch (error) { results.replaceChildren(el("p", { className: "warn" }, error.message), own); }
  });
  const isbn = el("input", { placeholder: "ISBN", "aria-label": "ISBN", inputMode: "numeric", required: true });
  const scanned = async result => { await render(); say(result.message); };
  return el("section", {}, el("h1", {}, bookName(book).title), el("img", { className: "crop", src: `/api/sightings/${book.id}/crop?${book.quad.flat()}`, alt: "Crop of this book" }),
    book.read ? el("p", { className: "soft" }, `Reads: ${book.read.text || "nothing legible"}`) : null,
    book.job?.active ? el("div", { className: "row" }, el("span", { className: "spinner", "aria-hidden": "true" }), jobText(book.job)) : null,
    book.errors.length ? el("p", { className: "warn" }, `Last problem: ${book.errors.at(-1).error}`) : null,
    book.works.map(c => el("div", { className: "candidate" }, el("div", { className: "row" },
      el("span", {}, c.candidate === OTHER ? "None of these" : c.title, el("div", { className: "soft" }, c.detail ?? "")),
      el("span", { className: "row" }, el("span", { className: "pct" }, pct(c.p)), c.candidate === OTHER ? null : [
        el("button", { "aria-label": `Yes, ${c.title}`, onclick: vote({ kind: "work", work_id: +c.candidate }) }, "Yes"),
        el("button", { "aria-label": `No, not ${c.title}`, onclick: vote({ kind: "work", work_id: +c.candidate, polarity: -1 }) }, "No")])),
      el("meter", { min: 0, max: 1, value: c.p, "aria-label": "Probability" }))),
    el("p", { className: "soft" }, "Percentages are a starting formula, not yet checked against real accuracy."),
    book.editions.filter(e => e.candidate !== OTHER).map(e => el("p", {}, `Edition: ${e.title}, ${e.detail} (${pct(e.p)})`)),
    el("div", { className: "row" }, el("button", { onclick: vote({ kind: "work", cannot_tell: true }) }, "Can’t tell"),
      el("button", { onclick: vote({ kind: "is_book", is_book: book.is_book < 0.5 ? "yes" : "no" }) }, book.is_book < 0.5 ? "It is a book" : "Not a book"),
      el("button", { onclick: adjust }, "Adjust outline"), el("button", { disabled: busy, onclick: again }, "Read again")),
    el("details", {}, el("summary", {}, "It’s something else"), el("form", { className: "row", onsubmit: search }, title, author, el("button", {}, "Search")), results),
    el("details", {}, el("summary", {}, "Add ISBN or barcode"),
      el("form", { className: "row", onsubmit: attempt(async () => scanned(await api(`sightings/${book.id}/isbn`, { isbn: isbn.value }))) }, isbn, el("button", {}, "Save ISBN")),
      filePicker("Photograph barcode", async e => scanned(await api(`sightings/${book.id}/barcode`, upload(e.target.files[0]))), { capture: "environment" })),
    el("details", {}, el("summary", {}, `Why? ${book.trail.length} pieces of evidence`), el("ol", { className: "trail" }, book.trail.map(trailItem)),
      el("h2", {}, "How the belief changed"), el("ol", { className: "trail" }, book.history.map(h =>
        el("li", {}, h.candidates.map(c => `${c.candidate === OTHER ? "None of these" : c.title} ${pct(c.p)}`).join(", "))))));
}

const isEditing = () => !!(document.activeElement?.matches("input, select") || document.querySelector(".uploading, .drawing, .zoom, details[open]"));
function poll(update) {
  clearTimeout(timer);
  const mine = visit;
  timer = setTimeout(async () => {
    if (mine !== visit) return;
    try {
      await update();
      if (outdated && mine === visit && !isEditing()) reload();
    }
    catch { if (mine === visit) { say("Can’t reach the laptop. Trying again…"); poll(update); } }
  }, POLL_MS);
}
async function render() {
  const mine = ++visit, scroll = window.scrollY;
  clearTimeout(timer);
  const [page, id, bookId] = location.hash.replace(/^#\//, "").split("/");
  try {
    config ??= await api("config");
    if (mine !== visit) return;
    if (page === "photo") await photoView(id, bookId); else if (page === "books") await booksView(); else await photosView();
    const samePage = shown[0] === page && shown[1] === id, newBook = bookId && shown[2] !== bookId;
    shown = [page, id, bookId];
    window.scrollTo(0, samePage ? scroll : 0);
    if (newBook) document.querySelector("section")?.scrollIntoView({ block: "nearest" });
    if (outdated && mine === visit) reload();
  } catch (error) {
    // The app was updated while this page was open: load the new page instead of showing an error.
    if (outdated) { reload(); return; }
    fill(view, el("p", { className: "warn" }, error.message), el("button", { onclick: render }, "Try again")); }
}
window.addEventListener("hashchange", render);
render();
