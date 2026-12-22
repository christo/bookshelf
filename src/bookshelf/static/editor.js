// Edit one book's outline up close. The view follows the outline: it zooms out when a corner nears the
// edge, and in when the outline gets small, so the book always fills most of the screen.
const SCALE = 1000, NEAR_EDGE = 0.08, TOO_SMALL = 0.45, MARGIN = 0.18, HANDLE_OUT = 24, NUDGE = 1;
const ARROWS = { ArrowLeft: [-NUDGE, 0], ArrowRight: [NUDGE, 0], ArrowUp: [0, -NUDGE], ArrowDown: [0, NUDGE] };
const CORNERS = ["Top left", "Top right", "Bottom right", "Bottom left"];
const clamp = v => Math.min(SCALE, Math.max(0, v));

export function outlineEditor({ el, svg, photo, quad, others, onconfirm, oncancel }) {
  let corners = quad.map(p => [...p]), view, drag, request = 0;
  const undo = [], image = el("img", { alt: "Close-up of the book being outlined", draggable: false });
  const overlay = svg("svg", { role: "group", "aria-label": "Outline: drag the round handles, or focus one and use the arrow keys" });
  const frame = el("div", { className: "zoom" }, image, overlay);
  const size = () => [frame.clientWidth || 1, frame.clientHeight || 1];
  const toScreen = ([x, y], v = view) => { const [w, h] = size(); return [(x - v.left) / (v.right - v.left) * w, (y - v.top) / (v.bottom - v.top) * h]; };

  function bestView() {
    const [w, h] = size(), px = photo.width / SCALE, py = photo.height / SCALE;
    const xs = corners.map(p => p[0] * px), ys = corners.map(p => p[1] * py);
    const [x1, x2, y1, y2] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const pad = Math.max(x2 - x1, y2 - y1) * MARGIN;
    let width = x2 - x1 + 2 * pad, height = y2 - y1 + 2 * pad;
    if (width / height < w / h) width = height * w / h; else height = width * h / w;
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    return { left: (cx - width / 2) / px, right: (cx + width / 2) / px, top: (cy - height / 2) / py, bottom: (cy + height / 2) / py };
  }
  function needsNewView() {
    const [w, h] = size(), points = corners.map(p => toScreen(p)), xs = points.map(p => p[0] / w), ys = points.map(p => p[1] / h);
    const near = Math.min(...xs, ...ys) < NEAR_EDGE || Math.max(...xs, ...ys) > 1 - NEAR_EDGE;
    return near || Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) < TOO_SMALL;
  }
  async function show(next) {
    const mine = ++request, loading = new Image();
    loading.src = `/api/photos/${photo.id}/region?${new URLSearchParams(next)}`;
    try { await loading.decode(); } catch { if (mine === request && !view) frame.append("Could not load the photo"); return; }
    if (mine !== request || drag) return;
    view = next; image.src = loading.src; paint();
  }
  const settle = () => { if (!view || needsNewView()) show(bestView()); };
  function paint() {
    if (!view) return;
    const [w, h] = size(), focused = overlay.contains(document.activeElement) ? document.activeElement.dataset.corner : null;
    overlay.setAttribute("viewBox", `0 0 ${w} ${h}`);
    const points = corners.map(p => toScreen(p)), middle = [0, 1].map(i => points.reduce((s, p) => s + p[i], 0) / 4);
    const shape = (list, name) => svg("polygon", { points: list.map(p => p.join(",")).join(" "), class: name });
    overlay.replaceChildren(...others.map(o => shape(o.map(p => toScreen(p)), "other")), shape(points, "current"));
    points.forEach((p, i) => {
      // Handles sit outside the corner so a finger does not cover it, and narrow spines keep them apart.
      const away = [p[0] - middle[0], p[1] - middle[1]], length = Math.hypot(...away) || 1;
      const side = [Math.sign(away[0]) || 1, Math.sign(away[1]) || 1], at = [p[0] + side[0] * HANDLE_OUT, p[1] + away[1] / length * HANDLE_OUT / 2];
      const handle = svg("g", { class: "handle", tabindex: 0, role: "button", "aria-label": `${CORNERS[i]} corner`, "data-corner": i });
      handle.append(svg("line", { x1: p[0], y1: p[1], x2: at[0], y2: at[1] }), svg("circle", { cx: at[0], cy: at[1], r: 22, class: "touch" }),
        svg("circle", { cx: at[0], cy: at[1], r: 10 }), svg("circle", { cx: p[0], cy: p[1], r: 3 }));
      overlay.append(handle);
    });
    if (focused != null) overlay.querySelector(`[data-corner="${focused}"]`)?.focus();
    undoButton.disabled = !undo.length;
  }
  const move = (which, dx, dy, from) => { corners = from.map((p, i) => which === "all" || i === +which ? [clamp(p[0] + dx), clamp(p[1] + dy)] : p); paint(); };
  overlay.addEventListener("pointerdown", e => {
    const handle = e.target.closest?.(".handle"), body = e.target.classList.contains("current");
    if (!view || !(handle || body)) return;
    e.preventDefault();
    drag = { which: handle ? handle.dataset.corner : "all", x: e.clientX, y: e.clientY, from: corners.map(p => [...p]) };
    overlay.setPointerCapture(e.pointerId);
  });
  overlay.addEventListener("pointermove", e => {
    if (!drag) return;
    const [w, h] = size();
    move(drag.which, (e.clientX - drag.x) / w * (view.right - view.left), (e.clientY - drag.y) / h * (view.bottom - view.top), drag.from);
  });
  const release = () => { if (!drag) return; if (String(drag.from) !== String(corners)) undo.push(drag.from); drag = null; paint(); settle(); };
  overlay.addEventListener("pointerup", release);
  overlay.addEventListener("pointercancel", release);
  overlay.addEventListener("keydown", e => {
    const corner = e.target.dataset?.corner, step = ARROWS[e.key];
    if (corner == null || !step) return;
    e.preventDefault(); undo.push(corners.map(p => [...p])); move(corner, ...step, corners); settle();
  });
  const undoButton = el("button", { type: "button", disabled: true, onclick: () => { corners = undo.pop(); paint(); settle(); } }, "Undo");
  new ResizeObserver(() => show(bestView())).observe(frame);
  return el("div", { className: "editor-box" }, frame,
    el("p", { className: "soft" }, "Drag the round handles to the corners, or drag inside the outline to move it. If something hides part of a book, outline the whole book anyway: you can cut out what is in front afterwards."),
    el("div", { className: "row" }, el("button", { type: "button", className: "primary", onclick: () => onconfirm(corners) }, "Confirm outline"), undoButton,
      el("button", { type: "button", onclick: oncancel }, "Cancel")));
}
