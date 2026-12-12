"use strict";
const $ = (id) => document.getElementById(id);
const cv = $("cv"), ctx = cv.getContext("2d");
const mask = document.createElement("canvas"), mctx = mask.getContext("2d", { willReadFrequently: true });
const tint = document.createElement("canvas"), tctx = tint.getContext("2d");

const prefs = Object.assign({
  height: 2.25, grid: false, mat: "11.5x11.5",
  quality: "best", askQuality: true, // the cut-out method; until you choose one, what suits this computer
  ornShape: "circle", ornD: 3, ornH: 4, holeD: 0.125, holeEdge: 0.125, ornColor: "#d9b27c", vinylColor: "#111111", // the ornament
  nameOn: false, caps: false, bold: false, thick: 0, autoSize: false, line2: "", place: "below", font: "serif", tsize: 0.3, font2: "", tsize2: 0.3, // lettering ("" = same font as the name)
  border: "none", space: 0, // what the files have behind the silhouette
  baseMm: 3, raiseMm: 1, thickMm: 2, holeMm: 4, hang: "auto", // 3D printing, in millimetres
  updates: true, // ask GitHub for the newest version number when the app starts (the switch is in Help)
}, readPrefs());
if (prefs.text === "name" || prefs.text === "both") prefs.nameOn = true; // from the version before
delete prefs.text;
if (prefs.border === "circle") prefs.border = "ornament";
if (!prefs.sameSize) { // once: the second line used to start smaller than the name; an untouched 0.24 becomes the name's size
  if (prefs.tsize2 === 0.24) prefs.tsize2 = prefs.tsize;
  prefs.sameSize = true;
}
let fonts = []; // lettering choices this computer has
let items = [], cur = null, photo = null, outlinePath = null;
let view = { s: 1, x: 0, y: 0 }, tool = "add", mode = "overlay";
let drag = null, space = false, pointer = null, raf = 0, loadToken = 0;
let tintStale = true, tintMode = "";
let queue = Promise.resolve(); // server calls run one after another, so the last answer is the newest

function readPrefs() { try { return JSON.parse(localStorage.getItem("prefs") || "{}"); } catch { return {}; } }
function savePrefs() { try { localStorage.setItem("prefs", JSON.stringify(prefs)); } catch {} }

async function api(method, url, body) {
  const opt = { method };
  if (body instanceof Blob || body instanceof FormData) opt.body = body;
  else if (body) { opt.body = JSON.stringify(body); opt.headers = { "Content-Type": "application/json" }; }
  let r;
  try { r = await fetch(url, opt); }
  catch { throw Object.assign(new Error("Silhouette Maker is not running. Start it again, then try once more."), { offline: true }); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `Something went wrong (${r.status}).`);
  return data;
}
function enqueue(fn) { queue = queue.then(fn).catch((e) => busy(e.message, 6000)); return queue; }

/* ---------- saves that did not reach the app ----------
   When the app's window is closed, a change stays on this page only. It is kept
   here and sent again every few seconds; the banner stays up until it is saved. */
const unsaved = new Map(); // id -> { it, blob: the shape or null, settings: true when the name/settings wait }
let retryTimer = 0, retrying = false;
function showUnsaved() {
  const on = unsaved.size > 0;
  $("unsaved").hidden = !on;
  $("savedNote").textContent = on ? "Not saved" : "Saves as you work";
  $("savedNote").classList.toggle("bad", on);
  if (on && !retryTimer) retryTimer = setInterval(() => { if (!retrying) { retrying = true; enqueue(retrySaves); } }, 3000);
  if (!on) { clearInterval(retryTimer); retryTimer = 0; }
}
async function save(it, blob) { // with a blob: the shape; without: the name and settings. null = the app is not running
  try {
    const r = blob ? await api("PUT", `/api/items/${it.id}/mask`, blob)
      : await api("PATCH", `/api/items/${it.id}`, { name: it.name, done: it.done, settings: it.settings });
    const u = unsaved.get(it.id);
    if (u) {
      if (blob) u.blob = null; else u.settings = false;
      if (!u.blob && !u.settings) unsaved.delete(it.id);
      showUnsaved();
    }
    return r;
  } catch (e) {
    if (!e.offline) throw e;
    const u = unsaved.get(it.id) || { it, blob: null, settings: false };
    if (blob) u.blob = blob; else u.settings = true;
    unsaved.set(it.id, u);
    showUnsaved();
    return null;
  }
}
async function retrySaves() {
  try {
    for (const [id, u] of [...unsaved]) {
      const it = u.it;
      if (u.blob) { // the open photo's newest shape, if it moved on since
        const o = await save(it, it === cur && hi >= 0 ? hist[hi].blob : u.blob);
        if (!o) return;
        it.outline = o;
      }
      if (unsaved.get(id)?.settings) {
        const r = await save(it);
        if (!r) return;
        it.outline = r.outline;
      }
    }
    busy("Saved.", 3000);
    if (cur) showOutline(); else renderList();
  } catch (e) { // the app answered, but not with a save (the photo was deleted, say): nothing left to send
    unsaved.clear();
    showUnsaved();
    throw e;
  } finally { retrying = false; }
}
addEventListener("beforeunload", (e) => { if (unsaved.size) { e.preventDefault(); e.returnValue = ""; } });

let busyTimer = 0;
function busy(text, ms) {
  clearTimeout(busyTimer);
  $("busy").textContent = text || "";
  $("busy").hidden = !text;
  if (text && ms) busyTimer = setTimeout(() => busy(""), ms);
}

/* ---------- list ---------- */
function label(it) { return it.name.trim() || "Unnamed"; }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function flipT(it) { const b = it.outline.bbox; return it.settings.flip ? `translate(${b[0] + b[2]} 0) scale(-1 1)` : ""; }
function thumb(it) {
  const b = it.outline.bbox;
  if (!b) return `<svg viewBox="0 0 1 1"></svg>`;
  const w = b[2] - b[0], h = b[3] - b[1], p = Math.max(w, h) * 0.08, m = Math.max(w, h) + 2 * p;
  return `<svg viewBox="${b[0] - (m - w) / 2} ${b[1] - (m - h) / 2} ${m} ${m}"><path fill-rule="evenodd" transform="${flipT(it)}" d="${it.outline.d}"/></svg>`;
}
function kidHtml(it) { return `<div class="kid${it === cur ? " sel" : ""}" data-id="${it.id}" tabindex="0" role="button" aria-label="Open ${esc(label(it))}">${thumb(it)}<span>${esc(label(it))}</span></div>`; }
function refreshItem(it) { // one child changed: redraw only its entry
  const el = $("list").querySelector(`[data-id="${it.id}"]`);
  if (el) el.outerHTML = kidHtml(it); else renderList();
}
function renderList() {
  $("list").innerHTML = items.map(kidHtml).join("");
  $("empty").hidden = items.length > 0;
  for (const id of ["bar", "panel", "hint"]) $(id).hidden = !cur;
  $("gallery").hidden = !!cur || !items.length;
  document.body.classList.toggle("home", !cur);
  if (!cur) renderGallery();
}

/* ---------- gallery ---------- */
const picked = new Set();
function shown() {
  const q = $("q").value.trim().toLowerCase(), f = $("filter").value;
  const list = items.filter((it) => (!q || it.name.toLowerCase().includes(q)) && (f === "all" || (f === "done") === it.done));
  if ($("sort").value === "name") list.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  else list.sort((a, b) => b.added - a.added);
  return list;
}
function targets() { return picked.size ? items.filter((it) => picked.has(it.id)) : shown(); }
function renderGallery() {
  for (const id of [...picked]) if (!items.some((it) => it.id === id)) picked.delete(id);
  const list = shown(), n = picked.size, photos = prefs.gView === "photo";
  $("grid").innerHTML = list.map((it) =>
    `<div class="card${picked.has(it.id) ? " picked" : ""}" data-id="${it.id}" tabindex="0" role="button" aria-label="Open ${esc(label(it))}" title="Open ${esc(label(it))}">` +
    `<div class="art">${photos && it.photo ? `<img loading="lazy" alt="" src="/api/items/${it.id}/thumb?v=${it.rev}">` : thumb(it)}</div>` +
    `<input type="checkbox" class="pick" title="Select"${picked.has(it.id) ? " checked" : ""}>` +
    `<div class="cap"><b>${esc(label(it))}</b><small>${it.outline.bbox ? `${it.outline.height_in.toFixed(2)} in tall` : "nothing to cut yet"}` +
    `${it.done ? ' · <span class="ok">Finished ✓</span>' : ""}${it.photo ? "" : ' · <span class="gone" title="The original photo was deleted. The silhouette is kept; it cannot be cut out again.">photo deleted</span>'}</small></div></div>`).join("") ||
    `<div class="none">No photos match.</div>`;
  $("gCount").textContent = list.length === items.length ? `${items.length} photo${items.length === 1 ? "" : "s"}` : `${list.length} of ${items.length}`;
  $("gView").textContent = photos ? "Show silhouettes" : "Show photos";
  $("gAll").textContent = n && list.every((it) => picked.has(it.id)) ? "Select none" : "Select all";
  $("gZip").textContent = n ? `Download ${n} SVG${n > 1 ? "s" : ""}` : "Download all SVGs";
  $("gSheet").textContent = n ? `Sheet of ${n}` : "Sheet of all";
  $("gDel").textContent = n ? `Delete ${n}` : "Delete";
  $("gDel").disabled = $("gDone").disabled = !n;
  const withPhoto = n ? targets().filter((it) => it.photo).length : 0;
  $("gForget").textContent = withPhoto ? `Delete ${withPhoto} photo${withPhoto > 1 ? "s" : ""} only` : "Delete photos only";
  $("gForget").disabled = !withPhoto;
  $("gProof").disabled = $("g3d").disabled = !targets().some((it) => it.outline.bbox);
  $("gDone").textContent = n && targets().every((it) => it.done) ? "Mark not finished" : "Mark finished";
  $("gZip").disabled = $("gSheet").disabled = !targets().some((it) => it.outline.bbox);
}
$("grid").addEventListener("click", (e) => {
  const card = e.target.closest(".card");
  if (!card) return;
  const id = card.dataset.id;
  if (e.target.classList.contains("pick")) { e.target.checked ? picked.add(id) : picked.delete(id); renderGallery(); }
  else select(items.find((it) => it.id === id));
});
for (const id of ["q", "filter", "sort"]) $(id).addEventListener("input", renderGallery);
$("gView").onclick = () => { prefs.gView = prefs.gView === "photo" ? "shape" : "photo"; savePrefs(); renderGallery(); };
$("gAll").onclick = () => {
  const list = shown(), all = picked.size && list.every((it) => picked.has(it.id));
  picked.clear();
  if (!all) list.forEach((it) => picked.add(it.id));
  renderGallery();
};
function idsQuery() { return "?ids=" + targets().filter((it) => it.outline.bbox).map((it) => it.id).join(","); }
$("gZip").onclick = () => download("/api/svgs.zip" + idsQuery() + "&" + exportQuery());
$("mat").value = prefs.mat;
if (!$("mat").value) $("mat").value = prefs.mat = "11.5x11.5"; // a saved size this version no longer offers
$("mat").onchange = (e) => { prefs.mat = e.target.value; savePrefs(); };
$("gSheet").onclick = () => {
  const [w, h] = prefs.mat.split("x");
  download(`/api/sheet${idsQuery()}&w=${w}&h=${h}&${exportQuery()}`);
};
$("gDone").onclick = () => {
  const list = targets(), done = !list.every((it) => it.done);
  enqueue(async () => {
    for (const it of list) { await api("PATCH", `/api/items/${it.id}`, { done }); it.done = done; }
    renderList();
  });
};
$("gDel").onclick = () => {
  const list = targets();
  if (!confirm(`Delete ${list.length} photo${list.length > 1 ? "s" : ""} and ${list.length > 1 ? "their silhouettes" : "its silhouette"} from this computer?`)) return;
  enqueue(async () => {
    for (const it of list) { await api("DELETE", `/api/items/${it.id}`); items.splice(items.indexOf(it), 1); }
    renderList();
  });
};
$("gProof").onclick = async () => {
  flushSettings();
  await queue;
  if (prefs.autoSize) await autoSize(targets());
  window.open(`/print${idsQuery()}&${exportQuery()}`, "_blank");
};
$("g3d").onclick = () => {
  busy("Making the 3D files…", 6000);
  download(`/api/models.zip${idsQuery()}&${modelQuery()}`);
};
$("gForget").onclick = () => {
  const list = targets().filter((it) => it.photo);
  if (!confirm(`Delete the original photo${list.length > 1 ? "s" : ""} of ${list.length} ${list.length > 1 ? "people" : "person"} and keep the silhouette${list.length > 1 ? "s" : ""}? They cannot be cut out again afterwards.`)) return;
  enqueue(async () => {
    for (const it of list) Object.assign(it, await api("POST", `/api/items/${it.id}/forget`), { name: it.name });
    renderList();
    busy(`${list.length} photo${list.length > 1 ? "s" : ""} deleted. The silhouettes are kept.`, 5000);
  });
};
$("backupBtn").onclick = () => { download("/api/backup"); setTimeout(showBackup, 1500); };
function ago(t) {
  const s = Date.now() / 1000 - t, n = (v, word) => `${Math.round(v)} ${word}${Math.round(v) === 1 ? "" : "s"} ago`;
  return s < 90 ? "just now" : s < 3600 ? n(s / 60, "minute") : s < 129600 ? n(s / 3600, "hour") : n(s / 86400, "day");
}
async function showBackup() { // the line above Back up: when, and whether anything changed since
  let r;
  try { r = await api("GET", "/api/backup/last"); } catch { return; }
  const el = $("backupNote");
  el.hidden = !r.photos;
  el.textContent = !r.at ? "Not backed up yet" : `Backed up ${ago(r.at)}` + (r.changed ? ", changed since" : "");
  el.classList.toggle("warn", !r.at || r.changed);
}
async function showUpdate() { // this copy's version in Help, and the note when a newer one is out
  let r;
  try { r = await api("GET", "/api/version" + (prefs.updates ? "?check=1" : "")); } catch { return; }
  $("verLine").textContent = `This is version ${r.version}.`;
  const el = $("updateNote");
  el.hidden = !r.newer;
  el.textContent = "";
  if (!r.newer) return;
  const a = document.createElement("a");
  a.href = r.url; a.target = "_blank"; a.rel = "noopener noreferrer"; a.textContent = "What is new";
  el.append(`Version ${r.newer} is out. To get it, close the app and double-click "Update Silhouette Maker" in its folder. `, a);
}
$("updatesOn").checked = prefs.updates;
$("updatesOn").onchange = (e) => { prefs.updates = e.target.checked; savePrefs(); showUpdate(); };
showUpdate();
$("restoreBtn").onclick = () => $("restoreFile").click();
$("restoreFile").onchange = (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f) return;
  busy("Restoring…");
  enqueue(async () => {
    const fd = new FormData();
    fd.append("backup", f);
    const r = await api("POST", "/api/restore", fd);
    items = await api("GET", "/api/items");
    if (cur) cur = items.find((it) => it.id === cur.id) || null;
    renderList();
    busy(`${r.added} photo${r.added === 1 ? "" : "s"} restored` + (r.skipped ? `, ${r.skipped} already here` : "") + ".", 6000);
  });
};
$("list").addEventListener("click", (e) => {
  const el = e.target.closest(".kid");
  if (el) select(items.find((it) => it.id === el.dataset.id));
});
for (const id of ["list", "grid"]) $(id).addEventListener("keydown", (e) => { // Enter or Space opens the child that has the focus
  if ((e.key !== "Enter" && e.key !== " ") || !e.target.matches(".kid, .card")) return;
  e.preventDefault(); e.stopPropagation();
  select(items.find((it) => it.id === e.target.dataset.id));
});

/* ---------- loading an item ---------- */
function loadImage(url) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url; });
}
async function loadMask(it) { putMask(await loadImage(`/api/items/${it.id}/mask?t=${Date.now()}`), it); }
function putMask(im, it) { // a black-and-white picture -> the editable shape
  mask.width = tint.width = it.w; mask.height = tint.height = it.h;
  mctx.globalCompositeOperation = "source-over";
  mctx.drawImage(im, 0, 0);
  const d = mctx.getImageData(0, 0, it.w, it.h), a = d.data;
  for (let i = 0; i < a.length; i += 4) { a[i + 3] = a[i] > 127 ? 255 : 0; a[i] = a[i + 1] = a[i + 2] = 255; }
  mctx.putImageData(d, 0, 0);
  tintStale = true;
}
async function select(it) {
  const token = ++loadToken;
  if (!it) {
    cur = null; photo = null; renderList(); draw(); showBackup();
    if (location.hash) history.pushState(null, "", location.pathname); // so Back reopens it
    return;
  }
  flushSettings();
  await queue;
  await openItem(it, token);
}
async function openItem(it, token) {
  const im = it.photo ? await loadImage(`/api/items/${it.id}/photo?v=${it.rev}`) : null;
  if (token !== loadToken) return;
  cur = it; photo = im;
  if (location.hash !== "#" + it.id) history.pushState(null, "", "#" + it.id); // Back closes; a reload reopens
  await loadMask(it);
  await startHist("As opened");
  renderList(); fillPanel(); showOutline(); resize(); fit();
}

/* ---------- panel ---------- */
function fillPanel() {
  const s = cur.settings;
  $("name").value = cur.name;
  $("height").value = s.height_in;
  $("done").checked = cur.done;
  $("flip").checked = s.flip; $("cutOn").checked = s.cut_on;
  $("smooth").value = s.smooth; $("detail").value = s.detail_mm; $("tilt").value = s.tilt_deg || 0;
  $("quality").value = prefs.quality;
  $("redo").disabled = $("quality").disabled = !cur.photo;
  $("forget").hidden = !cur.photo;
  fillOptions();
  labels();
}
function fillOptions() { // the choices that apply to every child
  const round = prefs.ornShape === "circle";
  $("ornShape").value = prefs.ornShape; $("ornD").value = prefs.ornD; $("ornH").value = prefs.ornH;
  $("ornHWrap").hidden = !["oval", "rect"].includes(prefs.ornShape);
  $("holeD").value = prefs.holeD; $("holeEdge").value = prefs.holeEdge;
  $("holeRow").hidden = ["heart", "star"].includes(prefs.ornShape); // no hole is drawn on those
  $("holeEdge").disabled = !(+prefs.holeD > 0);
  $("ornColor").value = prefs.ornColor; $("vinylColor").value = prefs.vinylColor;
  $("nameOn").checked = prefs.nameOn; $("caps").checked = prefs.caps; $("place").value = round ? prefs.place : "below"; $("place").disabled = !round;
  const auto = prefs.autoSize, autoLetter = +(0.085 * prefs.ornD).toFixed(2); // the same sum the files use
  $("font").value = prefs.font; $("tsize").value = auto ? autoLetter : prefs.tsize;
  $("font2").value = prefs.font2; $("tsize2").value = auto ? +(autoLetter * prefs.tsize2 / prefs.tsize).toFixed(2) : prefs.tsize2;
  $("autoSize").checked = auto;
  for (const id of ["height", "sizeAll", "tsize", "tsize2"]) $(id).disabled = auto; // worked out for you while it is on
  const chosen = [prefs.font, prefs.font2 || prefs.font].map((k) => fonts.find((f) => f.key === k));
  $("bold").checked = prefs.bold;
  $("bold").disabled = fonts.length > 0 && !chosen.some((f) => f && f.bold); // none of the fonts in use has a bold version
  $("thick").value = prefs.thick;
  $("thickV").textContent = +prefs.thick > 0 ? `+${(+prefs.thick).toFixed(3)} in` : "as the font is";
  if (document.activeElement !== $("line2")) $("line2").value = prefs.line2;
  $("border").value = prefs.border; $("space").value = prefs.space; $("space").disabled = prefs.border === "ornament";
  $("baseMm").value = prefs.baseMm; $("raiseMm").value = prefs.raiseMm; $("thickMm").value = prefs.thickMm;
  $("hang").value = prefs.hang; $("holeMm").value = prefs.holeMm; $("holeMm").disabled = prefs.hang === "none";
  $("m3dNote").textContent = `Sizes are in millimetres; the ornament comes out ${(+prefs.baseMm + +prefs.raiseMm).toFixed(1)} mm thick in all. ` +
    `For two colours on a one-colour printer, add a filament change at ${(+prefs.baseMm).toFixed(1)} mm, where the silhouette starts. ` +
    "Letters with strokes thinner than the nozzle will not print: make the lettering bigger or bolder.";
}
function labels() {
  $("smoothV").textContent = cur.settings.smooth;
  $("tiltV").textContent = `${(+cur.settings.tilt_deg || 0).toFixed(1)}°`;
  $("detailV").textContent = cur.settings.detail_mm ? `${(+cur.settings.detail_mm).toFixed(1)} mm` : "everything";
}
function showOutline() {
  const o = cur.outline;
  outlinePath = o.d ? new Path2D(o.d) : null;
  for (const id of ["svgBtn", "pngBtn", "printBtn", "stlOrn", "stlParts", "stlSil"]) $(id).disabled = !o.bbox;
  refreshItem(cur); draw(); refreshPreview();
}
// The picture of the ornament comes from the server, drawn by the same code
// that writes the files, so it is exact: wrapping, shrinking, curving and all.
let previewTimer = 0, previewSeq = 0;
function refreshPreview() {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    const it = cur, seq = ++previewSeq;
    if (!it) return;
    await queue; // after any save that is on its way
    if (prefs.autoSize && it.outline.bbox) await autoSize([it], it.name);
    if (seq !== previewSeq || it !== cur) return;
    let r;
    try {
      r = await api("GET", `/api/items/${it.id}/preview?${exportQuery()}&name=${encodeURIComponent(it.name)}` +
        `&fg=${encodeURIComponent(prefs.vinylColor)}&bg=${encodeURIComponent(prefs.ornColor)}`);
    } catch { return; }
    if (seq !== previewSeq || it !== cur) return;
    $("orn").setAttribute("viewBox", r.viewBox);
    $("orn").innerHTML = r.html;
    const o = it.outline, bad = !!o.bbox && !r.fits;
    $("size").classList.toggle("bad", bad);
    $("size").textContent = !o.bbox ? "Nothing left to cut. Paint with Add, or move the neckline."
      : `Silhouette ${o.height_in.toFixed(2)} in tall × ${o.width_in.toFixed(2)} in wide` + (bad ? " · too big for this ornament" : "");
    show3d();
  }, 90);
}
// Size automatically: the server works out the tallest silhouette that fits the
// ornament as it is set up now (lettering, hanging hole) and saves it.
async function autoSize(list, name) {
  const ids = list.filter((it) => it.outline.bbox).map((it) => it.id).join(",");
  if (!ids) return;
  let rs;
  try {
    rs = await api("POST", `/api/autosize?ids=${ids}&${exportQuery()}` + (name === undefined ? "" : `&name=${encodeURIComponent(name)}`));
  } catch { return; }
  for (const r of rs) {
    const it = items.find((i) => i.id === r.id);
    if (!it) continue;
    it.settings.height_in = r.settings.height_in; it.outline = r.outline;
    if (it === cur) $("height").value = r.settings.height_in;
  }
}
// The picture of the 3D file, also drawn by the server from the real model.
// Only while that section is open: it takes a moment to make.
let pic3dTimer = 0;
function show3d() {
  clearTimeout(pic3dTimer);
  if (!$("sec3d").open || !cur) return;
  pic3dTimer = setTimeout(async () => {
    const it = cur;
    await queue;
    if (it !== cur) return;
    if (!it.outline.bbox) { $("m3dPic").removeAttribute("src"); return; }
    $("m3dPic").src = `/api/items/${it.id}/model.png?what=ornament&${modelQuery()}&name=${encodeURIComponent(it.name)}` +
      `&fg=${encodeURIComponent(prefs.vinylColor)}&bg=${encodeURIComponent(prefs.ornColor)}&v=${Date.now()}`;
  }, 250);
}
$("sec3d").addEventListener("toggle", show3d);
function modelQuery() { // the 3D sizes, on top of the ornament and lettering choices
  return `${exportQuery()}&base_mm=${prefs.baseMm}&raise_mm=${prefs.raiseMm}&thick_mm=${prefs.thickMm}&hole_mm=${prefs.holeMm}&hang=${prefs.hang}`;
}
let patchTimer = 0, patchWaiting = null; // patchWaiting: the photo whose change has not been sent yet
function pushSettings(delay = 180) {
  clearTimeout(patchTimer);
  patchWaiting = cur;
  patchTimer = setTimeout(flushSettings, delay);
}
function flushSettings() { // send the waiting change now
  clearTimeout(patchTimer);
  const it = patchWaiting;
  if (!it) return;
  patchWaiting = null;
  enqueue(async () => {
    const r = await save(it);
    if (r) it.outline = r.outline;
    if (it === cur) showOutline(); else renderList();
  });
}
addEventListener("pagehide", () => { // closing the tab mid-typing: still save it
  const it = patchWaiting;
  if (it) fetch(`/api/items/${it.id}`, { method: "PATCH", keepalive: true, headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: it.name, done: it.done, settings: it.settings }) });
});
function bind(id, ev, fn) { $(id).addEventListener(ev, (e) => { if (cur) fn(e.target); }); }
bind("name", "input", (t) => { cur.name = t.value; pushSettings(400); refreshPreview(); });
bind("height", "change", (t) => {
  const v = Math.min(24, Math.max(0.25, +t.value || 2.25));
  t.value = v; cur.settings.height_in = prefs.height = v; savePrefs(); pushSettings(0); record("Size");
});
$("sizeAll").onclick = () => {
  const h = cur.settings.height_in;
  if (items.length < 2) return busy("This is the only photo so far.", 3000);
  if (!confirm(`Make all ${items.length} photos ${h} in tall?`)) return;
  flushSettings();
  busy("Resizing everyone…");
  enqueue(async () => {
    for (const r of await api("POST", "/api/height", { height_in: h })) {
      const it = items.find((i) => i.id === r.id);
      if (it) { it.settings.height_in = r.settings.height_in; it.outline = r.outline; }
    }
    prefs.height = h; savePrefs(); // new photos get it too
    renderList();
    if (cur) { fillPanel(); showOutline(); }
    busy(`All ${items.length} photos are now ${h} in tall.`, 4000);
  });
};
bind("done", "change", (t) => { cur.done = t.checked; pushSettings(0); });
bind("flip", "change", (t) => { cur.settings.flip = t.checked; pushSettings(0); record("Face the other way"); });
bind("cutOn", "change", (t) => { cur.settings.cut_on = t.checked; pushSettings(0); draw(); record(t.checked ? "Neckline on" : "Neckline off"); });
bind("tilt", "change", () => record("Straighten")); // "change" fires once, when the slider is let go
bind("smooth", "change", () => record("Smoothing"));
bind("detail", "change", () => record("Thinnest detail"));
bind("tilt", "input", (t) => { cur.settings.tilt_deg = +t.value; labels(); draw(); pushSettings(); });
bind("tilt", "dblclick", (t) => { t.value = 0; cur.settings.tilt_deg = 0; labels(); draw(); pushSettings(0); record("Straighten"); });
bind("smooth", "input", (t) => { cur.settings.smooth = +t.value; labels(); pushSettings(); });
bind("smooth", "dblclick", (t) => { t.value = 3; cur.settings.smooth = 3; labels(); pushSettings(0); record("Smoothing"); }); // 3 and 0.5: what a new photo starts with
bind("detail", "dblclick", (t) => { t.value = 0.5; cur.settings.detail_mm = 0.5; labels(); pushSettings(0); record("Thinnest detail"); });
$("shapeReset").onclick = () => { // the Shape section only: the painted shape stays
  const it = cur;
  flushSettings();
  enqueue(async () => {
    const r = await api("POST", `/api/items/${it.id}/reset-shape`);
    it.settings = r.settings; it.outline = r.outline;
    if (it !== cur) return renderList();
    fillPanel(); showOutline(); draw();
    if (hi >= 0) pushHist("Reset shape settings", hist[hi].blob, JSON.stringify(it.settings));
  });
};
bind("detail", "input", (t) => { cur.settings.detail_mm = +t.value; labels(); pushSettings(); });
function exportQuery() { // what goes around and under the silhouette, for every file and the preview
  const q = new URLSearchParams({ border: prefs.border, space: prefs.space, shape: prefs.ornShape, orn: prefs.ornD, orn_h: prefs.ornH,
    hole: prefs.holeD, hole_edge: prefs.holeEdge });
  if (fonts.length) {
    if (prefs.nameOn) q.set("name_on", "1");
    if (prefs.caps) q.set("caps", "1");
    if (prefs.bold) q.set("bold", "1");
    if (+prefs.thick > 0) q.set("thick", prefs.thick);
    if (prefs.autoSize) q.set("auto", "1");
    if (prefs.line2.trim()) q.set("line2", prefs.line2);
    q.set("place", prefs.ornShape === "circle" ? prefs.place : "below");
    q.set("font", prefs.font); q.set("tsize", prefs.tsize);
    if (prefs.font2) q.set("font2", prefs.font2);
    q.set("tsize2", prefs.tsize2);
  }
  return q.toString();
}
function option(id, ev, set) { // a choice that applies to every child: remember it, redraw the ornament
  $(id).addEventListener(ev, (e) => { set(e.target); savePrefs(); fillOptions(); refreshPreview(); });
}
const num = (t, lo, hi, d) => Math.min(hi, Math.max(lo, +t.value || d));
option("ornShape", "change", (t) => { prefs.ornShape = t.value; });
option("ornD", "change", (t) => { prefs.ornD = num(t, 0.5, 24, 3); });
option("ornH", "change", (t) => { prefs.ornH = num(t, 0.5, 24, 4); });
const num0 = (t, hi, d) => (t.value.trim() === "" || !isFinite(+t.value) ? d : Math.min(hi, Math.max(0, +t.value))); // 0 is a real answer here
option("holeD", "change", (t) => { prefs.holeD = num0(t, 3, 0.125); });
option("holeEdge", "change", (t) => { prefs.holeEdge = num0(t, 6, 0.125); });
option("ornColor", "input", (t) => { prefs.ornColor = t.value; });
option("vinylColor", "input", (t) => { prefs.vinylColor = t.value; });
option("nameOn", "change", (t) => { prefs.nameOn = t.checked; });
option("caps", "change", (t) => { prefs.caps = t.checked; });
option("bold", "change", (t) => { prefs.bold = t.checked; });
option("thick", "input", (t) => { prefs.thick = Math.min(0.08, Math.max(0, +t.value || 0)); });
option("thick", "dblclick", (t) => { prefs.thick = 0; });
option("autoSize", "change", (t) => { prefs.autoSize = t.checked; });
option("line2", "input", (t) => { prefs.line2 = t.value; });
option("place", "change", (t) => { prefs.place = t.value; });
option("font", "change", (t) => { prefs.font = t.value; });
option("tsize", "change", (t) => { prefs.tsize = num(t, 0.08, 2, 0.3); });
option("font2", "change", (t) => { prefs.font2 = t.value; });
option("tsize2", "change", (t) => { prefs.tsize2 = num(t, 0.08, 2, 0.24); });
option("border", "change", (t) => { prefs.border = t.value; });
option("space", "change", (t) => { prefs.space = Math.min(6, Math.max(0, +t.value || 0)); });
option("baseMm", "change", (t) => { prefs.baseMm = num(t, 0.4, 30, 3); });
option("raiseMm", "change", (t) => { prefs.raiseMm = num(t, 0.2, 20, 1); });
option("thickMm", "change", (t) => { prefs.thickMm = num(t, 0.4, 30, 2); });
option("holeMm", "change", (t) => { prefs.holeMm = num(t, 1, 15, 4); });
option("hang", "change", (t) => { prefs.hang = t.value; });
$("quality").addEventListener("change", (e) => { prefs.quality = e.target.value; prefs.qualityChosen = true; savePrefs(); showCutMode(); });

async function download(url) {
  flushSettings(); // the file must match what is on screen
  await queue;
  if (prefs.autoSize && !cur) await autoSize(targets()); // from the gallery: everyone in the file is sized first
  const a = document.createElement("a");
  a.href = url; a.download = "";
  document.body.append(a); a.click(); a.remove();
}
$("svgBtn").onclick = () => download(`/api/items/${cur.id}/export.svg?${exportQuery()}`);
async function toCricut(url) { // the file goes into the "For Cricut" folder, Design Space opens, the file's place is copied
  flushSettings(); // the file must match what is on screen
  await queue;
  if (prefs.autoSize && !cur) await autoSize(targets()); // from the gallery: everyone on the sheet is sized first
  busy("Making the file for Cricut…");
  let r;
  try { r = await api("POST", url); } catch { busy("The file for Cricut could not be made.", 8000); return; }
  let copied = false;
  try { await navigator.clipboard.writeText(r.files[0]); copied = true; } catch {} // the browser may refuse; the folder is named below
  const many = r.files.length > 1 ? ` There are ${r.files.length} sheets, all in that folder: upload each one.` : "";
  const paste = copied ? "press Ctrl+V, then Enter" : `choose the file in ${r.folder}`;
  const where = r.canvas ? "Design Space is opening on a new canvas. In it: "
    : r.opened ? "Design Space is open and your project there was left as it is. In it: "
    : r.installed ? "Open Design Space. In it: " : "Design Space was not found on this computer. In it, once installed: ";
  busy(where + `Upload → Upload Image → Browse, ${paste}.` + many, 30000);
}
$("cricutBtn").onclick = () => toCricut(`/api/cricut?id=${cur.id}&${exportQuery()}`);
$("gCricut").onclick = () => {
  const [w, h] = prefs.mat.split("x");
  toCricut(`/api/cricut${idsQuery()}&what=sheet&w=${w}&h=${h}&${exportQuery()}`);
};
$("pngBtn").onclick = () => download(`/api/items/${cur.id}/export.png?${exportQuery()}`);
$("printBtn").onclick = async () => {
  const it = cur;
  flushSettings(); // the page must match what is on screen
  await queue;
  window.open(`/print?ids=${it.id}&${exportQuery()}`, "_blank");
};
$("stlOrn").onclick = () => download(`/api/items/${cur.id}/model.stl?what=ornament&${modelQuery()}`);
$("stlParts").onclick = () => download(`/api/items/${cur.id}/model.zip?what=parts&${modelQuery()}`);
$("stlSil").onclick = () => download(`/api/items/${cur.id}/model.stl?what=silhouette&${modelQuery()}`);
$("redo").onclick = () => {
  if (!confirm("Run the automatic cut-out again? It replaces your brush edits and becomes the new starting point. (History can still take you back while this photo is open.)")) return;
  const it = cur;
  busy("Cutting out again…");
  enqueue(async () => {
    it.outline = await api("POST", `/api/items/${it.id}/redo`, { quality: prefs.quality });
    if (it === cur) { await loadMask(it); showOutline(); pushHist("New cut-out", await maskBlob(), JSON.stringify(it.settings)); }
    busy(it.outline.note || "", 8000);
  });
};
$("forget").onclick = () => {
  if (!confirm(`Delete the original photo of "${label(cur)}" and keep the silhouette? It cannot be cut out again afterwards.`)) return;
  const it = cur;
  enqueue(async () => {
    Object.assign(it, await api("POST", `/api/items/${it.id}/forget`), { name: it.name });
    if (it === cur) { photo = null; fillPanel(); draw(); }
    renderList();
    busy("Photo deleted. The silhouette is kept.", 5000);
  });
};
$("del").onclick = () => {
  if (!confirm(`Delete "${label(cur)}" completely, photo and silhouette?`)) return;
  const it = cur;
  enqueue(async () => {
    await api("DELETE", `/api/items/${it.id}`);
    const i = items.indexOf(it);
    items.splice(i, 1);
    if (it === cur) await select(null);
    else renderList();
  });
};

/* ---------- adding photos ---------- */
$("addBtn").onclick = () => $("file").click();
$("file").onchange = (e) => { addFiles([...e.target.files]); e.target.value = ""; };
/* What this computer can do, and how long cut-outs really take here. */
let hw = null;
async function loadHardware() {
  try { hw = await api("GET", "/api/hardware"); } catch { return; }
  if (!prefs.qualityChosen) { prefs.quality = hw.recommend; savePrefs(); } // nobody chose yet: what suits this computer
  showCutMode();
}
function showCutMode() {
  $("cutMode").value = prefs.askQuality ? "ask" : prefs.quality;
  if (cur) $("quality").value = prefs.quality;
  if (!hw) return;
  const card = hw.gpu ? `${hw.gpu}${hw.vram_gb ? `, ${hw.vram_gb} GB` : ""}` : "No graphics card found";
  $("hwLine").textContent = `${card}. ${hw.recommend === "best" ? "Best" : "Fast"} suits this computer.`;
  const how = { nvidia: " Cut-outs run on NVIDIA's own runtime, the quickest.", directml: " Cut-outs run on the graphics card through DirectML.", cpu: " Cut-outs run on the processor." }[hw.runtime] || "";
  const faster = hw.runtime === "directml" && /nvidia|geforce|rtx|gtx/i.test(hw.gpu || "")
    ? " This is an NVIDIA card: closing the app and running \"setup.bat nvidia\" in its folder makes Best about ten times faster (a 2.2 GB download, once)." : "";
  $("hwLine").dataset.tip = `${card}; ${hw.ram_gb} GB of memory. ${hw.why}${how}${faster}`;
}
function howLong(kind, n) { // "about 11 s a photo here", plus the total for a batch
  const s = hw && hw.secs[kind];
  if (!s) return kind === "fast" ? "About a second a photo." : "A few seconds a photo with a suitable graphics card; not timed on this computer yet.";
  const total = s * n, each = s < 10 ? s.toFixed(1) : Math.round(s);
  return `About ${each} s a photo on this computer` +
    (n > 1 ? `: roughly ${total < 90 ? Math.round(total) + " s" : Math.round(total / 60) + " min"} for these ${n}.` : ".");
}
let askDone = null;
function chooseQuality(n) { // ask before any work starts; resolves to "best", "fast" or null (cancelled)
  $("askTitle").textContent = `How should ${n === 1 ? "this photo" : `these ${n} photos`} be cut out?`;
  $("askHw").textContent = hw ? $("hwLine").dataset.tip.split(". ")[0] + "." : "";
  $("askBest").textContent = "Follows hair, lashes and the face most closely. " + howLong("best", n) +
    (hw && hw.best === "no" ? " It probably cannot run on this computer; if so, Fast is used instead and you are told." : "");
  $("askFast").textContent = "Rougher around hair, so expect a little more touching up. " + howLong("fast", n);
  $("askWhy").textContent = hw ? hw.why : "";
  $("recBest").hidden = !hw || hw.recommend !== "best";
  $("recFast").hidden = !hw || hw.recommend !== "fast";
  const pick = prefs.qualityChosen ? prefs.quality : (hw ? hw.recommend : prefs.quality);
  document.querySelector(`input[name=askQ][value=${pick}]`).checked = true;
  $("askRemember").checked = false;
  $("askGo").textContent = n === 1 ? "Cut it out" : `Cut out ${n} photos`;
  $("ask").hidden = false;
  $("askGo").focus();
  return new Promise((res) => { askDone = res; });
}
function closeAsk(go) {
  if (!askDone) return;
  const quality = go ? document.querySelector("input[name=askQ]:checked").value : null;
  if (quality) {
    prefs.quality = quality; prefs.qualityChosen = true;
    if ($("askRemember").checked) prefs.askQuality = false;
    savePrefs(); showCutMode();
  }
  $("ask").hidden = true;
  askDone(quality); askDone = null;
}
$("askGo").onclick = () => closeAsk(true);
$("askCancel").onclick = () => closeAsk(false);
$("ask").addEventListener("click", (e) => { if (e.target === $("ask")) closeAsk(false); });
$("cutMode").addEventListener("change", (e) => {
  prefs.askQuality = e.target.value === "ask";
  if (!prefs.askQuality) { prefs.quality = e.target.value; prefs.qualityChosen = true; }
  savePrefs(); showCutMode();
});

async function addFiles(files) {
  files = files.filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp|heic)$/i.test(f.name));
  if (!files.length) return;
  const quality = prefs.askQuality ? await chooseQuality(files.length) : prefs.quality;
  if (!quality) return; // cancelled: nothing is processed
  let first = null, failed = 0, note = "";
  for (let i = 0; i < files.length; i++) {
    const text = `Cutting out ${i + 1} of ${files.length}…`;
    busy(text);
    const slow = setTimeout(() => busy(text + " The first time, the cut-out model is downloaded (up to 1 GB), so this can take a few minutes."), 30000);
    const fd = new FormData();
    fd.append("photo", files[i]); fd.append("quality", quality); fd.append("height_in", prefs.height);
    try {
      const it = await api("POST", "/api/items", fd);
      items.push(it); first = first || it; note = it.note || note; renderList();
    } catch (e) { failed++; note = e.message; }
    clearTimeout(slow);
  }
  busy(failed > 1 ? `${failed} photos could not be added. ${note}` : note, 8000);
  loadHardware(); // the timings just changed
  if (first && !cur && files.length - failed === 1) select(first); // one photo: straight into the editor
}
addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("drag"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("drag"); });
addEventListener("drop", (e) => { e.preventDefault(); document.body.classList.remove("drag"); addFiles([...e.dataTransfer.files]); });

/* ---------- canvas ---------- */
function resize() {
  const r = $("stage").getBoundingClientRect(), dpr = devicePixelRatio || 1;
  cv.width = Math.max(1, Math.round(r.width * dpr)); cv.height = Math.max(1, Math.round(r.height * dpr));
  draw();
}
new ResizeObserver(resize).observe($("stage"));
function fit() {
  if (!cur) return;
  const r = $("stage").getBoundingClientRect();
  view.s = Math.min(r.width / cur.w, r.height / cur.h) * 0.94;
  view.x = (r.width - cur.w * view.s) / 2; view.y = (r.height - cur.h * view.s) / 2;
  draw();
}
$("fit").onclick = fit;
function draw() { if (!raf) raf = requestAnimationFrame(render); }
function cutPts() {
  const c = cur.settings.cut;
  if (!c) return null;
  const p = c.map(([x, y]) => ({ x: x * cur.w, y: y * cur.h }));
  // the middle dot sits on the curve; p[1] is the pull point behind it
  const mid = { x: 0.25 * p[0].x + 0.5 * p[1].x + 0.25 * p[2].x, y: 0.25 * p[0].y + 0.5 * p[1].y + 0.25 * p[2].y };
  return { p, handles: [p[0], mid, p[2]] };
}
function render() {
  raf = 0;
  const dpr = devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!cur) return;
  ctx.setTransform(dpr * view.s, 0, 0, dpr * view.s, dpr * view.x, dpr * view.y);
  const px = 1 / view.s; // one screen pixel, in photo pixels
  // the photo and painted shape are shown straightened; the cut line and neckline already are
  ctx.save();
  ctx.translate(cur.w / 2, cur.h / 2); ctx.rotate(tiltRad()); ctx.translate(-cur.w / 2, -cur.h / 2);
  if (mode === "shape") { ctx.fillStyle = "#f4efe6"; ctx.fillRect(0, 0, cur.w, cur.h); }
  else if (photo) ctx.drawImage(photo, 0, 0);
  else { ctx.fillStyle = "#e9e4da"; ctx.fillRect(0, 0, cur.w, cur.h); } // the photo was deleted
  if (mode !== "photo") {
    if (tintStale || tintMode !== mode) {
      tctx.globalCompositeOperation = "copy"; tctx.drawImage(mask, 0, 0);
      tctx.globalCompositeOperation = "source-in";
      tctx.fillStyle = mode === "shape" ? "#d3cbbd" : "#2f7df6"; tctx.fillRect(0, 0, tint.width, tint.height);
      tintStale = false; tintMode = mode;
    }
    ctx.globalAlpha = mode === "shape" ? 1 : 0.5; ctx.drawImage(tint, 0, 0); ctx.globalAlpha = 1;
  }
  if (drag?.kind === "smooth") { // where the Smooth brush has been; it works when the button is let go
    ctx.beginPath(); ctx.moveTo(drag.pts[0].x, drag.pts[0].y);
    for (const q of drag.pts) ctx.lineTo(q.x + 0.01, q.y + 0.01);
    ctx.lineCap = ctx.lineJoin = "round"; ctx.lineWidth = drag.width;
    ctx.strokeStyle = "rgba(255,179,71,.4)"; ctx.stroke();
  }
  ctx.restore();
  if (prefs.grid) {
    const step = Math.min(cur.w, cur.h) / 8, lines = (from, pick) => {
      ctx.beginPath();
      for (let x = from(cur.w); x <= cur.w; x += pick(cur.w)) { ctx.moveTo(x, 0); ctx.lineTo(x, cur.h); }
      for (let y = from(cur.h); y <= cur.h; y += pick(cur.h)) { ctx.moveTo(0, y); ctx.lineTo(cur.w, y); }
      ctx.lineWidth = 2.4 * px; ctx.strokeStyle = "rgba(0,0,0,.35)"; ctx.stroke();
    };
    lines((n) => (n / 2) % step, () => step);
    ctx.lineWidth = 1 * px; ctx.strokeStyle = "rgba(255,255,255,.55)"; ctx.stroke();
    lines((n) => n / 2, (n) => n); // the two centre lines, stronger
    ctx.lineWidth = 1.4 * px; ctx.strokeStyle = "#7fd1ff"; ctx.stroke();
  }
  if (outlinePath && mode === "shape") {
    // grey = painted area that will not be cut (below the neckline, wisps); black = the cut piece
    ctx.fillStyle = "#111"; ctx.fill(outlinePath, "evenodd");
  } else if (outlinePath) {
    ctx.lineJoin = "round";
    ctx.lineWidth = 3.5 * px; ctx.strokeStyle = "rgba(0,0,0,.55)"; ctx.stroke(outlinePath);
    ctx.lineWidth = 1.6 * px; ctx.strokeStyle = "#ffb347"; ctx.stroke(outlinePath);
  }
  const c = cur.settings.cut_on && cutPts();
  if (c) {
    const [a, q, b] = c.p, L = a.x <= b.x ? a : b, R = a.x <= b.x ? b : a;
    ctx.beginPath(); ctx.moveTo(-1e5, L.y); ctx.lineTo(L.x, L.y);
    ctx.moveTo(a.x, a.y); ctx.quadraticCurveTo(q.x, q.y, b.x, b.y);
    ctx.moveTo(R.x, R.y); ctx.lineTo(1e5, R.y);
    ctx.setLineDash([7 * px, 5 * px]);
    ctx.lineWidth = 3 * px; ctx.strokeStyle = "rgba(0,0,0,.5)"; ctx.stroke();
    ctx.lineWidth = 1.5 * px; ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.setLineDash([]);
    if (tool === "cut") for (const h of c.handles) {
      ctx.beginPath(); ctx.arc(h.x, h.y, 7 * px, 0, 7);
      ctx.fillStyle = "#fff"; ctx.fill(); ctx.lineWidth = 2 * px; ctx.strokeStyle = "#f0a23b"; ctx.stroke();
    }
  }
  if (pointer && tool !== "cut" && !space) {
    ctx.beginPath(); ctx.arc(pointer.x, pointer.y, (+$("brush").value / 2) * px, 0, 7);
    ctx.lineWidth = 2.5 * px; ctx.strokeStyle = "rgba(0,0,0,.6)"; ctx.stroke();
    ctx.lineWidth = 1 * px; ctx.strokeStyle = "#fff"; ctx.stroke();
  }
}

function pt(e) {
  const r = cv.getBoundingClientRect();
  return { x: (e.clientX - r.left - view.x) / view.s, y: (e.clientY - r.top - view.y) / view.s };
}
function tiltRad() { return ((cur && +cur.settings.tilt_deg) || 0) * Math.PI / 180; }
function toPhoto(p) { // a point on the straightened picture -> the same spot on the stored photo
  const t = -tiltRad(), x = p.x - cur.w / 2, y = p.y - cur.h / 2;
  return { x: x * Math.cos(t) - y * Math.sin(t) + cur.w / 2, y: x * Math.sin(t) + y * Math.cos(t) + cur.h / 2 };
}
function dab(a, b) {
  mctx.globalCompositeOperation = tool === "add" ? "source-over" : "destination-out";
  mctx.strokeStyle = "#fff"; mctx.lineCap = mctx.lineJoin = "round";
  mctx.lineWidth = +$("brush").value / view.s;
  mctx.beginPath(); mctx.moveTo(a.x, a.y); mctx.lineTo(b.x + 0.01, b.y + 0.01); mctx.stroke();
  tintStale = true;
}
/* The Smooth brush. The shape under the stroke is blurred and cut again at half
   strength, which rounds off bumps and fills dips about the size of the brush;
   outside the stroke nothing moves, and the stroke's soft rim joins the two
   without a step. pts are photo pixels, width is the brush in photo pixels. */
function blurBox(a, w, h, r) { // one box blur pass each way, the edges repeated
  const t = new Float32Array(a.length), n = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const o = y * w; let s = 0;
    for (let i = -r; i <= r; i++) s += a[o + Math.min(w - 1, Math.max(0, i))];
    for (let x = 0; x < w; x++) {
      t[o + x] = s / n;
      s += a[o + Math.min(w - 1, x + r + 1)] - a[o + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let i = -r; i <= r; i++) s += t[Math.min(h - 1, Math.max(0, i)) * w + x];
    for (let y = 0; y < h; y++) {
      a[y * w + x] = s / n;
      s += t[Math.min(h - 1, y + r + 1) * w + x] - t[Math.max(0, y - r) * w + x];
    }
  }
}
function blur(a, w, h, sigma) { // three box passes come close to a true soft blur
  const r = Math.max(1, Math.round((Math.sqrt(4 * sigma * sigma + 1) - 1) / 2));
  for (let i = 0; i < 3; i++) blurBox(a, w, h, r);
}
function smoothStroke(pts, width) { // -> whether the shape changed
  const sigma = Math.max(1.5, width / 6), rim = Math.max(1, width / 10), pad = Math.ceil(width / 2 + 3 * sigma + 3);
  const x0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p.x)) - pad));
  const y0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p.y)) - pad));
  const x1 = Math.min(mask.width, Math.ceil(Math.max(...pts.map((p) => p.x)) + pad));
  const y1 = Math.min(mask.height, Math.ceil(Math.max(...pts.map((p) => p.y)) + pad));
  const w = x1 - x0, h = y1 - y0;
  if (w < 1 || h < 1) return false;
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const x = c.getContext("2d");
  x.strokeStyle = "#fff"; x.lineCap = x.lineJoin = "round"; x.lineWidth = width;
  x.beginPath(); x.moveTo(pts[0].x - x0, pts[0].y - y0);
  for (const p of pts) x.lineTo(p.x - x0 + 0.01, p.y - y0 + 0.01);
  x.stroke();
  const sd = x.getImageData(0, 0, w, h).data, md = mctx.getImageData(x0, y0, w, h), m = md.data;
  const wt = new Float32Array(w * h), was = new Float32Array(w * h), soft = new Float32Array(w * h);
  for (let i = 0; i < wt.length; i++) { wt[i] = sd[i * 4 + 3] / 255; was[i] = soft[i] = m[i * 4 + 3] > 127 ? 1 : 0; }
  blur(wt, w, h, rim); blur(soft, w, h, sigma);
  let changed = false;
  for (let i = 0; i < wt.length; i++) {
    const on = wt[i] * soft[i] + (1 - wt[i]) * was[i] > 0.5;
    if (on !== (was[i] === 1)) changed = true;
    m[i * 4] = m[i * 4 + 1] = m[i * 4 + 2] = 255; m[i * 4 + 3] = on ? 255 : 0;
  }
  if (changed) { mctx.putImageData(md, x0, y0); tintStale = true; }
  return changed;
}
function maskBlob() { // the painted shape as a small black-and-white PNG
  const c = document.createElement("canvas");
  c.width = mask.width; c.height = mask.height;
  const x = c.getContext("2d");
  x.fillStyle = "#000"; x.fillRect(0, 0, c.width, c.height);
  x.drawImage(mask, 0, 0);
  return new Promise((res) => c.toBlob(res, "image/png"));
}

/* ---------- history ----------
   One entry per step since the photo was opened: the shape (a PNG, a few tens
   of KB) and the settings. hist[hi] is where you are; later ones are undone. */
let hist = [], hi = -1;
const HIST_MAX = 100;
function pushHist(label, blob, settings) {
  hist.length = hi + 1; // a new step drops the undone ones
  hist.push({ label, blob, settings, t: new Date() });
  if (hist.length > HIST_MAX) hist.splice(1, 1); // the first entry always stays
  hi = hist.length - 1;
  renderHist();
}
async function startHist(label) {
  hist = []; hi = -1;
  pushHist(label, await maskBlob(), JSON.stringify(cur.settings));
}
function record(label) { // a step that changed settings only
  const it = cur, settings = JSON.stringify(it.settings);
  enqueue(async () => { if (it === cur && hi >= 0) pushHist(label, hist[hi].blob, settings); });
}
function commitMask(label) { // a brush stroke: remember it and save it
  const it = cur;
  enqueue(async () => {
    if (it !== cur) return; // the shared mask canvas now holds another photo
    const blob = await maskBlob();
    pushHist(label, blob, JSON.stringify(it.settings));
    const o = await save(it, blob);
    if (o) it.outline = o;
    if (it === cur) showOutline(); else renderList();
  });
}
function goTo(i, relative = false) { // relative: i steps from wherever we are when its turn comes
  const it = cur;
  enqueue(async () => {
    if (relative) i += hi; // worked out here, so quick repeated Undo presses each count
    if (it !== cur || i < 0 || i >= hist.length || i === hi) return;
    const st = hist[i], maskChanged = st.blob !== hist[hi].blob;
    hi = i;
    if (maskChanged) {
      putMask(await createImageBitmap(st.blob), it);
      await save(it, st.blob);
    }
    it.settings = JSON.parse(st.settings);
    const r = await save(it);
    if (r) it.outline = r.outline;
    if (it === cur) { fillPanel(); showOutline(); renderHist(); } else renderList();
  });
}
function renderHist() {
  $("undo").disabled = hi <= 0;
  $("redoStep").disabled = hi >= hist.length - 1;
  $("histBtn").textContent = hist.length > 1 ? `History (${hist.length - 1})` : "History";
  $("histList").innerHTML = hist.map((h, i) =>
    `<div class="h${i === hi ? " cur" : i > hi ? " undone" : ""}" data-i="${i}"><span>${i ? i + ". " : ""}${esc(h.label)}</span>` +
    `<small>${h.t.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}</small></div>`).reverse().join("");
}
function showHist(on) { $("hist").hidden = !on; $("histBtn").classList.toggle("on", on); }
$("histBtn").onclick = () => showHist($("hist").hidden);
$("histList").addEventListener("click", (e) => { const el = e.target.closest(".h"); if (el) goTo(+el.dataset.i); });
$("redoStep").onclick = () => goTo(1, true);
$("resetBtn").onclick = () => {
  if (!confirm("Put this photo back to its first automatic cut-out and starting settings? (History can still take you back while this photo is open.)")) return;
  const it = cur;
  busy("Putting it back…");
  enqueue(async () => {
    const r = await api("POST", `/api/items/${it.id}/reset`, { quality: prefs.quality });
    Object.assign(it, r, { name: it.name, done: it.done });
    if (it === cur) {
      await loadMask(it); fillPanel(); showOutline();
      pushHist("Reset to how it started", await maskBlob(), JSON.stringify(it.settings));
    } else renderList();
    busy(r.note || "", 8000);
  });
};
cv.addEventListener("contextmenu", (e) => e.preventDefault());
cv.addEventListener("pointerdown", (e) => {
  if (!cur) return;
  cv.setPointerCapture(e.pointerId);
  const p = pt(e);
  if (e.button !== 0 || space) { drag = { kind: "pan", cx: e.clientX, cy: e.clientY, x: view.x, y: view.y }; return; }
  if (tool === "cut") {
    const c = cutPts();
    if (!c) return;
    const i = c.handles.findIndex((h) => Math.hypot(h.x - p.x, h.y - p.y) < 16 / view.s);
    if (i >= 0) drag = { kind: "cut", i };
    else drag = { kind: "pan", cx: e.clientX, cy: e.clientY, x: view.x, y: view.y };
    return;
  }
  if (tool === "smooth") { drag = { kind: "smooth", pts: [toPhoto(p)], width: +$("brush").value / view.s }; draw(); return; }
  drag = { kind: "paint", last: toPhoto(p), label: tool === "add" ? "Add" : "Erase" };
  dab(drag.last, drag.last); draw();
});
cv.addEventListener("pointermove", (e) => {
  if (!cur) return;
  const p = pointer = pt(e);
  if (drag?.kind === "pan") { view.x = drag.x + e.clientX - drag.cx; view.y = drag.y + e.clientY - drag.cy; }
  else if (drag?.kind === "paint") {
    for (const ev of (e.getCoalescedEvents?.().length ? e.getCoalescedEvents() : [e])) {
      const q = toPhoto(pt(ev)); dab(drag.last, q); drag.last = q;
    }
  }
  else if (drag?.kind === "smooth") {
    for (const ev of (e.getCoalescedEvents?.().length ? e.getCoalescedEvents() : [e])) drag.pts.push(toPhoto(pt(ev)));
  }
  else if (drag?.kind === "cut") {
    const c = cur.settings.cut, f = [Math.min(1, Math.max(0, p.x / cur.w)), Math.min(1, Math.max(0, p.y / cur.h))];
    if (drag.i === 1) c[1] = [2 * f[0] - 0.5 * (c[0][0] + c[2][0]), 2 * f[1] - 0.5 * (c[0][1] + c[2][1])];
    else c[drag.i] = f;
  }
  draw();
});
function endDrag() {
  if (drag?.kind === "paint") commitMask(drag.label);
  if (drag?.kind === "smooth") {
    const changed = smoothStroke(drag.pts, drag.width);
    drag = null; draw(); // the stroke's highlight goes whether or not anything moved
    if (changed) commitMask("Smooth");
  }
  if (drag?.kind === "cut") { pushSettings(0); record("Neckline"); }
  drag = null;
}
cv.addEventListener("pointerup", endDrag);
cv.addEventListener("pointercancel", endDrag);
cv.addEventListener("pointerleave", () => { pointer = null; draw(); });
cv.addEventListener("wheel", (e) => {
  if (!cur) return;
  e.preventDefault();
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const s = Math.min(40, Math.max(0.05, view.s * Math.exp(-e.deltaY * 0.0015)));
  view.x = mx - (mx - view.x) * (s / view.s); view.y = my - (my - view.y) * (s / view.s); view.s = s;
  draw();
}, { passive: false });

function undo() { if (cur) goTo(-1, true); }
$("undo").onclick = undo;
$("close").onclick = () => select(null);
function setGrid(on) { prefs.grid = on; savePrefs(); $("gridBtn").classList.toggle("on", on); draw(); }
$("gridBtn").onclick = () => setGrid(!prefs.grid);
$("gridBtn").classList.toggle("on", prefs.grid);
function rotate(turns) {
  const it = cur;
  enqueue(async () => {
    const r = await api("POST", `/api/items/${it.id}/rotate`, { turns });
    Object.assign(it, r, { name: it.name, done: it.done }); // keep a rename that is still on its way
    if (it === cur) await openItem(it, ++loadToken); else renderList();
  });
}
$("rotL").onclick = () => rotate(-1);
$("rotR").onclick = () => rotate(1);

function setTool(t) {
  tool = t;
  if (t === "cut" && cur && !cur.settings.cut_on) { cur.settings.cut_on = true; $("cutOn").checked = true; pushSettings(0); record("Neckline on"); }
  document.querySelectorAll("[data-tool]").forEach((b) => b.classList.toggle("on", b.dataset.tool === tool));
  $("brush").disabled = t === "cut";
  cv.style.cursor = t === "cut" ? "grab" : "none";
  draw();
}
function setMode(m) {
  mode = m;
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === mode));
  draw();
}
document.querySelectorAll("[data-tool]").forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));
document.querySelectorAll("[data-view]").forEach((b) => (b.onclick = () => setMode(b.dataset.view)));
$("brush").addEventListener("input", draw);

addEventListener("keydown", (e) => {
  if (/^(text|number|select-one)$/.test(e.target.type || "")) return;
  if (e.key === "Escape" && !$("ask").hidden) { closeAsk(false); return; }
  if (e.key === "Enter" && !$("ask").hidden) { closeAsk(true); return; }
  if (e.key === "Escape" && !$("help").hidden) { showHelp(false); return; }
  if (e.key === "Escape" && !$("hist").hidden) { showHist(false); return; }
  if (e.key === "Escape" && cur) { select(null); return; }
  if (e.code === "Space") { space = true; e.preventDefault(); draw(); return; }
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && (k === "y" || (k === "z" && e.shiftKey))) { e.preventDefault(); if (cur) goTo(1, true); }
  else if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); undo(); }
  else if (e.ctrlKey || e.metaKey || e.altKey) return;
  else if (k === "g") setGrid(!prefs.grid);
  else if (k === "f") fit();
  else if (k === "b") setTool("add");
  else if (k === "e") setTool("erase");
  else if (k === "s") setTool("smooth");
  else if (k === "n") setTool("cut");
  else if (k === "[" || k === "]") {
    const b = $("brush");
    b.value = Math.round(+b.value * (k === "]" ? 1.25 : 0.8) + (k === "]" ? 1 : -1));
    draw();
  }
});
addEventListener("keyup", (e) => { if (e.code === "Space") { space = false; draw(); } });

/* ---------- hover tips ----------
   Anything with data-tip explains itself when the mouse rests on it. */
let tipTimer = 0, tipFor = null;
function hideTip() { clearTimeout(tipTimer); tipFor = null; $("tip").hidden = true; }
function showTip(el) {
  const tip = $("tip");
  tip.textContent = el.dataset.tip;
  tip.hidden = false;
  const r = el.getBoundingClientRect(), t = tip.getBoundingClientRect();
  let y = r.bottom + 8;
  if (y + t.height > innerHeight - 8) y = r.top - t.height - 8; // no room below: go above
  tip.style.left = Math.min(innerWidth - t.width - 8, Math.max(8, r.left + r.width / 2 - t.width / 2)) + "px";
  tip.style.top = Math.max(8, y) + "px";
}
document.addEventListener("mouseover", (e) => {
  const el = e.target.closest ? e.target.closest("[data-tip]") : null;
  if (el === tipFor) return;
  hideTip();
  if (!el) return;
  tipFor = el;
  tipTimer = setTimeout(() => showTip(el), 450);
});
for (const ev of ["mousedown", "keydown", "wheel", "scroll"]) document.addEventListener(ev, hideTip, true);
document.addEventListener("mouseleave", hideTip);

/* ---------- help ---------- */
function showHelp(on) {
  $("help").hidden = !on;
  if (!on && !prefs.seenHelp) { prefs.seenHelp = true; savePrefs(); }
}
$("helpBtn").onclick = () => showHelp(true);
$("helpClose").onclick = () => showHelp(false);
$("help").addEventListener("click", (e) => { if (e.target === $("help")) showHelp(false); });
if (!prefs.seenHelp) showHelp(true); // the first time the app is opened
showCutMode();

/* ---------- start ---------- */
setTool("add"); setMode("overlay");
(async () => {
  try { items = await api("GET", "/api/items"); } catch (e) { busy(e.message); }
  loadHardware();
  showBackup();
  loadFonts(); // not awaited: looking through the computer's fonts can take a few seconds
  renderList();
  fromHash();
})();
async function loadFonts() {
  let r;
  try { r = await api("GET", "/api/fonts"); } catch { return; }
  fonts = r.fonts;
  $("letterSec").hidden = !fonts.length; // no usable font on this computer: no lettering
  const list = (pick) => fonts.filter(pick).map((f) => `<option value="${esc(f.key)}">${esc(f.label)}</option>`).join("");
  const groups = `<optgroup label="Suggested">${list((f) => f.suggested)}</optgroup>` +
    `<optgroup label="All fonts on this computer">${list(() => true)}</optgroup>`;
  $("font").innerHTML = groups;
  $("font2").innerHTML = `<option value="">Same as the name</option>` + groups;
  const known = (k) => fonts.some((f) => f.key === k);
  if (!known(prefs.font)) prefs.font = r.old[prefs.font] || r.default || ""; // a choice from an earlier version
  if (prefs.font2 && !known(prefs.font2)) prefs.font2 = "";
  if (cur) { fillOptions(); refreshPreview(); }
}
function fromHash() {
  const it = items.find((i) => "#" + i.id === location.hash);
  if (it !== (cur || undefined)) select(it || null);
}
addEventListener("popstate", fromHash);
