const MODEL_COLOURS = ["--vehicles", "--people", "--ink"];
const CROWD = 25; // with more boxes than this, names would hide the photo
const GROUPS = {
  people: { title: "People", names: ["person"] },
  animals: { title: "Animals", names: ["bird", "cat", "cow", "dog", "horse", "sheep"] },
  vehicles: { title: "Vehicles", names: ["aeroplane", "bicycle", "boat", "bus", "car", "motorbike", "train"] },
  indoor: { title: "Indoor", names: ["bottle", "chair", "diningtable", "pottedplant", "sofa", "tvmonitor"] },
};
const NICE = { diningtable: "dining table", pottedplant: "potted plant", tvmonitor: "TV" };
const LOWEST = 0.05; // ask once for everything; the slider then filters without a new request

const $ = (id) => document.getElementById(id);
const nice = (name) => NICE[name] ?? name;
const groupOf = (name) => Object.keys(GROUPS).find((key) => GROUPS[key].names.includes(name));
const colour = (name) => `--c: var(--${groupOf(name)})`;
const percent = (value) => `${Math.round(value * 100)}%`;
const count = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;

/** Make an element. Text is always set as text, never as HTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

function bar(label, share, value, style) {
  return el("div", { class: "bar", style }, el("b", {}, label), el("i", { style: `--w: ${share * 100}%` }), el("em", {}, value));
}

async function getJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "The server could not read this photo.");
  return body;
}

/* ---------- Photo ---------- */

let photo = null;
let found = null;
let request = 0;

async function look(file = photo) {
  if (!file) return;
  const current = ++request;
  const stage = $("stage");
  $("message").hidden = true;
  stage.classList.add("working");
  if (found) $("summary").textContent = "Looking…";
  stage.setAttribute("aria-busy", "true");
  try {
    const form = new FormData();
    form.append("file", file);
    const query = new URLSearchParams({ confidence: LOWEST, closer: $("closer").checked });
    const model = document.querySelector("#models :checked")?.value;
    if (model) query.set("model", model);
    const answer = await getJson(`predict?${query}`, { method: "POST", body: form });
    if (current !== request) return; // a newer photo was chosen meanwhile
    URL.revokeObjectURL($("photo").src);
    $("photo").src = URL.createObjectURL(file);
    $("frame").style.setProperty("--ratio", answer.width / answer.height);
    photo = file;
    found = answer;
    $("welcome").hidden = true;
    $("result").hidden = false;
    showFound();
  } catch (error) {
    if (current !== request) return;
    if (found) showFound();
    const offline = error instanceof TypeError;
    $("message").textContent = offline ? "I can't reach the server. Check that it is running, then try again." : `${error.message}. Try another photo.`;
    $("message").hidden = false;
  } finally {
    if (current === request) {
      stage.classList.remove("working");
      stage.removeAttribute("aria-busy");
    }
  }
}

/** While `target` is pointed at, show only these boxes. */
function onPoint(target, picked) {
  const pick = (on) => () => {
    $("boxes").classList.toggle("picking", on);
    for (const node of picked) node.classList.toggle("picked", on);
  };
  target.addEventListener("pointerenter", pick(true));
  target.addEventListener("pointerleave", pick(false));
  target.addEventListener("focus", pick(true));
  target.addEventListener("blur", pick(false));
}

function row(content, boxes) {
  const item = el("li", { tabindex: 0 }, content);
  onPoint(item, boxes);
  if (boxes.length === 1) onPoint(boxes[0], [...boxes, item]);
  return item;
}

function showFound() {
  const limit = $("limit").value / 100;
  $("limitText").textContent = percent(limit);
  const { width, height, inference_ms } = found;
  const things = found.detections.filter((d) => d.confidence >= limit).sort((a, b) => b.confidence - a.confidence);

  $("summary").textContent = things.length ? `I spotted ${count(things.length, "thing")}` : "Nothing I know in here";
  $("timing").textContent = things.length ? `It took ${inference_ms < 1000 ? `${Math.round(inference_ms)} ms` : `${(inference_ms / 1000).toFixed(1)} seconds`}.` : "Move the slider left to see my guesses.";

  const crowded = things.length > CROWD;
  const boxes = things.map((thing) => {
    const [x1, y1, x2, y2] = thing.box;
    const place = `left:${(x1 / width) * 100}%;top:${(y1 / height) * 100}%;width:${((x2 - x1) / width) * 100}%;height:${((y2 - y1) / height) * 100}%`;
    // Keep labels inside the photo
    const side = `${y1 / height < 0.07 ? " low" : ""}${x1 / width > 0.8 ? " right" : ""}`;
    return el("div", { class: `box${side}`, style: `${colour(thing.name)};${place}` }, el("span", {}, `${nice(thing.name)}${crowded ? ` ${percent(thing.confidence)}` : ""}`));
  });

  // One row per thing, or one row per kind when there are too many to read
  const kinds = [...new Set(things.map((thing) => thing.name))];
  const amount = (name) => things.filter((thing) => thing.name === name).length;
  const most = Math.max(...kinds.map(amount));
  const rows = crowded
    ? kinds.map((name) => row(bar(nice(name), amount(name) / most, String(amount(name)), colour(name)), boxes.filter((_, i) => things[i].name === name)))
    : things.map((thing, i) => row(bar(nice(thing.name), thing.confidence, percent(thing.confidence), colour(thing.name)), [boxes[i]]));
  if (crowded) boxes.forEach((box) => onPoint(box, [box]));

  // Small boxes last, so a big box never covers them
  boxes.sort((a, b) => parseFloat(b.style.width) * parseFloat(b.style.height) - parseFloat(a.style.width) * parseFloat(a.style.height));
  $("boxes").classList.remove("picking");
  $("boxes").classList.toggle("crowded", crowded);
  $("boxes").replaceChildren(...boxes);
  $("list").replaceChildren(...rows);
  if (!crowded) separateLabels(boxes);
}

/** If a label covers an earlier one, move it below its box. */
function separateLabels(boxes) {
  const placed = [];
  for (const box of boxes) {
    const area = () => box.firstChild.getBoundingClientRect();
    const hits = (a) => placed.some((b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom);
    if (hits(area())) {
      box.classList.add("under");
      if (hits(area())) box.classList.remove("under");
    }
    placed.push(area());
  }
}

/* ---------- Models ---------- */

const short = (version) => version.replace("base-yolo", "YOLO");

function showChoice(models) {
  const options = models.map(({ version, current }) => {
    const input = el("input", { type: "radio", name: "model", value: version });
    input.checked = current;
    input.addEventListener("change", () => look());
    return el("label", {}, input, el("span", {}, short(version)));
  });
  $("models").append(...options);
  $("models").hidden = models.length < 2;
}

function accuracyRow(name, values, attributes = {}) {
  const at = values.map((value) => value * 100);
  const line = el("i", { style: `left:${Math.min(...at)}%;width:${Math.max(...at) - Math.min(...at)}%` });
  const dots = at.map((value, i) => el("b", { style: `--at:${value}%;--c:var(${MODEL_COLOURS[i]})` }));
  return el("tr", attributes,
    el("th", { scope: "row" }, name),
    el("td", { "aria-hidden": "true" }, el("div", { class: "track" }, line, ...dots)),
    ...at.map((value) => el("td", { class: "number" }, String(Math.round(value)))));
}

function showAccuracy(models) {
  if (!$("accuracy")) return; // the section is switched off in index.html
  const rated = models.filter((model) => model.metrics?.ap_per_class).slice(0, MODEL_COLOURS.length);
  if (!rated.length) {
    $("accuracyNote").textContent = "No scores yet. Release a model to measure it.";
    return;
  }
  const best = rated.reduce((a, b) => (a.metrics.map50_95 > b.metrics.map50_95 ? a : b));
  const fastest = rated.reduce((a, b) => (a.metrics.latency_ms < b.metrics.latency_ms ? a : b));
  const speed = (model) => `${Math.round(model.metrics.latency_ms)} ms per photo`;
  $("accuracyNote").textContent =
    `Scores out of 100 (mAP50-95) on ${count(best.metrics.images, "photo")} that weren't used for training. ` +
    (best === fastest ? `${short(best.version)} is the most accurate and needs ${speed(best)}.` : `${short(best.version)} is more accurate but needs ${speed(best)}; ${short(fastest.version)} needs ${speed(fastest)}.`);
  const names = Object.keys(best.metrics.ap_per_class).sort((a, b) => best.metrics.ap_per_class[b] - best.metrics.ap_per_class[a]);
  const heads = rated.map((model, i) => el("th", { class: "number", scope: "col" }, el("span", { class: "swatch", style: `--c:var(${MODEL_COLOURS[i]})` }), short(model.version).replace("YOLO", "")));
  $("accuracy").replaceChildren(
    el("table", { class: "accuracy" },
      el("thead", {}, el("tr", {}, el("td"), el("td", { "aria-hidden": "true" }, el("div", { class: "scale" }, el("span", {}, "0"), el("span", {}, "50"), el("span", {}, "100"))), ...heads)),
      el("tbody", {},
        accuracyRow("Overall", rated.map((model) => model.metrics.map50_95), { class: "overall" }),
        ...names.map((name) => accuracyRow(nice(name), rated.map((model) => model.metrics.ap_per_class[name] ?? 0))))));
}

async function loadModels() {
  try {
    const models = await getJson("models");
    showChoice(models);
    showAccuracy(models);
  } catch {
    if ($("accuracyNote")) $("accuracyNote").textContent = "I can't reach the server. Check that it is running, then reload this page.";
  }
}

/* ---------- Events ---------- */

$("file").addEventListener("change", (event) => {
  if (event.target.files[0]) look(event.target.files[0]);
  event.target.value = ""; // so the same photo can be chosen again
});
$("limit").addEventListener("input", showFound);
$("closer").addEventListener("change", (event) => {
  $("limit").value = event.target.checked ? 15 : 25; // tiny things always look less certain
  look();
});
addEventListener("dragover", (event) => {
  event.preventDefault();
  $("stage").classList.add("dragging");
});
addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) $("stage").classList.remove("dragging");
});
addEventListener("drop", (event) => {
  event.preventDefault();
  $("stage").classList.remove("dragging");
  if (event.dataTransfer.files[0]) look(event.dataTransfer.files[0]);
});
addEventListener("paste", (event) => {
  if (event.clipboardData.files[0]) look(event.clipboardData.files[0]);
});

loadModels();
