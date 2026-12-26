"use strict";

const examples = new Map([
  ["CC1CCC(C(C)C)C(O)C1", "Menthol"],
  ["COc1cc(C=O)ccc1O", "Vanillin"],
  ["C=C(C)C1CC=C(C)CC1", "Limonene"],
  ["CC(C)=CCCC(C)=CCO", "Geraniol"],
]);

// The first nine positions refer to the cutouts on the 3 × 3 ingredient sheet.
const ingredients = {
  mint:    ["0% 0%",    "#e7f6ee", "#087754", "#129768"],
  herbal:  ["50% 0%",   "#f0f5e5", "#526f22", "#799d38"],
  cooling: ["100% 0%",  "#e9f5fc", "#246b98", "#459bcc"],
  vanilla: ["0% 50%",   "#fcf3df", "#92621b", "#c18b36"],
  sweet:   ["50% 50%",  "#fcedf0", "#ab4764", "#d66b89"],
  creamy:  ["100% 50%", "#faf4e8", "#876530", "#bc904a"],
  citrus:  ["0% 100%",  "#fff2da", "#a3540a", "#ed9229"],
  floral:  ["50% 100%", "#fbe9ee", "#a44865", "#d7718e"],
  apple:   ["100% 100%","#ffefeb", "#ac4b3c", "#d96b57"],
};
const palettes = [ingredients.mint, ingredients.herbal, ingredients.cooling];
const el = id => document.getElementById(id);
const field = el("smiles");
const panel = el("panel");
const recent = new Map();
let result;
let copyTimer;
const titleCase = word => word.charAt(0).toUpperCase() + word.slice(1);
const formatScore = value => value.toFixed(Math.abs(value) < .01 ? 3 : 2);
const percent = value => (value * 100).toFixed(2) + "%";

function child(parent, tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

// Give less common notes their own line motif instead of an unrelated photo.
function motif(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "abstract");
  svg.setAttribute("viewBox", "0 0 120 120");
  svg.setAttribute("aria-hidden", "true");
  const seed = [...name].reduce((a, b) => a + b.charCodeAt(0), 0);
  const steps = 20 + seed % 13;
  for (let i = 0; i < steps; i++) {
    const petal = document.createElementNS(ns, "ellipse");
    petal.setAttribute("cx", "60");
    petal.setAttribute("cy", "40");
    petal.setAttribute("rx", 12 + seed % 14);
    petal.setAttribute("ry", "32");
    petal.setAttribute("fill", "none");
    petal.setAttribute("stroke", "currentColor");
    petal.setAttribute("stroke-width", ".8");
    petal.setAttribute("transform", "rotate(" + (360 * i / steps) + " 60 60)");
    svg.append(petal);
  }
  return svg;
}

function renderNote(note, rank) {
  const item = child(el("cards"), "li", "", "note");
  const art = ingredients[note.name];
  const [position, wash, accent, fill] = art || palettes[rank];
  item.style.setProperty("--wash", wash);
  item.style.setProperty("--accent", accent);
  item.style.setProperty("--fill", fill);
  child(item, "h3", titleCase(note.name));
  if (art) {
    const picture = child(item, "div", "", "picture");
    picture.style.setProperty("--pos", position);
    picture.setAttribute("aria-hidden", "true");
  } else {
    item.append(motif(note.name));
  }
  const score = child(item, "div", "", "score");
  child(score, "strong", formatScore(note.score));
  child(score, "span", "model score");
  const bar = child(item, "div", "", "track");
  const maximum = Math.max(1, result.notes[0].score);
  child(bar, "i").style.width = (Math.max(0, note.score) / maximum * 100) + "%";
}

function showError(message) {
  el("problem").textContent = message;
  el("problem").hidden = !message;
  field.setAttribute("aria-invalid", String(Boolean(message)));
}

function syncInput() {
  const input = field.value.trim();
  showError("");
  el("clear").hidden = !field.value;
  el("results").hidden = !result || result.input !== input;
  for (const button of el("examples").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.value === input));
  }
}

function resetCopy() {
  clearTimeout(copyTimer);
  el("copy").querySelector("use").setAttribute("href", "#icon-copy");
  el("copy").querySelector("span").textContent = "Copy results";
}

function run(input, remember = true) {
  input = input.trim();
  field.value = input;
  field.scrollLeft = 0;
  if (typeof globalThis.predictScent !== "function") {
    showError("The model could not load. Open the complete preview file and try again.");
    return;
  }
  let prediction;
  try {
    prediction = globalThis.predictScent(input);
  } catch (error) {
    syncInput();
    el("results").hidden = true;
    showError(error.message);
    field.focus();
    return;
  }
  result = { input, name: examples.get(input), ...prediction };
  if (remember) {
    recent.delete(input);
    recent.set(input, result);
    if (recent.size > 20) recent.delete(recent.keys().next().value);
  }
  syncInput();
  resetCopy();
  el("for").textContent = result.name ? "for " + result.name : "";
  el("cards").replaceChildren();
  result.notes.forEach(renderNote);
  el("training").hidden = !result.trainingMatch;
  el("unfamiliar").hidden = !result.lowSimilarity;
  if (remember) {
    el("announce").textContent = "Predicted notes. " + summary() + " " + warning();
    requestAnimationFrame(() => {
      const results = el("results");
      if (results.getBoundingClientRect().bottom > window.innerHeight) {
        results.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" });
      }
    });
  }
}

function warning() {
  if (result.trainingMatch) return el("training").textContent;
  if (result.lowSimilarity) return el("unfamiliar").textContent;
  return "";
}

function summary() {
  return result.notes.map(n => titleCase(n.name) + " " + formatScore(n.score)).join(", ");
}

function historyList() {
  const list = el("recents");
  list.replaceChildren();
  el("clear-history").hidden = recent.size === 0;
  if (!recent.size) child(list, "p", "No predictions yet. Try an example or enter your own SMILES string.", "aside");
  for (const [input, item] of [...recent].reverse()) {
    const button = child(list, "button", "", "recent");
    child(button, "strong", item.name || input);
    child(button, "span", item.notes.map(n => titleCase(n.name)).join(" · "));
    button.addEventListener("click", () => { panel.close(); run(input); });
  }
  el("clear-history").onclick = () => { recent.clear(); historyList(); };
}

function showDialog(key) {
  const titles = {
    guide: "How it works", smiles: "What is a SMILES string?", model: "Model details",
    scores: "Reading your scores", history: "Prediction history", copy: "Copy results",
  };
  el("panel-title").textContent = titles[key];
  el("panel-body").replaceChildren(el(key + "-template").content.cloneNode(true));
  if (key === "scores") {
    el("closest").textContent = result.similarity.toFixed(2);
    for (const note of result.notes) {
      const row = child(el("breakdown"), "div", "", "breakdown-row");
      child(row, "strong", titleCase(note.name) + " · " + formatScore(note.score));
      child(row, "span", note.count + " of 15 have this label");
    }
  }
  if (key === "model" && globalThis.scentMetrics) {
    const { all, connected } = globalThis.scentMetrics;
    el("hit-rate").textContent = percent(all.hit3);
    el("precision").textContent = percent(all.precision3);
    el("test-count").textContent = all.hits + " of " + all.molecules;
    el("top-one").textContent = percent(all.top1);
    el("single-count").textContent = connected.hits + " of " + connected.molecules;
  }
  if (key === "history") historyList();
  panel.showModal();
  panel.scrollTop = 0;
}

el("copy").addEventListener("click", async () => {
  const current = result;
  const text = [
    "ScentSense AI" + (result.name ? " · " + result.name : ""),
    result.input, summary(), "Model scores rank the notes and do not measure probability or intensity.",
    warning(),
  ].filter(Boolean).join("\n");
  try {
    await navigator.clipboard.writeText(text);
    if (result !== current) return;
    resetCopy();
    el("copy").querySelector("use").setAttribute("href", "#icon-check");
    el("copy").querySelector("span").textContent = "Copied";
    el("announce").textContent = "Results copied.";
    copyTimer = setTimeout(resetCopy, 2000);
  } catch {
    showDialog("copy");
    el("manual-copy").value = text;
    el("manual-copy").select();
  }
});

function setMenu(open) {
  el("navigation").classList.toggle("visible", open);
  el("menu").setAttribute("aria-expanded", String(open));
  el("menu").querySelector("use").setAttribute("href", open ? "#icon-x" : "#icon-menu");
}

el("menu").onclick = () => setMenu(el("menu").getAttribute("aria-expanded") !== "true");
document.addEventListener("click", event => {
  if (!event.target.closest("#menu")) setMenu(false);
  const trigger = event.target.closest("[data-dialog]");
  if (trigger) showDialog(trigger.dataset.dialog);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && el("menu").getAttribute("aria-expanded") === "true") {
    setMenu(false);
    el("menu").focus();
  }
});
panel.querySelector(".close").onclick = () => panel.close();
panel.onclick = event => { if (event.target === panel) panel.close(); };

for (const [value, name] of examples) {
  const button = child(el("examples"), "button", name);
  button.value = value;
  button.onclick = () => run(value);
}
field.addEventListener("input", syncInput);
el("clear").onclick = () => { field.value = ""; syncInput(); field.focus(); };
el("form").onsubmit = event => { event.preventDefault(); run(field.value); };
run(field.value, false);
