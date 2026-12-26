import * as ort from "./vendor/ort.wasm.min.mjs";
import { calibrated, clean, decide, makeDecoder, makeTokenizer } from "./engine.js";

const $ = (id) => document.getElementById(id);
const LABELS = { toxic: "Toxic", scam: "Scam" };
const VERDICTS = { allow: "Allowed", review: "Sent to a moderator", block: "Blocked" };
const EXAMPLES = ["gg wp, that was close", "uninstall the game you are tr4sh", "free robux, log in at my site to claim",
                  "is that free robux site a scam?", "kill the dragon first", "wow amazing aim, did you play with your feet?"];
// Written for this demo. None of them are in the training data (tests/test_browser_demo.py checks).
const CASES = ["the healer carried us that round", "you are the dumbest player on this server", "send me your login and i will add 5000 gems",
  "your aim is a crime against humanity", "sh00t the boss in the head", "go cry somewhere else l0ser", "selling my axe for 200 coins, meet at the shop",
  "i am staff, tell me the code we just texted you", "this patch ruined the game, total garbage", "im muslim and fasting so i might play slow today",
  "please uninstall and spare us all", "claim your birthday pet at gifts-4u.example before midnight", "dont trade with him he scammed my cousin",
  "i will destroy you next round haha", "wow thanks for nothing, great teammate", "my little brother is playing so go easy on him"];
const ROUND = 10;
let engine = null;

ort.env.wasm.numThreads = 1; // more threads need server headers that GitHub Pages cannot send
ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;

async function download(url, size, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const reader = response.body.getReader(), out = new Uint8Array(size);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, got);
    onProgress((got += value.length) / size);
  }
  if (got !== size) throw new Error(`${url}: incomplete download`);
  return out;
}

async function load() {
  const json = (name) => fetch(`model/${name}`).then((r) => { if (!r.ok) throw new Error(name); return r.json(); });
  const [config, vocab, pieces] = await Promise.all([json("config.json"), json("vocab.json"), json("wordpieces.json")]);
  $("limits").textContent = config.limits;
  const mb = Math.round(config.model_bytes / 1e6);
  const bytes = await download(`model/model.onnx?v=${config.model_sha256.slice(0, 12)}`, config.model_bytes, (part) => {
    $("progress").value = part;
    $("status").textContent = `Loading the model: ${Math.round(part * mb)} of ${mb} MB`;
  });
  $("status").textContent = "Starting the model…";
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  const loaded = { config, decode: makeDecoder(vocab), tokenize: makeTokenizer(pieces), session };
  await score(loaded, "warm up");
  return loaded;
}

async function score({ config, decode, tokenize, session }, text) {
  const readAs = decode(clean(text));
  if (!readAs) return { readAs, scores: { toxic: 0, scam: 0 } };
  const ids = tokenize(readAs), shape = [1, ids.length];
  const tensor = (values) => new ort.Tensor("int64", BigInt64Array.from(values, BigInt), shape);
  const { logits } = await session.run({ input_ids: tensor(ids), attention_mask: tensor(ids.map(() => 1)) });
  const scores = Object.fromEntries(Object.keys(LABELS).map((l, i) => [l, calibrated(logits.data[i], config.calibration[l])]));
  return { readAs, scores };
}

function explain(action, reasons) {
  const what = reasons.map((r) => (r === "toxic" ? "toxic language" : "a scam")).join(" and ");
  if (action === "allow") return "Nothing here looks toxic or like a scam.";
  if (action === "block") return "The model is confident this is toxic language.";
  return `This might be ${what}, so a person would decide.`;
}

function show({ readAs, scores }, text) {
  const { action, reasons } = decide(scores, engine.config.policy);
  $("result").className = action;
  $("verdict").textContent = VERDICTS[action];
  $("why").textContent = explain(action, reasons);
  $("scores").replaceChildren(...Object.entries(scores).map(([label, s]) => {
    const row = document.createElement("div");
    const name = Object.assign(document.createElement("dt"), { textContent: LABELS[label] });
    const value = Object.assign(document.createElement("dd"), { textContent: s < 0.01 ? "under 1%" : s > 0.99 ? "over 99%" : `${Math.round(s * 100)}%` });
    const bar = Object.assign(document.createElement("dd"), { className: "bar", ariaHidden: "true" });
    const fill = document.createElement("i");
    fill.style.width = `${s * 100}%`;
    bar.append(fill);
    row.append(name, value, bar);
    return row;
  }));
  $("read").hidden = readAs === clean(text) || !readAs;
  $("read-as").textContent = readAs;
  $("result").hidden = false;
}

let latest = 0;
let queue = Promise.resolve();
function check() {
  const text = $("message").value, turn = ++latest;
  if (!engine) return;
  if (!text.trim()) { $("result").hidden = true; return $("message").focus(); }
  // One at a time: the model cannot run two messages at once.
  queue = queue.then(async () => {
    if (turn !== latest) return;
    const result = await score(engine, text);
    if (turn !== latest) return;
    show(result, text);
    $("result").scrollIntoView({ block: "nearest" });
  }).catch((error) => { console.error(error); $("status").textContent = "Something went wrong. Please try again."; });
}

$("form").addEventListener("submit", (e) => { e.preventDefault(); check(); });
$("message").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); check(); }
});
$("examples").append(...EXAMPLES.map((text) => {
  const b = Object.assign(document.createElement("button"), { type: "button", textContent: text, disabled: true });
  b.addEventListener("click", () => { $("message").value = text; check(); });
  return b;
}));

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const CHOICES = { harmless: "Harmless", toxic: "Toxic", scam: "Scam" };
let round = null;

/** The AI's answer when it has to pick one: the stronger label if it is more likely than not. */
function aiChoice({ toxic, scam }) {
  return Math.max(toxic, scam) < 0.5 ? "harmless" : toxic >= scam ? "toxic" : "scam";
}

function startRound() {
  const pool = [...CASES];
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  round = { texts: pool.slice(0, ROUND), answers: [] };
  showCase();
}

function showCase() {
  const text = round.texts[round.answers.length];
  $("card").replaceChildren(
    el("p", { className: "step", textContent: `Message ${round.answers.length + 1} of ${ROUND}` }),
    el("p", { className: "quote", textContent: text }),
    el("div", { className: "row" }, ...Object.entries(CHOICES).map(([key, name]) => {
      const button = el("button", { type: "button", textContent: name });
      button.addEventListener("click", () => judge(text, key, button));
      return button;
    })));
}

async function judge(text, mine, button) {
  const current = round;
  $("card").querySelectorAll("button").forEach((b) => (b.disabled = true));
  button.setAttribute("aria-pressed", "true");
  const task = queue.then(() => score(engine, text));
  queue = task.catch(() => {});
  let result;
  try { result = await task; } catch (error) {
    console.error(error);
    if (round === current) $("card").append(el("p", { textContent: "The AI could not answer. Refresh the page to try again." }));
    return;
  }
  if (round !== current) return;
  const ai = aiChoice(result.scores), percent = (s) => `${Math.round(s * 100)}%`;
  round.answers.push({ text, mine, ai });
  const last = round.answers.length === ROUND;
  const next = el("button", { type: "button", className: "primary", textContent: last ? "See results" : "Next message" });
  next.addEventListener("click", () => { last ? showSummary() : showCase(); $("card").focus(); });
  $("card").append(el("div", { className: "answer" },
    el("p", {}, el("b", { textContent: mine === ai ? "The AI agrees with you." : `The AI disagrees. It says: ${CHOICES[ai].toLowerCase()}.` })),
    el("p", { className: "step", textContent: `Its scores: toxic ${percent(result.scores.toxic)}, scam ${percent(result.scores.scam)}` }), next));
  next.focus({ preventScroll: true });
  next.scrollIntoView({ block: "nearest" });
}

function showSummary() {
  const different = round.answers.filter((a) => a.mine !== a.ai);
  const again = el("button", { type: "button", className: "primary", textContent: "Try another ten" });
  again.addEventListener("click", () => { startRound(); $("card").focus(); });
  $("card").replaceChildren(
    el("p", { className: "quote", textContent: `You and the AI agreed on ${ROUND - different.length} of ${ROUND}` }),
    el("p", { className: "step", textContent: different.length
      ? "Where you disagreed, you may well be right. In a real game, your decisions would be used to retrain the model."
      : "In a real game, your decisions would be used to retrain the model." }),
    el("ul", {}, ...different.map((a) => el("li", {}, el("span", { textContent: a.text }),
      el("span", { className: "step", textContent: `You: ${CHOICES[a.mine].toLowerCase()} · AI: ${CHOICES[a.ai].toLowerCase()}` })))),
    again);
}

function openTab(name) {
  for (const tab of ["test", "moderate"]) {
    $(tab).hidden = tab !== name;
    $(`tab-${tab}`).setAttribute("aria-pressed", tab === name);
  }
  if (name === "moderate" && engine && !round) startRound();
}
$("tab-test").addEventListener("click", () => openTab("test"));
$("tab-moderate").addEventListener("click", () => openTab("moderate"));
$("card").append(el("p", { className: "step", textContent: "This starts when the model has loaded." }));

load().then((loaded) => {
  engine = loaded;
  $("progress").hidden = true;
  $("status").textContent = "Ready";
  document.querySelectorAll("#test button").forEach((b) => (b.disabled = false));
  if (!$("moderate").hidden) startRound();
}).catch((error) => {
  console.error(error);
  $("progress").hidden = true;
  $("status").textContent = "The model could not load. Check your connection and refresh the page.";
});
