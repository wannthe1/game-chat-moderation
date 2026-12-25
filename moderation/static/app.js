"use strict";
const $ = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en");
const LABEL = { allow: "Harmless", toxic: "Toxic", scam: "Scam" };
const HINT = {
  review: "The model was unsure about these.",
  blocked: "The model blocked these without asking. Check for mistakes.",
  done: "Your latest decisions. Undo one to send it back.",
};
const EMPTY = {
  review: "Nothing to review. New messages the model is unsure about will appear here.",
  blocked: "No blocked messages left to check.",
  done: "No decisions yet.",
};
let view = "review", items = [], daily = [], lastId = null, toastTimer, loads = 0;

// Messages are written by strangers: always textContent, never innerHTML.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) throw new Error(res.status === 404 ? "That message has expired or was removed." : `The server answered with error ${res.status}.`);
  return res.status === 204 ? null : res.json();
}

function fail(error) {
  $("error").textContent = error instanceof TypeError ? "Can't reach the server. Check that it is still running." : error.message;
  $("error").hidden = false;
}

function ago(seconds) {
  const minutes = Math.round((Date.now() / 1000 - seconds) / 60);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  if (minutes < 1440) return `${Math.round(minutes / 60)} h ago`;
  return `${Math.round(minutes / 1440)} d ago`;
}

function card(item) {
  const scores = ["toxic", "scam"].filter((l) => item.reasons.includes(l))
    .map((l) => `${LABEL[l]} score ${item[l].toFixed(2)}`).join(", ");
  const li = el("li", { tabIndex: -1 });
  li.dataset.id = item.id;
  li.append(el("p", { className: "message", textContent: item.text }));
  const plain = (s) => s.toLowerCase().replace(/\s+/g, " ").trim();
  if (plain(item.text) !== item.read_as) li.append(el("p", { className: "read-as", textContent: `Read as: ${item.read_as.replaceAll("urltoken", "[link]")}` }));
  const verdict = item.verdict ? `You marked this ${LABEL[item.verdict].toLowerCase()} · ` : "";
  li.append(el("p", { className: "meta", textContent: `${verdict}${scores} · ${ago(item.created)}` }));
  const actions = el("div", { className: "actions" });
  if (item.verdict) actions.append(el("button", { textContent: "Undo", onclick: () => judge(item.id, null) }));
  else for (const v of ["allow", "toxic", "scam"]) actions.append(el("button", { textContent: LABEL[v], onclick: () => judge(item.id, v) }));
  li.append(actions);
  return li;
}

function drawList() {
  const active = document.activeElement?.closest?.("#list li")?.dataset.id;
  $("list").replaceChildren(...items.map(card));
  $("empty").textContent = EMPTY[view];
  $("empty").hidden = items.length > 0;
  $("hint").replaceChildren(HINT[view]);
  if (view !== "done") {
    const keys = el("span", { className: "keys" }, " Keys: ");
    for (const [k, text] of [["J", "next"], ["K", "previous"], ["H", "harmless"], ["T", "toxic"], ["S", "scam"], ["U", "undo"]]) keys.append(el("kbd", { textContent: k }), ` ${text}  `);
    $("hint").append(keys);
  }
  if (active) document.querySelector(`#list li[data-id="${active}"]`)?.focus({ preventScroll: true });
}

async function load() {
  const mine = ++loads;
  try {
    const [queue, stats] = await Promise.all([api(`/api/queue?view=${view}`), api(`/api/stats?days=${$("days").value}`)]);
    if (mine !== loads) return; // a newer request has started
    const same = JSON.stringify(queue) === JSON.stringify(items) && $("list").childElementCount;
    items = queue;
    if (!same) drawList();
    drawStats(stats);
    $("error").hidden = true;
  } catch (e) { fail(e); }
}

async function judge(id, verdict) {
  const index = items.findIndex((i) => i.id === id);
  try {
    await api(`/api/messages/${id}/verdict`, { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({ verdict }) });
  } catch (e) { fail(e); return load(); }
  lastId = verdict ? id : null;
  clearTimeout(toastTimer);
  $("toast").hidden = !verdict;
  if (verdict) {
    $("toast-text").textContent = `Marked ${LABEL[verdict].toLowerCase()}`;
    toastTimer = setTimeout(() => { $("toast").hidden = true; }, 6000);
  }
  await load();
  // Keep the keyboard on the message that took this one's place.
  if (verdict) $("list").children[Math.min(Math.max(index, 0), items.length - 1)]?.focus();
  else document.querySelector(`#list li[data-id="${id}"]`)?.focus();
}

function drawStats(s) {
  const t = s.totals;
  $("demo").hidden = !s.demo;
  $("retention").textContent = s.retention_days;
  $("count-review").textContent = number.format(s.waiting.review);
  $("count-blocked").textContent = number.format(s.waiting.blocked);
  $("t-checked").textContent = number.format(t.checked);
  $("t-review").textContent = number.format(t.review);
  $("t-blocked").textContent = number.format(t.blocked);
  $("t-wrong").textContent = t.blocks_checked ? number.format(t.blocks_wrong) : "–";
  $("t-wrong-note").textContent = t.blocks_checked ? `of ${number.format(t.blocks_checked)} checked by a person` : "No blocks checked yet";
  daily = s.daily;
  $("rows").replaceChildren(...daily.map((d) => el("tr", {}, el("td", { textContent: dayName(d.day) }), ...["checked", "review", "blocked"].map((k) => el("td", { textContent: number.format(d[k]) })))));
  drawChart();
}

const dayName = (iso) => new Date(`${iso}T12:00`).toLocaleDateString("en", { month: "short", day: "numeric" });

function svg(tag, attrs, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

function drawChart() {
  const width = $("chart").clientWidth, height = 190, left = 34, bottom = 22, top = 8;
  if (!width || !daily.length) return;
  const most = Math.max(...daily.map((d) => d.review + d.blocked), 4);
  const power = 10 ** Math.floor(Math.log10(most / 4));
  const step = Math.max(1, [1, 2, 5, 10].map((m) => m * power).find((s) => s * 4 >= most));
  const max = step * Math.ceil(most / step), plot = height - top - bottom, base = top + plot;
  const y = (v) => base - (v / max) * plot;
  const band = (width - left) / daily.length, bar = Math.min(24, band * 0.66);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "group", "aria-label": "Flagged messages per day" });
  for (let v = 0; v <= max; v += step) {
    root.append(svg("line", { x1: left, x2: width, y1: y(v), y2: y(v), class: v ? "grid" : "axis" }), svg("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, String(v)));
  }
  // Flat bottom, rounded top only on the end of the stack.
  const block = (x, y0, y1, cls, round) => {
    const h = y0 - y1, r = round ? Math.min(4, h, bar / 2) : 0;
    return svg("path", { class: cls, d: `M${x},${y0}V${y1 + r}Q${x},${y1} ${x + r},${y1}H${x + bar - r}Q${x + bar},${y1} ${x + bar},${y1 + r}V${y0}Z` });
  };
  const every = Math.ceil(daily.length / Math.max(1, Math.floor((width - left) / 68)));
  daily.forEach((d, i) => {
    const x0 = left + i * band, x = x0 + (band - bar) / 2;
    const g = svg("g", { class: "day", tabindex: 0, role: "img", "aria-label": `${dayName(d.day)}: ${d.review} sent to review, ${d.blocked} blocked` },
      svg("rect", { class: "hit", x: x0, y: top, width: band, height: plot }));
    const middle = y(d.review), end = y(d.review + d.blocked);
    if (d.review) g.append(block(x, base, middle, "review", !d.blocked));
    const gap = d.review ? 2 : 0;
    if (d.blocked && middle - gap > end) g.append(block(x, middle - gap, end, "blocked", true));
    if ((daily.length - 1 - i) % every === 0) g.append(svg("text", { x: Math.min(x0 + band / 2, width - 22), y: height - 5, "text-anchor": "middle" }, dayName(d.day)));
    const show = () => tip(d, g);
    g.addEventListener("pointerenter", show); g.addEventListener("focus", show);
    g.addEventListener("pointerleave", hideTip); g.addEventListener("blur", hideTip);
    root.append(g);
  });
  hideTip();
  $("chart").replaceChildren(root);
}

function tip(d, target) {
  const line = (value, name) => el("div", {}, el("b", { textContent: number.format(value) }), ` ${name}`);
  $("tip").replaceChildren(el("div", { textContent: dayName(d.day) }), line(d.review, "sent to review"), line(d.blocked, "blocked"), line(d.checked, "checked in total"));
  $("tip").hidden = false;
  const at = target.querySelector(".hit").getBoundingClientRect(), box = $("tip").getBoundingClientRect();
  $("tip").style.left = `${Math.max(8, Math.min(innerWidth - box.width - 8, at.left + at.width / 2 - box.width / 2))}px`;
  $("tip").style.top = `${Math.max(8, at.top - box.height - 6)}px`;
}
function hideTip() { $("tip").hidden = true; }

for (const button of document.querySelectorAll("[data-view]")) {
  button.onclick = () => {
    view = button.dataset.view;
    for (const b of document.querySelectorAll("[data-view]")) b.setAttribute("aria-pressed", b === button);
    items = [];
    $("list").replaceChildren();
    load();
  };
}
$("days").onchange = load;
$("undo").onclick = () => lastId && judge(lastId, null);

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || e.target.closest("select, input, textarea")) return;
  const key = e.key.toLowerCase(), cards = [...$("list").children];
  const current = document.activeElement.closest("#list li");
  if (key === "j" || key === "k") {
    const i = cards.indexOf(current);
    (current ? cards[i + (key === "j" ? 1 : -1)] : cards[0])?.focus();
  } else if (key === "u" && lastId) judge(lastId, null);
  else if (current && view !== "done" && { h: 1, t: 1, s: 1 }[key]) judge(Number(current.dataset.id), { h: "allow", t: "toxic", s: "scam" }[key]);
});

new ResizeObserver(drawChart).observe($("chart"));
setInterval(() => { if (!document.hidden) load(); }, 15000);
load();
