// Browser copy of moderation/text.py, decode.py, calibration.py and the WordPiece tokenizer.
// tests/test_browser_demo.py checks that it gives the same answers as the Python code.

const WS = "[\\s\\x1c-\\x1f\\x85]", NOT_WS = "[^\\s\\x1c-\\x1f\\x85]";
const WORD = "[\\p{L}\\p{N}_]";
// JavaScript's own \b only knows English letters; Python's knows all of them.
const EDGE_OF_WORD = `(?:(?<=${WORD})(?!${WORD})|(?<!${WORD})(?=${WORD}))`;
const URL_LIKE = new RegExp(
  `(?:https?://|www\\.)${NOT_WS}+|${EDGE_OF_WORD}[a-z0-9\\-]+(?:\\.[a-z0-9\\-]+)*` +
  `\\.(?:com|net|org|gg|io|xyz|ru|site|shop|co|me|link|example)${EDGE_OF_WORD}(?:/${NOT_WS}*)?`, "giu");
const INVISIBLE = /[\u200b-\u200f\u2060\ufeff\u00ad]/gu;
const SPACES = new RegExp(`${WS}+`, "gu");

export function clean(text) {
  text = text.normalize("NFKC").replace(INVISIBLE, "").replaceAll("[SEPA]", " ");
  text = text.replace(URL_LIKE, " urltoken ").toLowerCase().replace(/([^\n])\1{3,}/gu, "$1$1$1");
  return text.replace(SPACES, " ").trim();
}

const SWAPS = { 0: "o", 1: "il", 3: "e", 4: "a", 5: "s", 7: "t", 8: "b", 9: "g", "@": "a", $: "s", "!": "i" };
const SPACED = new RegExp(`(?<!${NOT_WS})${NOT_WS}(?:[ ._\\-]+[^\\s\\x1c-\\x1f\\x85._\\-](?![^\\s\\x1c-\\x1f\\x85._\\-])){2,}`, "gu");
const EDGE = ".,?!:;\"'()";
const isLetter = (c) => /^\p{L}$/u.test(c);
const allLetters = (s) => /^\p{L}+$/u.test(s);
const allDigits = (s) => /^\p{Nd}+$/u.test(s);

function strip(token) {
  let a = 0, b = token.length;
  while (a < b && EDGE.includes(token[a])) a++;
  while (b > a && EDGE.includes(token[b - 1])) b--;
  return token.slice(a, b);
}

export function makeDecoder(words) {
  const vocab = new Map(Object.entries(words));
  const byLength = new Map();
  for (const w of vocab.keys()) {
    if (!byLength.has(w.length)) byLength.set(w.length, []);
    byLength.get(w.length).push(w);
  }

  function mostCommonSpelling(chars) {
    let options = [""];
    for (const c of chars) options = options.flatMap((o) => [...(SWAPS[c] ?? c)].map((x) => o + x));
    // Second try: squeeze letters repeated three times or more (loooser -> loser).
    for (const form of [(w) => w, (w) => w.replace(/(.)\1{2,}/gu, "$1")]) {
      let best = null;
      for (const w of options.map(form)) if (w.length >= 3 && vocab.has(w) && (best === null || vocab.get(w) > vocab.get(best))) best = w;
      if (best) return best;
    }
    return null;
  }

  function word(token) {
    const core = strip(token), chars = [...core], letters = chars.filter(isLetter).length;
    if (!core || allLetters(core) || allDigits(core) || core === "urltoken" || letters === 0) return token;
    const swap = (to) => token.replaceAll(core, () => to);
    if (core.includes("*")) {
      if (letters < 3 || letters < chars.length / 2) return token;
      let best = null, total = 0;
      for (const w of byLength.get(chars.length) ?? []) {
        if (!chars.every((c, i) => c === "*" || c === w[i])) continue;
        total += vocab.get(w);
        if (best === null || vocab.get(w) > vocab.get(best)) best = w;
      }
      return best && vocab.get(best) > 0.6 * total ? swap(best) : token;
    }
    const joined = core.replace(/[._\-]/g, ""), parts = [...joined];
    if (parts.filter(isLetter).length < 2) return token;
    if (allLetters(joined)) {
      const pieces = core.split(/[._\-]+/);
      return parts.length >= 3 && vocab.has(joined) && pieces.every(Boolean) && pieces.some((p) => [...p].length <= 2) ? swap(joined) : token;
    }
    if (parts.filter((c) => c in SWAPS).length > 5 || !parts.every((c) => isLetter(c) || c in SWAPS)) return token;
    const best = mostCommonSpelling(parts);
    return best ? swap(best) : token;
  }

  function splitWords(s) {
    const best = [[0, 0, []]];
    const less = (a, b) => {
      if (a[0] !== b[0]) return a[0] < b[0];
      if (a[1] !== b[1]) return a[1] < b[1];
      for (let i = 0; i < a[2].length; i++) if (a[2][i] !== b[2][i]) return a[2][i] < b[2][i];
      return false;
    };
    for (let end = 1; end <= s.length; end++) {
      for (let i = Math.max(0, end - 15); i < end; i++) {
        const w = s.slice(i, end);
        if (!best[i] || !vocab.has(w)) continue;
        const option = [best[i][0] + 1, best[i][1] - vocab.get(w), [...best[i][2], w]];
        if (!best[end] || less(option, best[end])) best[end] = option;
      }
    }
    return best[s.length]?.[2].join(" ");
  }

  function spaced(match) {
    const joined = match.replace(/[ ._\-]/g, "");
    const plain = [...joined].map((c) => SWAPS[c]?.[0] ?? c).join("");
    if (!allLetters(plain) || allDigits(joined)) return match;
    return splitWords(plain) || match;
  }

  return (text) => text.replace(SPACED, spaced).split(SPACES).filter(Boolean).map(word).join(" ");
}

const PUNCT = /[!-/:-@[-`{-~\p{P}]/u;
const CJK = /[\u4e00-\u9fff\u3400-\u4dbf\u{20000}-\u{2a6df}\u{2a700}-\u{2b73f}\u{2b740}-\u{2b81f}\u{2b820}-\u{2ceaf}\uf900-\ufaff\u{2f800}-\u{2fa1f}]/u;

export function makeTokenizer(pieces, maxLength = 512) {
  const ids = new Map(pieces.map((p, i) => [p, i]));
  const [CLS, SEP, UNK] = ["[CLS]", "[SEP]", "[UNK]"].map((t) => ids.get(t));

  function wordPieces(word) {
    const chars = [...word], out = [];
    if (chars.length > 100) return [UNK];
    for (let start = 0; start < chars.length;) {
      let end = chars.length, id;
      for (; end > start; end--) {
        id = ids.get((start ? "##" : "") + chars.slice(start, end).join(""));
        if (id !== undefined) break;
      }
      if (id === undefined) return [UNK];
      out.push(id);
      start = end;
    }
    return out;
  }

  return (text) => {
    text = text.replace(/[\t\n\r]/g, " ").replace(/[\p{C}\ufffd]/gu, "").normalize("NFD").replace(/\p{Mn}/gu, "").toLowerCase();
    const words = [];
    for (const chunk of text.split(/\s+/u).filter(Boolean)) {
      let current = "";
      for (const c of chunk) {
        if (PUNCT.test(c) || CJK.test(c)) {
          if (current) words.push(current);
          words.push(c);
          current = "";
        } else current += c;
      }
      if (current) words.push(current);
    }
    return [CLS, ...words.flatMap(wordPieces).slice(0, maxLength - 2), SEP];
  };
}

export function calibrated(logit, [a, b]) {
  const limit = Math.log((1 - 1e-6) / 1e-6); // same clipping as calibration.py
  return 1 / (1 + Math.exp(-(a * Math.min(limit, Math.max(-limit, logit)) + b)));
}

/** The strictest label wins. Uncertain messages go to a person, not a block. */
export function decide(scores, policy) {
  const rank = { allow: 0, review: 1, block: 2 };
  let action = "allow";
  const reasons = [];
  for (const [label, s] of Object.entries(scores)) {
    const rule = policy[label];
    const result = rule.block !== null && s >= rule.block ? "block" : s >= rule.review ? "review" : "allow";
    if (result !== "allow") reasons.push(label);
    if (rank[result] > rank[action]) action = result;
  }
  return { action, reasons };
}
