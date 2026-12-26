// Reads messages as JSON on stdin and prints what the browser code makes of them.
import { readFileSync } from "node:fs";
import { calibrated, clean, makeDecoder, makeTokenizer } from "../docs/engine.js";

const json = (name) => JSON.parse(readFileSync(new URL(`../docs/model/${name}`, import.meta.url), "utf8"));
const decode = makeDecoder(json("vocab.json")), tokenize = makeTokenizer(json("wordpieces.json"));
const { texts, logits, ab } = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify({
  rows: texts.map((t) => { const c = clean(t), d = decode(c); return { clean: c, decoded: d, ids: tokenize(d) }; }),
  calibrated: logits.map((x) => calibrated(x, ab)),
}));
