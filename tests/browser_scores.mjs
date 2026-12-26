// Runs a model with the same WebAssembly runtime that visitors use. Usage: node browser_scores.mjs model.onnx < texts.json
// Input: decoded messages. Output: raw logits, one pair per message.
import { readFileSync } from "node:fs";
import * as ort from "../docs/vendor/ort.wasm.min.mjs";
import { makeTokenizer } from "../docs/engine.js";

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("../docs/vendor/", import.meta.url).href;
ort.env.wasm.wasmBinary = readFileSync(new URL("../docs/vendor/ort-wasm-simd-threaded.wasm", import.meta.url));
const { pieces, texts } = JSON.parse(readFileSync(0, "utf8"));
const tokenize = makeTokenizer(pieces);
const session = await ort.InferenceSession.create(readFileSync(process.argv[2]), { executionProviders: ["wasm"] });
const out = [];
for (const text of texts) {
  const ids = tokenize(text), shape = [1, ids.length];
  const tensor = (v) => new ort.Tensor("int64", BigInt64Array.from(v, BigInt), shape);
  const { logits } = await session.run({ input_ids: tensor(ids), attention_mask: tensor(ids.map(() => 1)) });
  out.push([...logits.data]);
}
process.stdout.write(JSON.stringify(out));
