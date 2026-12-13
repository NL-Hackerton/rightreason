// Embed a JSONL file of {"id": ..., "text": ...} rows with a transformers.js
// feature-extraction model, using the same runtime and quantization the web app uses.
// Output: <out>.f32 (row-major float32, n x dim) and <out>.json (ids, model, dim).
import { pipeline, env } from "@huggingface/transformers";
import { readFileSync, writeFileSync } from "node:fs";

const [input, out, model = "Xenova/all-MiniLM-L6-v2", dtype = "q8"] = process.argv.slice(2);
if (!input || !out) {
  console.error("usage: bun embed.ts <input.jsonl> <out-prefix> [model] [dtype]");
  process.exit(2);
}
env.allowLocalModels = false;

const rows = readFileSync(input, "utf8")
  .split("\n")
  .filter((l) => l.trim())
  .map((l) => JSON.parse(l) as { id: string | number; text: string });

const extractor = await pipeline("feature-extraction", model, { dtype: dtype as "q8" });
const batch = 64;
let dim = 0;
let buf: Float32Array | null = null;
const t0 = Date.now();
for (let i = 0; i < rows.length; i += batch) {
  const slice = rows.slice(i, i + batch).map((r) => r.text);
  const t = await extractor(slice, { pooling: "mean", normalize: true });
  if (!buf) {
    dim = t.dims[1];
    buf = new Float32Array(rows.length * dim);
  }
  buf.set(t.data as Float32Array, i * dim);
  if ((i / batch) % 50 === 0) console.error(`${i + slice.length}/${rows.length} ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
writeFileSync(`${out}.f32`, Buffer.from(buf!.buffer));
writeFileSync(`${out}.json`, JSON.stringify({ model, dtype, dim, n: rows.length, ids: rows.map((r) => r.id) }));
console.error(`done ${rows.length} rows, dim ${dim}, ${((Date.now() - t0) / 1000).toFixed(0)}s`);
