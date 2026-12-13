// Sentence-embedding worker: runs Xenova/all-MiniLM-L6-v2 (q8) with transformers.js entirely in the browser.
// The model files are self-hosted under <site>/models/. transformers.js 4.3 only probes optional files
// (such as tokenizer_config.json) for local paths that are not absolute http(s) URLs, so the local model
// path is given as a root-relative path.
import { AutoModel, AutoTokenizer, env, mean_pooling, type PreTrainedModel, type PreTrainedTokenizer } from "@huggingface/transformers";

const MODEL_ID = "Xenova/all-MiniLM-L6-v2";

type InMsg = { type: "init"; modelBase: string; wasmBase: string } | { type: "embed"; id: number; text: string };

let tokenizer: PreTrainedTokenizer | null = null;
let model: PreTrainedModel | null = null;

self.onmessage = async (ev: MessageEvent<InMsg>) => {
  const msg = ev.data;
  if (msg.type === "init") {
    try {
      env.allowRemoteModels = false;
      env.allowLocalModels = true;
      env.localModelPath = new URL(msg.modelBase).pathname;
      // Serve the ONNX Runtime WebAssembly files from this site instead of a CDN.
      if (env.backends.onnx.wasm) env.backends.onnx.wasm.wasmPaths = msg.wasmBase;
      [tokenizer, model] = await Promise.all([
        AutoTokenizer.from_pretrained(MODEL_ID),
        AutoModel.from_pretrained(MODEL_ID, {
          dtype: "q8",
          device: "wasm",
          progress_callback: (p: { status: string; file?: string; loaded?: number; total?: number }) => {
            if (p.status === "progress" && p.file?.endsWith(".onnx") && p.total) {
              self.postMessage({ type: "progress", loaded: p.loaded ?? 0, total: p.total });
            }
          },
        }),
      ]);
      self.postMessage({ type: "ready" });
    } catch (err) {
      self.postMessage({ type: "failed", error: String(err) });
    }
    return;
  }
  if (msg.type === "embed") {
    if (!tokenizer || !model) {
      self.postMessage({ type: "embedding", id: msg.id, error: "not ready" });
      return;
    }
    try {
      const inputs = tokenizer(msg.text, { padding: true, truncation: true });
      const out = await model(inputs);
      const pooled = mean_pooling(out.last_hidden_state, inputs.attention_mask).normalize(2, -1);
      self.postMessage({ type: "embedding", id: msg.id, vector: Array.from(pooled.data as Float32Array) });
    } catch (err) {
      self.postMessage({ type: "embedding", id: msg.id, error: String(err) });
    }
  }
};
