import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Relative base so the build works from any GitHub Pages sub-path; hash routing needs no server rewrites.
// appType "mpa": missing files return 404 (as on GitHub Pages) instead of index.html, which transformers.js
// would otherwise parse as an optional model file.
export default defineConfig({
  base: "./",
  appType: "mpa",
  plugins: [react()],
  worker: { format: "es" },
  test: { environment: "node" },
});
