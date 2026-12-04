// Vite configuration allowing dev server access to the compiled WASM package in ../sim-core/pkg.
import { defineConfig } from "vite";

export default defineConfig({
  server: {
    fs: {
      allow: [".."],
    },
  },
});
