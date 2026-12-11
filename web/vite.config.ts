import { defineConfig } from "vite";

export default defineConfig({
  build: {
    rolldownOptions: { input: { demo: "index.html", about: "about.html" } },
  },
});
