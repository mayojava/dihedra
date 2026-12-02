import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const target = "http://127.0.0.1:7777";
export default defineConfig({
  plugins: [react()],
  base: "/static/",
  build: { outDir: "../dihedra/static", emptyOutDir: true },
  server: {
    host: "127.0.0.1",
    strictPort: true,
    proxy: {
      "/api": { target, changeOrigin: false },
      // FastAPI's index response initializes the same-origin local session.
      "/session": { target, changeOrigin: false, rewrite: () => "/" },
    },
  },
});
