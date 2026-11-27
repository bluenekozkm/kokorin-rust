import { fileURLToPath, URL } from "node:url"

import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vitest/config"

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
    },
  },
  server: {
    proxy: {
      // Kokorin server (default bind 127.0.0.1:7860). The app itself uses
      // same-origin relative URLs (""); in dev these proxies forward them.
      "/api": { target: "http://127.0.0.1:7860", changeOrigin: true },
      "/image": { target: "http://127.0.0.1:7860", changeOrigin: true },
      "/static": { target: "http://127.0.0.1:7860", changeOrigin: true },
    },
  },
  test: {
    environment: "jsdom",
  },
})
