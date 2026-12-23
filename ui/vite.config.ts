// Vite (dev server + bundler) and Vitest (test runner) configuration.
// In production FastAPI serves the built files itself, so the proxy below is dev-only.

import react from "@vitejs/plugin-react"; // JSX transform and hot reload.
import { defineConfig } from "vitest/config"; // Vite's defineConfig plus the typed `test` key.

// Where the Python API runs during development.
const API = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    // Forward API paths to FastAPI. The browser sees one origin, so no CORS setup is needed and
    // the UI code uses the same relative URLs in dev and in production.
    proxy: { "/ask": API, "/documents": API },
  },
  test: {
    environment: "jsdom", // A fake browser DOM inside Node; enough for component tests.
    setupFiles: "./src/test-setup.ts", // Runs before each test file.
  },
});
