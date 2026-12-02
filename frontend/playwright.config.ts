import { defineConfig } from "@playwright/test";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
const root = fileURLToPath(new URL("..", import.meta.url));
const chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
export default defineConfig({
  testDir: "./tests",
  timeout: 180_000,
  workers: 1,
  reporter: "list",
  use: {
    baseURL: "http://127.0.0.1:7782",
    viewport: { width: 1360, height: 1100 },
    colorScheme: "light",
    launchOptions: {
      executablePath:
        process.env.LATTICE_TEST_BROWSER ||
        (existsSync(chrome) ? chrome : undefined),
    },
    trace: "retain-on-failure",
  },
  webServer: {
    command:
      ".venv/bin/python frontend/tests/prepare_e2e.py && .venv/bin/python -m lattice --port 7782 --data-dir frontend/.test-data/server",
    cwd: root,
    url: "http://127.0.0.1:7782",
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
