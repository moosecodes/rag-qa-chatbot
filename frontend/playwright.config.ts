import { defineConfig, devices } from "@playwright/test";

// End-to-end tests: the built UI (npm run build) served by the real FastAPI app, with an
// offline fake LLM (../e2e/app_server.py), so no API key is needed. Run: npm run e2e
const PORT = 8765;

export default defineConfig({
  testDir: "e2e",
  testMatch: "*.e2e.ts", // keeps vitest (*.test.ts) and Playwright apart
  timeout: 30_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: `http://localhost:${PORT}`,
    trace: "retain-on-failure",
    // locally, an already-installed Chromium can be used: PW_CHROMIUM=/path/to/chrome
    launchOptions: process.env.PW_CHROMIUM ? { executablePath: process.env.PW_CHROMIUM } : {},
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"] } },
    { name: "phone", use: { ...devices["Pixel 7"] } },
  ],
  webServer: {
    command: `${process.env.PYTHON ?? "python"} -m uvicorn e2e.app_server:app --port ${PORT}`,
    cwd: "..",
    url: `http://localhost:${PORT}/api/health`,
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
