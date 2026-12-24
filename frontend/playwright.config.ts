import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "tests",
  timeout: 90000,
  workers: 1,
  use: {
    baseURL: process.env.PLAYWRIGHT_BASE_URL || "http://127.0.0.1:5173",
    channel: "msedge",
    headless: true,
    reducedMotion: "reduce",
  },
  projects: [
    {
      name: "desktop",
      use: { viewport: { width: 1440, height: 970 }, deviceScaleFactor: 0.6 },
    },
    {
      name: "mobile",
      use: {
        viewport: { width: 390, height: 844 },
        deviceScaleFactor: 0.85,
        isMobile: true,
        hasTouch: true,
      },
    },
  ],
});
