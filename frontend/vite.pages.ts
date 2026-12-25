import config from "./vite.config.ts";
import { fileURLToPath } from "node:url";

export default {
  ...config,
  base: "/hybrid-recommender/",
  publicDir: false,
  resolve: {
    alias: {
      "./api": fileURLToPath(new URL("./src/demo.ts", import.meta.url)),
      "./Insights": fileURLToPath(
        new URL("./src/DemoInsights.tsx", import.meta.url),
      ),
    },
  },
};

