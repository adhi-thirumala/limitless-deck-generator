import { existsSync, statSync } from "node:fs";
import { join } from "node:path";
import { defineConfig } from "wxt";

/** Generated files in public/ and the package.json script that makes each one. */
const GENERATED = { "deck.wasm": "wasm", "cards.bin": "cards" };

export default defineConfig({
  manifest: ({ browser }) => ({
    name: "Copy Decklist",
    description: "Right-click a Limitless deck image on X and copy its decklist.",
    permissions: [
      "contextMenus",
      "activeTab",
      "scripting",
      "clipboardWrite",
      ...(browser === "chrome" ? ["offscreen" as const] : []),
    ],
    ...(browser === "chrome" && { minimum_chrome_version: "119" }),
    host_permissions: ["https://pbs.twimg.com/*"],
    content_security_policy: {
      extension_pages: "script-src 'self' 'wasm-unsafe-eval'; object-src 'self'",
    },
    ...(browser === "firefox" && {
      browser_specific_settings: {
        gecko: {
          id: "copy-decklist@limitless-deck-generator",
          strict_min_version: "140.0",
          data_collection_permissions: { required: ["none"] },
        },
      },
    }),
  }),
  hooks: {
    "vite:build:extendConfig": (_, config) => {
      // Packaged extension responses need not include a Content-Length.
      const size = statSync(join(config.publicDir as string, "cards.bin")).size;
      config.define = { ...config.define, __CARDS_SIZE__: size };
    },
    "build:before": ({ config }) => {
      for (const [file, script] of Object.entries(GENERATED)) {
        if (!existsSync(join(config.publicDir, file))) {
          throw new Error(`public/${file} is missing. Create it with: bun run ${script}`);
        }
      }
    },
  },
  zip: {
    // Firefox reviewers need the Rust source of deck.wasm, which is outside this folder.
    sourcesRoot: "..",
    includeSources: [
      "Cargo.*",
      "LICENSE",
      "README.md",
      "crates/**",
      "extension/**",
      "install.ts",
      "tools/pyproject.toml",
      "tools/uv.lock",
      "tools/src/**/*.py",
    ],
  },
});
