import { $ } from "bun";
import { statSync } from "node:fs";
import pkg from "./package.json";

process.chdir(import.meta.dir);
const force = process.argv.includes("--force");

// Track additions, removals and edits without reading every card image and ZIP.
function fingerprint(...patterns: string[]) {
  const hash = new Bun.CryptoHasher("sha256");
  for (const pattern of patterns) {
    const files = new Bun.Glob(pattern).scanSync({ followSymlinks: true });
    for (const path of [...files].sort()) {
      if (path.endsWith(".test.ts")) continue;
      const { size, mtimeNs, ctimeNs } = statSync(path, { bigint: true });
      hash.update(`${path}\0${size}:${mtimeNs}:${ctimeNs}\n`);
    }
  }
  return hash.digest("hex");
}

async function build(script: string, inputs: string, ...outputs: string[]) {
  const stamp = Bun.file(`.wxt/install/${script.replace(":", "-")}`);
  if (!force && await stamp.exists() && await stamp.text() === inputs + fingerprint(...outputs)) {
    console.info(`${script} is up to date`);
    return;
  }

  if (script === "wasm" && Bun.which("rustup")) {
    await $`rustup target add wasm32-unknown-unknown`;
  }
  await $`bun run ${script}`;
  await Bun.write(stamp, inputs + fingerprint(...outputs));
}

await $`bun install --frozen-lockfile`;
const rust = fingerprint("../Cargo.*", "../crates/deck-core/**");
const wasm = rust + fingerprint("../crates/deck-wasm/**") + pkg.scripts.wasm;
await build("wasm", wasm, "public/deck.wasm");

const catalog = "../data/catalog/cards.jsonl";
if (!(await Bun.file(catalog).exists())) {
  await $`uv run --directory ../tools decktools catalog --langs en`;
}
const cards = rust + fingerprint("../crates/deckrec/**", catalog, "../data/catalog/images/en/**") + pkg.scripts.cards;
await build("cards", cards, "public/cards.bin");

const extension = fingerprint(
  "package.json", "bun.lock", "tsconfig.json", "wxt.config.ts", "entrypoints/**", "lib/**", "public/**",
);
const zip = `.output/${pkg.name}-${pkg.version}`;
for (const script of Object.keys(pkg.scripts)) {
  if (!script.startsWith("zip:")) continue;
  const browser = script.slice(4);
  const outputs = [`.output/${browser}-mv?/**`, `${zip}-${browser}.zip`];
  let inputs = extension;
  if (browser === "firefox") {
    inputs += fingerprint(
      "../Cargo.*", "../crates/**", "../LICENSE", "../README.md", "../install.ts", "install.ts", "AGENTS.md",
      "scripts/**", "../tools/pyproject.toml", "../tools/uv.lock", "../tools/src/**/*.py",
    );
    outputs.push(`${zip}-sources.zip`);
  }
  await build(script, inputs, ...outputs);
}
