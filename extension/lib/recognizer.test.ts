import { afterAll, beforeAll, describe, expect, mock, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { deflateSync, inflateSync } from "node:zlib";
import { Cause, ManagedRuntime } from "effect";
import { formatDeck, type Line } from "./deck";
import { Recognizer, RecognizerError } from "./recognizer";

const ROOT = join(import.meta.dir, "../..");
const QUANTITIES = [4, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 4, 2, 1, 1, 1, 1, 4, 4, 2, 1, 1, 1, 1, 3, 10, 4];
const RECTS = QUANTITIES.map((_, i) => ({
  x: 88 + (i % 10) * 111,
  y: [135, 287, 439][Math.floor(i / 10)]!,
  w: 105,
  h: 146,
}));

type Pixels = { w: number; h: number; rgb: Uint8Array };

function encodePng({ w, h, rgb }: Pixels): Uint8Array {
  const chunk = (type: string, data: Uint8Array) => {
    const body = Buffer.concat([Buffer.from(type), data]);
    const out = Buffer.alloc(body.length + 8);
    out.writeUInt32BE(data.length, 0);
    out.set(body, 4);
    out.writeUInt32BE(Bun.hash.crc32(body), body.length + 4);
    return out;
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(w, 0);
  header.writeUInt32BE(h, 4);
  header.set([8, 2], 8); // 8-bit RGB
  const rows = Buffer.alloc(h * (w * 3 + 1));
  for (let y = 0; y < h; y++) rows.set(rgb.subarray(y * w * 3, (y + 1) * w * 3), y * (w * 3 + 1) + 1);
  return Buffer.concat([
    Buffer.from("\x89PNG\r\n\x1a\n", "latin1"),
    chunk("IHDR", header),
    chunk("IDAT", deflateSync(rows)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

/** Decodes the one PNG flavour slopbox.png uses: 8-bit RGB, not interlaced. */
function decodePng(bytes: Uint8Array): Pixels {
  const png = Buffer.from(bytes);
  const [w, h] = [png.readUInt32BE(16), png.readUInt32BE(20)];
  const data: Buffer[] = [];
  for (let at = 8; at < png.length; at += png.readUInt32BE(at) + 12) {
    if (png.toString("latin1", at + 4, at + 8) === "IDAT") {
      data.push(png.subarray(at + 8, at + 8 + png.readUInt32BE(at)));
    }
  }
  const raw = inflateSync(Buffer.concat(data));
  const stride = w * 3;
  const rgb = new Uint8Array(stride * h);
  for (let y = 0; y < h; y++) {
    const filter = raw[y * (stride + 1)];
    for (let x = 0; x < stride; x++) {
      const left = x >= 3 ? rgb[y * stride + x - 3]! : 0;
      const up = y > 0 ? rgb[(y - 1) * stride + x]! : 0;
      const corner = x >= 3 && y > 0 ? rgb[(y - 1) * stride + x - 3]! : 0;
      const [a, b, c] = [Math.abs(up - corner), Math.abs(left - corner), Math.abs(left + up - 2 * corner)];
      const paeth = a <= b && a <= c ? left : b <= c ? up : corner;
      const predicted = [0, left, up, (left + up) >> 1, paeth][filter!]!;
      rgb[y * stride + x] = raw[y * (stride + 1) + 1 + x]! + predicted;
    }
  }
  return { w, h, rgb };
}

function crop(src: Pixels, { x, y, w, h }: { x: number; y: number; w: number; h: number }): Pixels {
  const rgb = new Uint8Array(w * h * 3);
  for (let row = 0; row < h; row++) {
    const from = ((y + row) * src.w + x) * 3;
    rgb.set(src.rgb.subarray(from, from + w * 3), row * w * 3);
  }
  return { w, h, rgb };
}

async function run(command: string[], env: Record<string, string> = {}) {
  const child = Bun.spawn(command, { cwd: ROOT, env: { ...process.env, ...env }, stderr: "pipe" });
  const log = await new Response(child.stderr).text();
  if ((await child.exited) !== 0) throw new Error(`${command.join(" ")}\n${log}`);
}

let work: string;
let wasm: Uint8Array;
let slopbox: Uint8Array;
let deck: Pixels;
/** Card data whose cards are the 28 tiles of slopbox.png, "Card 0" to "Card 27". */
let allCards: Uint8Array;

/** Card data made by the real `deckrec index` from tiles of slopbox.png. */
async function index(name: string, cards: { name: string; tile: number }[]): Promise<Uint8Array> {
  const catalog = join(work, name);
  mkdirSync(catalog);
  const lines = cards.map((card, i) => ({
    set: "TST",
    number: String(i),
    name: card.name,
    category: "pokemon",
    images: { en: `${i}.png` },
  }));
  await Promise.all(
    cards.map((card, i) => Bun.write(join(catalog, `${i}.png`), encodePng(crop(deck, RECTS[card.tile]!)))),
  );
  await Bun.write(join(catalog, "cards.jsonl"), lines.map((line) => JSON.stringify(line)).join("\n"));
  const out = join(work, `${name}.bin`);
  await run([join(ROOT, "target/release/deckrec"), "index", "--catalog", catalog, "--out", out]);
  return Bun.file(out).bytes();
}

function chunks(...parts: Uint8Array[]) {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const part of parts) controller.enqueue(part);
      controller.close();
    },
  });
}

function recognizer(
  cards: (signal: AbortSignal) => Promise<Uint8Array | ReadableStream<Uint8Array>>,
  size = allCards.length,
  loadWasm: () => Promise<Response | Uint8Array> = async () => wasm,
) {
  const load = { wasm: mock(loadWasm), cards: mock(cards) };
  const runtime = ManagedRuntime.make(
    Recognizer.layer({
      wasm: load.wasm,
      cards: {
        size,
        async open(signal) {
          const data = await load.cards(signal);
          return data instanceof Uint8Array ? chunks(data) : data;
        },
      },
    }),
  );
  return {
    load,
    warm: () => runtime.runPromise(Recognizer.use((r) => r.warm)),
    read: (image: Uint8Array) => runtime.runPromise(Recognizer.use((r) => r.read(image))),
    readUntilCancelled: async (image: Uint8Array, signal: AbortSignal) => {
      const exit = await runtime.runPromiseExit(Recognizer.use((r) => r.read(image)), { signal });
      expect(exit._tag === "Failure" && Cause.hasInterruptsOnly(exit.cause)).toBe(true);
    },
    format: (lines: Line[]) => runtime.runPromise(Recognizer.use((r) => r.format(lines))),
  };
}

const noCards = async (): Promise<Uint8Array> => {
  throw new Error("card data must not be loaded");
};
const garbage = new TextEncoder().encode("this is not an image");
const line = (qty: number, name: string, set: string, number: string, category: Line["card"]["category"]): Line => ({
  qty,
  card: { set, number, name, category },
});

beforeAll(async () => {
  work = mkdtempSync(join(tmpdir(), "recognizer-"));
  await run(["cargo", "build", "--release", "-p", "deckrec"]);
  await run(["cargo", "build", "--profile", "wasm", "-p", "deck-wasm", "--target", "wasm32-unknown-unknown"], {
    RUSTFLAGS: "-C target-feature=+simd128",
  });
  wasm = await Bun.file(join(ROOT, "target/wasm32-unknown-unknown/wasm/deck_wasm.wasm")).bytes();
  slopbox = await Bun.file(join(ROOT, "slopbox.png")).bytes();
  deck = decodePng(slopbox);
  allCards = await index("all", RECTS.map((_, tile) => ({ name: `Card ${tile}`, tile })));
}, 600_000);

afterAll(() => rmSync(work, { recursive: true, force: true }));

describe("read", () => {
  test("lists every tile of a deck with its place and quantity", async () => {
    const { read, load } = recognizer(async () => allCards);
    const expected = QUANTITIES.map((qty, i) => ({
      rect: RECTS[i],
      options: [line(qty, `Card ${i}`, "TST", String(i), "pokemon")],
    }));
    expect(await read(slopbox) as unknown).toEqual({ outcome: "deck", tiles: expected });
    expect(await read(slopbox) as unknown).toEqual({ outcome: "deck", tiles: expected });
    expect(load.wasm).toHaveBeenCalledTimes(1);
    expect(load.cards).toHaveBeenCalledTimes(1);
  });

  test("reads a portrait screenshot with its last row centered", async () => {
    const [columns, gap] = [6, 6];
    const [w, h] = [columns * (105 + gap) + gap, 5 * (146 + gap) + gap];
    const rgb = new Uint8Array(w * h * 3).fill(20);
    const places = RECTS.map((rect, i) => {
      const row = Math.floor(i / columns);
      const missing = columns - Math.min(columns, RECTS.length - row * columns);
      const x = gap + (i % columns) * (rect.w + gap) + (missing * (rect.w + gap)) / 2;
      const y = gap + row * (rect.h + gap);
      const tile = crop(deck, rect);
      for (let line = 0; line < rect.h; line++) {
        rgb.set(tile.rgb.subarray(line * rect.w * 3, (line + 1) * rect.w * 3), ((y + line) * w + x) * 3);
      }
      return { x, y };
    });
    const { read } = recognizer(async () => allCards);
    const result = await read(encodePng({ w, h, rgb }));
    if (result.outcome !== "deck") throw new Error(result.reason);
    expect(result.tiles.map((t) => t.options)).toEqual(
      QUANTITIES.map((qty, i) => [line(qty, `Card ${i}`, "TST", String(i), "pokemon")]),
    );
    result.tiles.forEach(({ rect }, i) => {
      expect(Math.abs((rect.x * w) / 1280 - places[i]!.x)).toBeLessThan(1.5);
      expect(Math.abs((rect.y * h) / 720 - places[i]!.y)).toBeLessThan(1.5);
    });
  });

  test("loads everything once for simultaneous reads", async () => {
    const { read, load } = recognizer(async () => allCards);
    const reads = await Promise.all([read(slopbox), read(slopbox), read(garbage)]);
    expect(reads.map((r) => r.outcome)).toEqual(["deck", "deck", "refused"]);
    expect(load.wasm).toHaveBeenCalledTimes(1);
    expect(load.cards).toHaveBeenCalledTimes(1);
  });

  test("offers both cards when two names match equally well", async () => {
    const cards = RECTS.map((_, tile) => ({ name: `Card ${tile}`, tile }));
    const twins = await index("twins", [...cards, { name: "Twin", tile: 12 }]);
    const { read } = recognizer(async () => twins, twins.length);
    const result = await read(slopbox);
    if (result.outcome !== "deck") throw new Error(result.reason);
    expect(result.tiles.map((t) => t.options.length)).toEqual(QUANTITIES.map((_, i) => (i === 12 ? 2 : 1)));
    expect(result.tiles[12]!.options.map((o) => `${o.qty} ${o.card.name}`).sort()).toEqual(["4 Card 12", "4 Twin"]);
  });

  test("refuses the deck when one card is unknown", async () => {
    const known = RECTS.map((_, tile) => ({ name: `Card ${tile}`, tile })).slice(1);
    const missing = await index("missing", known);
    const { read } = recognizer(async () => missing, missing.length);
    expect(await read(slopbox)).toEqual({ outcome: "refused", reason: "unreadable_card" });
  });

  test("refuses other images without loading card data", async () => {
    const { warm, read, load } = recognizer(noCards);
    await warm();
    const [w, h] = [1280, 720];
    const gradient = encodePng({ w, h, rgb: Uint8Array.from({ length: w * h * 3 }, (_, i) => i >> 12) });
    const square = await Bun.file(join(ROOT, "crates/deck-core/assets/badges/4.png")).bytes();
    expect(await read(gradient)).toEqual({ outcome: "refused", reason: "not_a_deck" });
    expect(await read(square)).toEqual({ outcome: "refused", reason: "not_a_deck" });
    expect(await read(garbage)).toEqual({ outcome: "refused", reason: "bad_image" });
    expect(await read(new Uint8Array())).toEqual({ outcome: "refused", reason: "bad_image" });
    expect(await read(slopbox.subarray(0, 100_000))).toEqual({ outcome: "refused", reason: "bad_image" });
    expect(load.cards).not.toHaveBeenCalled();
  });

  test("interrupts a warm read at a yield without reloading the index", async () => {
    const { read, readUntilCancelled, load } = recognizer(async () => allCards);
    const expected = await read(slopbox);
    const cancel = new AbortController();
    const pending = readUntilCancelled(slopbox, cancel.signal);
    queueMicrotask(() => cancel.abort());
    await pending;
    expect(await read(garbage)).toEqual({ outcome: "refused", reason: "bad_image" });
    expect(await read(slopbox)).toEqual(expected);
    expect(load.cards).toHaveBeenCalledTimes(1);
  });

  test("cancels a partial stream and lets the next read load the index", async () => {
    const started = Promise.withResolvers<void>();
    const cancelled = Promise.withResolvers<void>();
    const partial = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(allCards.subarray(0, 100));
      },
      pull() {
        started.resolve();
      },
      cancel() {
        cancelled.resolve();
      },
    });
    const answers = [partial, chunks(allCards.subarray(0, 13), allCards.subarray(13))];
    const { read, readUntilCancelled } = recognizer(async () => answers.shift()!);
    const cancel = new AbortController();
    const pending = readUntilCancelled(slopbox, cancel.signal);
    await started.promise;
    cancel.abort();
    await pending;
    await cancelled.promise;
    expect((await read(slopbox)).outcome).toBe("deck");
  });

  test("does not grow memory when repeated", async () => {
    const { Instance } = WebAssembly;
    const created: WebAssembly.Instance[] = [];
    WebAssembly.Instance = class extends Instance {
      constructor(module: WebAssembly.Module) {
        super(module);
        created.push(this);
      }
    };
    try {
      const { read, format } = recognizer(async () => allCards);
      const round = async () => {
        await read(slopbox);
        await read(garbage);
        await format([line(4, "Ultra Ball", "MEG", "131", "trainer")]);
      };
      await round();
      await round();
      expect(created).toHaveLength(1);
      const { memory } = created[0]!.exports as { memory: WebAssembly.Memory };
      const before = memory.buffer.byteLength;
      for (let i = 0; i < 30; i++) await round();
      expect(memory.buffer.byteLength).toBe(before);
    } finally {
      WebAssembly.Instance = Instance;
    }
  }, 60_000);
});

test("format groups lines into import text without card data", async () => {
  const { format, load } = recognizer(noCards);
  const lines = [
    line(10, "Grass Energy", "MEE", "9", "energy"),
    line(2, "Boss's Orders", "MEG", "114", "trainer"),
    line(1, "Pecharunt", "SVP", "149", "pokemon"),
  ];
  expect(await format(lines)).toBe(
    "Pokémon: 1\n1 Pecharunt PR-SV 149\nTrainer: 2\n2 Boss's Orders MEG 114\nEnergy: 10\n10 Grass Energy MEE 9\n",
  );
  expect(load.cards).not.toHaveBeenCalled();
});

test("formatDeck matches WASM format across promo sets and interleaved sections", async () => {
  const { format } = recognizer(noCards);
  const lines = [
    line(10, "Grass Energy", "MEE", "9", "energy"),
    line(2, "Promo SW", "SP", "1", "trainer"),
    line(1, "Pecharunt", "SVP", "149", "pokemon"),
    line(3, "Promo SM", "SMP", "2", "pokemon"),
    line(1, "Promo XY", "XYP", "3", "trainer"),
    line(2, "Promo BW", "BWP", "4", "energy"),
    line(1, "Promo HS", "HSP", "5", "pokemon"),
    line(4, "Ultra Ball", "MEG", "131", "trainer"),
  ];
  expect(formatDeck(lines)).toBe(await format(lines));
  expect(formatDeck([])).toBe(await format([]));
  expect(formatDeck([line(4, "Ultra Ball", "MEG", "131", "trainer")])).toBe(
    await format([line(4, "Ultra Ball", "MEG", "131", "trainer")]),
  );
});

test("loads WASM via instantiateStreaming when given a Response", async () => {
  const { read, load } = recognizer(
    async () => allCards,
    allCards.length,
    async () => new Response(wasm as Uint8Array<ArrayBuffer>, { headers: { "content-type": "application/wasm" } }),
  );
  const result = await read(slopbox);
  expect(result.outcome).toBe("deck");
  if (result.outcome === "deck") expect(result.tiles).toHaveLength(QUANTITIES.length);
  expect(load.wasm).toHaveBeenCalledTimes(1);
  expect(load.cards).toHaveBeenCalledTimes(1);
});

describe("after a failure", () => {
  test("retries card data that could not be loaded or is not card data", async () => {
    const answers = [
      noCards,
      async () => new Uint8Array(allCards.length),
      async () => allCards.subarray(0, -1),
      async () => chunks(allCards, new Uint8Array([1])),
      async () => allCards,
    ];
    const { read, load } = recognizer(() => answers.shift()!());
    for (let i = 0; i < 4; i++) await expect(read(slopbox)).rejects.toBeInstanceOf(RecognizerError);
    expect((await read(slopbox)).outcome).toBe("deck");
    expect(load.cards).toHaveBeenCalledTimes(5);
  });

  test("retries a wasm file that could not be loaded", async () => {
    const answers = [noCards, async () => wasm];
    const { read } = recognizer(noCards, allCards.length, () => answers.shift()!());
    await expect(read(garbage)).rejects.toBeInstanceOf(RecognizerError);
    expect(await read(garbage)).toEqual({ outcome: "refused", reason: "bad_image" });
  });

  test("rejects an empty index before scoring", async () => {
    const empty = await index("empty", []);
    const { read } = recognizer(async () => empty, empty.length);
    await expect(read(slopbox)).rejects.toBeInstanceOf(RecognizerError);
    expect(await read(garbage)).toEqual({ outcome: "refused", reason: "bad_image" });
  });

  test("replaces a trapped instance", async () => {
    const { read, format, load } = recognizer(async () => allCards);
    const expected = await read(slopbox);
    // Negative quantities cannot deserialize into a Rust u32.
    await expect(format([line(-1, "Pecharunt", "SVP", "149", "pokemon")])).rejects.toMatchObject({
      cause: expect.any(WebAssembly.RuntimeError),
    });
    expect(await read(garbage)).toEqual({ outcome: "refused", reason: "bad_image" });
    expect(await format([line(1, "Pecharunt", "SVP", "149", "pokemon")])).toBe("Pokémon: 1\n1 Pecharunt PR-SV 149\n");
    expect(await read(slopbox)).toEqual(expected);
    expect(load.wasm).toHaveBeenCalledTimes(2);
    expect(load.cards).toHaveBeenCalledTimes(2);
  });
});
