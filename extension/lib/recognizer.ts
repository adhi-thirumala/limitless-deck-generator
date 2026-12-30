import { Context, Data, Effect, Layer, SynchronizedRef } from "effect";
import type { DeckRead, Line } from "./deck";

/** The C ABI of `crates/deck-wasm`. */
type Exports = {
  memory: WebAssembly.Memory;
  deck_alloc(len: number): number;
  deck_free(ptr: number, len: number): void;
  deck_read(ptr: number, len: number): number;
  deck_load_cards(ptr: number, len: number): number;
  deck_step(): number;
  deck_cancel(): void;
  deck_format(ptr: number, len: number): number;
  deck_output(): number;
};

type Cards = {
  size: number;
  open(signal: AbortSignal): Promise<ReadableStream<Uint8Array>>;
};

type Engine = Exports | undefined;

/** What a piece of work came to, and the engine it leaves behind. */
type Outcome<A> = readonly [Effect.Effect<A, RecognizerError>, Engine];

const decoder = new TextDecoder();
const encoder = new TextEncoder();
const YIELD_BUDGET_MS = 8;

export class RecognizerError extends Data.TaggedError("RecognizerError")<{
  readonly cause: unknown;
}> {}

const attempt = <A>(run: (signal: AbortSignal) => Promise<A>) =>
  Effect.tryPromise({ try: run, catch: (cause) => new RecognizerError({ cause }) });

function input(wasm: Exports, bytes: Uint8Array): number {
  // Addresses above 2 GB arrive as negative numbers.
  const ptr = wasm.deck_alloc(bytes.length) >>> 0;
  new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
  return ptr;
}

function output<A>(wasm: Exports, length: number): A {
  const bytes = new Uint8Array(wasm.memory.buffer, wasm.deck_output() >>> 0, length);
  return JSON.parse(decoder.decode(bytes));
}

async function loadCards(wasm: Exports, cards: Cards, signal: AbortSignal) {
  const stream = await cards.open(signal);
  if (signal.aborted) {
    await stream.cancel(signal.reason).catch(() => {});
    signal.throwIfAborted();
  }
  const ptr = wasm.deck_alloc(cards.size) >>> 0;
  const reader = stream.getReader();
  let cancelling: Promise<void> | undefined;
  const onAbort = () => {
    cancelling = reader.cancel(signal.reason).catch(() => {});
  };
  signal.addEventListener("abort", onAbort, { once: true });
  try {
    const buffer = new Uint8Array(wasm.memory.buffer, ptr, cards.size);
    let offset = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      signal.throwIfAborted();
      if (offset + value.length > cards.size) {
        throw new Error(`Expected ${cards.size} bytes of card data, got more`);
      }
      buffer.set(value, offset);
      offset += value.length;
    }
    signal.throwIfAborted();
    if (offset !== cards.size) throw new Error(`Expected ${cards.size} bytes of card data, got ${offset}`);
  } catch (error) {
    await (cancelling ?? reader.cancel(error).catch(() => {}));
    wasm.deck_free(ptr, cards.size);
    throw error;
  } finally {
    signal.removeEventListener("abort", onAbort);
    reader.releaseLock();
  }
  // Only a fully initialized allocation can be handed to Rust.
  return wasm.deck_load_cards(ptr, cards.size);
}

async function read(wasm: Exports, image: Uint8Array, cards: Cards, signal: AbortSignal): Promise<DeckRead> {
  let length = wasm.deck_read(input(wasm, image), image.length);
  // A worker needs a task boundary, not a microtask, to dispatch clicks and disconnects.
  let channel: MessageChannel | undefined;
  let firstYield = true;
  let sliceStart = performance.now();
  try {
    for (;;) {
      if (length === 0) {
        if (firstYield || performance.now() - sliceStart >= YIELD_BUDGET_MS) {
          firstYield = false;
          const { port1, port2 } = (channel ??= new MessageChannel());
          const { promise, resolve } = Promise.withResolvers<void>();
          port1.onmessage = () => resolve();
          port2.postMessage(null);
          await promise;
          signal.throwIfAborted();
          sliceStart = performance.now();
        }
        length = wasm.deck_step();
      } else {
        const result = output<DeckRead | string | null>(wasm, length);
        if (typeof result === "string") throw new Error(result);
        if (result !== null) return result;
        length = await loadCards(wasm, cards, signal);
        signal.throwIfAborted();
        sliceStart = performance.now();
      }
    }
  } finally {
    channel?.port1.close();
    channel?.port2.close();
  }
}

export class Recognizer extends Context.Service<
  Recognizer,
  {
    readonly warm: Effect.Effect<void, RecognizerError>;
    /** Checks the layout first; card data is only loaded for real deck images. */
    read(image: Uint8Array): Effect.Effect<DeckRead, RecognizerError>;
    /** Import text for resolved lines. Never needs card data. */
    format(lines: readonly Line[]): Effect.Effect<string, RecognizerError>;
  }
>()("copy-decklist/Recognizer") {
  static readonly layer = (load: { wasm: () => Promise<Response | Uint8Array>; cards: Cards }) =>
    Layer.effect(
      Recognizer,
      Effect.gen(function* () {
        const engine = yield* SynchronizedRef.make<Engine>(undefined);

        const start = attempt(async () => {
          const source = await load.wasm();
          if (source instanceof Response) {
            const { instance } = await WebAssembly.instantiateStreaming(source);
            return instance.exports as Exports;
          }
          const module = await WebAssembly.compile(source as Uint8Array<ArrayBuffer>);
          return new WebAssembly.Instance(module).exports as Exports;
        });

        /**
         * One piece of work at a time. Any failure turns the engine off, because a
         * trapped instance is broken for good; the next use starts a new one.
         */
        const use = <A>(work: (exports: Exports) => Effect.Effect<A, RecognizerError>) =>
          SynchronizedRef.modifyEffect(engine, (current) =>
            (current ? Effect.succeed(current) : start).pipe(
              Effect.flatMap((exports) => work(exports).pipe(Effect.map((result) => [result, exports] as const))),
              Effect.matchCause({
                onSuccess: ([result, next]): Outcome<A> => [Effect.succeed(result), next],
                onFailure: (cause): Outcome<A> => [Effect.failCause(cause), undefined],
              }),
            ),
          ).pipe(Effect.flatten);

        return Recognizer.of({
          warm: use(() => Effect.void),
          read: (image) =>
            use((wasm) =>
              attempt((signal) => read(wasm, image, load.cards, signal)).pipe(
                Effect.onInterrupt(() => Effect.sync(wasm.deck_cancel)),
              ),
            ),
          format: (lines) =>
            use((wasm) =>
              Effect.try({
                try: () => {
                  const bytes = encoder.encode(JSON.stringify(lines));
                  return output<string>(wasm, wasm.deck_format(input(wasm, bytes), bytes.length));
                },
                catch: (cause) => new RecognizerError({ cause }),
              }),
            ),
        });
      }),
    );
}
