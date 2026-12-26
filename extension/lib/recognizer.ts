import { Context, Effect, Layer, Schema, SynchronizedRef } from "effect";
import type { DeckRead, Line } from "./deck";

/** The C ABI of `crates/deck-wasm`. */
type Operation = (ptr: number, len: number) => number;
type Exports = {
  memory: WebAssembly.Memory;
  deck_alloc(len: number): number;
  deck_output(): number;
  deck_load_cards: Operation;
  deck_check: Operation;
  deck_read: Operation;
  deck_format: Operation;
};

/** A running WASM instance; only a `Ready` one can read decks. */
type Running = { readonly _tag: "Bare" | "Ready"; readonly exports: Exports };
type Engine = { readonly _tag: "Off" } | Running;

const OFF: Engine = { _tag: "Off" };

/** What a piece of work came to, and the engine it leaves behind. */
type Outcome<A> = readonly [Effect.Effect<A, RecognizerError>, Engine];

export class RecognizerError extends Schema.TaggedError<RecognizerError>()("RecognizerError", {
  cause: Schema.Defect(),
}) {}

const attempt = <A>(run: () => Promise<A>) =>
  Effect.tryPromise({ try: run, catch: (cause) => new RecognizerError({ cause }) });

/** Synchronous, so an interrupted copy never leaves a call half done. */
const call = (
  { exports }: Running,
  operation: "deck_load_cards" | "deck_check" | "deck_read" | "deck_format",
  input: Uint8Array,
) =>
  Effect.try({
    try: (): unknown => {
      // `>>> 0`: addresses above 2 GB arrive as negative numbers.
      const ptr = exports.deck_alloc(input.length) >>> 0;
      new Uint8Array(exports.memory.buffer, ptr, input.length).set(input);
      const length = exports[operation](ptr, input.length);
      const output = new Uint8Array(exports.memory.buffer, exports.deck_output() >>> 0, length);
      return JSON.parse(new TextDecoder().decode(output));
    },
    catch: (cause) => new RecognizerError({ cause }),
  });

export class Recognizer extends Context.Service<
  Recognizer,
  {
    /** Checks the layout first; card data is only loaded for real deck images. */
    read(image: Uint8Array): Effect.Effect<DeckRead, RecognizerError>;
    /** Import text for resolved lines. Never needs card data. */
    format(lines: readonly Line[]): Effect.Effect<string, RecognizerError>;
  }
>()("copy-decklist/Recognizer") {
  static readonly layer = (load: {
    wasm: () => Promise<Uint8Array>;
    cards: () => Promise<Uint8Array>;
  }) =>
    Layer.effect(
      Recognizer,
      Effect.gen(function* () {
        const engine = yield* SynchronizedRef.make(OFF);

        const start = attempt(async (): Promise<Running> => {
          const module = await WebAssembly.compile((await load.wasm()) as Uint8Array<ArrayBuffer>);
          return { _tag: "Bare", exports: new WebAssembly.Instance(module).exports as Exports };
        });

        const withCards = Effect.fnUntraced(function* (running: Running) {
          const problem = yield* call(running, "deck_load_cards", yield* attempt(load.cards));
          if (problem !== null) return yield* new RecognizerError({ cause: problem });
          return { _tag: "Ready", exports: running.exports } satisfies Running;
        });

        /**
         * One piece of work at a time. Any failure turns the engine off, because a
         * trapped instance is broken for good; the next use starts a new one.
         */
        const use = <A>(work: (engine: Running) => Effect.Effect<readonly [A, Running], RecognizerError>) =>
          SynchronizedRef.modifyEffect(engine, (current) =>
            (current._tag === "Off" ? start : Effect.succeed(current)).pipe(
              Effect.flatMap(work),
              Effect.matchCause({
                onSuccess: ([result, next]): Outcome<A> => [Effect.succeed(result), next],
                onFailure: (cause): Outcome<A> => [Effect.failCause(cause), OFF],
              }),
            ),
          ).pipe(Effect.flatten);

        return Recognizer.of({
          read: (image) =>
            use(
              Effect.fnUntraced(function* (running) {
                let ready = running;
                if (running._tag === "Bare") {
                  const refused = yield* call(running, "deck_check", image);
                  if (refused !== null) return [refused as DeckRead, running] as const;
                  ready = yield* withCards(running);
                }
                return [(yield* call(ready, "deck_read", image)) as DeckRead, ready] as const;
              }),
            ),
          format: (lines) =>
            use((running) =>
              call(running, "deck_format", new TextEncoder().encode(JSON.stringify(lines))).pipe(
                Effect.map((text) => [text as string, running] as const),
              ),
            ),
        });
      }),
    );
}
