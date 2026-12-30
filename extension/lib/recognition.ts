import { Effect, ManagedRuntime } from "effect";
import type { PhotoAnswer } from "./deck";
import { downloadImage } from "./image-url";
import { Recognizer } from "./recognizer";

declare const __CARDS_SIZE__: number;

export type Recognition = {
  read(url: string, signal: AbortSignal): Promise<PhotoAnswer>;
};

/** Owned by the dedicated worker on Chrome and the background page elsewhere. */
export function makeRecognition(): Recognition & { warm(): void } {
  const runtime = ManagedRuntime.make(
    Recognizer.layer({
      wasm: async () => {
        const response = await fetch("/deck.wasm");
        if (!response.ok) throw new Error(`Cannot load deck.wasm (${response.status})`);
        return response;
      },
      cards: {
        size: __CARDS_SIZE__,
        open: async (signal) => {
          const response = await fetch("/cards.bin", { signal });
          if (!response.ok || !response.body) throw new Error(`Cannot load cards.bin (${response.status})`);
          return response.body;
        },
      },
    }),
  );
  return {
    read: (url, signal) => runtime.runPromise(readPhoto(url), { signal }),
    warm: () => {
      void runtime.runPromise(Recognizer.use((recognizer) => recognizer.warm)).catch(() => {});
    },
  };
}

const readPhoto = Effect.fn("readPhoto")(
  function* (clickedUrl: string) {
    const recognizer = yield* Recognizer;
    const [image] = yield* Effect.all([downloadImage(clickedUrl), recognizer.warm], { concurrency: "unbounded" });
    const read = yield* recognizer.read(image.bytes);
    return { type: "read", imageUrl: image.url, read } satisfies PhotoAnswer;
  },
  Effect.tapError((error) =>
    Effect.logError(error._tag === "DownloadError" ? { error: error._tag, status: error.status } : error._tag),
  ),
  Effect.catchTags({
    DownloadError: () => Effect.succeed<PhotoAnswer>({ type: "failed", reason: "download" }),
    TimeoutError: () => Effect.succeed<PhotoAnswer>({ type: "failed", reason: "download" }),
    RecognizerError: () => Effect.succeed<PhotoAnswer>({ type: "failed", reason: "internal" }),
  }),
);
