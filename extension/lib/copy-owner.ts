import { Effect } from "effect";
import type { FormatAnswer, Formatted, Line, ToBackground } from "./deck";

export type Click = { generation: string; tabId: number };

/** One clipboard across all tabs. Only a menu click can acquire it. */
export function makeCopyOwner(
  lastClick: (next?: Click) => Promise<Click | undefined>,
  format: (lines: readonly Line[], signal: AbortSignal) => Promise<string>,
) {
  let current: { generation: string; cancel: AbortController } | undefined;

  function begin(tabId: number) {
    const generation = crypto.randomUUID();
    const cancel = new AbortController();
    const old = current;
    current = { generation, cancel };
    old?.cancel.abort();
    return { generation, signal: cancel.signal, previous: lastClick({ generation, tabId }) };
  }

  async function answer(request: ToBackground): Promise<FormatAnswer | boolean> {
    // The worker can restart while a question or the Copy button is showing.
    if (!current) {
      const saved = await lastClick();
      if (saved) current ??= { generation: saved.generation, cancel: new AbortController() };
    }
    const { generation } = request;
    if (request.type === "check") return current?.generation === generation;

    const replaced = { type: "replaced", generation } as const;
    if (current?.generation !== generation) return replaced;
    const { signal } = current.cancel;
    try {
      const text = await format(request.lines, signal);
      return signal.aborted ? replaced : { type: "formatted", generation, text };
    } catch (cause) {
      if (signal.aborted) return replaced;
      throw cause;
    }
  }

  return { begin, answer };
}

/** Check again for every attempt, including a retry after the clipboard was blocked. */
export const writeClipboard = Effect.fnUntraced(function* (
  { generation, text }: Formatted,
  send: (request: ToBackground) => Promise<FormatAnswer | boolean>,
  write: (text: string) => Promise<void>,
) {
  const allowed = yield* Effect.tryPromise(() => send({ type: "check", generation })).pipe(
    Effect.flatMap(Effect.fromNullishOr),
  );
  if (allowed !== true) return "replaced" as const;
  return yield* Effect.tryPromise(() => write(text)).pipe(
    Effect.as("copied" as const),
    Effect.catch(() => Effect.succeed("blocked" as const)),
  );
});
