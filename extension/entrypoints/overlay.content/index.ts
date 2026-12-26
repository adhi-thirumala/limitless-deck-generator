import { Effect, FiberHandle } from "effect";
import type { Browser } from "wxt/browser";
import type { FormatAnswer, Line, Tile, ToBackground, ToOverlay } from "../../lib/deck";
import { createView, type View } from "./view";

export default defineContentScript({
  registration: "runtime",
  main() {
    // Every click injects this script again into the same isolated world.
    const world = globalThis as { copyDecklistStarted?: true };
    if (world.copyDecklistStarted) return;
    world.copyDecklistStarted = true;
    Effect.runFork(overlay);
  },
});

const overlay = Effect.gen(function* () {
  // Whatever runs in this handle owns the panel. A newer click and closing the
  // panel both run something else in it, which interrupts the copy at any step.
  const owner = yield* FiberHandle.make();
  const own = yield* FiberHandle.runtime(owner)();

  const view = createView({
    close: () => own(Effect.sync(() => view.render({ kind: "closed" }))),
  });
  browser.runtime.onConnect.addListener((port) => own(copyDeck(view, port)));
  yield* Effect.never;
}).pipe(Effect.scoped);

const copyDeck = Effect.fnUntraced(
  function* (view: View, port: Browser.runtime.Port) {
    view.render({ kind: "working" });
    const answer = yield* receive(port);
    if (answer.type === "replaced") return view.render({ kind: "closed" });
    if (answer.type === "failed") return view.render({ kind: "problem", problem: answer.reason });

    const { imageUrl, read } = answer;
    if (read.outcome === "refused") return view.render({ kind: "problem", problem: read.reason });
    const lines = yield* resolveTiles(view, imageUrl, read.tiles);

    view.render({ kind: "working" });
    const answered = read.tiles.some(({ options }) => options.length > 1);
    const text = yield* format({ type: "format", lines, answered });
    const cards = lines.reduce((sum, line) => sum + line.qty, 0);
    while (!(yield* writeClipboard(text))) {
      yield* Effect.callback<void>((resume) => {
        view.render({ kind: "blocked", text, cards, copy: () => resume(Effect.void) });
      });
    }
    view.render({ kind: "copied", text, cards });
  },
  (copy, view) =>
    copy.pipe(
      Effect.catchCause((cause) =>
        Effect.logError(cause).pipe(
          Effect.andThen(Effect.sync(() => view.render({ kind: "problem", problem: "internal" }))),
        ),
      ),
    ),
);

/** The background's one answer. Closing the port tells it to stop working. */
const receive = (port: Browser.runtime.Port) =>
  Effect.callback<ToOverlay>((resume) => {
    const lost = () => resume(Effect.succeed({ type: "failed", reason: "internal" }));
    port.onMessage.addListener((message: ToOverlay) => resume(Effect.succeed(message)));
    port.onDisconnect.addListener(lost);
    // A page kept for the Back button loses its port without being told.
    window.addEventListener("pagehide", (event) => event.persisted && lost(), { once: true });
    return Effect.sync(() => port.disconnect());
  });

const resolveTiles = Effect.fnUntraced(function* (view: View, imageUrl: string, tiles: Tile[]) {
  const count = tiles.filter(({ options }) => options.length > 1).length;
  const lines: Line[] = [];
  let position = 0;
  for (const tile of tiles) {
    if (tile.options.length === 1) {
      lines.push(tile.options[0]);
      continue;
    }
    position++;
    lines.push(
      yield* Effect.callback<Line>((resume) => {
        const pick = (line: Line) => resume(Effect.succeed(line));
        view.render({ kind: "question", imageUrl, tile, position, count, pick });
      }),
    );
  }
  return lines;
});

const format = (request: ToBackground) =>
  Effect.tryPromise((): Promise<FormatAnswer> => browser.runtime.sendMessage(request)).pipe(
    Effect.flatMap(Effect.fromNullishOr),
  );

/** Whether the browser allowed it. `navigator.clipboard` does not exist on http pages. */
const writeClipboard = (text: string) =>
  Effect.tryPromise(() => navigator.clipboard.writeText(text)).pipe(
    Effect.as(true),
    Effect.catch(() => Effect.succeed(false)),
  );
