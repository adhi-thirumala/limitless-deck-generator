import { Cause, Effect, FiberHandle } from "effect";
import type { Browser } from "wxt/browser";
import { writeClipboard } from "../../lib/copy-owner";
import { formatDeck, type Line, type Replaced, type Tile, type ToOverlay } from "../../lib/deck";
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
  const own = yield* FiberHandle.makeRuntime<never>();
  let active: string | undefined;
  const close = () => {
    active = undefined;
    own(Effect.sync(() => view.render({ kind: "closed" })));
  };
  const view = createView({ close });
  browser.runtime.onMessage.addListener((message: Replaced) => {
    if (message.type === "replaced" && message.generation === active) close();
  });
  browser.runtime.onConnect.addListener((port) => {
    active = port.name;
    const panel: View = {
      render(state) {
        if (active === port.name) view.render(state);
      },
    };
    own(copyDeck(panel, port));
  });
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
    const text = formatDeck(lines);
    const cards = lines.reduce((sum, line) => sum + line.qty, 0);
    const write = writeClipboard(
      { type: "formatted", generation: answer.generation, text },
      (request) => browser.runtime.sendMessage(request),
      (text) => navigator.clipboard.writeText(text),
    );
    while (true) {
      const outcome = yield* write;
      if (outcome === "replaced") return view.render({ kind: "closed" });
      if (outcome === "copied") return view.render({ kind: "copied", text, cards });
      yield* Effect.callback<void>((resume) => {
        view.render({ kind: "blocked", text, cards, copy: () => resume(Effect.void) });
      });
    }
  },
  (copy, view) =>
    copy.pipe(
      Effect.catchCause((cause) => {
        if (Cause.hasInterruptsOnly(cause)) return Effect.void;
        return Effect.logError(cause).pipe(
          Effect.andThen(Effect.sync(() => view.render({ kind: "problem", problem: "internal" }))),
        );
      }),
    ),
);

/** The background's one answer. Closing the port tells it to stop working. */
const receive = (port: Browser.runtime.Port) =>
  Effect.callback<ToOverlay>((resume) => {
    const finish = (message: ToOverlay) => {
      window.removeEventListener("pagehide", hidden);
      resume(Effect.succeed(message));
    };
    const lost = () => finish({ type: "failed", generation: port.name, reason: "internal" });
    // A page kept for the Back button loses its port without being told.
    const hidden = (event: PageTransitionEvent) => event.persisted && lost();
    port.onMessage.addListener(finish);
    port.onDisconnect.addListener(lost);
    window.addEventListener("pagehide", hidden, { once: true });
    return Effect.sync(() => {
      window.removeEventListener("pagehide", hidden);
      port.disconnect();
    });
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
