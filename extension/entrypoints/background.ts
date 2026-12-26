import { Context, Effect, FiberHandle, Layer, ManagedRuntime, Schedule } from "effect";
import { browser } from "wxt/browser";
import { defineBackground } from "wxt/utils/define-background";
import type { FormatAnswer, ToBackground, ToOverlay } from "../lib/deck";
import { downloadImage } from "../lib/image-url";
import { Recognizer } from "../lib/recognizer";

/**
 * The copy in progress. There is one clipboard, so there is one copy: a newer
 * click interrupts the older one, whichever tab it came from.
 */
class CurrentCopy extends Context.Service<CurrentCopy, FiberHandle.FiberHandle>()(
  "copy-decklist/CurrentCopy",
) {
  static readonly layer = Layer.effect(CurrentCopy, FiberHandle.make());
}

export default defineBackground({
  persistent: false,
  main() {
    const runtime = ManagedRuntime.make(
      Layer.merge(
        CurrentCopy.layer,
        Recognizer.layer({
          wasm: () => readOwnFile("/deck.wasm"),
          cards: () => readOwnFile("/cards.bin"),
        }),
      ),
    );

    browser.runtime.onInstalled.addListener(createMenu);
    // Safari forgets menu items when it quits.
    browser.runtime.onStartup.addListener(createMenu);

    browser.contextMenus.onClicked.addListener((info, tab) => {
      const copy = copyDecklist(info.srcUrl!, tab!.id!);
      runtime.runFork(CurrentCopy.use((current) => FiberHandle.run(current, copy)));
    });

    browser.runtime.onMessage.addListener((message: ToBackground, _sender, sendResponse) => {
      runtime.runPromise(format(message)).then(sendResponse);
      return true; // Chrome only waits for an async answer when told to.
    });
  },
});

const copyDecklist = Effect.fn("copyDecklist")(
  function* (clickedUrl: string, tabId: number) {
    yield* injectOverlay(tabId);
    const port = yield* Effect.acquireRelease(
      Effect.sync(() => browser.tabs.connect(tabId, { frameId: 0 })),
      (port) => Effect.sync(() => port.disconnect()),
    );
    const closed = Effect.callback<undefined>((resume) => {
      port.onDisconnect.addListener(() => resume(Effect.undefined));
    });
    const send = (message: ToOverlay) => Effect.sync(() => port.postMessage(message));

    const answer = yield* readPhoto(clickedUrl).pipe(
      Effect.raceFirst(closed),
      Effect.onInterrupt(() => send({ type: "replaced" })),
    );
    if (answer) yield* send(answer);
  },
  Effect.scoped,
  Effect.catchCause((cause) => Effect.logError(cause)),
);

/**
 * Chrome sometimes delivers the click before the tab access that comes with it
 * (https://crbug.com/570354836), so the first attempt can be refused.
 */
const injectOverlay = (tabId: number) =>
  Effect.tryPromise(() =>
    browser.scripting.executeScript({ target: { tabId }, files: ["/content-scripts/overlay.js"] }),
  ).pipe(Effect.retry({ schedule: Schedule.spaced("100 millis"), times: 5 }));

const readPhoto = Effect.fn("readPhoto")(
  function* (clickedUrl: string) {
    const image = yield* downloadImage(clickedUrl);
    const read = yield* Recognizer.use((recognizer) => recognizer.read(image.bytes));
    return { type: "read", imageUrl: image.url, read } as ToOverlay;
  },
  Effect.tapError((error) => Effect.logError(error)),
  Effect.catchTags({
    DownloadError: () => Effect.succeed<ToOverlay>({ type: "failed", reason: "download" }),
    TimeoutError: () => Effect.succeed<ToOverlay>({ type: "failed", reason: "download" }),
    RecognizerError: () => Effect.succeed<ToOverlay>({ type: "failed", reason: "internal" }),
  }),
);

/** Always answers; without one the overlay would wait forever. */
const format = Effect.fn("format")(
  function* ({ lines, answered }: ToBackground) {
    if (answered) yield* FiberHandle.clear(yield* CurrentCopy);
    return yield* Recognizer.use((recognizer) => recognizer.format(lines));
  },
  Effect.catchCause((cause) => Effect.logError(cause).pipe(Effect.as<FormatAnswer>(null))),
);

async function createMenu() {
  await browser.contextMenus.removeAll(); // browser updates also fire onInstalled, with the item still there
  browser.contextMenus.create({
    id: "copy-decklist",
    title: "Copy decklist",
    contexts: ["image"],
    targetUrlPatterns: ["https://pbs.twimg.com/media/*"],
  });
}

async function readOwnFile(path: string): Promise<Uint8Array> {
  const response = await fetch(path);
  return new Uint8Array(await response.arrayBuffer());
}
