import { Cause, Effect, Fiber, Schedule } from "effect";
import { browser } from "wxt/browser";
import { defineBackground } from "wxt/utils/define-background";
import { type Click, makeCopyOwner } from "../lib/copy-owner";
import {
  formatDeck,
  PHOTO_URL_PREFIX,
  type PhotoAnswer,
  type Replaced,
  type ToBackground,
  type ToOverlay,
} from "../lib/deck";
import { offscreenRecognition } from "../lib/offscreen";
import { makeRecognition, type Recognition } from "../lib/recognition";

export default defineBackground({
  persistent: false,
  main() {
    const recognition = import.meta.env.CHROME ? offscreenRecognition : makeRecognition();
    const copies = makeCopyOwner(lastClick, async (lines) => formatDeck(lines));

    browser.runtime.onInstalled.addListener(createMenu);
    // Safari forgets menu items when it quits.
    browser.runtime.onStartup.addListener(createMenu);

    browser.contextMenus.onClicked.addListener((info, tab) => {
      const tabId = tab!.id!;
      const { generation, signal, previous } = copies.begin(tabId);
      previous.then(dismissPrevious, (cause) => Effect.runFork(Effect.logError(cause)));
      Effect.runFork(copyDecklist(recognition, info.srcUrl!, tabId, generation), { signal });
    });

    browser.runtime.onMessage.addListener((message: ToBackground, _sender, sendResponse) => {
      copies.answer(message).then(sendResponse, (cause) => {
        Effect.runFork(Effect.logError(cause));
        sendResponse(null);
      });
      return true; // Chrome only waits for an async answer when told to.
    });
  },
});

const copyDecklist = Effect.fn("copyDecklist")(
  function* (recognition: Recognition, clickedUrl: string, tabId: number, generation: string) {
    const read = Effect.tryPromise((signal) => recognition.read(clickedUrl, signal)).pipe(
      Effect.tapError((error) => Effect.logError(error)),
      Effect.catch(() => Effect.succeed<PhotoAnswer>({ type: "failed", reason: "internal" })),
    );
    // Start reading while the browser grants tab access and injects the overlay.
    const pending = yield* Effect.forkChild(read);
    yield* injectOverlay(tabId);
    const port = yield* Effect.acquireRelease(
      Effect.sync(() => browser.tabs.connect(tabId, { frameId: 0, name: generation })),
      (port) => Effect.sync(() => port.disconnect()),
    );
    const closed = Effect.callback<undefined>((resume) => {
      port.onDisconnect.addListener(() => resume(Effect.undefined));
    });
    const send = (message: ToOverlay) => Effect.sync(() => port.postMessage(message));

    const answer = yield* Fiber.join(pending).pipe(
      Effect.raceFirst(closed),
      Effect.onInterrupt(() => send({ type: "replaced", generation })),
    );
    if (answer) yield* send({ ...answer, generation });
  },
  Effect.scoped,
  Effect.catchCause((cause) => (Cause.hasInterruptsOnly(cause) ? Effect.void : Effect.logError(cause))),
);

/**
 * Chrome sometimes delivers the click before the tab access that comes with it
 * (https://crbug.com/570354836), so the first attempt can be refused.
 */
const injectOverlay = (tabId: number) =>
  Effect.tryPromise(() =>
    browser.scripting.executeScript({ target: { tabId }, files: ["/content-scripts/overlay.js"] }),
  ).pipe(Effect.retry({ schedule: Schedule.spaced("100 millis"), times: 5 }));

/** Questions and blocked writes can outlive the read port. */
function dismissPrevious(click: Click | undefined) {
  if (!click) return;
  const message: Replaced = { type: "replaced", generation: click.generation };
  browser.tabs.sendMessage(click.tabId, message, { frameId: 0 }).catch(() => {
    // The previous tab may already have navigated or closed.
  });
}

// Keep only the last generation and tab, never a photo URL or the deck. IndexedDB
// survives an idle worker stopping and needs no extension storage permission.
let database: Promise<IDBDatabase> | undefined;

async function lastClick(next?: Click): Promise<Click | undefined> {
  if (!database) {
    const ready = Promise.withResolvers<IDBDatabase>();
    const open = indexedDB.open("copy-decklist", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("clicks");
    open.onsuccess = () => ready.resolve(open.result);
    open.onerror = () => {
      database = undefined;
      ready.reject(open.error);
    };
    database = ready.promise;
  }
  const db = await database;
  const tx = db.transaction("clicks", next ? "readwrite" : "readonly");
  const clicks = tx.objectStore("clicks");
  const previous = clicks.get("last");
  if (next) clicks.put(next, "last");
  const done = Promise.withResolvers<Click | undefined>();
  tx.oncomplete = () => done.resolve(previous.result);
  tx.onabort = () => done.reject(tx.error);
  return done.promise;
}

async function createMenu() {
  await browser.contextMenus.removeAll(); // browser updates also fire onInstalled, with the item still there
  browser.contextMenus.create({
    id: "copy-decklist",
    title: "Copy decklist",
    contexts: ["image"],
    targetUrlPatterns: [`${PHOTO_URL_PREFIX}*`],
  });
}
