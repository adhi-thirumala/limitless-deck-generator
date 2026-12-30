import { browser, type Browser } from "wxt/browser";
import { type Answer, type Command, type Job, recognitionPort, type Reply } from "../../lib/recognition-port";

const idleMs = 5 * 60_000;
const jobMs = 25_000;
const clients = new Map<number, { port: Browser.runtime.Port; watchdog: number }>();
let nextId = 0;
let worker: Worker | undefined;
let idleTimer: number;
let expires: number;

function discardWorker() {
  worker?.terminate();
  worker = undefined;
}

function startIdleTimer() {
  expires = Date.now() + idleMs;
  const timer = window.setTimeout(() => {
    if (clients.size || timer !== idleTimer) return;
    discardWorker();
    window.close();
  }, idleMs);
  idleTimer = timer;
}

function finish(id: number, answer?: Answer) {
  const client = clients.get(id);
  if (!client) return;
  clients.delete(id);
  window.clearTimeout(client.watchdog);
  if (!clients.size) startIdleTimer();

  if (!answer) {
    worker?.postMessage({ id, command: { type: "cancel" } } satisfies Job);
    return;
  }
  try {
    client.port.postMessage(answer);
  } catch {
    // The background can close the port before we receive its disconnect event.
    client.port.disconnect();
  }
}

function failWorker(message: string) {
  console.error(message);
  discardWorker();
  for (const id of clients.keys()) finish(id, { type: "failed", reason: "internal" });
}

function startWorker() {
  const engine = new Worker("/recognition-engine.js");
  engine.onmessage = ({ data }: MessageEvent<Reply>) => finish(data.id, data.answer);
  engine.onerror = engine.onmessageerror = (event: Event) => {
    event.preventDefault();
    if (engine === worker) failWorker("Recognition worker failed");
  };
  return engine;
}

browser.runtime.onConnect.addListener((port) => {
  if (port.name !== recognitionPort) return;
  const { sender } = port;
  // The background service worker has neither a tab nor a document.
  if (sender?.id !== browser.runtime.id || sender.tab || sender.documentId) return port.disconnect();

  port.onMessage.addListener(function receive(command: Command) {
    port.onMessage.removeListener(receive);
    if (!clients.size) {
      window.clearTimeout(idleTimer);
      // A request can beat the delayed idle timer after the computer wakes.
      if (Date.now() >= expires) discardWorker();
    }

    const id = ++nextId;
    const watchdog = window.setTimeout(() => {
      if (clients.has(id)) failWorker("Recognition worker timed out");
    }, jobMs);
    clients.set(id, { port, watchdog });
    port.onDisconnect.addListener(() => finish(id));
    try {
      (worker ??= startWorker()).postMessage({ id, command } satisfies Job);
    } catch {
      failWorker("Could not start recognition job");
    }
  });
});

startIdleTimer();
worker = startWorker();
