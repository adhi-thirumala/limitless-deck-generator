import { browser } from "wxt/browser";
import type { Recognition } from "./recognition";
import { type Answer, type Command, recognitionPort } from "./recognition-port";

export const offscreenRecognition: Recognition = {
  read: (url, signal) => request({ type: "read", url }, signal),
};

let opening: Promise<void> | undefined;

async function openHost() {
  const contexts = await browser.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] });
  if (contexts.length) return;
  await browser.offscreen.createDocument({
    url: "recognition-host.html",
    reasons: ["WORKERS"],
    justification: "Run image recognition in a dedicated worker that reuses the local card index between copies.",
  });
}

async function request(command: Command, signal: AbortSignal): Promise<Answer> {
  const cancelled = Promise.withResolvers<never>();
  const abort = () => cancelled.reject(signal.reason);

  async function send() {
    signal.throwIfAborted();
    opening ??= openHost().finally(() => {
      opening = undefined;
    });
    await Promise.race([opening, cancelled.promise]);
    signal.throwIfAborted();

    const port = browser.runtime.connect({ name: recognitionPort });
    const reply = Promise.withResolvers<Answer | Error>();
    const disconnected = () => {
      reply.resolve(new Error(browser.runtime.lastError?.message ?? "Recognition host disconnected"));
    };
    try {
      port.onMessage.addListener(reply.resolve);
      port.onDisconnect.addListener(disconnected);
      port.postMessage(command);
      return await Promise.race([reply.promise, cancelled.promise]);
    } finally {
      port.onMessage.removeListener(reply.resolve);
      port.onDisconnect.removeListener(disconnected);
      port.disconnect();
    }
  }

  signal.addEventListener("abort", abort);
  try {
    const answer = await send();
    if (!(answer instanceof Error)) return answer;

    // Let an idle host finish closing. Reading never writes to the clipboard, so one replay is safe.
    const settled = Promise.withResolvers<void>();
    const timer = setTimeout(settled.resolve, 50);
    try {
      await Promise.race([settled.promise, cancelled.promise]);
    } finally {
      clearTimeout(timer);
    }
    const retry = await send();
    if (retry instanceof Error) throw retry;
    return retry;
  } finally {
    signal.removeEventListener("abort", abort);
  }
}
