import { defineUnlistedScript } from "wxt/utils/define-unlisted-script";
import { makeRecognition } from "../lib/recognition";
import type { Answer, Job, Reply } from "../lib/recognition-port";

export default defineUnlistedScript({
  include: ["chrome"],
  main() {
    const recognition = makeRecognition();
    // Overlap WASM streaming compilation with offscreen host port handshake.
    recognition.warm();
    const jobs = new Map<number, AbortController>();

    self.onmessage = async ({ data: { id, command } }: MessageEvent<Job>) => {
      if (command.type === "cancel") {
        jobs.get(id)?.abort();
        return;
      }

      const controller = new AbortController();
      const { signal } = controller;
      jobs.set(id, controller);
      try {
        const answer: Answer = await recognition.read(command.url, signal);
        if (!signal.aborted) self.postMessage({ id, answer } satisfies Reply);
      } catch {
        if (signal.aborted) return;
        console.error("Recognition job failed", command.type);
        self.postMessage({ id, answer: { type: "failed", reason: "internal" } } satisfies Reply);
      } finally {
        jobs.delete(id);
      }
    };
  },
});
