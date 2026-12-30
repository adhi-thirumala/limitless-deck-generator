import { expect, test } from "bun:test";
import { Effect, Fiber } from "effect";
import { type Click, makeCopyOwner, writeClipboard } from "./copy-owner";
import type { Formatted, Line } from "./deck";

const card = { name: "Grass Energy", set: "MEE", number: "9", category: "energy" } as const;
const automatic: Line[] = [{ qty: 4, card }];
const picked: Line[] = [{ qty: 10, card }];

function store() {
  let saved: Click | undefined;
  return async (next?: Click) => {
    const previous = saved;
    if (next) saved = next;
    return previous;
  };
}

const format = async (lines: readonly Line[]) => `${lines[0]!.qty} Grass Energy`;

test.each(["completes", "fails"])("a stale auto format %s after a manual answer", async (outcome) => {
  const pending = Promise.withResolvers<string>();
  const started = Promise.withResolvers<AbortSignal>();
  const owner = makeCopyOwner(store(), (lines, signal) => {
    if (lines[0]!.qty === 10) return format(lines);
    started.resolve(signal);
    return pending.promise;
  });
  const first = owner.begin(1);
  const auto = owner.answer({ type: "format", generation: first.generation, lines: automatic });
  const signal = await started.promise;
  const second = owner.begin(2);
  expect(signal.aborted).toBe(true);
  const answer = await owner.answer({ type: "format", generation: second.generation, lines: picked });
  expect(answer).toEqual({ type: "formatted", generation: second.generation, text: "10 Grass Energy" });
  if (outcome === "completes") pending.resolve("4 Grass Energy");
  else pending.reject(new Error("interrupted"));
  expect(await auto).toEqual({ type: "replaced", generation: first.generation });
});

test("a late pick cannot interrupt a newer automatic copy, even in the same tab", async () => {
  const formatted: string[] = [];
  const owner = makeCopyOwner(store(), async (lines) => {
    const text = await format(lines);
    formatted.push(text);
    return text;
  });
  const first = owner.begin(7);
  const second = owner.begin(7);
  const auto = owner.answer({ type: "format", generation: second.generation, lines: automatic });
  const late = await owner.answer({ type: "format", generation: first.generation, lines: picked });
  expect(late).toEqual({ type: "replaced", generation: first.generation });
  expect(second.signal.aborted).toBe(false);
  expect(await auto).toEqual({ type: "formatted", generation: second.generation, text: "4 Grass Energy" });
  expect(formatted).toEqual(["4 Grass Energy"]);
});

test("a click whose download fails before formatting still revokes the previous deck across worker restarts", async () => {
  const saved = store();
  const owner = makeCopyOwner(saved, format);
  const first = owner.begin(1);
  const deck: Formatted = { type: "formatted", generation: first.generation, text: "4 Grass Energy" };
  const clipboard: string[] = [];
  const write = async (text: string) => {
    clipboard.push(text);
  };
  const failed = owner.begin(2); // No format request follows this click.
  expect(first.signal.aborted).toBe(true);
  expect(await Effect.runPromise(writeClipboard(deck, owner.answer, write))).toBe("replaced");
  await failed.previous;
  const restarted = makeCopyOwner(saved, format);
  expect(await Effect.runPromise(writeClipboard(deck, restarted.answer, write))).toBe("replaced");
  expect(clipboard).toEqual([]);
});

test("resolving an ambiguity wakes an idle worker without reclaiming an older click", async () => {
  const saved = store();
  const first = makeCopyOwner(saved, format).begin(1);
  await first.previous;
  const restarted = makeCopyOwner(saved, format);
  const answer = await restarted.answer({ type: "format", generation: first.generation, lines: picked });
  expect(answer).toEqual({ type: "formatted", generation: first.generation, text: "10 Grass Energy" });

  const restore = Promise.withResolvers<Click>();
  const waking = makeCopyOwner((next) => (next ? saved(next) : restore.promise), format);
  const late = waking.answer({ type: "format", generation: first.generation, lines: picked });
  const second = waking.begin(2);
  restore.resolve({ generation: first.generation, tabId: 1 });
  expect(await late).toEqual({ type: "replaced", generation: first.generation });
  expect(await waking.answer({ type: "check", generation: second.generation })).toBe(true);
});

test.each(["current", "replaced"])("retrying a blocked write when the deck is %s", async (status) => {
  const owner = makeCopyOwner(store(), format);
  const { generation } = owner.begin(1);
  const deck: Formatted = { type: "formatted", generation, text: "10 Grass Energy" };
  const clipboard: string[] = [];
  let blocked = true;
  const copy = writeClipboard(deck, owner.answer, async (text) => {
    if (blocked) throw new Error("NotAllowedError");
    clipboard.push(text);
  });
  expect(await Effect.runPromise(copy)).toBe("blocked");
  blocked = false;
  if (status === "replaced") owner.begin(2);
  const outcome = await Effect.runPromise(copy);
  expect(outcome).toBe(status === "current" ? "copied" : "replaced");
  expect(clipboard).toEqual(status === "current" ? ["10 Grass Energy"] : []);
});

test("closing the panel cancels a write waiting for the worker's approval", async () => {
  const approval = Promise.withResolvers<boolean>();
  const checking = Promise.withResolvers<void>();
  const clipboard: string[] = [];
  const copy = writeClipboard(
    { type: "formatted", generation: "a", text: "4 Grass Energy" },
    () => {
      checking.resolve();
      return approval.promise;
    },
    async (text) => {
      clipboard.push(text);
    },
  );
  const fiber = Effect.runFork(copy);
  await checking.promise;
  await Effect.runPromise(Fiber.interrupt(fiber));
  approval.resolve(true);
  await approval.promise;
  expect(clipboard).toEqual([]);
});
