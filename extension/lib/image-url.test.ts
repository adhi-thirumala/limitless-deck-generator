/// <reference types="bun" />
import { afterEach, expect, spyOn, test } from "bun:test";
import { Effect, Fiber } from "effect";
import { TestClock } from "effect/testing";
import { downloadImage, fullSizeUrl } from "./image-url";

const MEDIA = "https://pbs.twimg.com/media/Go6lFkVWsAAQwOo";

test.each([
  ["?format=jpg&name=small", "?format=jpg&name=orig"],
  ["?format=png&name=900x900", "?format=png&name=orig"],
  ["?format=jpg", "?format=jpg&name=orig"],
  [".jpg:large", ".jpg?name=orig"],
  [".jpg?name=small", ".jpg?name=orig"],
  [".jpg", ".jpg?name=orig"],
  ["?format=webp&name=small", "?format=webp&name=4096x4096"],
  [".jpg?format=webp&name=small", ".jpg?format=webp&name=4096x4096"],
])("full-size URL for %s", (clicked, full) => {
  expect(fullSizeUrl(MEDIA + clicked)).toBe(MEDIA + full);
});

const fetchSpy = spyOn(globalThis, "fetch");
afterEach(() => fetchSpy.mockReset());

function serve(responses: Record<string, Response>) {
  fetchSpy.mockImplementation((async (url: string) => responses[url]!) as unknown as typeof fetch);
}

const CLICKED = `${MEDIA}?format=png&name=small`;
const FULL = `${MEDIA}?format=png&name=orig`;

test("downloads the full-size image", async () => {
  serve({ [FULL]: new Response("full"), [CLICKED]: new Response("small") });
  expect(await Effect.runPromise(downloadImage(CLICKED))).toEqual({
    url: FULL,
    bytes: new TextEncoder().encode("full"),
  });
});

test("falls back to the clicked URL when there is no full-size image", async () => {
  serve({ [FULL]: new Response(null, { status: 404 }), [CLICKED]: new Response("small") });
  expect(await Effect.runPromise(downloadImage(CLICKED))).toEqual({
    url: CLICKED,
    bytes: new TextEncoder().encode("small"),
  });
});

test("a server error fails instead of reading the smaller image", async () => {
  serve({ [FULL]: new Response(null, { status: 503 }), [CLICKED]: new Response("small") });
  await expect(Effect.runPromise(downloadImage(CLICKED))).rejects.toMatchObject({ url: FULL, status: 503 });
});

test("fails when the clicked URL is gone too", async () => {
  serve({ [FULL]: new Response(null, { status: 404 }), [CLICKED]: new Response(null, { status: 404 }) });
  await expect(Effect.runPromise(downloadImage(CLICKED))).rejects.toMatchObject({ url: CLICKED, status: 404 });
});

test("gives up on a body that stops arriving, and aborts it", async () => {
  let signal: AbortSignal | undefined;
  fetchSpy.mockImplementation((async (_url: string, init: RequestInit) => {
    signal = init.signal!;
    return new Response(new ReadableStream()); // headers, then silence
  }) as unknown as typeof fetch);

  const error = await Effect.gen(function* () {
    const download = yield* Effect.forkChild(Effect.flip(downloadImage(CLICKED)));
    yield* TestClock.adjust("19 seconds");
    expect(signal!.aborted).toBe(false);
    yield* TestClock.adjust("1 second");
    return yield* Fiber.join(download);
  }).pipe(Effect.provide(TestClock.layer()), Effect.runPromise);
  expect(error._tag).toBe("TimeoutError");
  expect(signal!.aborted).toBe(true);
});
