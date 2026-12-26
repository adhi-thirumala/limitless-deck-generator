import { Effect, Schema } from "effect";

/**
 * The full-size version of a pbs.twimg.com photo URL, whichever size was asked for.
 *
 * X serves `name=orig` only in the format the photo is stored in, which is
 * never WebP, so WebP links get the largest converted size, which is not upscaled.
 */
export function fullSizeUrl(clicked: string): string {
  const url = new URL(clicked);
  url.pathname = url.pathname.replace(/:\w+$/, ""); // "/media/ID.jpg:large"
  const webp = url.searchParams.get("format") === "webp";
  url.searchParams.set("name", webp ? "4096x4096" : "orig");
  return url.href;
}

export class DownloadError extends Schema.TaggedError<DownloadError>()("DownloadError", {
  url: Schema.String,
  /** Missing when there was no answer at all. */
  status: Schema.optional(Schema.Number),
  cause: Schema.optional(Schema.Defect()),
}) {}

const download = Effect.fn("download")(function* (url: string) {
  // One promise for headers and body, so an interruption aborts either.
  const { status, ok, bytes } = yield* Effect.tryPromise({
    try: async (signal) => {
      const response = await fetch(url, { signal });
      const bytes = response.ok ? new Uint8Array(await response.arrayBuffer()) : new Uint8Array();
      return { status: response.status, ok: response.ok, bytes };
    },
    catch: (cause) => new DownloadError({ url, cause }),
  });
  if (!ok) return yield* new DownloadError({ url, status });
  return { url, bytes };
});

/** Downloads the photo at full size, or as clicked when X has no full-size version. */
export const downloadImage = (clicked: string) =>
  download(fullSizeUrl(clicked)).pipe(
    Effect.catchIf(
      ({ status = 0 }) => status >= 400 && status < 500,
      () => download(clicked),
    ),
    // Browsers stop the background after about 30 seconds without events.
    Effect.timeout("20 seconds"),
  );
