/** Shapes shared by the recognizer (WASM), the background script and the overlay. */

export type Card = {
  set: string;
  number: string;
  name: string;
  category: "pokemon" | "trainer" | "energy";
};

export type Line = { qty: number; card: Card };

/** Rectangle in ImgGen canvas units (the full image is always 1280x720). */
export type Rect = { x: number; y: number; w: number; h: number };

/** One card slot. A single option is certain; several mean the user has to pick. */
export type Tile = { rect: Rect; options: [Line, ...Line[]] };

export type Refusal =
  | "bad_image" // cannot be decoded
  | "not_a_deck" // not an ImgGen export
  | "too_many_cards" // the export cuts off its fifth row
  | "unreadable_card" // no trustworthy match for a tile
  | "unreadable_quantity"; // no trustworthy badge, e.g. more than 20 copies

export type DeckRead =
  | { outcome: "deck"; tiles: Tile[] }
  | { outcome: "refused"; reason: Refusal };

/**
 * Background -> overlay. Each click opens one port, which carries one answer.
 * A port that closes without an answer means the background stopped; the
 * overlay closes the port to cancel the work.
 */
export type ToOverlay =
  | { type: "read"; imageUrl: string; read: DeckRead }
  | { type: "failed"; reason: "download" | "internal" }
  | { type: "replaced" }; // by a newer click, in this tab or another

/**
 * Overlay -> background, answered with the import text, or null if that failed.
 * Not sent over the port: answering a question can take longer than the
 * browser keeps an idle background, and a message starts it again.
 */
export type ToBackground = {
  type: "format";
  lines: readonly Line[];
  /** The user just picked a card. That is newer than any click still being copied, so it wins. */
  answered: boolean;
};
export type FormatAnswer = string | null;
