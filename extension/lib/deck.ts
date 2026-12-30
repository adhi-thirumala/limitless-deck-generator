/** Shapes shared by the recognizer (WASM), the background script and the overlay. */

export type Card = {
  set: string;
  number: string;
  name: string;
  category: "pokemon" | "trainer" | "energy";
};

export type Line = { qty: number; card: Card };

/** Rectangle normalized to 1280x720, even for portrait images. */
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

export const PHOTO_URL_PREFIX = "https://pbs.twimg.com/media/";

export type PhotoAnswer =
  | { type: "read"; imageUrl: string; read: DeckRead }
  | { type: "failed"; reason: "download" | "internal" };

export type Replaced = { type: "replaced"; generation: string };

/** Each click opens a port named for its generation. Closing it cancels the read. */
export type ToOverlay = (PhotoAnswer & { generation: string }) | Replaced;

/** A message wakes the background if it stopped while the user was answering. */
export type ToBackground =
  | { type: "format"; generation: string; lines: readonly Line[] }
  | { type: "check"; generation: string };

export type Formatted = { type: "formatted"; generation: string; text: string };
export type FormatAnswer = Formatted | Replaced | null;

const SECTIONS: readonly (readonly [Card["category"], string])[] = [
  ["pokemon", "Pokémon"],
  ["trainer", "Trainer"],
  ["energy", "Energy"],
];

function importSetCode(set: string): string {
  switch (set) {
    case "SVP":
      return "PR-SV";
    case "SP":
      return "PR-SW";
    case "SMP":
      return "PR-SM";
    case "XYP":
      return "PR-XY";
    case "BWP":
      return "PR-BLW";
    case "HSP":
      return "PR-HS";
    default:
      return set;
  }
}

/** PTCGL-style import text; matches `deck_core::export::ptcgl_text`. */
export function formatDeck(lines: readonly Line[]): string {
  let out = "";
  for (const [category, title] of SECTIONS) {
    let total = 0;
    let body = "";
    for (const { qty, card } of lines) {
      if (card.category !== category) continue;
      total += qty;
      body += `${qty} ${card.name} ${importSetCode(card.set)} ${card.number}\n`;
    }
    if (body) out += `${title}: ${total}\n${body}`;
  }
  return out;
}
