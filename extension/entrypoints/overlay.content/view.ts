import type { Line, Refusal, Tile } from "../../lib/deck";
import css from "./style.css?inline";

type Problem = Refusal | "download" | "internal";

export type State =
  | { kind: "closed" }
  | { kind: "working" }
  | {
      kind: "question";
      imageUrl: string;
      tile: Tile;
      position: number;
      count: number;
      pick(line: Line): void;
    }
  | { kind: "copied"; text: string; cards: number }
  /** The browser refused the clipboard write; a click on Copy may still be allowed. */
  | { kind: "blocked"; text: string; cards: number; copy(): void }
  | { kind: "problem"; problem: Problem };

export type View = { render(state: State): void };

type Content = { title: string; detail: string; body: Node[] };

const HOST = "copy-decklist";
const DECK_SIZE = 60;
const AUTO_CLOSE_MS = 5000;
const CANVAS = { w: 1280, h: 720 };
const CROP = { w: 132, h: 184 };

const PROBLEMS: Record<Problem, { title: string; detail: string }> = {
  not_a_deck: {
    title: "No deck found",
    detail: "Works on Limitless deck images",
  },
  too_many_cards: {
    title: "Too many different cards",
    detail: "This image cuts off its last row, so the full list can't be read.",
  },
  unreadable_card: {
    title: "Card not recognized",
    detail: "One card has no sure match, so it may be from a new set or the image was edited.",
  },
  unreadable_quantity: {
    title: "Card count not readable",
    detail: "The number of copies of one card could not be read, so nothing was copied.",
  },
  bad_image: {
    title: "Image not readable",
    detail: "This file could not be opened as an image.",
  },
  download: {
    title: "Download failed",
    detail: "The photo could not be downloaded, so nothing was copied.",
  },
  internal: {
    title: "Something went wrong",
    detail: "The deck could not be read, so nothing was copied.",
  },
};

export function createView(actions: { close(): void }): View {
  // Left by this script from before the extension was updated; nothing drives it anymore.
  for (const old of document.querySelectorAll(HOST)) old.remove();
  const host = document.createElement(HOST);
  const root = host.attachShadow({ mode: "open" });

  // A <style> element, not adoptedStyleSheets: Firefox before 153 rejects those from
  // content scripts, and exempts this from the page's CSP only when set via textContent.
  const style = el("style", { textContent: css });

  // Stays in the page while the panel is closed: screen readers only announce changes
  // to live regions they already know.
  const announcer = el("div", { className: "announcer", role: "status" });

  const title = el("h2", { id: "title" });
  const detail = el("p", { className: "detail" });
  const close = el("button", { type: "button", className: "close", ariaLabel: "Close" });
  const body = el("div", { className: "body" });
  const panel = el("section", { className: "panel", tabIndex: -1 });
  panel.setAttribute("aria-labelledby", title.id);
  panel.append(title, close, detail, body);

  root.append(style, announcer);
  document.documentElement.append(host);

  let current: State = { kind: "closed" };
  let timer: number | undefined;

  /** Every event that may release the panel restarts the countdown. */
  function countDown() {
    clearTimeout(timer);
    if (current.kind !== "copied") return;
    timer = window.setTimeout(() => {
      const held = panel.matches(":hover, :focus-within") || panel.querySelector("details[open]");
      if (!held) actions.close();
    }, AUTO_CLOSE_MS);
  }

  close.addEventListener("click", () => actions.close());
  panel.addEventListener("pointerleave", countDown);
  panel.addEventListener("focusout", countDown);
  // `toggle` does not bubble.
  panel.addEventListener("toggle", countDown, true);

  // Keeps the page's own keyboard shortcuts from reacting to keys used in the panel.
  host.addEventListener("keydown", (event) => event.stopPropagation());

  // Capture on window runs before the page, so one Escape closes the overlay and leaves
  // the photo viewer behind it open.
  window.addEventListener(
    "keydown",
    (event) => {
      if (event.key !== "Escape" || event.isComposing || !panel.isConnected) return;
      event.stopImmediatePropagation();
      actions.close();
    },
    true,
  );

  return {
    render(state) {
      current = state;
      countDown();
      if (state.kind === "closed") {
        panel.remove();
        announcer.replaceChildren();
        return;
      }

      const content = describe(state);
      const active = root.activeElement;
      const keyboardInBody = body.contains(active) && active!.matches(":focus-visible");

      panel.dataset.kind = state.kind;
      title.textContent = content.title;
      detail.textContent = content.detail;
      body.replaceChildren(...content.body);
      body.scrollTop = 0;
      if (!panel.isConnected) root.append(panel);
      announcer.replaceChildren(
        el("p", { textContent: content.title }),
        el("p", { textContent: content.detail }),
      );

      // The control that had the focus is gone. The panel takes it instead of the next
      // answer button, so a held Enter key cannot answer the next question.
      if (keyboardInBody) panel.focus({ preventScroll: true });
    },
  };
}

function describe(state: Exclude<State, { kind: "closed" }>): Content {
  switch (state.kind) {
    case "working":
      return {
        title: "Reading deck…",
        detail: "",
        body: [el("div", { className: "progress", role: "progressbar", ariaLabel: "Reading deck" })],
      };
    case "question":
      return describeQuestion(state);
    case "copied":
      return state.cards === DECK_SIZE
        ? {
            title: "Decklist copied",
            detail: `${DECK_SIZE} cards, ready to paste`,
            body: [collapsedList(state.text)],
          }
        : {
            title: `Copied, ${state.cards} cards (not ${DECK_SIZE})`,
            detail: "Check the list before you use it",
            body: [collapsedList(state.text)],
          };
    case "blocked": {
      const copy = el("button", { type: "button", className: "primary", textContent: "Copy" });
      copy.addEventListener("click", () => state.copy());
      const count = `${state.cards} cards${state.cards === DECK_SIZE ? "" : ` (not ${DECK_SIZE})`}`;
      return {
        title: "Not copied yet",
        detail: `${count}. The browser blocked copying, so press Copy or select the list yourself.`,
        body: [copy, el("pre", { textContent: state.text })],
      };
    }
    case "problem":
      return { ...PROBLEMS[state.problem], body: [] };
  }
}

function describeQuestion(state: Extract<State, { kind: "question" }>): Content {
  const { tile, position, count } = state;
  const [first] = tile.options;
  const sameCard = tile.options.every(
    ({ card }) => card.set === first.card.set && card.number === first.card.number,
  );
  const sameQty = tile.options.every(({ qty }) => qty === first.qty);

  const options = tile.options.map((line) => {
    const button = el("button", { type: "button", className: "option" });
    if (sameCard) {
      button.append(el("strong", { textContent: String(line.qty) }));
    } else {
      const { name, set, number } = line.card;
      button.append(
        el("strong", { textContent: sameQty ? name : `${line.qty} × ${name}` }),
        " ",
        el("span", { textContent: `${set} ${number}` }),
      );
    }
    button.addEventListener("click", (event) => {
      // The second click of a double click lands on the next question's answer.
      if (event.detail <= 1) state.pick(line);
    });
    return button;
  });

  const answers = el("div", { className: sameCard ? "answers quantities" : "answers" });
  answers.append(...options);
  const question = el("div", { className: "question" });
  question.append(crop(state.imageUrl, tile), answers);

  const progress = count > 1 ? `${position} of ${count} · ` : "";
  return {
    title: sameCard ? "How many copies?" : "Which card is this?",
    detail: `${progress}Nothing copied yet`,
    body: [question],
  };
}

function crop(imageUrl: string, { rect }: Tile): HTMLElement {
  const sx = CROP.w / rect.w;
  const sy = CROP.h / rect.h;
  const box = el("div", { className: "crop", role: "img", ariaLabel: "Card from the photo" });
  box.style.width = `${CROP.w}px`;
  box.style.height = `${CROP.h}px`;
  box.style.backgroundImage = `url(${JSON.stringify(imageUrl)})`;
  box.style.backgroundSize = `${CANVAS.w * sx}px ${CANVAS.h * sy}px`;
  box.style.backgroundPosition = `${-rect.x * sx}px ${-rect.y * sy}px`;
  return box;
}

function collapsedList(text: string): HTMLElement {
  const details = el("details", {});
  details.append(
    el("summary", { textContent: "Show list" }),
    el("pre", { textContent: text }),
  );
  return details;
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Partial<HTMLElementTagNameMap[K]>,
): HTMLElementTagNameMap[K] {
  return Object.assign(document.createElement(tag), props);
}
