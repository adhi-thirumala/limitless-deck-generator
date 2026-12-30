import { PHOTO_URL_PREFIX } from "../lib/deck";

function isPostPhoto(target: EventTarget | null) {
  return target instanceof HTMLImageElement
    && (target.currentSrc || target.src).startsWith(PHOTO_URL_PREFIX)
    && !/^\/(?:i\/chat|messages)(?:\/|$)/.test(location.pathname);
}

export default defineContentScript({
  matches: ["https://x.com/*"],
  runAt: "document_start",
  main(ctx) {
    const capture = { capture: true };
    let restoreLink: (() => void) | undefined;

    // X sometimes puts a link over an inert photo. Firefox picks the menu target
    // before contextmenu fires, so expose the image on the secondary press.
    ctx.addEventListener(window, "pointerdown", (event) => {
      if (event.button !== 2 || !(event.target instanceof Element)) return;
      const link = event.target.closest<HTMLAnchorElement>('a[href*="/photo/"]');
      const layer = link?.previousElementSibling;
      if (!link || !(layer instanceof HTMLElement) || !layer.inert) return;
      if (!isPostPhoto(layer.querySelector("img"))) return;

      link.inert = true;
      layer.inert = false;
      restoreLink = () => {
        layer.inert = true;
        link.inert = false;
      };
    }, capture);

    // Chromium still hit-tests the image after the contextmenu handler returns.
    const finish = () => {
      if (!restoreLink) return;
      requestAnimationFrame(restoreLink);
      restoreLink = undefined;
    };
    ctx.addEventListener(window, "contextmenu", (event) => {
      finish();
      if (isPostPhoto(event.target)) event.stopImmediatePropagation();
    }, capture);
    ctx.addEventListener(window, "pointerup", finish, capture);
    ctx.addEventListener(window, "pointercancel", finish, capture);
    ctx.addEventListener(window, "blur", finish);
  },
});
