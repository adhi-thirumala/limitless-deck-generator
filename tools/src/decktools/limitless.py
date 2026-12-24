"""Minimal client for the public Limitless pages and ImgGen renderer.

All requests to limitlesstcg.com are serialized and spaced out; image downloads
go to the CDN and are cached on disk by the callers.
"""

from __future__ import annotations

import html
import re
import threading
import time
from dataclasses import dataclass

import httpx

SITE = "https://limitlesstcg.com"
USER_AGENT = "limitless-deck-generator/0.1 (deck image recognizer research)"

# Languages that share international set numbers and differ only in card image.
INT_LANGS = ("en", "de", "fr", "es", "it", "pt")

_NON_SET_PATHS = {"advanced", "syntax", "jp", "pokedex"}
_ROW = re.compile(r'<tr data-hover="(?P<img>[^"]+)">(?P<body>.*?)</tr>', re.S)
_CELL = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_TAG = re.compile(r"<[^>]+>")
_SET_LINK = re.compile(r'href="/cards/([A-Za-z0-9]+)"')


@dataclass(frozen=True)
class ListedCard:
    set: str
    number: str
    name: str
    type_line: str
    category: str  # "pokemon" | "trainer" | "energy"
    image_sm: str


def _text(fragment: str) -> str:
    return html.unescape(_TAG.sub("", fragment)).strip()


def _category(type_cell: str) -> str:
    text = _text(type_cell)
    if "Energy" in text:
        return "energy"
    # Pokémon rows carry an energy-type symbol; trainers do not.
    if 'class="ptcg-symbol"' in type_cell:
        return "pokemon"
    return "trainer"


class Limitless:
    def __init__(self, min_interval: float = 0.5) -> None:
        self._http = httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True
        )
        self._min_interval = min_interval
        self._last = 0.0
        self._lock = threading.Lock()

    def close(self) -> None:
        self._http.close()

    def _request(self, method: str, url: str, **kw) -> httpx.Response:
        """One request, retried with backoff on network errors and 5xx/429."""
        for attempt in range(4):
            try:
                resp = self._http.request(method, url, **kw)
                if resp.status_code < 500 and resp.status_code != 429:
                    return resp
            except httpx.TransportError:
                if attempt == 3:
                    raise
            time.sleep(2 ** attempt * 2)
        return resp

    def _site(self, method: str, path: str, **kw) -> httpx.Response:
        with self._lock:
            wait = self._min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            resp = self._request(method, SITE + path, **kw)
            self._last = time.monotonic()
        resp.raise_for_status()
        return resp

    def international_sets(self) -> list[str]:
        page = self._site("GET", "/cards").text
        seen: dict[str, None] = {}
        for code in _SET_LINK.findall(page):
            if code not in _NON_SET_PATHS:
                seen.setdefault(code, None)
        return list(seen)

    def list_set(self, set_code: str, lang: str = "en") -> list[ListedCard]:
        page = self._site(
            "GET",
            "/cards",
            params={"q": f"set:{set_code}", "display": "list", "show": "all", "lang": lang},
        ).text
        cards = []
        for row in _ROW.finditer(page):
            cells = _CELL.findall(row["body"])
            if len(cells) < 4:
                continue
            img = row["img"]
            # Limitless CDN images have size variants; older sets link external images as-is.
            if img.endswith("_XS.png"):
                img = img[: -len("_XS.png")] + "_SM.png"
            cards.append(
                ListedCard(
                    set=_text(cells[0]),
                    number=_text(cells[1]),
                    name=_text(cells[2]),
                    type_line=_text(cells[3]),
                    category=_category(cells[3]),
                    image_sm=img,
                )
            )
        return cards

    def render(self, entries: list[tuple[int, str, str]], lang: str, region: str = "int") -> bytes:
        """Render an ImgGen PNG export for (quantity, set, number) entries, in order."""
        data = " ".join(f"{q}:{s}-{n}~{region}*{lang}" for q, s, n in entries)
        resp = self._site(
            "POST", "/tools/pnggen", data={"data": data, "game": "PTCG", "_token": ""}
        )
        if resp.headers.get("content-type") != "image/png":
            raise RuntimeError(f"renderer returned {resp.headers.get('content-type')}")
        return resp.content

    def parse_decklist(self, text: str) -> list[tuple[int, str, str]]:
        """Parse import text with ImgGen's own parser; returns (quantity, set, number)."""
        page = self._site(
            "POST",
            "/tools/imggen",
            data={"input": text, "_token": ""},
        ).text
        match = re.search(r'name="data" value="([^"]*)"', page)
        if match is None:
            return []
        out = []
        for token in html.unescape(match[1]).split():
            qty, rest = token.split(":", 1)
            card = rest.split("~", 1)[0]
            set_code, number = card.rsplit("-", 1)
            out.append((int(qty), set_code, number))
        return out

    def download(self, url: str) -> bytes | None:
        resp = self._request("GET", url)
        if resp.status_code in (403, 404):
            return None
        resp.raise_for_status()
        return resp.content
