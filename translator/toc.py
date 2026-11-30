"""Table-of-contents and nav-document translation."""

from __future__ import annotations

import json

from bs4 import BeautifulSoup
from ebooklib import epub

from .config import Glossary
from .engines.base import ENGINES, EngineConfig
from .html_translator import extract_html_batches, translate_html

_TOC_KEY = "__toc__"


def _collect_toc_links(book: epub.EpubBook) -> tuple[list[str], list[epub.Link]]:
    titles: list[str] = []
    links: list[epub.Link] = []

    def walk_links(link_list: list[epub.Link]) -> None:
        for link in link_list:
            if getattr(link, "title", None):
                titles.append(link.title)
                links.append(link)
            if getattr(link, "content", None):
                walk_links(link.content)  # type: ignore[arg-type]

    walk_links(book.toc or [])
    return titles, links


def _prepared_nav_bytes(item: epub.EpubItem) -> bytes:
    soup = BeautifulSoup(item.get_content(), "xml")
    for anchor in soup.find_all("a"):
        text = anchor.get_text(strip=True)
        if text:
            anchor.string = text
    return soup.encode("utf-8")


def collect_toc_and_nav_batches(
    book: epub.EpubBook,
    cache: dict[str, str],
    char_limit: int,
    elem_limit: int,
) -> tuple[list[str] | None, str | None, list[list[str]]]:
    """Return uncached (toc_titles, nav_name, nav_batches) for batch submission."""
    titles, _ = _collect_toc_links(book)
    uncached_titles: list[str] | None = None
    if titles:
        cached = cache.get(_TOC_KEY)
        valid_cache = False
        if cached:
            try:
                valid_cache = len(json.loads(cached)) == len(titles)
            except (json.JSONDecodeError, TypeError):
                pass
        if not valid_cache:
            uncached_titles = titles

    nav_name: str | None = None
    nav_batches: list[list[str]] = []
    for item in book.get_items():
        if not isinstance(item, epub.EpubNav):
            continue
        name = item.get_name()
        if name not in cache:
            nav_name = name
            nav_batches = extract_html_batches(
                _prepared_nav_bytes(item), char_limit, elem_limit
            )
        break

    return uncached_titles, nav_name, nav_batches


def translate_toc_and_nav(
    book: epub.EpubBook,
    engine: str,
    cache: dict[str, str],
    creativity: float | None = None,
    glossary: Glossary | None = None,
    extra_prompt: str = "",
    engine_config: EngineConfig | None = None,
    pretranslated_toc: list[str] | None = None,
    pretranslated_nav: list[list[str] | None] | None = None,
) -> None:
    """Translate TOC link titles and the EPUB nav document in-place.

    Uses *cache* to avoid re-translating the TOC on subsequent runs.
    """
    titles, links = _collect_toc_links(book)

    if titles:
        cached = cache.get(_TOC_KEY)
        if cached:
            try:
                translated_titles = json.loads(cached)
                if len(translated_titles) == len(titles):
                    for link, translated in zip(links, translated_titles):
                        link.title = translated
                    titles = []  # Mark as handled, skip API call
            except (json.JSONDecodeError, TypeError):
                pass

        if titles:  # Not cached — use pretranslated batch if valid, else API
            if (
                pretranslated_toc is not None
                and len(pretranslated_toc) == len(titles)
                and all(isinstance(t, str) and t.strip() for t in pretranslated_toc)
            ):
                translated_titles = pretranslated_toc
            else:
                cfg = engine_config or ENGINES[engine]
                translated_titles = cfg.translate(
                    titles,
                    creativity=creativity,
                    glossary=glossary,
                    extra_prompt=extra_prompt,
                )
            cache[_TOC_KEY] = json.dumps(translated_titles, ensure_ascii=False)
            for link, translated in zip(links, translated_titles):
                link.title = translated

    for item in book.get_items():
        if not isinstance(item, epub.EpubNav):
            continue
        nav_name = item.get_name()
        if nav_name in cache:
            item.set_content(cache[nav_name].encode("utf-8"))
            break
        translated_html, _ = translate_html(
            _prepared_nav_bytes(item),
            engine,
            creativity=creativity,
            glossary=glossary,
            extra_prompt=extra_prompt,
            engine_config=engine_config,
            pretranslated_batches=pretranslated_nav,
        )
        cache[nav_name] = translated_html.decode("utf-8")
        item.set_content(translated_html)
        break


def _toc_href_to_relative(href: str, toc_dir: str) -> str:
    """Convert a book.toc href (relative to epub root) to a path relative to the TOC page."""
    from posixpath import basename

    if toc_dir and href.startswith(toc_dir):
        return href[len(toc_dir) :]
    return basename(href)


# Filenames that typically appear in the in-book TOC
_TOC_ITEM_PATTERNS = {"_c0", "_ack", "_nts", "_app", "_idx", "_ata", "_ded", "_nt"}


def _is_toc_candidate(href: str) -> bool:
    """Check if an href looks like a chapter/section entry (not front matter)."""
    from posixpath import basename

    bn = basename(href)
    return any(p in bn for p in _TOC_ITEM_PATTERNS)


def rebuild_toc_links(book: epub.EpubBook) -> None:
    """Rebuild <a> tags in the in-book TOC page from book.toc link hrefs."""
    from posixpath import dirname

    toc_entries: list[str] = []
    for link in book.toc or []:
        if getattr(link, "href", None):
            toc_entries.append(link.href)
        if getattr(link, "content", None):
            for child in link.content:  # type: ignore[union-attr]
                if getattr(child, "href", None):
                    toc_entries.append(child.href)

    for item in book.get_items():
        if isinstance(item, epub.EpubNav):
            continue
        if "toc" not in item.get_name().lower():
            continue
        soup = BeautifulSoup(item.get_content(), "xml")
        toc_div = soup.find("div", attrs={"role": "doc-toc"})
        if not toc_div:
            continue

        toc_dir = dirname(item.get_name())
        if toc_dir and not toc_dir.endswith("/"):
            toc_dir += "/"

        paragraphs = [
            p
            for p in toc_div.find_all("p")
            if p.get_text(strip=True) and not p.find("a")
        ]

        # Find the offset: first toc_entries entry that is a chapter/section item
        start_idx = 0
        for i, href in enumerate(toc_entries):
            if _is_toc_candidate(href):
                start_idx = i
                break

        matched = toc_entries[start_idx : start_idx + len(paragraphs)]
        for p, href in zip(paragraphs, matched):
            text = p.get_text(strip=True)
            rel_href = _toc_href_to_relative(href, toc_dir)
            a = soup.new_tag("a", href=rel_href)
            a.string = text
            p.clear()
            p.append(a)
        item.set_content(str(soup).encode("utf-8"))
        break
