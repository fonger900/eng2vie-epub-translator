"""HTML translation logic."""

from __future__ import annotations

import html as html_lib
import re
from collections.abc import Callable

from bs4 import BeautifulSoup, Tag
from bs4.element import NavigableString

from .config import Glossary
from .engines.base import EMPHASIS_TAGS, ENGINES, EngineConfig, set_current_chapter_info

# Tags whose text content should be translated
TRANSLATE_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "td", "th"}

# Tags that act as block boundaries (must not be nested inside each other)
BLOCK_TAGS = TRANSLATE_TAGS

# Tags whose subtree should never be translated
PRESERVE_TAGS = {"style", "script"}

# CSS classes whose subtree should never be translated
PRESERVE_CLASSES = {"note", "footnote"}

# Progress callback: (batch_number, total_batches, batch_chars)
ProgressCallback = Callable[[int, int, int], None]


class TranslationIncompleteError(RuntimeError):
    """Raised when a passage could not be translated (after all retries).

    A chapter that hits this error must not be cached: caching partial output
    is what produces EPUBs with Vietnamese and English mixed together.
    """


# Matches any tag that isn't an emphasis tag — used to strip everything else
# from the LLM's output.
_STRIP_TAGS_RE = re.compile(
    rf"<(?!/?(?:{'|'.join(EMPHASIS_TAGS)})\b)[^>]+>", re.IGNORECASE
)

# Pre-compiled regex for emphasis tag splitting
_EMPHASIS_RE = re.compile(r"(</?(?:em|strong|b|i)\s*/?>)")

# HTML attributes whose values should be translated
_ATTRS_TO_TRANSLATE = {"alt", "title", "placeholder", "aria-label"}

# Tags whose translatable attributes are collected even outside text blocks
_STANDALONE_ATTR_TAGS = {"img"}

# HTML void elements — can't contain text, safe to preserve and re-append
_VOID_ELEMENTS = {"img", "br", "hr", "input", "source", "track", "embed"}

# Minimum prose size before the untranslated-output check kicks in. Short
# headings, numbers, and proper names are routinely identical in both
# languages and must not be treated as failures.
_MIN_PROSE_ALPHA = 20
_MIN_PROSE_WORDS = 3

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

# Common English speech tags. If one survives in the translated text, the
# model has produced mixed-language output (e.g. `"Thôi đi, Mẹ," Jason said.`).
_ENGLISH_DIALOGUE_TAG_RE = re.compile(
    r"\b(?:said|says|asked|replied|answered|whispered|shouted|muttered|cried)\b",
    re.IGNORECASE,
)

# A prose paragraph in English almost always contains at least one of these.
# Requiring one avoids flagging standalone names/titles ("Jason Lycurgus
# Compson") that are legitimately identical in the translation.
_ENGLISH_FUNCTION_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "in",
        "is",
        "it",
        "its",
        "my",
        "not",
        "of",
        "on",
        "or",
        "our",
        "she",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)


def _normalise_for_compare(text: str) -> str:
    """Strip HTML, normalise punctuation/quotes, and collapse whitespace."""
    text = _HTML_TAG_RE.sub(" ", text)
    text = html_lib.unescape(text)
    for src, dst in (
        ("\u2019", "'"),
        ("\u2018", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2013", "-"),
        ("\u2014", "-"),
    ):
        text = text.replace(src, dst)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split()).strip().lower()


def is_untranslated(original: str, translated: str) -> bool:
    """Return True when *translated* is just the English source text."""
    if not isinstance(original, str) or not isinstance(translated, str):
        return False

    orig = _normalise_for_compare(original)
    trans = _normalise_for_compare(translated)
    if not orig or not trans:
        return False

    alpha = sum(c.isalpha() for c in orig)
    words = _WORD_RE.findall(orig)
    if alpha < _MIN_PROSE_ALPHA or len(words) < _MIN_PROSE_WORDS:
        return False
    if not _ENGLISH_FUNCTION_WORDS.intersection(words):
        return False

    return orig == trans


def has_english_dialogue_tag(text: str) -> bool:
    """Return True when translated text still contains an English speech tag."""
    if not isinstance(text, str):
        return False
    return bool(_ENGLISH_DIALOGUE_TAG_RE.search(text))


def _should_preserve(
    tag: Tag, preserve_tags: set[str], preserve_classes: set[str]
) -> bool:
    """Check if *tag* (or any of its ancestors) should be preserved."""
    for current in [tag, *tag.parents]:
        if getattr(current, "name", None) in preserve_tags:
            return True
        if hasattr(current, "get"):
            classes: list[str] | str = current.get("class") or []  # type: ignore[assignment]
            if isinstance(classes, str):
                classes = classes.split()
            if any(cls in preserve_classes for cls in classes):
                return True
    return False


def _get_translatable_nodes(soup: BeautifulSoup) -> list[Tag]:
    """Return all translatable tag nodes from a BeautifulSoup *soup*."""
    return [
        tag
        for tag in soup.find_all(TRANSLATE_TAGS)
        if tag.get_text(strip=True)
        and not tag.find(BLOCK_TAGS)
        and not _should_preserve(tag, PRESERVE_TAGS, PRESERVE_CLASSES)
    ]


def count_translatable_chars(html_bytes: bytes) -> int:
    """Count total characters in translatable text nodes and attributes."""
    soup = BeautifulSoup(html_bytes, "lxml-xml")
    nodes = _get_translatable_nodes(soup)
    text_chars = sum(len(_extract_text_with_emphasis(node)) for node in nodes)
    attrs = _collect_translatable_attributes(soup, nodes)
    attr_chars = sum(len(val) for _, _, val in attrs)
    return text_chars + attr_chars


def _extract_text_with_emphasis(node: Tag) -> str:
    """Extract text content keeping only emphasis tags for translation.

    ``<br/>`` tags are preserved as ``\\n`` so line breaks are not lost.
    """
    parts: list[str] = []
    for child in node.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        elif isinstance(child, Tag) and child.name in EMPHASIS_TAGS:
            inner = _extract_text_with_emphasis(child)
            parts.append(f"<{child.name}>{inner}</{child.name}>")
        elif isinstance(child, Tag) and child.name == "br":
            parts.append("\n")
        else:
            parts.append(child.get_text())
    return "".join(parts).strip()


def _collect_translatable_attributes(soup: BeautifulSoup, nodes: list[Tag]) -> list:
    """Collect translatable attribute values from within text nodes and standalone tags."""
    results: list = []
    seen: set = set()

    def collect(tag: Tag) -> None:
        tid = id(tag)
        if tid in seen:
            return
        seen.add(tid)
        for attr in _ATTRS_TO_TRANSLATE:
            value = tag.get(attr)
            if isinstance(value, str) and value.strip():
                results.append((tag, attr, value.strip()))

    for node in nodes:
        for child in node.find_all():
            if not isinstance(child, Tag):
                continue
            if _should_preserve(child, PRESERVE_TAGS, PRESERVE_CLASSES):
                continue
            collect(child)

    for tag_name in _STANDALONE_ATTR_TAGS:
        for tag_elem in soup.find_all(tag_name):
            if not isinstance(tag_elem, Tag):
                continue
            if _should_preserve(tag_elem, PRESERVE_TAGS, PRESERVE_CLASSES):
                continue
            collect(tag_elem)

    return results


def _clean_translated(raw: str) -> str:
    """Sanitise the LLM's output: keep only known emphasis tags, strip the rest."""
    return _STRIP_TAGS_RE.sub("", raw.strip()).strip()


def _is_bad_translation(source: str, output: object) -> bool:
    """Return True when *output* is missing, still English, or mixed-language."""
    if not isinstance(output, str) or not output.strip():
        return True
    return is_untranslated(source, output) or has_english_dialogue_tag(output)


def _prepare_html_batches(
    html_bytes: bytes, char_limit: int, elem_limit: int
) -> tuple[BeautifulSoup, list[Tag], list, list[list[str]], list[list], int]:
    """Parse *html_bytes* and pack translatable nodes/attributes into batches."""
    soup = BeautifulSoup(html_bytes, "lxml-xml")
    nodes = _get_translatable_nodes(soup)
    attrs = _collect_translatable_attributes(soup, nodes)
    if not nodes and not attrs:
        return soup, nodes, attrs, [], [], 0

    texts: list[str] = [_extract_text_with_emphasis(node) for node in nodes]
    attr_texts = [val for _, _, val in attrs]
    char_count = sum(len(t) for t in texts) + sum(len(t) for t in attr_texts)

    all_texts = texts + attr_texts
    all_sources = [("node", i) for i in range(len(nodes))] + [
        ("attr", i) for i in range(len(attrs))
    ]

    batches: list[list[str]] = []
    source_batches: list[list] = []
    cur_batch: list[str] = []
    cur_sources: list = []
    cur_len = 0

    for text, source in zip(all_texts, all_sources):
        if (
            cur_len + len(text) > char_limit or len(cur_batch) >= elem_limit
        ) and cur_batch:
            batches.append(cur_batch)
            source_batches.append(cur_sources)
            cur_batch, cur_sources, cur_len = [], [], 0
        cur_batch.append(text)
        cur_sources.append(source)
        cur_len += len(text)
    if cur_batch:
        batches.append(cur_batch)
        source_batches.append(cur_sources)

    return soup, nodes, attrs, batches, source_batches, char_count


def extract_html_batches(
    html_bytes: bytes, char_limit: int, elem_limit: int
) -> list[list[str]]:
    """Return the exact text batches ``translate_html`` produces for *html_bytes*."""
    _, _, _, batches, _, _ = _prepare_html_batches(html_bytes, char_limit, elem_limit)
    return batches


def translate_html(
    html_bytes: bytes,
    engine: str,
    creativity: float | None = None,
    progress_cb: ProgressCallback | None = None,
    glossary: Glossary | None = None,
    extra_prompt: str = "",
    engine_config: EngineConfig | None = None,
    pretranslated_batches: list[list[str] | None] | None = None,
) -> tuple[bytes, int]:
    """Translate all translatable text nodes in *html_bytes*.

    Returns ``(translated_html_bytes, total_char_count)``.
    """
    cfg = engine_config or ENGINES[engine]
    soup, nodes, attrs, batches, source_batches, char_count = _prepare_html_batches(
        html_bytes, cfg.char_limit, cfg.elem_limit
    )
    if not nodes and not attrs:
        return html_bytes, 0

    total_batches = len(batches)

    # ── Translate each batch ──────────────────────────────────────────────────
    def translate_batch(
        batch_texts: list[str],
        _retried: bool = False,
        _quality_retried: bool = False,
        initial_result: list[str] | None = None,
    ) -> list[str]:
        try:
            result = (
                initial_result
                if initial_result is not None
                else cfg.translate(
                    batch_texts,
                    creativity=creativity,
                    glossary=glossary,
                    extra_prompt=extra_prompt,
                )
            )
            if len(result) == len(batch_texts):
                untranslated = [
                    i
                    for i, (source, output) in enumerate(zip(batch_texts, result))
                    if _is_bad_translation(source, output)
                ]
                if not untranslated:
                    return result
                if len(batch_texts) == 1:
                    if not _quality_retried:
                        return translate_batch(batch_texts, _quality_retried=True)
                    raise TranslationIncompleteError(
                        f"engine returned an empty or untranslated passage: "
                        f"{batch_texts[0][:100]!r}"
                    )
                # Keep the good translations and retry only the bad items.
                fixed = list(result)
                for idx in untranslated:
                    fixed[idx] = translate_batch([batch_texts[idx]])[0]
                return fixed
            if not _retried and len(batch_texts) > 1:
                return translate_batch(
                    batch_texts, _retried=True, _quality_retried=_quality_retried
                )
        except TranslationIncompleteError:
            raise
        except Exception:  # noqa: BLE001, S110 - exhausted retries, split below
            pass

        if len(batch_texts) == 1:
            raise TranslationIncompleteError(
                f"could not translate passage: {batch_texts[0][:100]!r}"
            )
        mid = len(batch_texts) // 2
        return translate_batch(batch_texts[:mid]) + translate_batch(batch_texts[mid:])

    translated_all: list[str] = []
    translated_sources: list = []
    for i, (batch, src_batch) in enumerate(zip(batches, source_batches)):
        if total_batches > 1:
            set_current_chapter_info(f"batch {i + 1}/{total_batches}")
        initial = (
            pretranslated_batches[i]
            if pretranslated_batches and i < len(pretranslated_batches)
            else None
        )
        translated = translate_batch(batch, initial_result=initial)
        translated_all.extend(translated)
        translated_sources.extend(src_batch)
        if progress_cb:
            progress_cb(i + 1, total_batches, sum(len(t) for t in batch))

    # ── Write back: nodes & attributes ────────────────────────────────────────
    for trans, (kind, idx) in zip(translated_all, translated_sources):
        if kind == "attr":
            tag, attr_name, _ = attrs[idx]
            tag[attr_name] = trans
            continue

        node = nodes[idx]
        cleaned = _clean_translated(trans)
        # Only preserve void elements and elements with translatable attrs.
        preserved_children = [
            child
            for child in node.children
            if isinstance(child, Tag)
            and child.name not in EMPHASIS_TAGS
            and (
                child.name in _VOID_ELEMENTS
                or any(a in _ATTRS_TO_TRANSLATE for a in child.attrs)
            )
        ]
        node.clear()
        if "<" in cleaned:
            parts = _EMPHASIS_RE.split(cleaned)
            for j in range(0, len(parts), 2):
                parts[j] = html_lib.escape(parts[j], quote=False)
            escaped = "".join(parts)
            frag = BeautifulSoup(f"<x>{escaped}</x>", "lxml-xml").find("x")
            assert frag is not None
            for child in list(frag.children):
                node.append(child)
        else:
            node.append(NavigableString(cleaned))
        for child in preserved_children:
            node.append(child)

    return soup.encode("utf-8"), char_count
