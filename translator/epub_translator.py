"""Top-level EPUB translation orchestration."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from ebooklib import ITEM_DOCUMENT, epub
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from .config import Glossary, load_glossary, scan_glossary_matches, validate_glossary
from .engines.base import (
    ENGINES,
    EngineConfig,
    RateLimiter,
    request_cancel,
    reset_cancel_event,
    set_current_chapter,
    set_verbose,
)
from .html_translator import (
    _collect_translatable_attributes,
    _extract_text_with_emphasis,
    _get_translatable_nodes,
    extract_html_batches,
    has_english_dialogue_tag,
    is_untranslated,
    translate_html,
)
from .toc import (
    collect_toc_and_nav_batches,
    rebuild_toc_links,
    translate_toc_and_nav,
)

console = Console()

_MAX_NAME_LEN = 30
_CACHE_HASH_KEY = "__epub_hash__"


def _short_name(name: str) -> str:
    """Shorten an item path for display, e.g. ``OEBPS/Text/ch01.xhtml`` → ``ch01.xhtml``."""
    basename = os.path.basename(name)
    if len(basename) > _MAX_NAME_LEN:
        return "…" + basename[-(_MAX_NAME_LEN - 1) :]
    return basename


def _repack_epub(path: str) -> None:
    """Rewrite the epub zip in-place to fix CRC mismatches from ebooklib."""
    original = Path(path).read_bytes()
    buf = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(original), "r") as src,
        zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as dst,
    ):
        if "mimetype" in src.namelist():
            dst.writestr(
                zipfile.ZipInfo("mimetype"),
                src.read("mimetype"),
                compress_type=zipfile.ZIP_STORED,
            )
        for item in src.infolist():
            if item.filename == "mimetype":
                continue
            dst.writestr(item.filename, src.read(item.filename))
    Path(path).write_bytes(buf.getvalue())


def get_spine_items(book: epub.EpubBook) -> list[epub.EpubItem]:
    """Return spine items in spine order, skipping any missing IDs."""
    spine_ids = [idref for idref, _ in book.spine]
    by_id = {item.get_id(): item for item in book.get_items_of_type(ITEM_DOCUMENT)}
    return [by_id[sid] for sid in spine_ids if sid in by_id]


# ── Helpers ───────────────────────────────────────────────────────────────────


def _compute_epub_hash(input_path: str) -> str | None:
    """Return MD5 hex digest of *input_path* if it exists."""
    epub_path = Path(input_path)
    return (
        hashlib.md5(epub_path.read_bytes()).hexdigest() if epub_path.exists() else None
    )


def _load_cache(
    cache_path: Path,
    input_path: str,
    fresh: bool,
    epub_hash: str | None = None,
) -> dict[str, str]:
    """Load and validate the translation cache.

    Validates JSON integrity and checks that the cache matches the current EPUB.
    Returns an empty dict if the cache is missing, corrupted, or fresh is True.
    """
    if fresh or not cache_path.exists():
        return {}

    try:
        data = json.loads(cache_path.read_text())
    except json.JSONDecodeError:
        console.print(
            "[yellow]Warning:[/yellow] Cache file is corrupted, starting fresh"
        )
        return {}

    if not isinstance(data, dict):
        console.print("[yellow]Warning:[/yellow] Invalid cache format, starting fresh")
        return {}

    # Check EPUB hash to detect changed source files
    current_hash = (
        epub_hash if epub_hash is not None else _compute_epub_hash(input_path)
    )
    cached_hash = data.pop(_CACHE_HASH_KEY, None)
    if cached_hash and cached_hash != current_hash:
        console.print(
            "[yellow]Warning:[/yellow] EPUB has changed since cache was created. "
            "Use [bold]--fresh[/bold] to re-translate from scratch."
        )

    return data


def _save_cache(
    cache_path: Path,
    cache: dict[str, str],
    input_path: str,
    epub_hash: str | None = None,
) -> None:
    """Save cache with EPUB integrity hash using an atomic write."""
    current_hash = (
        epub_hash if epub_hash is not None else _compute_epub_hash(input_path)
    )
    if current_hash is not None:
        cache[_CACHE_HASH_KEY] = current_hash
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(cache, ensure_ascii=False))
    os.replace(tmp_path, cache_path)
    cache.pop(_CACHE_HASH_KEY, None)


def _cached_chapter_is_complete(source_texts: list[str], cached_html: str) -> bool:
    """Check that a cached chapter really is translated."""
    try:
        cached_soup = BeautifulSoup(cached_html, "lxml-xml")
    except Exception:  # noqa: BLE001 - broken cache content, treat as invalid
        return False
    cached_nodes = _get_translatable_nodes(cached_soup)
    if len(cached_nodes) != len(source_texts):
        return False

    for source_text, cached_node in zip(source_texts, cached_nodes):
        cached_text = _extract_text_with_emphasis(cached_node)
        if is_untranslated(source_text, cached_text):
            return False
        if has_english_dialogue_tag(cached_text):
            return False
    return True


def _scan_chapters(
    work_items: list[tuple[int, epub.EpubItem]],
    cache: dict[str, str],
    fresh: bool,
    retranslate: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Scan chapters to pre-calculate metrics and cache statuses."""
    jobs = []
    invalid_cached = 0
    for i, item in work_items:
        name = item.get_name()
        content = item.get_content()

        soup = BeautifulSoup(content, "lxml-xml")
        nodes = _get_translatable_nodes(soup)
        attrs = _collect_translatable_attributes(soup, nodes)
        node_texts = [_extract_text_with_emphasis(n) for n in nodes]
        char_count = sum(len(t) for t in node_texts)
        char_count += sum(len(val) for _, _, val in attrs)
        elem_count = len(nodes) + len(attrs)

        is_retranslate = bool(retranslate and i in retranslate)
        is_cached = name in cache and not fresh and not is_retranslate

        cached_content = cache.get(name) if is_cached else None
        if is_cached and (
            not isinstance(cached_content, str)
            or not _cached_chapter_is_complete(node_texts, cached_content)
        ):
            cache.pop(name, None)
            is_cached = False
            cached_content = None
            invalid_cached += 1

        jobs.append(
            {
                "index": i,
                "item": item,
                "name": name,
                "char_count": char_count,
                "elem_count": elem_count,
                "is_cached": is_cached,
                "cached_content": cached_content,
            }
        )
    if invalid_cached:
        console.print(
            f"[yellow]Warning:[/yellow] {invalid_cached} cached chapter(s) "
            "contain untranslated text — re-translating them."
        )
    return jobs


def _print_book_info(
    total_items: int,
    engine: str,
    threads: int,
    jobs: list[dict[str, Any]],
    glossary: Glossary | None = None,
    extra_prompt: str = "",
    batch: bool = False,
) -> None:
    """Print book summary metrics and estimated cost."""
    total_chars = sum(j["char_count"] for j in jobs)
    cached_chars = sum(j["char_count"] for j in jobs if j["is_cached"])
    pending_chapters = [j["char_count"] for j in jobs if not j["is_cached"]]
    pending_elems = [j["elem_count"] for j in jobs if not j["is_cached"]]
    total_pending = sum(pending_chapters)

    mode = " (batch 50% off)" if batch else ""
    console.print(
        f"[bold]Book:[/bold] {total_items} items  "
        f"[bold]Engine:[/bold] {engine}{mode}  "
        f"[bold]Threads:[/bold] {threads}"
    )
    console.print(
        f"[bold]Total:[/bold] {total_chars:,} chars  "
        f"[bold]Cached:[/bold] {cached_chars:,} chars  "
        f"[bold]Pending:[/bold] {total_pending:,} chars"
    )

    if engine == "gemini" and total_pending > 0:
        from .engines.base import build_prompt
        from .engines.gemini import estimate_gemini_cost

        prompt_chars = len(build_prompt(glossary, extra_prompt))
        est = estimate_gemini_cost(
            pending_chapters,
            prompt_chars=prompt_chars,
            elem_counts=pending_elems,
            batch=batch,
        )
        if est > 0:
            console.print(f"[bold]Est. cost:[/bold] ${est:.4f}")
        else:
            console.print("[bold]Est. cost:[/bold] [green]free[/green]")

        # Warn about free tier RPM limits for lite models (not applicable in batch mode)
        import os

        model = os.environ.get("GEMINI_MODEL") or ""
        if not batch and "lite" in model.lower():
            batch_count = sum(
                max(1, (c + 10_000 - 1) // 10_000) for c in pending_chapters if c > 0
            )
            if batch_count > 15:
                est_min = batch_count / 15
                console.print(
                    f"[yellow]Free tier:[/yellow] {batch_count} API calls"
                    f" at 15 RPM = ~{est_min:.0f} min minimum"
                )


def _confirm_proceed(cached_chars: int, fresh: bool) -> bool:
    """Prompt user to confirm. Returns True to proceed, False to abort."""
    if not sys.stdin.isatty():
        return True
    if not fresh:
        console.print(
            f"\n[bold yellow]Use cache for {cached_chars:,} chars?[/bold yellow]"
        )
    try:
        choice = input("\nProceed? [Y/n] ").strip().lower()
        if choice and choice not in ("y", "yes"):
            console.print("[yellow]Aborted[/yellow]")
            return False
    except (EOFError, KeyboardInterrupt):
        console.print("\n[yellow]Aborted[/yellow]")
        return False
    return True


def _setup_progress(
    threads: int,
) -> tuple[Progress, TaskID, TaskID, list[TaskID], threading.Lock, list[int]]:
    """Create progress bar and worker tracking."""
    progress = Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        expand=True,
    )
    toc_task = progress.add_task("[yellow]Translating TOC", total=1)
    overall_task = progress.add_task("[bold green]Overall", total=0)
    worker_tasks = [
        progress.add_task("", total=1, visible=False) for _ in range(threads)
    ]
    return (
        progress,
        toc_task,
        overall_task,
        worker_tasks,
        threading.Lock(),
        list(range(threads)),
    )


def _print_results(
    output_path: str,
    engine: str,
    total_chars: int,
    cached_chars: int,
    failed: list[tuple[str, str]],
    untranslated: list[str] | None = None,
    batch: bool = False,
) -> None:
    """Print final summary, cost, and failure details."""
    if engine == "gemini":
        from .engines.gemini import actual_gemini_cost, get_gemini_stats

        cost = actual_gemini_cost(batch=batch)
        stats = get_gemini_stats()
        prompt_tok = stats["prompt_tokens"]
        output_tok = stats["output_tokens"]
        total_tok = stats["total_tokens"]
        if cost > 0:
            console.print(
                f"[bold]Cost:[/bold] ${cost:.4f}  "
                f"([dim]{prompt_tok:,} in + {output_tok:,} out = "
                f"{total_tok:,} tokens[/dim])"
            )
        elif total_tok > 0:
            console.print(
                f"[bold]Cost:[/bold] [green]free[/green]  "
                f"([dim]{prompt_tok:,} in + {output_tok:,} out = "
                f"{total_tok:,} tokens[/dim])"
            )
        if total_chars > 0 and total_tok > 0:
            ratio = stats["tokens_per_char"]
            avg_call = stats["avg_tokens_per_call"]
            calls = stats["api_calls"]
            input_pct = prompt_tok / total_tok * 100 if total_tok else 0
            console.print(
                "\n[bold]Token analysis[/bold] [dim](use for future estimates)[/dim]:"
            )
            console.print(
                f"  Tokens per char: [bold]{ratio:.2f}[/bold]  |  API calls: {calls}"
            )
            console.print(
                f"  Avg tokens/call: {avg_call:,.0f}"
                f"  |  Split: {input_pct:.0f}% in / {100 - input_pct:.0f}% out"
            )

    status = (
        "[bold yellow]⚠ Partial[/bold yellow]"
        if untranslated
        else "[bold green]✓ Done[/bold green]"
    )
    console.print(
        f"{status} → {output_path}  "
        f"([dim]{total_chars:,} chars translated ({total_chars // 4:,} tokens)[/dim], "
        f"[dim]{cached_chars:,} cached[/dim])"
    )

    if untranslated:
        console.print(
            f"\n[yellow]{len(untranslated)} chapter(s) still contain English[/yellow]"
            " (interrupted or failed). Re-run the same command to finish them —"
            " completed chapters are reused from the cache."
        )
        for name in untranslated[:5]:
            console.print(f"  [yellow]•[/yellow] {_short_name(name)}")
        if len(untranslated) > 5:
            console.print(f"  [dim]... and {len(untranslated) - 5} more[/dim]")

    if failed:
        # Categorize failures for targeted recovery advice
        quota_fails = []
        network_fails = []
        parse_fails = []
        other_fails = []
        for name, err in failed:
            err_lower = err.lower()
            if any(
                kw in err_lower
                for kw in (
                    "quota",
                    "limit exceeded",
                    "daily limit",
                    "insufficient quota",
                    "billing",
                    "payment required",
                    "rate limit",
                )
            ):
                quota_fails.append((name, err))
            elif any(
                kw in err_lower
                for kw in (
                    "timeout",
                    "connection",
                    "network",
                    "reset by peer",
                    "refused",
                )
            ):
                network_fails.append((name, err))
            elif "parse" in err_lower or "json" in err_lower:
                parse_fails.append((name, err))
            else:
                other_fails.append((name, err))

        console.print(
            f"\n[bold red]{len(failed)} item(s) failed[/bold red]"
            f" ([dim]re-run to retry[/dim]):"
        )

        def _show_group(label, items, advice):
            if not items:
                return
            console.print(f"\n  [bold]{label}[/bold] ({len(items)}):")
            for name, err in items[:5]:
                short = _short_name(name)
                console.print(f"    [red]•[/red] {short}: {err[:120]}")
            if len(items) > 5:
                console.print(f"    [dim]... and {len(items) - 5} more[/dim]")
            console.print(f"  [dim]Fix: {advice}[/dim]")

        _show_group(
            "Quota / rate limit",
            quota_fails,
            "Check API billing, reduce --creativity, wait before retrying.",
        )
        _show_group(
            "Network / timeout",
            network_fails,
            "Check internet connection. Set GEMINI_TIMEOUT higher or reduce --threads.",
        )
        _show_group(
            "Parse / JSON error",
            parse_fails,
            "API returned malformed response. Try different --creativity or engine.",
        )
        _show_group(
            "Other",
            other_fails,
            "Check error details above. Run with --verbose for request-level logs.",
        )


# ── Main ──────────────────────────────────────────────────────────────────────


def _run_batch(
    book: epub.EpubBook,
    jobs: list[dict[str, Any]],
    cache: dict[str, str],
    input_path: str,
    output_path: str,
    cfg: EngineConfig,
    *,
    creativity: float | None = None,
    glossary: Glossary | None = None,
    extra_prompt: str = "",
    fresh: bool = False,
    no_wait: bool = False,
    poll_interval: int = 30,
) -> tuple[
    bool,
    list[str] | None,
    list[list[str] | None] | None,
    dict[str, list[list[str] | None]],
]:
    """Submit (or resume) a Gemini or OpenRouter Batch API job.

    Returns ``(should_exit, toc_result, nav_results, chapter_results)``.
    When ``should_exit`` is True (e.g. ``no_wait=True`` or interrupted while
    waiting), the caller should return without modifying the output EPUB.
    """
    if cfg.name == "openrouter":
        from .engines import openrouter as batch_engine

        engine_label = "OpenRouter"
        build_request_body = batch_engine.build_openrouter_request_body
        parse_results = batch_engine.parse_openrouter_batch_results
        submit_batch = batch_engine.submit_openrouter_batch
        wait_batch = batch_engine.wait_for_openrouter_batch
    else:
        from .engines import gemini as batch_engine

        engine_label = "Gemini"
        build_request_body = batch_engine.build_gemini_request_body
        parse_results = batch_engine.parse_gemini_batch_responses
        submit_batch = batch_engine.submit_gemini_batch
        wait_batch = batch_engine.wait_for_gemini_batch

    uncached_toc, nav_name, nav_batches = collect_toc_and_nav_batches(
        book, cache, cfg.char_limit, cfg.elem_limit
    )
    chapter_batch_counts: dict[str, int] = {}
    planned_requests: list[tuple[str, list[str]]] = []

    if uncached_toc:
        planned_requests.append(("__toc__", uncached_toc))
    if nav_name and nav_batches:
        for i, batch_texts in enumerate(nav_batches):
            planned_requests.append((f"__nav__:{i}", batch_texts))
    for job in jobs:
        if job["is_cached"]:
            continue
        ch_batches = extract_html_batches(
            job["item"].get_content(), cfg.char_limit, cfg.elem_limit
        )
        chapter_batch_counts[job["name"]] = len(ch_batches)
        for i, batch_texts in enumerate(ch_batches):
            planned_requests.append((f"ch:{job['name']}:{i}", batch_texts))

    if not planned_requests:
        return False, None, None, {}

    batch_state_path = Path(output_path + ".batch.json")
    batch_name: str | None = None
    expected_keys = [k for k, _ in planned_requests]

    if batch_state_path.exists() and not fresh:
        try:
            saved = json.loads(batch_state_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and isinstance(saved.get("batch_name"), str):
                batch_name = saved["batch_name"]
                if isinstance(saved.get("keys"), list):
                    expected_keys = [str(k) for k in saved["keys"]]
                console.print(
                    f"[cyan]Resuming {engine_label} batch:[/cyan] {batch_name}"
                )
        except (OSError, json.JSONDecodeError):
            batch_name = None

    if not batch_name:
        requests_list = [
            (
                req_key,
                build_request_body(
                    texts,
                    creativity=creativity,
                    glossary=glossary,
                    extra_prompt=extra_prompt,
                ),
            )
            for req_key, texts in planned_requests
        ]
        if engine_label == "Gemini":
            batch_name = submit_batch(
                requests_list,
                display_name=Path(input_path).stem[:100] or "epub-translation",
            )
        else:
            batch_name = submit_batch(requests_list)
        batch_state_path.write_text(
            json.dumps(
                {"batch_name": batch_name, "keys": expected_keys},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        console.print(
            f"[green]Submitted {engine_label} batch:[/green] {batch_name} "
            f"({len(requests_list)} requests)"
        )
        if no_wait:
            console.print(
                "[dim]Re-run the same command without --no-wait to collect results.[/dim]"
            )
            return True, None, None, {}

    last_state = ""

    def on_status(state: str, elapsed: float) -> None:
        nonlocal last_state
        if state != last_state or int(elapsed) % (poll_interval * 4) < poll_interval:
            console.print(f"[dim][Batch] {batch_name}: {state} ({elapsed:.0f}s)[/dim]")
            last_state = state

    try:
        job_data = wait_batch(
            batch_name, poll_interval=poll_interval, on_status=on_status
        )
    except KeyboardInterrupt:
        console.print(
            f"\n[yellow]Batch still running on {engine_label}:[/yellow] {batch_name}\n"
            "[dim]Re-run the same command later to collect results.[/dim]"
        )
        return True, None, None, {}
    except RuntimeError:
        batch_state_path.unlink(missing_ok=True)
        raise

    parsed = parse_results(job_data, expected_keys)
    batch_state_path.unlink(missing_ok=True)

    pretranslated_toc = parsed.get("__toc__")
    pretranslated_nav: list[list[str] | None] | None = (
        [parsed.get(f"__nav__:{i}") for i in range(len(nav_batches))]
        if nav_name and nav_batches
        else None
    )
    chapter_results: dict[str, list[list[str] | None]] = {
        name: [parsed.get(f"ch:{name}:{i}") for i in range(count)]
        for name, count in chapter_batch_counts.items()
    }
    return False, pretranslated_toc, pretranslated_nav, chapter_results


def translate_epub(
    input_path: str,
    output_path: str,
    engine: str,
    only_chapters: set[int] | None = None,
    list_only: bool = False,
    threads: int = 4,
    creativity: float | None = None,
    glossary_path: str | None = None,
    fresh: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
    rpm: int | None = None,
    elem_limit: int | None = None,
    chapter_timeout: int = 600,
    retranslate_items: set[int] | None = None,
    extra_prompt: str = "",
    batch: bool = False,
    no_wait: bool = False,
    batch_poll_interval: int = 30,
) -> None:
    """Translate *input_path* from English to Vietnamese and write *output_path*."""
    if batch and engine not in ("gemini", "openrouter"):
        raise ValueError(
            "--batch is only supported with --engine gemini or --engine openrouter"
        )
    if no_wait and not batch:
        raise ValueError("--no-wait requires --batch")

    set_verbose(verbose)
    reset_cancel_event()

    engine_cfg: EngineConfig | None = None
    if (rpm is not None or elem_limit is not None) and engine in ENGINES:
        overrides: dict[str, Any] = {}
        if rpm is not None:
            overrides["limiter"] = RateLimiter(rpm=rpm)
            if verbose:
                console.print(f"[dim]Rate limit: {rpm} RPM[/dim]")
        if elem_limit is not None:
            overrides["elem_limit"] = elem_limit
            if verbose:
                console.print(f"[dim]Elem limit: {elem_limit}[/dim]")
        engine_cfg = replace(ENGINES[engine], **overrides)

    epub_hash = _compute_epub_hash(input_path)
    cache_path = Path(output_path + ".cache.json")
    cache: dict[str, str] = _load_cache(
        cache_path, input_path, fresh, epub_hash=epub_hash
    )

    if engine == "gemini":
        from .engines.gemini import reset_gemini_usage

        reset_gemini_usage()

    glossary: Glossary | None = None
    if glossary_path:
        glossary_file = Path(glossary_path)
        if not glossary_file.exists():
            console.print(f"[red]Glossary not found:[/red] {glossary_path}")
            return
        glossary = load_glossary(glossary_file)
    else:
        glossary = load_glossary()

    if glossary:
        console.print(
            f"[dim]Glossary:[/dim] {len(glossary.characters)} characters, "
            f"{len(glossary.terms)} terms"
        )
        warnings = validate_glossary(glossary)
        for w in warnings:
            console.print(f"  [yellow]! {w}[/yellow]")

    book = epub.read_epub(input_path)
    if not any(isinstance(item, epub.EpubNav) for item in book.items):
        book.add_item(epub.EpubNav())

    items = get_spine_items(book)

    if list_only:
        console.print("[bold]No.   Chars  File[/bold]")
        console.print("-" * 60)
        work_items = [(i, item) for i, item in enumerate(items, 1)]
        jobs = _scan_chapters(work_items, {}, False)
        total_chars = 0
        for job in jobs:
            console.print(
                str(job["index"]).ljust(5)
                + " "
                + str(job["char_count"]).rjust(10)
                + "  "
                + job["name"]
            )
            total_chars += job["char_count"]
        console.print("\n[bold]Total:[/bold] " + format(total_chars, ",") + " chars")
        return

    work_items = [
        (i, item)
        for i, item in enumerate(items, 1)
        if not only_chapters or i in only_chapters
    ]

    # Compile jobs in a single pass, sort by size descending
    # so large chapters start first and run in parallel from the start.
    jobs = _scan_chapters(work_items, cache, fresh, retranslate_items)
    jobs.sort(key=lambda j: j["char_count"], reverse=True)
    _print_book_info(
        len(items),
        engine,
        threads,
        jobs,
        glossary=glossary,
        extra_prompt=extra_prompt,
        batch=batch,
    )

    if dry_run:
        pending_chapters = [j["char_count"] for j in jobs if not j["is_cached"]]
        total_pending = sum(pending_chapters)
        if total_pending == 0:
            total_cached = sum(j["char_count"] for j in jobs if j["is_cached"])
            console.print(
                f"\n[bold green]All {total_cached:,} chars cached[/bold green]"
                " — no translation needed."
            )
        if glossary and not glossary.is_empty():
            chapter_texts = [
                BeautifulSoup(job["item"].get_content(), "xml").get_text()
                for job in jobs
            ]
            matches = scan_glossary_matches(glossary, chapter_texts)
            if matches:
                console.print("\n[bold]Glossary match stats:[/bold]")
                found_any = False
                for key, count in sorted(matches.items()):
                    label = key.removeprefix("[character] ")
                    is_char = key.startswith("[character] ")
                    tag = "[character]" if is_char else "[term]"
                    if count > 0:
                        console.print(
                            f"  [green]✓[/green] {tag} {label}: found {count} time(s)"
                        )
                        found_any = True
                    else:
                        console.print(
                            f"  [yellow]✗[/yellow] {tag} {label}: "
                            f"[dim]not found in text[/dim]"
                        )
                if not found_any:
                    console.print(
                        "  [dim]No glossary terms found in selected chapters.[/dim]"
                    )

        console.print(
            "\n[bold green]Dry run complete[/bold green] — no translation performed."
        )
        console.print(
            "[dim]Run without [bold]--dry-run[/bold] to start translation.[/dim]"
        )
        return

    cached_chars = sum(j["char_count"] for j in jobs if j["is_cached"])
    if not _confirm_proceed(cached_chars, fresh):
        return

    pretranslated_toc: list[str] | None = None
    pretranslated_nav: list[list[str] | None] | None = None
    pretranslated_chapters: dict[str, list[list[str] | None]] = {}
    if batch:
        effective_cfg = engine_cfg or ENGINES[engine]
        (
            should_exit,
            pretranslated_toc,
            pretranslated_nav,
            pretranslated_chapters,
        ) = _run_batch(
            book,
            jobs,
            cache,
            input_path,
            output_path,
            effective_cfg,
            creativity=creativity,
            glossary=glossary,
            extra_prompt=extra_prompt,
            fresh=fresh,
            no_wait=no_wait,
            poll_interval=batch_poll_interval,
        )
        if should_exit:
            return

    # Reset structural tracking counters
    total_chars = 0
    cached_chars = 0
    total_chars_lock = threading.Lock()
    cache_lock = threading.Lock()
    completed_lock = threading.Lock()
    completed_names: set[str] = set()

    progress, toc_task, overall_task, worker_tasks, worker_lock, free_workers = (
        _setup_progress(threads)
    )
    progress.update(overall_task, total=len(jobs))

    def process_chapter(job: dict[str, Any]) -> None:
        nonlocal total_chars, cached_chars
        item = job["item"]
        name = job["name"]

        if job["is_cached"]:
            item.set_content(job["cached_content"].encode("utf-8"))
            progress.update(overall_task, advance=1)
            with total_chars_lock:
                total_chars += job["char_count"]
                cached_chars += job["char_count"]
            with completed_lock:
                completed_names.add(name)
            return

        with worker_lock:
            wid = free_workers.pop(0)

        fname = _short_name(name)
        progress.update(
            worker_tasks[wid],
            description=f"  [cyan]{fname}[/cyan]",
            completed=0,
            total=1,
            visible=True,
        )

        def on_progress(batch_num: int, total_batches: int, batch_chars: int) -> None:
            nonlocal total_chars
            progress.update(
                worker_tasks[wid],
                description=f"  [cyan]{fname}[/cyan]",
                completed=batch_num,
                total=total_batches,
            )
            with total_chars_lock:
                total_chars += batch_chars

        try:
            set_current_chapter(_short_name(name))
            translated, _ = translate_html(
                item.get_content(),
                engine,
                creativity=creativity,
                progress_cb=on_progress,
                glossary=glossary,
                extra_prompt=extra_prompt,
                engine_config=engine_cfg,
                pretranslated_batches=pretranslated_chapters.get(name),
            )
        except Exception as e:
            raise RuntimeError(f"{name}: {e}") from e
        finally:
            progress.update(worker_tasks[wid], visible=False)
            with worker_lock:
                free_workers.append(wid)

        progress.update(overall_task, advance=1)
        with cache_lock:
            cache[name] = translated.decode("utf-8")
            _save_cache(cache_path, cache, input_path, epub_hash=epub_hash)
        with completed_lock:
            completed_names.add(name)
        item.set_content(translated)

    def restore_skipped(_i: int, item: epub.EpubItem) -> None:
        with cache_lock:
            cached_content = cache.get(item.get_name())
        if cached_content:
            item.set_content(cached_content.encode("utf-8"))

    failed: list[tuple[str, str]] = []
    toc_failed = False
    executor: ThreadPoolExecutor | None = None
    try:
        with progress:
            set_current_chapter("TOC")
            try:
                translate_toc_and_nav(
                    book,
                    engine,
                    cache,
                    creativity=creativity,
                    glossary=glossary,
                    extra_prompt=extra_prompt,
                    engine_config=engine_cfg,
                    pretranslated_toc=pretranslated_toc,
                    pretranslated_nav=pretranslated_nav,
                )
                _save_cache(cache_path, cache, input_path, epub_hash=epub_hash)
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - TOC failure must not abort chapters
                toc_failed = True
                progress.console.print(
                    f"\n[yellow]⚠ TOC/nav translation failed: {e}[/yellow]\n"
                    "[yellow]TOC/nav may be partially or fully untranslated and "
                    "is not cached. Chapters will still be translated; re-run "
                    "to retry the TOC/nav.[/yellow]"
                )
            progress.update(toc_task, advance=1, visible=False)

            executor = ThreadPoolExecutor(max_workers=threads)
            future_map = {
                executor.submit(process_chapter, job): job["name"] for job in jobs
            }
            for i, item in enumerate(items, 1):
                if only_chapters and i not in only_chapters:
                    restore_skipped(i, item)
            for future in as_completed(future_map):
                name = future_map[future]
                try:
                    future.result(timeout=chapter_timeout)
                except KeyboardInterrupt:
                    raise
                except TimeoutError:
                    failed.append((name, f"timed out after {chapter_timeout}s"))
                except Exception as e:  # noqa: BLE001 - record any chapter failure
                    failed.append((name, str(e)))
            executor.shutdown(wait=True)
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled by user[/yellow]")
        request_cancel()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        console.print("[dim]Saving partial progress...[/dim]")

    rebuild_toc_links(book)
    epub.write_epub(output_path, book)
    _repack_epub(output_path)
    _save_cache(cache_path, cache, input_path, epub_hash=epub_hash)

    untranslated = [job["name"] for job in jobs if job["name"] not in completed_names]
    if toc_failed:
        untranslated.insert(0, "TOC")
    _print_results(
        output_path,
        engine,
        total_chars,
        cached_chars,
        failed,
        untranslated=untranslated,
        batch=batch,
    )
