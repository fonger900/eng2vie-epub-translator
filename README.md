# eng2vie-epub-translator

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/github/license/fonger900/eng2vie-epub-translator)](LICENSE)

![terminal image](./transepub.png)

Translate EPUB books from English to Vietnamese using AI translation engines.

**Supported Engines:** Azure Translator, Google Gemini, DeepSeek, Alibaba Qwen, OpenRouter, Google Cloud Translation, DeepL

## Features

- Multi-engine AI translation (7 engines)
- Parallel processing with progress bars and char/token tracking
- Smart caching — resume interrupted runs, EPUB hash integrity check, atomic writes
- HTML attribute translation — `alt`, `title`, `placeholder`, `aria-label`
- Pronoun matrix / glossary injection with validation and match stats
- Proactive rate limiting — stays under API RPM limits, configurable via `--rpm`
- Configurable batching, threading, creativity/temperature, chapter timeout
- Instant cancellation — Ctrl+C interrupts retry loops immediately

## Prerequisites

- Python 3.11+
- [UV package manager](https://github.com/astral-sh/uv) (recommended)

## Installation

Install the CLI as an isolated tool — no repo clone needed:

```bash
uv tool install eng2vie-epub-translator
```

This gives you a global `eng2vie-epub-translator` command that can be run from
any directory. To try it once without installing anything:

```bash
uvx eng2vie-epub-translator book.epub
```

(`pipx install eng2vie-epub-translator` works too if you don't use uv.)

Then add your API keys, either as shell environment variables or in a `.env`
file in the directory you run the tool from:

```dotenv
GEMINI_API_KEY=your-key-here
```

See the [Authentication](#authentication) table below for every supported
variable.

<details>
<summary>Developing from source</summary>

```bash
git clone https://github.com/fonger900/eng2vie-epub-translator.git
cd eng2vie-epub-translator
uv sync
cp .env.example .env
# Edit .env with your API keys
```

Run commands inside the repo as `uv run eng2vie-epub-translator ...`.
</details>

## Usage

```bash
# Basic translation (auto-detects engine from available API keys)
eng2vie-epub-translator book.epub

# With specific engine
eng2vie-epub-translator book.epub -e alibaba

# Translate specific chapters
eng2vie-epub-translator book.epub -i 1-5

# List chapters with char counts
eng2vie-epub-translator book.epub --list

# Custom output path
eng2vie-epub-translator book.epub -o translated.epub

# Parallel threads
eng2vie-epub-translator book.epub -t 8

# Creativity/temperature for LLM engines
eng2vie-epub-translator book.epub --creativity 0.5

# Glossary for consistent character pronouns and terminology
eng2vie-epub-translator book.epub -g glossary.toml

# Fresh translation (ignore cache)
eng2vie-epub-translator book.epub --fresh

# Dry-run: validate glossary, count chars, estimate cost, scan glossary matches
eng2vie-epub-translator book.epub --dry-run

# Batch API is opt-in (50% cheaper, async turnaround — ideal for overnight runs)
# Without --batch, requests stay synchronous.
# OpenRouter batch requires a model with a batch variant (e.g. google/gemini-3.5-flash-lite).
eng2vie-epub-translator book.epub -e gemini --batch
eng2vie-epub-translator book.epub -e openrouter --batch
# Or submit at night and exit immediately, then collect in the morning:
eng2vie-epub-translator book.epub -e gemini --batch --no-wait
eng2vie-epub-translator book.epub -e gemini --batch
eng2vie-epub-translator book.epub -e openrouter --batch --no-wait
eng2vie-epub-translator book.epub -e openrouter --batch

# Override API rate limit (paid tier)
eng2vie-epub-translator book.epub --rpm 60

# Set per-chapter timeout (default: 600s)
eng2vie-epub-translator book.epub --chapter-timeout 300

# Verbose per-request logging
eng2vie-epub-translator book.epub --verbose

# Extra prompt instructions from file
eng2vie-epub-translator book.epub -p instructions.txt
```

## Configuration

### Authentication

Copy `.env.example` and add API keys for your chosen engine(s):

```bash
cp .env.example .env
```

| Engine | Env Variable |
|---|---|
| Azure Translator | `AZURE_TRANSLATOR_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| Alibaba DashScope | `DASHSCOPE_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Google Cloud Translation | `GOOGLE_TRANSLATE_API_KEY` |
| DeepL | `DEEPL_API_KEY` |

### Settings

Defaults are built into the CLI:

- `--engine auto` — auto-detects engine from available API keys
- `--threads 4` — concurrent translation threads
- `--creativity` — LLM temperature (engine defaults if not set)

No config file needed — use CLI flags, and put API keys in `.env` (or environment variables).

### Glossary (pronoun matrix + terminology)

Ensure consistent character voices with a glossary:

```bash
# Auto-detected from .eng2vie-epub-translator/glossary.toml or ~/.config/eng2vie-epub-translator/glossary.toml
eng2vie-epub-translator book.epub

# Explicit path
eng2vie-epub-translator book.epub -g my-glossary.toml
```

Glossary format (`.toml`):

```toml
[narrative]
pov = "first-person"    # first-person, third-person, or mixed
narrator = "tôi"        # narrator's self-reference
notes = "Keep the source POV fixed in every batch."

[characters.John]
self = "tôi"            # how John refers to himself in dialogue
form = "anh"            # how others address John
narrator = "anh ấy"     # how narration refers to John
aliases = ["Johnny"]    # other names/nicknames for John
avoid = ["lão"]         # optional hard bans for this character
note = "ông chủ, ~40 tuổi"

[relationships."John->Mary"]
self = "anh"            # John refers to himself this way when speaking to Mary
address = "em"          # John calls Mary this way

[terms]
"machine learning" = "học máy"
"the King" = "Nhà vua"
```

See [.eng2vie-epub-translator/glossary.example.toml](.eng2vie-epub-translator/glossary.example.toml) for all options.

### Fixing mixed Vietnamese pronouns

Pronoun mixing usually comes from three things: no glossary, a prompt that
changes the book's point of view, and reusing the cache after editing the
prompt/glossary.

1. **Lock the book's POV.** In `[narrative]`, set `pov` and `narrator`. A
   first-person book must stay `tôi/chúng tôi` in narration; do not let the
   model switch to `ta/chúng ta` for style.
2. **Lock each character separately for narration and dialogue.** Use
   `narrator` for how the narration refers to a character, and `self`/`form`
   for dialogue. Add `avoid` for variants the model keeps mixing in (`hắn`,
   `gã`, `cậu ta`, `anh ta`, …).
3. **Use relationship pairs for dialogue.** Vietnamese pronouns depend on who
   is speaking to whom, so `[relationships."Kirill->Red"]` is more reliable
   than one global pronoun per character.
4. **Re-translate after editing.** Prompt and glossary changes do not
   invalidate the cache. Use `--fresh`, or `--retranslate 1,2,3` for selected
   chapters.

Test one chapter before paying for a full run:

```bash
eng2vie-epub-translator book.epub test-ch1.epub -i 1 --fresh --creativity 0.2
```

Lower creativity (`0.2-0.3`) reduces pronoun variation. The glossary is
injected last and overrides conflicting book-level prompt rules.

## Cost Optimization

| Engine | Approx. Cost | Notes |
|---|---|---|
| Azure Translator | ~$25/million chars | Cheap for bulk, free tier: 2M chars/month |
| Alibaba Qwen | ~$0.80/million chars | Best value, qwen-mt-plus optimized for translation |
| DeepSeek | ~$2/million chars | Often has free tier promotions |
| OpenRouter | Model-dependent | One API for many models, including free ones. Set `OPENROUTER_MODEL`. |
| Google Gemini | ~$1.50/million chars | Free tier: 15 RPM, 250K tokens/min. Check limits. |
| Google Cloud Translation | ~$20/million chars | Premium MT, no LLM overhead |
| DeepL | ~$25/million chars | Free tier: 500K chars/month |

## Resume Capability

Each translated chapter is cached in `{output}.cache.json` with atomic writes:

- **Normal run**: Uses cache to skip already-translated chapters — re-run the same command to resume.
- **Partial-output repair**: Cached chapters are checked before reuse; if a chapter still contains English prose (from an old interrupted/rate-limited run), it is re-translated automatically.
- **EPUB hash check**: Warns if the source EPUB changed since cache was created.
- **Corruption recovery**: Corrupted cache files are detected and replaced automatically.
- **Fresh run**: `--fresh` ignores the cache and translates everything from scratch.
- Cache is never automatically deleted — delete `output.epub.cache.json` manually if needed.

## Developer Documentation

- [Architecture](docs/architecture.md) — code structure, pipeline, threading, known issues
- [Engines](docs/engines.md) — engine registry pattern, adding new engines, retry strategies

## Known Issues / Limitations

- **LLM engines may hallucinate or invent content** at high creativity values. Stick to `--creativity 0.3-0.8` for faithful translation.
- **Very large chapters** (30K+ chars) may hit API token limits especially with glossary + extra prompt. Split the EPUB into smaller sections or use `--chapter-timeout` to skip problematic chapters.
- **Free tier rate limits**: Gemini free tier limits at 15 RPM. Use `--dry-run` to preview batch count and estimated minimum runtime.
- **Failed chapters stay English**: if a chapter cannot be translated after all retries, it is reported, left in English, and **not cached** — re-run the same command to retry it. The tool never silently caches a half-English chapter.
- **Mixed-language output is retried**: a leftover English speech tag (e.g. `Jason said`) triggers a retry; if it persists, the chapter fails and is not cached.
- **TOC/nav failures don't abort the run**: if the TOC or nav document cannot be translated after retries, chapter translation continues. The TOC/nav is reported as partial and not cached; re-run the same command to retry it.

## License

MIT — see [LICENSE](LICENSE).

## Support

Open an issue on GitHub.
