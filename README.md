# fa-dev-wiki-bot

Automated EN -> FA (`/fa` subpage) documentation translation pipeline for [Fandom Developers Wiki](https://dev.fandom.com).

## Architecture

1. **Fetcher & Format Detector (`wiki_pipeline/fetcher.py`):** Fetches English wikitext from `https://dev.fandom.com/api.php` and detects Dev Wiki documentation mode (`transclude_params` via `{{:<Page>|...}}`, `legacy_en`, or `standalone`).
2. **Reference & Code Protection (`wiki_pipeline/ref_manager.py`, `wiki_pipeline/code_protector.py`):** Locks `<ref>`, `<syntaxhighlight>`, `<source>`, `<pre>`, `<code>`, `{{ImportJS|...}}`, `{{Code|...}}`, MediaWiki page titles (`MediaWiki:...`, `Special:...`), JS/CSS/Lua identifiers, template parameter keys, magic words, URLs, and interwikis using immutable placeholders.
3. **Section / Parameter Writer (`wiki_pipeline/writer.py`):** Uses Gemini Series-4 models (`gemini-4-helium` -> `gemini-helium` -> `gemini-4-hydrogen`) with strict completeness rules, Fandom UI + Dev Wiki technical glossary hints, and sanitized error formatting.
4. **Link Preservation & RTL Formatting (`wiki_pipeline/link_mapper.py`, `wiki_pipeline/template_mapper.py`):** Preserves Dev Wiki templates cleanly and wraps Persian `/fa` output in `<div lang="fa" dir="rtl" class="mw-content-rtl">...</div>`.
5. **QA Gate (`wiki_pipeline/qa_gate.py`):** Enforces >= 65% length ratio, restored placeholders, zero Arabic `ي`/`ك`, parameter key integrity (for transclusion subpages), and balanced wiki syntax.
6. **Gentle Queue & Publisher (`wiki_pipeline/discovery.py`, `wiki_pipeline/publisher.py`, `wiki_pipeline/batch.py`):** Maintains `dev_pipeline_state.db`, strictly excludes `.js`/`.css`/`.lua`/`.json`, `/doc`, non-mainspace pages, and language subpages, defaults to `--limit 5` and `--delay 15` seconds between edits, and protects existing `/fa` translations.

## Quick Start

```bash
pip install -r requirements.txt

# Preview queue without hitting Gemini or editing the wiki
python -m wiki_pipeline.batch --status-only

# Dry-run a single documentation page locally
python -m wiki_pipeline.cli --page "Global Lua Modules/Base64" --dry-run
```

Required environment variables (`.env` locally or GitHub Repository Secrets):
- `GEMINI_API_KEY`
- `FANDOM_BOT_USER`
- `FANDOM_BOT_PASSWORD`
