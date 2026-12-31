# fa-dev-wiki-bot

Automated standalone EN -> FA documentation translation pipeline reading from [Fandom Developers Wiki](https://dev.fandom.com) (`https://dev.fandom.com/api.php`) and publishing exclusively to the separate Persian Developers Wiki (`https://dev.fandom.com/fa/api.php`).

## Architecture

1. **Read-Only English Fetcher (`wiki_pipeline/fetcher.py`):** Fetches English wikitext from `https://dev.fandom.com/api.php`, unwraps `{{{param|default}}}` transclusion fallbacks into clean standalone source, and strips root-wiki `{{LangSelect}}`/`{{Languages}}`/`{{Untranslated}}` shells.
2. **Reference & Code Protection (`wiki_pipeline/ref_manager.py`, `wiki_pipeline/code_protector.py`):** Locks `<ref>`, `<syntaxhighlight>`, `<source>`, `<pre>`, `<code>`, `{{ImportJS|...}}`, `{{Code|...}}`, MediaWiki page titles (`MediaWiki:...`, `Special:...`), JS/CSS/Lua identifiers, template parameter keys, magic words, URLs, and interwikis using immutable placeholders.
3. **Section Writer (`wiki_pipeline/writer.py`):** Uses Gemini Series-4 models (`gemini-4-helium` -> `gemini-helium` -> `gemini-4-hydrogen`) with strict completeness rules, Fandom UI + Dev Wiki technical glossary hints, `[[en:...]]` interwiki linking, and secret-redacted error formatting.
4. **Link & Template Cleanup (`wiki_pipeline/link_mapper.py`, `wiki_pipeline/template_mapper.py`):** Normalizes starter Dev Wiki template aliases and rewrites internal links only where a distinct Persian page title exists on `dev.fandom.com/fa` (e.g., `Repository` -> `مخزن کد منبع`). No forced `dir="rtl"` HTML wrappers are added because `dev.fandom.com/fa` is natively RTL.
5. **QA Gate (`wiki_pipeline/qa_gate.py`):** Enforces >= 65% pure-text length ratio, matching headings, restored placeholders, zero Arabic `ي`/`ك`, valid `[[File:...]]`/`[[پرونده:...]]` links, and balanced wiki syntax.
6. **Hard Target Guard & Publisher (`wiki_pipeline/config.py`, `wiki_pipeline/mw_client.py`, `wiki_pipeline/publisher.py`):** Strictly blocks any login or write to `https://dev.fandom.com/api.php` (raising `RuntimeError`), maintains `dev_pipeline_state.db`, defaults to `--limit 5` and `--delay 15` seconds between edits, and protects manual pages on `dev.fandom.com/fa`.

## Quick Start

```bash
pip install -r requirements.txt

# Preview queue without hitting Gemini or editing dev.fandom.com/fa
python -m wiki_pipeline.batch --status-only

# Dry-run a single documentation page locally
python -m wiki_pipeline.cli --page "Global Lua Modules/Base64" --dry-run
```

Required environment variables (`.env` locally or GitHub Repository Secrets):
- `GEMINI_API_KEY`
- `FANDOM_BOT_USER`
- `FANDOM_BOT_PASSWORD`
