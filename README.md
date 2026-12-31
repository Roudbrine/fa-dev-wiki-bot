# fa-dev-wiki-bot

Automated standalone EN -> FA documentation translation pipeline reading from [Fandom Developers Wiki](https://dev.fandom.com) (`https://dev.fandom.com/api.php`) and publishing exclusively to the separate Persian Developers Wiki (`https://dev.fandom.com/fa/api.php`).

## Architecture

1. **Read-Only English Fetcher (`wiki_pipeline/fetcher.py`):** Fetches English wikitext from `https://dev.fandom.com/api.php`, unwraps `{{{param|default}}}` transclusion fallbacks into clean standalone source, and strips root-wiki `{{LangSelect}}`/`{{Languages}}`/`{{Untranslated}}` shells.
2. **Persian Title Resolver (`wiki_pipeline/title_resolver.py`):** Translates each English title into a canonical Persian title (`<fa_title>`) using verified dictionary mappings, `dev_glossary.json`, and Gemini, with MediaWiki title validation (`ی`/`ک`, illegal characters, namespaces) and SQLite collision prevention.
3. **Reference & Code Protection (`wiki_pipeline/ref_manager.py`, `wiki_pipeline/code_protector.py`):** Locks `<ref>`, `<syntaxhighlight>`, `<source>`, `<pre>`, `<code>`, `{{ImportJS|...}}`, `{{Code|...}}`, MediaWiki page titles (`MediaWiki:...`, `Special:...`), JS/CSS/Lua identifiers, template parameter keys, magic words, URLs, and interwikis using immutable placeholders.
4. **Section Writer (`wiki_pipeline/writer.py`):** Enforces a strict Gemini 4+ quality policy (`gemini-4-helium` -> `gemini-4-hydrogen`, rejecting Gemini <= 3, Flash/Flash-Lite, and redundant aliases), >= 180s client timeouts, progressive `503`/`504` backoff, smart <= 5,000-char chunking for heavy pages, `[[en:...]]` interwiki linking, and secret-redacted error formatting.
5. **QA Gate & Link Cleanup (`wiki_pipeline/qa_gate.py`, `wiki_pipeline/link_mapper.py`, `wiki_pipeline/template_mapper.py`):** Enforces >= 65% pure-text length ratio, matching headings, restored placeholders, zero Arabic `ي`/`ك`, valid `[[File:...]]`/`[[پرونده:...]]` links, balanced wiki syntax, and native RTL output (no forced `dir="rtl"` HTML wrappers).
6. **Hard Target Guard & 3-Step Publisher (`wiki_pipeline/config.py`, `wiki_pipeline/mw_client.py`, `wiki_pipeline/publisher.py`):** Strictly blocks any login, edit, or protect call to `https://dev.fandom.com/api.php` (`RuntimeError`), publishes `<fa_title>`, creates `#تغییرمسیر [[<fa_title>]]` at `<en_title>`, and locks `<en_title>` via `action=protect` (`edit=sysop|move=sysop`, `expiry=infinite`) with graceful `permissiondenied` fallback.

## Quick Start

```bash
pip install -r requirements.txt

# Preview queue without hitting Gemini or editing dev.fandom.com/fa
python -m wiki_pipeline.batch --status-only

# Dry-run two documentation pages locally
python -m wiki_pipeline.batch --dry-run --limit 2
```

Required environment variables (`.env` locally or GitHub Repository Secrets):
- `GEMINI_API_KEY`
- `FANDOM_BOT_USER`
- `FANDOM_BOT_PASSWORD` (enable `Protect and unprotect pages` in `Special:BotPasswords` for automatic redirect locking)
