"""Read-only fetcher from English dev.fandom.com converting pages cleanly for standalone Persian translation."""

from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import DEFAULT_SOURCE_API, USER_AGENT

_NOINCLUDE_RE = re.compile(r"<noinclude\b[^>]*>.*?</noinclude>", re.I | re.S)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_LEGACY_LANG_SHELL_RE = re.compile(
    r"^(?:\s*\{\{\s*(?:LangSelect|Languages)\s*\}\}\s*)+$",
    re.I,
)
_XML_CODE_OPEN_RE = re.compile(
    r'''<!--|<(syntaxhighlight|source|pre|nowiki|code|templatedata|math)\b(?:[^>"']|"[^"]*"|'[^']*')*(/?)>''',
    re.I | re.S,
)
_I18N_DOC_CALL_RE = re.compile(
    r"\{\{\s*i18n\s*\|\s*getMsg\s*\|\s*Documentation\s*\|\s*([a-zA-Z0-9_-]+)\s*\}\}",
    re.I,
)
_DOC_HEADINGS_MAP: dict[str, str] = {
    "installation": "Installation",
    "usage": "Usage",
    "configuration": "Configuration",
    "parameters": "Parameters",
    "examples": "Examples",
    "see_also": "See also",
    "notes": "Notes",
    "dependencies": "Dependencies",
    "changelog": "Changelog",
    "troubleshooting": "Troubleshooting",
    "description": "Description",
    "credits": "Credits",
    "localization": "Localization",
    "internationalization": "Internationalization",
}


@dataclass(slots=True)
class FetchedPage:
    """Standalone English Dev Wiki page payload prepared for Persian translation."""

    requested_title: str
    canonical_title: str
    source_page_used: str
    source_api: str
    pageid: int
    revid: int
    timestamp: str
    raw_wikitext: str
    standalone_wikitext: str


def request_json(
    api_url: str,
    params: dict[str, str],
    timeout: int = 30,
    retries: int = 5,
) -> dict[str, Any]:
    """Perform a read-only MediaWiki GET query with exponential backoff."""
    qs = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    url = f"{api_url}?{qs}"
    last_exc: Exception | None = None

    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            ConnectionError,
            json.JSONDecodeError,
        ) as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in {429, 500, 502, 503, 504}:
                raise
            time.sleep(min(30.0, 1.5 * (2**attempt)))

    raise RuntimeError(f"Failed querying {api_url} after {retries} retries: {type(last_exc).__name__}")


def _skip_xml_code_span(text: str, pos: int) -> int | None:
    """Return end index if pos starts a raw code XML tag or HTML comment, else None."""
    m = _XML_CODE_OPEN_RE.match(text, pos)
    if not m:
        return None
    if m.group(0) == "<!--":
        end_c = text.find("-->", m.end())
        return (end_c + 3) if end_c != -1 else len(text)
    if m.group(2) == "/":
        return m.end()
    tag = m.group(1).lower()
    close_pat = re.compile(rf"</{re.escape(tag)}\s*>", re.I)
    m_cl = close_pat.search(text, m.end())
    return m_cl.end() if m_cl else None


def unwrap_transclusion_defaults(wikitext: str) -> str:
    """Unwrap {{{param|default English text}}} expressions into standalone wikitext.

    Raw code XML tags (<syntaxhighlight>, <code>, <pre>, <nowiki>) are left verbatim so code
    examples like <code>{{{title}}}</code> are never modified.
    """
    out: list[str] = []
    i = 0
    n = len(wikitext)

    while i < n:
        if wikitext[i] == "<":
            span_end = _skip_xml_code_span(wikitext, i)
            if span_end is not None:
                out.append(wikitext[i:span_end])
                i = span_end
                continue

        if wikitext[i : i + 3] == "{{{":
            t_depth = 1
            b_depth = 0
            j = i + 3
            while j < n and t_depth > 0:
                if wikitext[j] == "<":
                    span_end = _skip_xml_code_span(wikitext, j)
                    if span_end is not None:
                        j = span_end
                        continue
                if wikitext[j : j + 3] == "{{{":
                    t_depth += 1
                    j += 3
                elif wikitext[j : j + 3] == "}}}" and t_depth > 0:
                    t_depth -= 1
                    j += 3
                    if t_depth == 0:
                        break
                elif wikitext[j : j + 2] == "{{":
                    b_depth += 1
                    j += 2
                elif wikitext[j : j + 2] == "}}" and b_depth > 0:
                    b_depth -= 1
                    j += 2
                else:
                    j += 1

            if t_depth != 0:
                out.append("{{{")
                i += 3
                continue

            inner = wikitext[i + 3 : j - 3]
            # Locate first top-level pipe inside {{{param|default}}}
            pipe_idx = -1
            tb = 0
            bb = 0
            sq = 0
            k = 0
            while k < len(inner):
                if inner[k] == "<":
                    span_end = _skip_xml_code_span(inner, k)
                    if span_end is not None:
                        k = span_end
                        continue
                if inner[k : k + 3] == "{{{":
                    tb += 1
                    k += 3
                elif inner[k : k + 3] == "}}}" and tb > 0:
                    tb -= 1
                    k += 3
                elif inner[k : k + 2] == "{{":
                    bb += 1
                    k += 2
                elif inner[k : k + 2] == "}}" and bb > 0:
                    bb -= 1
                    k += 2
                elif inner[k : k + 2] == "[[":
                    sq += 1
                    k += 2
                elif inner[k : k + 2] == "]]" and sq > 0:
                    sq -= 1
                    k += 2
                elif inner[k] == "|" and tb == 0 and bb == 0 and sq == 0:
                    pipe_idx = k
                    break
                else:
                    k += 1

            if pipe_idx != -1:
                raw_default = inner[pipe_idx + 1 :]
                out.append(unwrap_transclusion_defaults(raw_default))
            else:
                out.append(wikitext[i:j])
            i = j
            continue

        out.append(wikitext[i])
        i += 1

    return "".join(out)


def prepare_standalone_wikitext(raw_wikitext: str) -> str:
    """Convert English Dev Wiki source (including <includeonly> / {{{param|default}}}) into clean standalone EN wikitext."""
    text = _NOINCLUDE_RE.sub("", raw_wikitext)
    text = re.sub(r"</?(?:includeonly|onlyinclude)\s*>", "", text, flags=re.I)
    # Remove multilingual root-wiki switches not used on the standalone /fa wiki
    text = re.sub(r"(?m)^[ \t]*\{\{\s*(?:LangSelect|Languages|Untranslated)\s*\}\}[ \t]*\r?\n?", "", text, flags=re.I)
    text = re.sub(r"\{\{\s*(?:LangSelect|Languages|Untranslated)\s*\}\}", "", text, flags=re.I)
    text = _I18N_DOC_CALL_RE.sub(
        lambda m: _DOC_HEADINGS_MAP.get(m.group(1).lower(), m.group(1).replace("_", " ").title()),
        text,
    )
    text = unwrap_transclusion_defaults(text)
    # Strip trailing | Languages = auto metadata row on standalone FA wiki if empty/auto noise isn't needed (harmless either way)
    return text.strip() + "\n"


def _fetch_raw_revision(title: str, api_url: str, timeout: int, retries: int) -> tuple[dict[str, Any], str]:
    payload = request_json(
        api_url,
        {
            "action": "query",
            "titles": title,
            "prop": "revisions",
            "rvprop": "content|ids|timestamp",
            "rvslots": "main",
            "redirects": "1",
        },
        timeout=timeout,
        retries=retries,
    )
    pages = payload.get("query", {}).get("pages", [])
    if not pages:
        raise RuntimeError(f"Empty pages payload for '{title}'.")
    page = pages[0]
    if page.get("missing") or not page.get("revisions"):
        raise FileNotFoundError(f"English page '{title}' not found on {api_url}.")
    rev = page["revisions"][0]
    wikitext = str(rev.get("slots", {}).get("main", {}).get("content", ""))
    if not wikitext.strip():
        raise RuntimeError(f"Empty wikitext content for '{title}'.")
    return page, wikitext


def fetch_english_dev_page(
    title: str,
    api_url: str = DEFAULT_SOURCE_API,
    timeout: int = 30,
    retries: int = 5,
) -> FetchedPage:
    """Fetch English documentation page (resolving legacy /en subpage if needed) as standalone EN wikitext."""
    page, raw_wikitext = _fetch_raw_revision(title, api_url, timeout, retries)
    canonical = str(page.get("title", title))
    rev = page["revisions"][0]
    source_used = canonical

    shell_check = _COMMENT_RE.sub("", _NOINCLUDE_RE.sub("", raw_wikitext)).strip()
    if _LEGACY_LANG_SHELL_RE.match(shell_check):
        try:
            en_page, en_raw = _fetch_raw_revision(f"{canonical}/en", api_url, timeout, retries)
            page = en_page
            raw_wikitext = en_raw
            rev = en_page["revisions"][0]
            source_used = str(en_page.get("title", f"{canonical}/en"))
        except FileNotFoundError:
            pass

    standalone_wt = prepare_standalone_wikitext(raw_wikitext)
    return FetchedPage(
        requested_title=title,
        canonical_title=canonical,
        source_page_used=source_used,
        source_api=api_url,
        pageid=int(page.get("pageid", 0) or 0),
        revid=int(rev.get("revid", 0) or 0),
        timestamp=str(rev.get("timestamp", "")),
        raw_wikitext=raw_wikitext,
        standalone_wikitext=standalone_wt,
    )
