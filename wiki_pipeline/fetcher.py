"""Fetch English wikitext from dev.fandom.com and parse Dev Wiki translation structure."""

from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import DEFAULT_API_URL, USER_AGENT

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


@dataclass(slots=True)
class TransclusionParam:
    """One named parameter extracted from a Dev Wiki <includeonly> doc page."""

    key: str
    default_en: str


@dataclass(slots=True)
class DevPageDocument:
    """English Dev Wiki documentation payload ready for /fa translation."""

    requested_title: str
    canonical_title: str
    source_page_used: str
    fa_title: str
    doc_mode: str  # "transclude_params" or "standalone"
    source_api: str
    pageid: int
    revid: int
    timestamp: str
    raw_wikitext: str
    params: list[TransclusionParam] = field(default_factory=list)
    standalone_wikitext: str = ""


def request_json(
    api_url: str,
    params: dict[str, str],
    timeout: int = 30,
    retries: int = 5,
) -> dict[str, Any]:
    """Perform a MediaWiki GET query with exponential backoff."""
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
    """If an XML raw/code tag or HTML comment starts at pos, return end index; else None."""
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


def extract_transclusion_params(wikitext: str) -> list[TransclusionParam]:
    """Extract ordered, deduplicated {{{key|default}}} entries outside XML code tags.

    Matches Module:Languages p.preload semantics while handling nested {{...}} and [[...]].
    """
    cleaned = _NOINCLUDE_RE.sub("", wikitext)
    params: list[TransclusionParam] = []
    seen_keys: set[str] = set()

    i = 0
    n = len(cleaned)
    while i < n:
        if cleaned[i] == "<":
            span_end = _skip_xml_code_span(cleaned, i)
            if span_end is not None:
                i = span_end
                continue

        if cleaned[i : i + 3] == "{{{":
            # Scan balanced triple-brace expression {{{key|default}}}
            t_depth = 1
            b_depth = 0
            j = i + 3
            while j < n and t_depth > 0:
                if cleaned[j] == "<":
                    span_end = _skip_xml_code_span(cleaned, j)
                    if span_end is not None:
                        j = span_end
                        continue
                if cleaned[j : j + 3] == "{{{":
                    t_depth += 1
                    j += 3
                elif cleaned[j : j + 3] == "}}}" and t_depth > 0:
                    t_depth -= 1
                    if t_depth == 0:
                        j += 3
                        break
                    j += 3
                elif cleaned[j : j + 2] == "{{":
                    b_depth += 1
                    j += 2
                elif cleaned[j : j + 2] == "}}" and b_depth > 0:
                    b_depth -= 1
                    j += 2
                else:
                    j += 1

            if t_depth != 0:
                i += 3
                continue

            inner = cleaned[i + 3 : j - 3]
            # Split only at the first top-level pipe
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
                raw_key = inner[:pipe_idx].strip()
                raw_default = inner[pipe_idx + 1 :]
                if (
                    raw_key
                    and re.match(r"^[A-Za-z0-9_ .-]+$", raw_key)
                    and raw_key not in seen_keys
                    and re.search(r"[A-Za-z]", raw_default)
                ):
                    seen_keys.add(raw_key)
                    params.append(TransclusionParam(key=raw_key, default_en=raw_default))
            i = j
            continue

        i += 1

    return params


def prepare_standalone_wikitext(raw_wikitext: str) -> str:
    """Prepare standalone EN documentation wikitext for /fa translation."""
    text = _NOINCLUDE_RE.sub("", raw_wikitext)
    # Strip outer <onlyinclude>/<includeonly> wrapper tags while preserving body content
    text = re.sub(r"</?(?:includeonly|onlyinclude)\s*>", "", text, flags=re.I)
    text = re.sub(r"\{\{\s*Untranslated\s*\}\}\s*", "", text, flags=re.I)
    text = text.strip()
    if not re.search(r"\{\{\s*Languages\b", text, re.I):
        text = "{{Languages}}\n" + text
    return text + "\n"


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
    api_url: str = DEFAULT_API_URL,
    timeout: int = 30,
    retries: int = 5,
) -> DevPageDocument:
    """Fetch English documentation page from dev.fandom.com and classify its translation mode."""
    page, raw_wikitext = _fetch_raw_revision(title, api_url, timeout, retries)
    canonical = str(page.get("title", title))
    rev = page["revisions"][0]
    source_used = canonical

    # Handle legacy /en shell pages (where parent contains only {{LangSelect}} / {{Languages}})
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

    params = extract_transclusion_params(raw_wikitext)
    if params and (
        "<includeonly" in raw_wikitext.lower()
        or "{{languages" in raw_wikitext.lower()
        or "{{infobox" in raw_wikitext.lower()
        or len(params) >= 2
    ):
        return DevPageDocument(
            requested_title=title,
            canonical_title=canonical,
            source_page_used=source_used,
            fa_title=f"{canonical}/fa",
            doc_mode="transclude_params",
            source_api=api_url,
            pageid=int(page.get("pageid", 0) or 0),
            revid=int(rev.get("revid", 0) or 0),
            timestamp=str(rev.get("timestamp", "")),
            raw_wikitext=raw_wikitext,
            params=params,
        )

    standalone_wt = prepare_standalone_wikitext(raw_wikitext)
    return DevPageDocument(
        requested_title=title,
        canonical_title=canonical,
        source_page_used=source_used,
        fa_title=f"{canonical}/fa",
        doc_mode="standalone",
        source_api=api_url,
        pageid=int(page.get("pageid", 0) or 0),
        revid=int(rev.get("revid", 0) or 0),
        timestamp=str(rev.get("timestamp", "")),
        raw_wikitext=raw_wikitext,
        standalone_wikitext=standalone_wt,
    )
