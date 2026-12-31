"""Dev Wiki placeholder locking and restoration for code blocks, templates, MediaWiki pages, and identifiers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Raw parser/code XML tags and HTML comments
_CODE_TAG_OPEN_RE = re.compile(
    r'''<!--|<(syntaxhighlight|source|pre|nowiki|code|templatedata|math)\b(?:[^>"']|"[^"]*"|'[^']*')*(/?)>''',
    re.I | re.S,
)

# Dev Wiki templates whose entire call/arguments must remain untranslated code/imports
_LOCKED_TEMPLATE_HEAD_RE = re.compile(
    r"\{\{\s*(?:ImportJS|Code|#tag\s*:\s*(?:syntaxhighlight|pre))\s*(?:\||\}\})",
    re.I,
)

# MediaWiki double-underscore behavior switches (excluding our internal tokens)
_MAGIC_SWITCH_RE = re.compile(
    r"__(?!(?:REF|CODE|MAGIC|TPLPARAM|URL|IW|MWPAGE|IDENT)_\d{3,}__)[A-Z][A-Z0-9_]{1,35}__",
)

# Standalone all-caps MediaWiki variable calls
_MAGIC_VAR_RE = re.compile(
    r"\{\{\s*(?:PAGENAME|BASEPAGENAME|SUBPAGENAME|FULLPAGENAME|TALKPAGENAME|SUBJECTPAGENAME|"
    r"NAMESPACE|NAMESPACENUMBER|SITENAME|SERVER|SERVERNAME|SCRIPTPATH|STYLEPATH|"
    r"CURRENTYEAR|CURRENTMONTH|CURRENTMONTHNAME|CURRENTDAY|CURRENTTIME|CURRENTTIMESTAMP|"
    r"NUMBEROFARTICLES|NUMBEROFPAGES|NUMBEROFFILES|NUMBEROFUSERS|NUMBEROFEDITS|"
    r"REVISIONID|REVISIONUSER|REVISIONTIMESTAMP|PAGEID|DIRMARK|DIRECTIONMARK|!|&)\s*\}\}",
)

# Triple-brace template parameter definitions
_TRIPLE_PARAM_EMPTY_RE = re.compile(r"\{\{\{\s*([a-zA-Z0-9_.-]+)\s*(?:\|\s*)?\}\}\}")
_TRIPLE_PARAM_DEFAULT_RE = re.compile(r"\{\{\{\s*([a-zA-Z0-9_.-]+)\s*\|")

# External URLs outside code blocks
_URL_RE = re.compile(r"https?://[^\s\]\[<>\"'|{}]+", re.I)

# Known non-local interwiki prefixes on dev.fandom.com
_INTERWIKI_PREFIXES = (
    "m", "mw", "mediawikiwiki", "meta", "commons", "wikipedia", "wiktionary",
    "wikibooks", "wikiquote", "wikisource", "wikinews", "wikiversity",
    "wikidata", "github", "w", "c", "dev", "wikia", "fandom",
    "templates", "portability", "community",
)
_IW_LINK_RE = re.compile(
    r"\[\[(:?(?:" + "|".join(_INTERWIKI_PREFIXES) + r"):[^\]|\n]+?)(\|[^\]]+)?\]\]",
    re.I,
)

# Technical MediaWiki/Special/Module page identifiers (outside URLs/code blocks)
_MW_PAGE_RE = re.compile(
    r"(?<![A-Za-z0-9_/.])(?:MediaWiki|Special|Module):[A-Za-z0-9_./:-]+(?<![.,;:!?)])",
)

# JS/CSS/Lua filenames, Dev script references, API dotted paths, and lowerCamelCase identifiers
_CODE_FILENAME_RE = re.compile(
    r"(?<![A-Za-z0-9_/.])(?:u:)?(?:dev:)?[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*\.(?:js|css|lua|json|less|scss)\b",
    re.I,
)
_API_DOT_RE = re.compile(
    r"\b(?:window|mw|document|jQuery)\.[A-Za-z0-9_.$]+\b"
    r"|\bu:dev:[A-Za-z0-9_./:-]+"
    r"|(?<![A-Za-z0-9_])@(?:import|media|keyframes|font-face)\b"
    r"|\bimportArticles\b",
)
_CAMEL_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])[a-z][a-z0-9]{1,}(?:[A-Z][A-Za-z0-9]*)+(?![A-Za-z0-9_])",
)

# File/Image tags temporarily masked while locking technical identifiers
_FILE_LINK_MASK_RE = re.compile(r"\[\[(?:File|Image|پرونده|تصویر)\s*:[^\]]+\]\]", re.I)

# Standalone interlanguage links at page bottom
_LANG_INTERWIKI_LINE_RE = re.compile(
    r"(?m)^[ \t]*\[\[(?:[a-z]{2,3}|simple|zh-[a-z]+):[^\]\n]+\]\][ \t]*\r?\n?",
    re.I,
)

_TOKEN_FAMILIES = ("CODE", "MAGIC", "TPLPARAM", "URL", "IW", "MWPAGE", "IDENT")
_ALL_TOKEN_RE = re.compile(r"__(CODE|MAGIC|TPLPARAM|URL|IW|MWPAGE|IDENT)_(\d{3,})__")
_LOOSE_TOKEN_RE = re.compile(
    r"(?:\*{1,2}[ \t]*)?__\s*(CODE|MAGIC|TPLPARAM|URL|IW|MWPAGE|IDENT)[_\s-]*(\d{3,})\s*__(?:[ \t]*\*{1,2})?"
)

_SINGLE_HEADING_LINE_RE = re.compile(r"^[ \t]*(={2,6})(?:(?!={2,6}).)+\1[ \t]*$")
_GLUED_TOKEN_HEADING_RE = re.compile(
    r"__(?:REF|CODE|MAGIC|TPLPARAM|URL|IW|MWPAGE|IDENT)_\d{3,}__[ \t]*={2,6}"
)
_GLUED_TOKEN_FILE_RE = re.compile(
    r"__(?:REF|CODE|MAGIC|TPLPARAM|URL|IW|MWPAGE|IDENT)_\d{3,}__[ \t]*(?:File|Image|پرونده)\s*:",
    re.I,
)


def is_single_heading_line(line: str) -> bool:
    """Return True if line is a valid single MediaWiki heading line."""
    return bool(_SINGLE_HEADING_LINE_RE.fullmatch(line))


def find_glued_token_lines(text: str) -> list[str]:
    """Flag lines where a locked placeholder is glued immediately before a heading or File: line."""
    bad: list[str] = []
    for line in text.splitlines():
        if _GLUED_TOKEN_FILE_RE.search(line):
            bad.append(line.strip())
            continue
        if _GLUED_TOKEN_HEADING_RE.search(line) and not is_single_heading_line(line):
            bad.append(line.strip())
    return bad


@dataclass(slots=True)
class CodeLockResult:
    """Container holding masked wikitext and reversible placeholder dictionaries."""

    masked_text: str
    code_map: dict[str, str] = field(default_factory=dict)
    magic_map: dict[str, str] = field(default_factory=dict)
    tplparam_map: dict[str, str] = field(default_factory=dict)
    url_map: dict[str, str] = field(default_factory=dict)
    iw_map: dict[str, str] = field(default_factory=dict)
    mwpage_map: dict[str, str] = field(default_factory=dict)
    ident_map: dict[str, str] = field(default_factory=dict)
    lang_interwikis: list[str] = field(default_factory=list)

    def all_tokens(self) -> list[str]:
        return [
            *self.code_map.keys(),
            *self.magic_map.keys(),
            *self.tplparam_map.keys(),
            *self.url_map.keys(),
            *self.iw_map.keys(),
            *self.mwpage_map.keys(),
            *self.ident_map.keys(),
        ]

    def full_token_map(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        merged.update(self.ident_map)
        merged.update(self.mwpage_map)
        merged.update(self.url_map)
        merged.update(self.iw_map)
        merged.update(self.tplparam_map)
        merged.update(self.magic_map)
        merged.update(self.code_map)
        return merged


def _find_matching_tag_end(text: str, tag_name: str, search_start: int) -> int:
    """Find closing position of raw XML/parser tags, nesting safely for <code>."""
    lower_tag = tag_name.lower()
    open_pat = re.compile(
        rf'''<{re.escape(lower_tag)}\b(?:[^>"']|"[^"]*"|'[^']*')*(/?)>''',
        re.I | re.S,
    )
    close_pat = re.compile(rf"</{re.escape(lower_tag)}\s*>", re.I)

    if lower_tag in {"syntaxhighlight", "source", "pre", "nowiki", "templatedata", "math"}:
        m_close = close_pat.search(text, search_start)
        return m_close.end() if m_close else -1

    depth = 1
    pos = search_start
    n = len(text)
    nowiki_open_re = re.compile(r"<nowiki\b[^>]*>", re.I)
    nowiki_close_re = re.compile(r"</nowiki\s*>", re.I)

    while pos < n and depth > 0:
        m_nw = nowiki_open_re.search(text, pos)
        m_op = open_pat.search(text, pos)
        m_cl = close_pat.search(text, pos)
        if not m_cl:
            return -1

        candidates: list[tuple[int, str, re.Match[str]]] = [(m_cl.start(), "close", m_cl)]
        if m_op:
            candidates.append((m_op.start(), "open", m_op))
        if m_nw and not m_nw.group(0).rstrip().endswith("/>"):
            candidates.append((m_nw.start(), "nowiki", m_nw))
        candidates.sort(key=lambda item: item[0])

        _, kind, match = candidates[0]
        if kind == "nowiki":
            m_nw_end = nowiki_close_re.search(text, match.end())
            pos = m_nw_end.end() if m_nw_end else match.end()
        elif kind == "open":
            if not match.group(1):
                depth += 1
            pos = match.end()
        else:
            depth -= 1
            pos = match.end()
    return pos if depth == 0 else -1


def _find_matching_template_end(text: str, start_idx: int) -> int:
    """Given index at '{{', return end index right after balanced '}}', or -1."""
    depth = 1
    j = start_idx + 2
    n = len(text)
    while j < n - 1 and depth > 0:
        two = text[j : j + 2]
        if two == "{{":
            depth += 1
            j += 2
        elif two == "}}":
            depth -= 1
            j += 2
        else:
            j += 1
    return j if depth == 0 else -1


def _lock_code_blocks(text: str) -> tuple[str, dict[str, str]]:
    """Lock code tags, HTML comments, {{ImportJS|...}}, {{Code|...}}, and {{#tag:syntaxhighlight|...}}."""
    code_map: dict[str, str] = {}
    out: list[str] = []
    pos = 0
    n = len(text)
    counter = 0

    while pos < n:
        m_tag = _CODE_TAG_OPEN_RE.search(text, pos)
        m_tpl = _LOCKED_TEMPLATE_HEAD_RE.search(text, pos)

        use_tpl = False
        if m_tpl and (not m_tag or m_tpl.start() < m_tag.start()):
            end_tpl = _find_matching_template_end(text, m_tpl.start())
            if end_tpl != -1:
                inner = text[m_tpl.start() : end_tpl]
                # Never lock {{#tag:syntaxhighlight|...}} if it wraps translatable {{{param|...}}} syntax
                if not ("#tag:" in m_tpl.group(0).lower() and "{{{" in inner):
                    use_tpl = True
                    out.append(text[pos : m_tpl.start()])
                    counter += 1
                    token = f"__CODE_{counter:03d}__"
                    code_map[token] = inner
                    out.append(token)
                    pos = end_tpl
                    continue

        if not use_tpl and m_tpl and (not m_tag or m_tpl.start() < m_tag.start()):
            # Advance safely past un-locked #tag head
            out.append(text[pos : m_tpl.end()])
            pos = m_tpl.end()
            continue

        if not m_tag:
            out.append(text[pos:])
            break

        out.append(text[pos : m_tag.start()])
        raw_match = m_tag.group(0)

        if raw_match == "<!--":
            end_comment = text.find("-->", m_tag.end())
            end_idx = (end_comment + 3) if end_comment != -1 else n
        elif m_tag.group(2) == "/":
            end_idx = m_tag.end()
        else:
            tag_name = m_tag.group(1)
            found_end = _find_matching_tag_end(text, tag_name, m_tag.end())
            if found_end == -1:
                out.append(raw_match)
                pos = m_tag.end()
                continue
            end_idx = found_end

        counter += 1
        token = f"__CODE_{counter:03d}__"
        code_map[token] = text[m_tag.start() : end_idx]
        out.append(token)
        pos = end_idx

    return "".join(out), code_map


def _lock_magic_words(text: str) -> tuple[str, dict[str, str]]:
    magic_map: dict[str, str] = {}
    counter = 0

    def _sub_magic(match: re.Match[str]) -> str:
        nonlocal counter
        counter += 1
        tok = f"__MAGIC_{counter:03d}__"
        magic_map[tok] = match.group(0)
        return tok

    masked = _MAGIC_SWITCH_RE.sub(_sub_magic, text)
    masked = _MAGIC_VAR_RE.sub(_sub_magic, masked)
    return masked, magic_map


def _lock_template_params_in_calls(text: str, start_counter: int = 0) -> tuple[str, dict[str, str]]:
    """Lock named parameter keys inside balanced {{...}} invocations so key names are never translated."""
    tplparam_map: dict[str, str] = {}
    counter = start_counter

    def _new_tok(val: str) -> str:
        nonlocal counter
        counter += 1
        tok = f"__TPLPARAM_{counter:03d}__"
        tplparam_map[tok] = val
        return tok

    def _process_segment(seg: str) -> str:
        out: list[str] = []
        i = 0
        n = len(seg)
        while i < n:
            if seg[i : i + 2] == "{{":
                if seg[i : i + 3] == "{{{":
                    out.append("{{{")
                    i += 3
                    continue
                j = _find_matching_template_end(seg, i)
                if j == -1:
                    out.append(seg[i:])
                    break
                inner = seg[i + 2 : j - 2]
                out.append("{{" + _rewrite_template_inner(inner) + "}}")
                i = j
            else:
                out.append(seg[i])
                i += 1
        return "".join(out)

    def _rewrite_template_inner(inner: str) -> str:
        parts: list[str] = []
        buf: list[str] = []
        b_depth = 0
        sq_depth = 0
        k = 0
        m_len = len(inner)
        while k < m_len:
            two = inner[k : k + 2]
            if two == "{{":
                b_depth += 1
                buf.append(two)
                k += 2
            elif two == "}}" and b_depth > 0:
                b_depth -= 1
                buf.append(two)
                k += 2
            elif two == "[[":
                sq_depth += 1
                buf.append(two)
                k += 2
            elif two == "]]" and sq_depth > 0:
                sq_depth -= 1
                buf.append(two)
                k += 2
            elif inner[k] == "|" and b_depth == 0 and sq_depth == 0:
                parts.append("".join(buf))
                buf.clear()
                k += 1
            else:
                buf.append(inner[k])
                k += 1
        parts.append("".join(buf))

        if not parts:
            return inner

        rebuilt_parts = [parts[0]]
        for arg in parts[1:]:
            m_kv = re.match(r"^(\s*)([a-zA-Z0-9_ .-]+?)(\s*=)(.*)$", arg, re.S)
            if m_kv and not m_kv.group(2).startswith("__"):
                lead_ws, key_name, eq_part, val_part = m_kv.groups()
                tok = _new_tok(key_name)
                rebuilt_parts.append(f"{lead_ws}{tok}{eq_part}{_process_segment(val_part)}")
            else:
                rebuilt_parts.append(_process_segment(arg))
        return "|".join(rebuilt_parts)

    step1 = _TRIPLE_PARAM_EMPTY_RE.sub(lambda m: _new_tok(m.group(0)), text)
    step2 = _TRIPLE_PARAM_DEFAULT_RE.sub(lambda m: _new_tok(m.group(0)), step1)
    step3 = _process_segment(step2)
    return step3, tplparam_map


def _lock_urls_and_interwikis(text: str) -> tuple[str, dict[str, str], dict[str, str]]:
    url_map: dict[str, str] = {}
    iw_map: dict[str, str] = {}
    url_cnt = 0
    iw_cnt = 0

    def _sub_url(m: re.Match[str]) -> str:
        nonlocal url_cnt
        raw_url = m.group(0)
        trailing = ""
        while raw_url and raw_url[-1] in ".,;:!?" or (raw_url.endswith(")") and raw_url.count(")") > raw_url.count("(")):
            trailing = raw_url[-1] + trailing
            raw_url = raw_url[:-1]
        url_cnt += 1
        tok = f"__URL_{url_cnt:03d}__"
        url_map[tok] = raw_url
        return tok + trailing

    masked = _URL_RE.sub(_sub_url, text)

    def _sub_iw(m: re.Match[str]) -> str:
        nonlocal iw_cnt
        target = m.group(1)
        label = m.group(2) or ""
        iw_cnt += 1
        tok = f"__IW_{iw_cnt:03d}__"
        iw_map[tok] = target
        return f"[[{tok}{label}]]"

    masked = _IW_LINK_RE.sub(_sub_iw, masked)
    return masked, url_map, iw_map


def _lock_dev_identifiers(text: str) -> tuple[str, dict[str, str], dict[str, str]]:
    """Lock MediaWiki:/Special:/Module: titles and JS/CSS/Lua filenames or camelCase API identifiers."""
    file_stash: dict[str, str] = {}
    existing_tok_stash: dict[str, str] = {}
    mwpage_map: dict[str, str] = {}
    ident_map: dict[str, str] = {}

    # Preserve [[File:...]] and previously locked __TOKEN_XXX__ blocks untouched during identifier scan
    def _stash_file(m: re.Match[str]) -> str:
        k = f"\x00FILE{len(file_stash)}\x00"
        file_stash[k] = m.group(0)
        return k

    def _stash_tok(m: re.Match[str]) -> str:
        k = f"\x00TOK{len(existing_tok_stash)}\x00"
        existing_tok_stash[k] = m.group(0)
        return k

    working = _FILE_LINK_MASK_RE.sub(_stash_file, text)
    working = _ALL_TOKEN_RE.sub(_stash_tok, working)

    mw_cnt = 0
    id_cnt = 0

    def _sub_mwpage(m: re.Match[str]) -> str:
        nonlocal mw_cnt
        mw_cnt += 1
        tok = f"__MWPAGE_{mw_cnt:03d}__"
        mwpage_map[tok] = m.group(0)
        return tok

    working = _MW_PAGE_RE.sub(_sub_mwpage, working)
    # Hide newly minted __MWPAGE_XXX__ before scanning code filenames/camelCase
    working = _ALL_TOKEN_RE.sub(_stash_tok, working)

    def _sub_ident(m: re.Match[str]) -> str:
        nonlocal id_cnt
        val = m.group(0)
        id_cnt += 1
        tok = f"__IDENT_{id_cnt:03d}__"
        ident_map[tok] = val
        return tok

    for pat in (_CODE_FILENAME_RE, _API_DOT_RE, _CAMEL_IDENT_RE):
        working = pat.sub(_sub_ident, working)
        working = _ALL_TOKEN_RE.sub(_stash_tok, working)

    for k, v in existing_tok_stash.items():
        working = working.replace(k, v)
    for k, v in file_stash.items():
        working = working.replace(k, v)

    return working, mwpage_map, ident_map


def extract_language_interwikis(text: str) -> tuple[str, list[str]]:
    """Extract bottom/standalone interlanguage links (e.g., [[en:...]], [[es:...]]) cleanly."""
    found: list[str] = []

    def _collect(m: re.Match[str]) -> str:
        line = m.group(0).strip()
        if line:
            found.append(line)
        return ""

    cleaned = _LANG_INTERWIKI_LINE_RE.sub(_collect, text)
    return cleaned.strip(), found


def lock_protected_constructs(wikitext: str) -> CodeLockResult:
    """Lock code blocks, templates, magic words, template params, URLs, interwikis, MW pages, and Dev identifiers."""
    no_lang_iw, lang_iws = extract_language_interwikis(wikitext)
    masked, code_map = _lock_code_blocks(no_lang_iw)
    masked, magic_map = _lock_magic_words(masked)
    masked, tplparam_map = _lock_template_params_in_calls(masked)
    masked, url_map, iw_map = _lock_urls_and_interwikis(masked)
    masked, mwpage_map, ident_map = _lock_dev_identifiers(masked)
    return CodeLockResult(
        masked_text=masked,
        code_map=code_map,
        magic_map=magic_map,
        tplparam_map=tplparam_map,
        url_map=url_map,
        iw_map=iw_map,
        mwpage_map=mwpage_map,
        ident_map=ident_map,
        lang_interwikis=lang_iws,
    )


def find_lock_tokens(text: str, prefix: str | None = None) -> list[str]:
    """Return ordered list of placeholder tokens present in text."""
    if prefix:
        pat = re.compile(rf"__{re.escape(prefix)}_(\d{{3,}})__")
        return [f"__{prefix}_{m.group(1)}__" for m in pat.finditer(text)]
    return [f"__{m.group(1)}_{m.group(2)}__" for m in _ALL_TOKEN_RE.finditer(text)]


def normalize_loose_lock_tokens(text: str, valid_tokens: set[str]) -> str:
    """Normalize minor spacing/bolding around valid numbered placeholder tokens."""
    def _clean(m: re.Match[str]) -> str:
        cand = f"__{m.group(1)}_{m.group(2)}__"
        return cand if cand in valid_tokens else m.group(0)

    return _LOOSE_TOKEN_RE.sub(_clean, text)


def restore_protected_constructs(
    text: str,
    lock_result: CodeLockResult,
) -> tuple[str, list[str], list[str]]:
    """Restore all locked placeholders in reverse order; return (restored, missing, unknown)."""
    full_map = lock_result.full_token_map()
    valid_set = set(full_map.keys())
    normalized = normalize_loose_lock_tokens(text, valid_set)

    present = set(find_lock_tokens(normalized))
    missing = [tok for tok in lock_result.all_tokens() if tok not in present]
    unknown = sorted(tok for tok in present if tok not in valid_set)

    ordered_maps = (
        lock_result.ident_map,
        lock_result.mwpage_map,
        lock_result.url_map,
        lock_result.iw_map,
        lock_result.tplparam_map,
        lock_result.magic_map,
        lock_result.code_map,
    )
    restored = normalized
    for _ in range(2):
        for layer_map in ordered_maps:
            if not layer_map:
                continue
            restored = _ALL_TOKEN_RE.sub(
                lambda m, lm=layer_map: lm.get(f"__{m.group(1)}_{m.group(2)}__", m.group(0)),
                restored,
            )

    return restored, missing, unknown
