"""Section-by-section Gemini API writer for standalone Persian pages on dev.fandom.com/fa."""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from .code_protector import (
    CodeLockResult,
    find_glued_token_lines,
    find_lock_tokens,
    lock_protected_constructs,
    normalize_loose_lock_tokens,
)
from .config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_TIMEOUT_MS,
    DEFAULT_GLOSSARY_PATH,
    MIN_GEMINI_TIMEOUT_MS,
    SERIES_4_FALLBACK_MODELS,
    redact_secrets,
    validate_gemini_4_plus_model,
)
from .fetcher import FetchedPage
from .qa_gate import BANNED_BOILERPLATE_PATTERNS
from .ref_manager import RefLockResult, find_tokens, lock_references

_H2_SPLIT_RE = re.compile(r"(?m)^(?===[^=\n].*?==\s*$)")
_H3_SPLIT_RE = re.compile(r"(?m)^(?====[^=\n].*?===\s*$)")
_H2_LINE_RE = re.compile(r"(?m)^==[^=\n].*?==\s*$")
_H2_CAPTURE_RE = re.compile(r"^==\s*([^=\n]+?)\s*==\s*$")
_ALL_HEADINGS_RE = re.compile(r"(?m)^={2,6}[^=\n].*?={2,6}\s*$")
_CODE_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n|\n\s*```\s*$")
_FILE_LINK_NAME_RE = re.compile(r"\[\[(?:File|Image|پرونده|تصویر)\s*:\s*([^|\]]+)", re.I)
_GALLERY_BLOCK_RE = re.compile(r"<gallery\b[^>]*>(.*?)</gallery>", re.S | re.I)
_RAW_OPEN_TAG_RE = re.compile(r"<(syntaxhighlight|source|pre|nowiki|gallery|templatedata|math|ref)\b(?:[^>]*)>", re.I)
_SMALL_PAGE_SINGLE_CALL_CHARS = 5500
_HEAVY_CHUNK_TARGET_MAX_CHARS = 5000
_SERVER_BACKOFF_SECONDS: tuple[float, ...] = (15.0, 35.0, 60.0)

_STANDARD_BYPASS_H2: dict[str, str] = {
    "see also": "جستارهای وابسته",
    "references": "منابع",
    "notes": "یادداشت‌ها",
    "external links": "پیوند به بیرون",
}
_HTML_WRAPPER_TAG_RE = re.compile(r"</?(?:div|span|center|references|br|hr)\b[^>]*>", re.I)
_SIMPLE_WIKILINK_RE = re.compile(r"\[\[(?!(?:Category|رده|File|Image|پرونده|تصویر)\s*:)[^\]|\n]+\]\]", re.I)
_BARE_EXT_LINK_RE = re.compile(r"\[(?:https?://[^\s\]]+|__URL_\d{3,}__)\]")

SYSTEM_INSTRUCTION = """You are an expert Persian (Farsi) technical documentation translator for the standalone Persian Fandom Developers Wiki (dev.fandom.com/fa).
Your job is to translate English MediaWiki technical documentation from dev.fandom.com (JavaScript enhancements, CSS stylesheets, Global Lua Modules, and developer guides) into clear, natural, authoritative standalone Persian wikitext.

MANDATORY RULES:
1. COMPLETENESS & ZERO SUMMARIZATION:
   - Translate 100% of all descriptions, instructions, parameter explanations, bullet points, warnings, table cells, and notes.
   - NEVER omit, shorten, or summarize any sentence, list item, or table row.

2. IMMUTABLE PLACEHOLDER TOKENS (CRITICAL):
   - Input contains locked immutable placeholders: __REF_001__, __CODE_001__, __MAGIC_001__, __TPLPARAM_001__, __URL_001__, __IW_001__, __MWPAGE_001__, __IDENT_001__.
   - Preserve EVERY locked placeholder EXACTLY verbatim (exact spelling, numbers, underscores, no bolding around tokens, no spaces added).
   - Notice __CODE_XXX__ locks code blocks (<syntaxhighlight>, <pre>, <code>), {{ImportJS|...}}, and {{Code|...}}.
   - Notice __MWPAGE_XXX__ locks technical page names (MediaWiki:..., Special:..., Module:...).
   - Notice __IDENT_XXX__ locks JS/CSS/Lua filenames and API/config identifiers (do NOT translate or alter).
   - Notice __TPLPARAM_XXX__= represents a locked template parameter key; keep the key untouched and translate ONLY the English prose value after '='.
   - Keep line breaks after tokens: NEVER glue a heading (== ... ==) or File/پرونده line right after a placeholder token.

3. PERSIAN DEV WIKI (dev.fandom.com/fa) TARGET RULES:
   - dev.fandom.com/fa is a separate natively RTL Persian MediaWiki instance. Write normal standalone Persian wikitext (do NOT emit {{LangSelect}}, {{Languages}}, {{Untranslated}}, or HTML dir="rtl" wrappers).
   - Keep Dev Wiki template names untouched in English (e.g., {{Infobox JavaScript}}, {{Infobox CSS}}, {{Infobox Lua}}, {{Script Install}}, {{Lua Install}}, {{CSS Install}}, {{Documentation}}, {{MessageBox}}, {{Main}}, {{for}}, {{t|...}}). NEVER translate template names or strip templates.
   - Keep file links as [[File:...]] or [[پرونده:...]] (NEVER write [[فایل:...]]), and NEVER rename or translate filenames inside file links or <gallery>.
   - Preserve categories as [[رده:...]] or [[Category:...]] without altering filenames or dropping categories.
   - For piped links like [[MediaWiki:ImportJS|ImportJS page]] or [[Installation|Install]], keep targets untouched and translate ONLY the display label after '|'.

4. PERSIAN ORTHOGRAPHY & TERMINOLOGY:
   - Use standard Persian ی and ک (NEVER Arabic ي or ك).
   - Use proper Persian half-spaces (ZWNJ, نیم‌فاصله) in words such as می‌شود، نمی‌شود، اسکریپت‌ها، شیوه‌نامه‌ها، پودمان‌ها، جعبه‌اطلاعات، ویکی‌متن.
   - Refer to Fandom as «فندوم» consistently.
   - Preserve exact level-2 (== ... ==) and deeper heading structure outside code blocks.
   - Output ONLY the translated wikitext with ZERO markdown code fences (```) and ZERO extra commentary."""


@dataclass(slots=True)
class SectionResult:
    index: int
    heading: str
    english_wikitext: str
    persian_wikitext: str
    expected_ref_tokens: list[str]
    expected_lock_tokens: list[str]
    attempts: int = 1


@dataclass(slots=True)
class ArticleWriteResult:
    source_title: str
    fa_title: str
    doc_mode: str
    model_used: str
    persian_wikitext: str
    en_combined_for_qa: str
    merged_ref_lock: RefLockResult
    merged_code_lock: CodeLockResult
    sections: list[SectionResult] = field(default_factory=list)
    api_calls: int = 0
    bypassed_sections: int = 0
    batched_calls: int = 0
    used_batching: bool = False


def _normalize_fa_term(term: str) -> str:
    return term.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9").strip()


def _load_glossary_pairs(glossary_path: Path) -> list[tuple[str, str, int]]:
    if not glossary_path.exists():
        return []
    raw = json.loads(glossary_path.read_text(encoding="utf-8"))
    entries: dict[str, tuple[str, int]] = {}

    def _add_dict(mapping: dict[str, Any], tier: int) -> None:
        for en_term, fa_term in mapping.items():
            if not isinstance(en_term, str) or not isinstance(fa_term, str):
                continue
            clean_en = en_term.strip()
            clean_fa = _normalize_fa_term(fa_term)
            if not clean_en or not clean_fa or "%s" in clean_en or "%s" in clean_fa or "$" in clean_en:
                continue
            key = clean_en.lower()
            if len(key) < 3 or key in entries:
                continue
            if tier > 2 and (len(clean_en.split()) > 3 or len(clean_en) > 28):
                continue
            entries[key] = (f"{clean_en} -> {clean_fa}", tier)

    if isinstance(raw.get("curated_dev_en_to_fa"), dict):
        _add_dict(raw["curated_dev_en_to_fa"], tier=1)
    if isinstance(raw.get("curated_en_to_fa"), dict):
        _add_dict(raw["curated_en_to_fa"], tier=2)
    if isinstance(raw.get("allmessages_en_to_fa"), dict):
        _add_dict(raw["allmessages_en_to_fa"], tier=3)

    return sorted(
        [(k, line, tier) for k, (line, tier) in entries.items()],
        key=lambda item: (item[2], -len(item[0])),
    )


def _match_glossary_hints(
    section_text: str,
    glossary_pairs: list[tuple[str, str, int]],
    limit: int = 30,
    max_allmessages: int = 8,
) -> list[str]:
    lowered = section_text.lower()
    curated_hits: list[str] = []
    allmsg_hits: list[str] = []

    for key, line, tier in glossary_pairs:
        if key not in lowered:
            continue
        if not re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", lowered):
            continue
        if tier <= 2:
            curated_hits.append(line)
        elif len(allmsg_hits) < max_allmessages:
            allmsg_hits.append(line)
        if len(curated_hits) >= limit:
            break

    out = curated_hits[:limit]
    rem = limit - len(out)
    if rem > 0:
        out.extend(allmsg_hits[:rem])
    return out


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    return cleaned


def _extract_file_names(text: str) -> list[str]:
    names = [m.group(1).strip() for m in _FILE_LINK_NAME_RE.finditer(text)]
    for g in _GALLERY_BLOCK_RE.finditer(text):
        for raw_line in g.group(1).splitlines():
            line = raw_line.strip()
            if not line or line.startswith("<"):
                continue
            fname = line.split("|", 1)[0].strip()
            if fname.lower().startswith(("file:", "image:", "پرونده:", "تصویر:")):
                fname = fname.split(":", 1)[1].strip()
            if fname:
                names.append(fname)
    return names


def format_short_api_error(exc: Exception, max_len: int = 160) -> str:
    """Format concise, secret-redacted exception message safe for public logs and SQLite storage."""
    name = type(exc).__name__
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "").strip()
        raw_msg = str(getattr(exc, "message", "") or "").strip()
        if not raw_msg:
            m = re.search(r"['\"]message['\"]\s*:\s*['\"]([^'\"]+)['\"]", str(exc))
            raw_msg = m.group(1).strip() if m else ""
        raw_msg = re.sub(r"\s+", " ", raw_msg)
        header = " ".join(part for part in (f"HTTP {code}" if code else "", status) if part)
        detail = f"{header}: {raw_msg}" if (header and raw_msg) else (header or raw_msg)
        out = f"{name} ({detail})" if detail else name
    else:
        raw_msg = re.sub(r"\s+", " ", str(exc)).strip()
        out = f"{name}: {raw_msg}" if raw_msg else name

    out = redact_secrets(out)
    if len(out) > max_len:
        return out[: max_len - 3].rstrip() + "..."
    return out


def _extract_retry_delay_seconds(exc: Exception) -> float | None:
    m = re.search(r"retry(?:\s+in|\s+delay)?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*s", str(exc), re.I)
    return float(m.group(1)) if m else None


def _is_zero_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "limit: 0" in msg and any(k in msg for k in ("quota", "free_tier", "resource_exhausted", "generaterequests"))


def is_daily_quota_error(exc: Exception) -> bool:
    """Return True when Gemini returned 429 RESOURCE_EXHAUSTED quota error."""
    msg = str(exc).lower()
    if _is_zero_limit_error(exc):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "")).upper()
        if code == 429 or status == "RESOURCE_EXHAUSTED":
            return any(k in msg for k in ("perday", "per_day", "daily", "quota", "free_tier", "exceeded your current quota", "limit: 0"))
    return any(k in msg for k in ("quota", "free_tier", "limit: 0")) and ("429" in msg or "resource_exhausted" in msg)


def _is_server_or_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, (OSError, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in {500, 502, 503, 504}:
            return True
        if str(getattr(exc, "status", "")).upper() in {"UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED"}:
            return True
    type_name = type(exc).__name__.lower()
    if any(k in type_name for k in ("readerror", "connecterror", "protocolerror", "networkerror", "timeout", "transport")):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("500", "502", "503", "504", "unavailable", "deadline_exceeded", "timed out", "timeout"))


def _is_retryable_api_error(exc: Exception) -> bool:
    if _is_server_or_timeout_error(exc):
        return True
    if isinstance(exc, genai_errors.APIError):
        if getattr(exc, "code", None) == 429 or str(getattr(exc, "status", "")).upper() == "RESOURCE_EXHAUSTED":
            return True
    msg = str(exc).lower()
    return any(k in msg for k in ("429", "resource_exhausted", "rate limit"))


def try_bypass_template_section(section_text: str) -> str | None:
    """Bypass purely template/link boilerplate sections without wasting an API call."""
    lines = section_text.strip().splitlines()
    if len(lines) < 2:
        return None
    m_h2 = _H2_CAPTURE_RE.match(lines[0].strip())
    if not m_h2:
        return None
    fa_heading = _STANDARD_BYPASS_H2.get(m_h2.group(1).strip().lower())
    if not fa_heading or len(_ALL_HEADINGS_RE.findall(section_text)) != 1:
        return None
    body = "\n".join(lines[1:]).strip()
    if not body or find_tokens(body) or find_lock_tokens(body):
        return None
    if re.search(r"<ref\b|<gallery\b|\[\[(?:File|Image|پرونده|تصویر|Category|رده)\s*:", body, re.I):
        return None
    check = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    check = _HTML_WRAPPER_TAG_RE.sub(" ", check)
    check = _SIMPLE_WIKILINK_RE.sub(" ", check)
    check = _BARE_EXT_LINK_RE.sub(" ", check)
    check = re.sub(r"[\s*\-:;,.!?()\[\]{}|/'\"=]+", "", check)
    if check:
        return None
    return f"== {fa_heading} ==\n{body}".strip()


def _is_wikitext_balanced_prefix(text: str) -> bool:
    """Return True if text has zero unclosed comments, raw XML tags, {{}}, {||}, or [[]]."""
    in_comment = False
    raw_tag: str | None = None
    tpl = 0
    tbl = 0
    lnk = 0
    i = 0
    n = len(text)
    while i < n:
        if in_comment:
            end = text.find("-->", i)
            if end < 0:
                return False
            in_comment = False
            i = end + 3
            continue
        if raw_tag is not None:
            idx = text.lower().find(f"</{raw_tag}", i)
            if idx < 0:
                return False
            gt = text.find(">", idx)
            if gt < 0:
                return False
            raw_tag = None
            i = gt + 1
            continue
        if text.startswith("<!--", i):
            in_comment = True
            i += 4
            continue
        if text[i] == "<":
            m = _RAW_OPEN_TAG_RE.match(text, i)
            if m:
                if not m.group(0).rstrip().endswith("/>"):
                    raw_tag = m.group(1).lower()
                i = m.end()
                continue
        two = text[i : i + 2]
        if two == "{{":
            tpl += 1
            i += 2
        elif two == "}}":
            if tpl > 0:
                tpl -= 1
            i += 2
        elif two == "{|":
            tbl += 1
            i += 2
        elif two == "|}":
            if tbl > 0:
                tbl -= 1
            i += 2
        elif two == "[[":
            lnk += 1
            i += 2
        elif two == "]]":
            if lnk > 0:
                lnk -= 1
            i += 2
        else:
            i += 1
    return not in_comment and raw_tag is None and tpl == 0 and tbl == 0 and lnk == 0


def _split_oversized_block_on_paragraphs(
    block: str,
    max_chars: int = _HEAVY_CHUNK_TARGET_MAX_CHARS,
) -> list[str]:
    """Split an oversized wikitext section on paragraph or line boundaries at balanced syntax points."""
    clean = block.strip()
    if len(clean) <= max_chars:
        return [clean] if clean else []

    sep = "\n\n"
    units = [u for u in re.split(r"\n{2,}", clean) if u.strip()]
    if len(units) <= 1:
        sep = "\n"
        units = clean.splitlines()
        if len(units) <= 1:
            return [clean]

    num_chunks = max(2, math.ceil(len(clean) / max_chars))
    target_cap = min(max_chars, math.ceil(len(clean) / num_chunks) + 250)

    out: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for unit in units:
        if buf:
            cand_prefix = sep.join(buf)
            projected = buf_len + len(sep) + len(unit)
            if projected > target_cap and len(cand_prefix) >= 400 and _is_wikitext_balanced_prefix(cand_prefix):
                out.append(cand_prefix.strip())
                buf = [unit]
                buf_len = len(unit)
                continue
        buf.append(unit)
        buf_len += (len(sep) if len(buf) > 1 else 0) + len(unit)

    if buf:
        last_piece = sep.join(buf).strip()
        if out and len(last_piece) < 350 and len(out[-1]) + len(sep) + len(last_piece) <= max_chars + 400:
            out[-1] = f"{out[-1]}{sep}{last_piece}".strip()
        elif last_piece:
            out.append(last_piece)
    return out


def split_into_sections(wikitext: str, max_section_chars: int = _HEAVY_CHUNK_TARGET_MAX_CHARS) -> list[str]:
    """Split standalone wikitext into lead + level-2 sections, sub-splitting heavy sections on === or paragraphs."""
    raw_chunks = [chunk for chunk in _H2_SPLIT_RE.split(wikitext) if chunk.strip()]
    out_chunks: list[str] = []
    for chunk in raw_chunks:
        if len(chunk) <= max_section_chars:
            out_chunks.append(chunk)
            continue
        subchunks = [sub for sub in _H3_SPLIT_RE.split(chunk) if sub.strip()]
        if len(subchunks) > 1:
            num_target = max(2, math.ceil(len(chunk) / max_section_chars))
            balanced_cap = min(max_section_chars, math.ceil(len(chunk) / num_target) + 250)
            grouped: list[str] = []
            buf: list[str] = []
            buf_len = 0
            for sub in subchunks:
                buf_joined = "".join(buf)
                if buf and _is_wikitext_balanced_prefix(buf_joined) and buf_len + len(sub) > balanced_cap:
                    grouped.append(buf_joined.strip())
                    buf = [sub]
                    buf_len = len(sub)
                else:
                    buf.append(sub)
                    buf_len += len(sub)
            if buf:
                grouped.append("".join(buf).strip())
            for grp in grouped:
                out_chunks.extend(_split_oversized_block_on_paragraphs(grp, max_chars=max_section_chars))
        else:
            out_chunks.extend(_split_oversized_block_on_paragraphs(chunk, max_chars=max_section_chars))
    return out_chunks


class GeminiSectionWriter:
    """Writes standalone Persian Dev Wiki pages using Gemini 4+ models strictly."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        delay_seconds: float = 6.0,
        max_retries: int = 5,
        glossary_path: Path = DEFAULT_GLOSSARY_PATH,
        request_timeout_ms: int = DEFAULT_GEMINI_TIMEOUT_MS,
        fallback_models: tuple[str, ...] = SERIES_4_FALLBACK_MODELS,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Set it in .env or environment variables.")
        self.api_key = api_key
        self.request_timeout_ms = max(MIN_GEMINI_TIMEOUT_MS, int(request_timeout_ms))
        self.client = self._new_client()
        self.model = validate_gemini_4_plus_model(model)
        validated_fb: list[str] = []
        for m in fallback_models:
            if not m:
                continue
            vm = validate_gemini_4_plus_model(m)
            if vm != self.model and vm not in validated_fb:
                validated_fb.append(vm)
        self.fallback_models = tuple(validated_fb)
        self.delay_seconds = max(0.0, float(delay_seconds))
        self.max_retries = max(1, int(max_retries))
        self.glossary_pairs = _load_glossary_pairs(glossary_path=glossary_path)
        self._last_call_ts = 0.0
        self.api_calls = 0
        self.models_used: list[str] = []
        self._exhausted_models: set[str] = set()
        self._deprioritized_models: list[str] = []
        self._last_quota_exc: Exception | None = None

    def _new_client(self) -> genai.Client:
        return genai.Client(
            api_key=self.api_key,
            http_options=genai_types.HttpOptions(timeout=self.request_timeout_ms),
        )

    def _respect_rate_limit(self) -> None:
        if self._last_call_ts <= 0 or self.delay_seconds <= 0:
            return
        remaining = self.delay_seconds - (time.monotonic() - self._last_call_ts)
        if remaining > 0:
            time.sleep(remaining)

    def _ordered_available_models(self) -> tuple[str, ...]:
        configured = tuple(dict.fromkeys((self.model, *self.fallback_models)))
        available = [m for m in configured if m not in self._exhausted_models]
        healthy = [m for m in available if m not in self._deprioritized_models]
        degraded = [m for m in available if m in self._deprioritized_models]
        return tuple([*healthy, *degraded])

    def _call_model(self, prompt: str, system_instruction: str = SYSTEM_INSTRUCTION) -> str:
        last_exc: Exception | None = None
        config = genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.25,
            max_output_tokens=32768,
        )
        models_to_try = self._ordered_available_models()
        if not models_to_try:
            if self._last_quota_exc is not None:
                raise self._last_quota_exc
            raise RuntimeError("All configured Gemini 4+ models are exhausted.")

        for model_idx, active_model in enumerate(models_to_try):
            server_failures = 0
            max_server_retries = min(3, max(0, self.max_retries - 1))

            for attempt in range(self.max_retries):
                self._respect_rate_limit()
                try:
                    self._last_call_ts = time.monotonic()
                    self.api_calls += 1
                    response = self.client.models.generate_content(
                        model=active_model,
                        contents=prompt,
                        config=config,
                    )
                    candidates = getattr(response, "candidates", None) or []
                    if candidates and "MAX_TOKENS" in str(getattr(candidates[0], "finish_reason", "") or "").upper():
                        raise RuntimeError(f"Output truncated at MAX_TOKENS for model {active_model}")
                    text = (response.text or "").strip()
                    if not text:
                        raise RuntimeError("Gemini returned an empty response")
                    self.models_used.append(active_model)
                    if active_model in self._deprioritized_models:
                        self._deprioritized_models.remove(active_model)
                    return _strip_code_fences(text)
                except Exception as exc:
                    last_exc = exc
                    short_err = format_short_api_error(exc)
                    if is_daily_quota_error(exc):
                        self._exhausted_models.add(active_model)
                        self._last_quota_exc = exc
                        reason = "limit: 0 on Free Tier" if _is_zero_limit_error(exc) else "daily quota exhausted"
                        if model_idx + 1 < len(models_to_try):
                            print(
                                f"  [Gemini quota] {active_model} ({reason}: {short_err}); switching -> {models_to_try[model_idx + 1]}",
                                flush=True,
                            )
                            break
                        raise
                    if not _is_retryable_api_error(exc):
                        raise

                    is_server_err = _is_server_or_timeout_error(exc)
                    if is_server_err:
                        server_failures += 1
                        retries_exhausted = server_failures > max_server_retries or (attempt + 1 >= self.max_retries)
                        retry_label = f"{server_failures}/{max_server_retries}"
                    else:
                        retries_exhausted = attempt + 1 >= self.max_retries
                        retry_label = f"{attempt + 1}/{self.max_retries}"

                    if retries_exhausted:
                        if is_server_err and active_model not in self._deprioritized_models:
                            self._deprioritized_models.append(active_model)
                        if model_idx + 1 < len(models_to_try):
                            print(
                                f"  [Gemini fallback] {active_model} unavailable ({short_err}); switching -> {models_to_try[model_idx + 1]}",
                                flush=True,
                            )
                            break
                        raise

                    if is_server_err:
                        base_wait = _SERVER_BACKOFF_SECONDS[min(server_failures - 1, len(_SERVER_BACKOFF_SECONDS) - 1)]
                        wait = base_wait + random.uniform(0.5, 2.5)
                    else:
                        backoff = min(60.0, 5.0 * (2**attempt) + random.uniform(0.5, 2.0))
                        server_wait = _extract_retry_delay_seconds(exc)
                        wait = min(60.0, max(backoff, server_wait + 1.0)) if server_wait else backoff

                    print(
                        f"  [Gemini retry {retry_label}] {active_model}: {short_err} -> sleeping {wait:.1f}s",
                        flush=True,
                    )
                    if not isinstance(exc, genai_errors.APIError):
                        self.client = self._new_client()
                    time.sleep(wait)

        err_summary = format_short_api_error(last_exc) if last_exc is not None else "unknown error"
        raise RuntimeError(f"Gemini call failed after retries across {models_to_try}: {err_summary}")

    @staticmethod
    def _validate_fragment(
        src_fragment: str,
        out_fragment: str,
        expected_ref_tokens: list[str],
        expected_lock_tokens: list[str],
        check_headings: bool = True,
    ) -> list[str]:
        issues: list[str] = []
        exp_ref = Counter(expected_ref_tokens)
        out_ref = Counter(find_tokens(out_fragment))
        miss_r = [t for t, c in exp_ref.items() if out_ref[t] < c]
        extra_r = [t for t, c in out_ref.items() if c > exp_ref[t]]
        if miss_r:
            issues.append(f"Missing reference tokens: {', '.join(miss_r)}")
        if extra_r:
            issues.append(f"Extra reference tokens: {', '.join(extra_r)}")

        valid_locks = set(expected_lock_tokens)
        norm_out = normalize_loose_lock_tokens(out_fragment, valid_locks)
        exp_lk = Counter(expected_lock_tokens)
        out_lk = Counter(find_lock_tokens(norm_out))
        miss_l = [t for t, c in exp_lk.items() if out_lk[t] < c]
        extra_l = [t for t, c in out_lk.items() if c > exp_lk[t]]
        if miss_l:
            issues.append(f"Missing locked placeholder tokens: {', '.join(miss_l[:10])}")
        if extra_l:
            issues.append(f"Unknown or duplicated placeholder tokens: {', '.join(extra_l[:10])}")

        if check_headings:
            s_h2, o_h2 = len(_H2_LINE_RE.findall(src_fragment)), len(_H2_LINE_RE.findall(norm_out))
            if s_h2 != o_h2:
                issues.append(f"Level-2 heading count mismatch (expected {s_h2}, got {o_h2})")
            s_all, o_all = len(_ALL_HEADINGS_RE.findall(src_fragment)), len(_ALL_HEADINGS_RE.findall(norm_out))
            if s_all != o_all:
                issues.append(f"Total heading count mismatch (expected {s_all}, got {o_all})")

        src_files = _extract_file_names(src_fragment)
        out_files = _extract_file_names(norm_out)
        src_fn = {f.replace("_", " ").lower() for f in src_files}
        bad_f = [f for f in out_files if f.replace("_", " ").lower() not in src_fn]
        if bad_f:
            issues.append(f"Corrupted file names: {', '.join(bad_f)}")
        if len(out_files) != len(src_files):
            issues.append(f"File link count mismatch (expected {len(src_files)}, got {len(out_files)})")
        if find_glued_token_lines(norm_out):
            issues.append("Missing newline after locked token before heading or File line")
        if norm_out.count("[[") != norm_out.count("]]"):
            issues.append(f"Unbalanced [[ vs ]] ({norm_out.count('[[')} vs {norm_out.count(']]')})")
        if norm_out.count("{{") != norm_out.count("}}") and (norm_out.count("{{") - norm_out.count("}}")) != (
            src_fragment.count("{{") - src_fragment.count("}}")
        ):
            issues.append(f"Unbalanced {{ vs }} ({norm_out.count('{{')} vs {norm_out.count('}}')})")
        return issues

    def _write_chunk_standalone(
        self,
        source_title: str,
        fa_title: str,
        chunk_idx: int,
        total_chunks: int,
        chunk_text: str,
        exp_refs: list[str],
        exp_locks: list[str],
        verbose: bool,
    ) -> tuple[str, int, list[str]]:
        hints = _match_glossary_hints(chunk_text, self.glossary_pairs, limit=30)
        hint_block = "\n".join(f"- {h}" for h in hints) if hints else "- (none)"
        s_h2 = len(_H2_LINE_RE.findall(chunk_text))
        s_all = len(_ALL_HEADINGS_RE.findall(chunk_text))
        prompt = (
            f"Source English Dev Wiki Page (dev.fandom.com): '{source_title}' -> "
            f"Target Persian Dev Wiki Page (dev.fandom.com/fa): '{fa_title}'\n"
            f"Section {chunk_idx + 1} of {total_chunks}\n"
            f"Required exact heading counts: level-2={s_h2}, total={s_all}\n"
            f"Required ref tokens verbatim: {', '.join(exp_refs) if exp_refs else 'None'}\n"
            f"Required locked tokens verbatim: {', '.join(exp_locks) if exp_locks else 'None'}\n\n"
            f"Glossary:\n{hint_block}\n\n"
            f"Translate this section into complete Persian wikitext:\n\n"
            f"--- SOURCE START ---\n{chunk_text}\n--- SOURCE END ---"
        )
        out = normalize_loose_lock_tokens(self._call_model(prompt), set(exp_locks))
        attempts = 1
        issues: list[str] = []
        for repair_try in range(2):
            issues = self._validate_fragment(chunk_text, out, exp_refs, exp_locks, check_headings=True)
            if not issues:
                break
            attempts += 1
            if verbose:
                print(f"    [Section repair {repair_try + 1}] {'; '.join(issues)}", flush=True)
            rep_prompt = (
                f"{prompt}\n\nFix these validation errors:\n"
                + "\n".join(f"- {iss}" for iss in issues)
                + f"\n\n--- PREVIOUS DRAFT ---\n{out}\n--- END ---"
            )
            cand = normalize_loose_lock_tokens(self._call_model(rep_prompt), set(exp_locks))
            if len(self._validate_fragment(chunk_text, cand, exp_refs, exp_locks, check_headings=True)) <= len(issues):
                out = cand
        issues = self._validate_fragment(chunk_text, out, exp_refs, exp_locks, check_headings=True)
        return out, attempts, issues

    def plan_section_requests(
        self,
        masked_english_wikitext: str,
        enable_batching: bool = True,
        max_batch_chars: int | None = None,
    ) -> list[tuple[str, Any]]:
        """Keep small/medium pages (<=5500 chars) in 1 call; balance heavy pages into <=5000-char chunks."""
        raw_sections = split_into_sections(masked_english_wikitext, max_section_chars=_HEAVY_CHUNK_TARGET_MAX_CHARS)
        classified: list[tuple[str, str, str | None]] = []
        total_llm_chars = 0
        for sec in raw_sections:
            bypassed = try_bypass_template_section(sec)
            if bypassed is not None:
                classified.append(("bypass", sec, bypassed))
            else:
                classified.append(("llm", sec, None))
                total_llm_chars += len(sec)

        if max_batch_chars is not None:
            effective_cap = max_batch_chars
        elif total_llm_chars <= _SMALL_PAGE_SINGLE_CALL_CHARS:
            effective_cap = _SMALL_PAGE_SINGLE_CALL_CHARS
        else:
            num_target = max(2, math.ceil(total_llm_chars / _HEAVY_CHUNK_TARGET_MAX_CHARS))
            effective_cap = min(
                _HEAVY_CHUNK_TARGET_MAX_CHARS,
                math.ceil(total_llm_chars / num_target) + 250,
            )

        plan_items: list[tuple[str, Any]] = []
        idx = 0
        while idx < len(classified):
            kind, sec, bypassed = classified[idx]
            if kind == "bypass":
                plan_items.append(("bypass", (sec, bypassed)))
                idx += 1
                continue
            if not enable_batching:
                plan_items.append(("llm", [sec]))
                idx += 1
                continue

            group = [sec]
            group_chars = len(sec)
            j = idx + 1
            while j < len(classified):
                n_kind, n_sec, _ = classified[j]
                if n_kind == "bypass":
                    break
                if group_chars + 2 + len(n_sec) > effective_cap:
                    break
                group.append(n_sec)
                group_chars += 2 + len(n_sec)
                j += 1
            plan_items.append(("llm", group))
            idx = j
        return plan_items

    def write_article(
        self,
        fetched: FetchedPage,
        fa_title: str | None = None,
        verbose: bool = True,
        enable_batching: bool = True,
        max_batch_chars: int | None = None,
    ) -> ArticleWriteResult:
        """Translate a standalone English Dev Wiki page cleanly for dev.fandom.com/fa."""
        self.models_used.clear()
        target_fa = (fa_title or fetched.canonical_title).strip()

        ref_lock = lock_references(fetched.standalone_wikitext)
        code_lock = lock_protected_constructs(ref_lock.masked_text)
        plan_items = self.plan_section_requests(
            code_lock.masked_text,
            enable_batching=enable_batching,
            max_batch_chars=max_batch_chars,
        )
        bypassed_count = sum(1 for k, _ in plan_items if k == "bypass")

        llm_units = [p for k, p in plan_items if k == "llm"]
        used_batching = any(len(g) > 1 for g in llm_units)
        results: list[SectionResult] = []
        llm_pos = 0
        sec_counter = 0
        batched_calls = 0

        for kind, payload in plan_items:
            if kind == "bypass":
                src_sec, out_sec = payload
                results.append(SectionResult(sec_counter, src_sec.splitlines()[0], src_sec, out_sec, [], [], 0))
                sec_counter += 1
                continue

            llm_pos += 1
            group: list[str] = payload
            if len(group) == 1:
                sec = group[0]
                out_sec, att, _ = self._write_chunk_standalone(
                    fetched.canonical_title, target_fa, llm_pos - 1, len(llm_units), sec,
                    find_tokens(sec), find_lock_tokens(sec), verbose,
                )
                results.append(SectionResult(sec_counter, sec.splitlines()[0], sec, out_sec, [], [], att))
                sec_counter += 1
                continue

            batch_src = "\n\n".join(group)
            out_batch, att, issues = self._write_chunk_standalone(
                fetched.canonical_title, target_fa, llm_pos - 1, len(llm_units), batch_src,
                find_tokens(batch_src), find_lock_tokens(batch_src), verbose,
            )
            if not issues and len(out_batch.strip()) < len(batch_src.strip()) * 0.50:
                issues = ["Batched draft shrank below 50%"]
            if not issues:
                batched_calls += 1
                results.append(SectionResult(sec_counter, group[0].splitlines()[0], batch_src, out_batch, [], [], att))
                sec_counter += len(group)
            else:
                for sub_i, sec in enumerate(group, 1):
                    s_out, s_att, _ = self._write_chunk_standalone(
                        fetched.canonical_title, target_fa, sub_i - 1, len(group), sec,
                        find_tokens(sec), find_lock_tokens(sec), verbose,
                    )
                    results.append(SectionResult(sec_counter, sec.splitlines()[0], sec, s_out, [], [], s_att))
                    sec_counter += 1

        combined = "\n\n".join(r.persian_wikitext.strip() for r in results).strip()

        en_iw = f"[[en:{fetched.canonical_title}]]"
        preserved_iws = [
            iw.strip() for iw in code_lock.lang_interwikis
            if not re.match(r"^\[\[(?:en|fa):", iw.strip(), re.I)
        ]
        all_iws = list(dict.fromkeys([*preserved_iws, en_iw]))
        if all_iws:
            combined = (combined + "\n\n" if combined else "") + "\n".join(all_iws)
        combined = combined.strip() + "\n"

        return ArticleWriteResult(
            source_title=fetched.canonical_title,
            fa_title=target_fa,
            doc_mode="standalone",
            model_used=", ".join(dict.fromkeys(self.models_used)) or self.model,
            persian_wikitext=combined,
            en_combined_for_qa=fetched.standalone_wikitext,
            merged_ref_lock=ref_lock,
            merged_code_lock=code_lock,
            sections=results,
            api_calls=self.api_calls,
            bypassed_sections=bypassed_count,
            batched_calls=batched_calls,
            used_batching=used_batching,
        )

    write_dev_page = write_article
