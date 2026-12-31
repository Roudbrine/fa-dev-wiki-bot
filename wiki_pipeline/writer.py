"""Section/parameter Gemini API writer for dev.fandom.com /fa documentation."""

from __future__ import annotations

import json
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
    DEFAULT_GLOSSARY_PATH,
    SERIES_4_FALLBACK_MODELS,
)
from .fetcher import DevPageDocument
from .qa_gate import BANNED_BOILERPLATE_PATTERNS
from .ref_manager import RefLockResult, find_tokens, lock_references

_H2_SPLIT_RE = re.compile(r"(?m)^(?===[^=\n].*?==\s*$)")
_H3_SPLIT_RE = re.compile(r"(?m)^(?====[^=\n].*?===\s*$)")
_H2_LINE_RE = re.compile(r"(?m)^==[^=\n].*?==\s*$")
_H2_CAPTURE_RE = re.compile(r"^==\s*([^=\n]+?)\s*==\s*$")
_ALL_HEADINGS_RE = re.compile(r"(?m)^={2,6}[^=\n].*?={2,6}\s*$")
_CODE_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n|\n\s*```\s*$")
_FILE_LINK_NAME_RE = re.compile(r"\[\[(?:File|Image)\s*:\s*([^|\]]+)", re.I)
_GALLERY_BLOCK_RE = re.compile(r"<gallery\b[^>]*>(.*?)</gallery>", re.S | re.I)
_DEFAULT_BATCH_MAX_CHARS = 7000
_PARAM_BATCH_MAX_CHARS = 6000

_STANDARD_BYPASS_H2: dict[str, str] = {
    "see also": "جستارهای وابسته",
    "references": "منابع",
    "notes": "یادداشت‌ها",
    "external links": "پیوند به بیرون",
}
_HTML_WRAPPER_TAG_RE = re.compile(r"</?(?:div|span|center|references|br|hr)\b[^>]*>", re.I)
_SIMPLE_WIKILINK_RE = re.compile(r"\[\[(?!(?:Category|File|Image)\s*:)[^\]|\n]+\]\]", re.I)
_BARE_EXT_LINK_RE = re.compile(r"\[(?:https?://[^\s\]]+|__URL_\d{3,}__)\]")

SYSTEM_INSTRUCTION = """You are an expert Persian (Farsi) technical documentation translator for Fandom Developers Wiki (dev.fandom.com).
Your job is to translate English MediaWiki technical documentation (JavaScript enhancements, CSS stylesheets, Global Lua Modules, and developer guides) into clear, natural, authoritative Persian wikitext.

MANDATORY RULES:
1. COMPLETENESS & ZERO SUMMARIZATION:
   - Translate 100% of all descriptions, instructions, parameter explanations, bullet points, warnings, table cells, and notes.
   - NEVER omit, shorten, or summarize any sentence, parameter item, or row.

2. IMMUTABLE PLACEHOLDER TOKENS (CRITICAL):
   - Input contains locked immutable placeholders: __REF_001__, __CODE_001__, __MAGIC_001__, __TPLPARAM_001__, __URL_001__, __IW_001__, __MWPAGE_001__, __IDENT_001__.
   - Preserve EVERY locked placeholder EXACTLY verbatim (exact spelling, numbers, underscores, no bolding around tokens, no spaces added).
   - Notice __CODE_XXX__ locks code blocks (<syntaxhighlight>, <pre>, <code>), {{ImportJS|...}}, and {{Code|...}}.
   - Notice __MWPAGE_XXX__ locks technical page names (MediaWiki:..., Special:..., Module:...).
   - Notice __IDENT_XXX__ locks JS/CSS/Lua filenames and API/config identifiers (do NOT translate or alter).
   - Notice __TPLPARAM_XXX__= represents a locked template parameter key; keep the key untouched and translate ONLY the English prose value after '='.
   - Keep line breaks after tokens: NEVER glue a heading (== ... ==) or File: line right after a placeholder token.

3. DEV WIKI HOST RULES (dev.fandom.com IS AN ENGLISH HOST WIKI):
   - Keep ALL template names in English (e.g., {{Languages}}, {{Infobox JavaScript}}, {{Infobox CSS}}, {{Infobox Lua}}, {{Script Install}}, {{Lua Install}}, {{CSS Install}}, {{i18n|...}}, {{Main}}, {{for}}, {{t|...}}). NEVER translate template names.
   - Keep file links strictly as [[File:...]] (NEVER write [[پرونده:...]] or [[فایل:...]]), and NEVER rename file names inside [[File:...]].
   - Keep [[Category:...]] namespace in English if present in the source section.
   - For piped links like [[MediaWiki:ImportJS|ImportJS page]] or [[__MWPAGE_001__|explanation]], keep targets untouched and translate ONLY the display label after '|'.

4. PERSIAN ORTHOGRAPHY & TERMINOLOGY:
   - Use standard Persian ی and ک (NEVER Arabic ي or ك).
   - Use proper Persian half-spaces (ZWNJ, نیم‌فاصله) in words such as می‌شود، نمی‌شود، اسکریپت‌ها، شیوه‌نامه‌ها، پودمان‌ها، جعبه‌اطلاعات، ویکی‌متن.
   - Refer to Fandom as «فندوم» consistently.
   - Output ONLY the translated wikitext (or requested <<<PARAM:...>>> blocks) with ZERO markdown code fences (```) and ZERO extra commentary."""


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
    expected_param_keys: list[str] = field(default_factory=list)
    sections: list[SectionResult] = field(default_factory=list)
    api_calls: int = 0
    bypassed_sections: int = 0
    batched_calls: int = 0
    used_batching: bool = False


def _shift_tokens(text: str, offsets: dict[str, int]) -> str:
    """Shift per-item placeholder token numbers by offsets to build globally unique tokens."""
    pat = re.compile(r"__(REF|CODE|MAGIC|TPLPARAM|URL|IW|MWPAGE|IDENT)_(\d{3,})__")
    return pat.sub(
        lambda m: f"__{m.group(1)}_{int(m.group(2)) + offsets.get(m.group(1), 0):03d}__",
        text,
    )


def lock_document_params(
    doc: DevPageDocument,
) -> tuple[list[tuple[str, str]], RefLockResult, CodeLockResult]:
    """Lock each extracted parameter independently while merging globally unique token maps."""
    locked_items: list[tuple[str, str]] = []
    merged_refs: dict[str, str] = {}
    total_refs = 0
    merged_code: dict[str, str] = {}
    merged_magic: dict[str, str] = {}
    merged_tpl: dict[str, str] = {}
    merged_url: dict[str, str] = {}
    merged_iw: dict[str, str] = {}
    merged_mw: dict[str, str] = {}
    merged_ident: dict[str, str] = {}

    offsets: dict[str, int] = {
        "REF": 0, "CODE": 0, "MAGIC": 0, "TPLPARAM": 0,
        "URL": 0, "IW": 0, "MWPAGE": 0, "IDENT": 0,
    }

    for p in doc.params:
        rlock = lock_references(p.default_en)
        total_refs += rlock.total_found
        shifted_ref_text = _shift_tokens(rlock.masked_text, {"REF": offsets["REF"]})
        for tok, val in rlock.ref_map.items():
            new_tok = _shift_tokens(tok, {"REF": offsets["REF"]})
            merged_refs[new_tok] = val
        offsets["REF"] += len(rlock.ref_map)

        clock = lock_protected_constructs(shifted_ref_text)
        local_offsets = {k: offsets[k] for k in ("CODE", "MAGIC", "TPLPARAM", "URL", "IW", "MWPAGE", "IDENT")}
        final_masked = _shift_tokens(clock.masked_text, local_offsets)

        # Also shift nested inner tokens inside dictionary values (except REF which is already globally numbered)
        for src_map, dst_map, prefix in (
            (clock.code_map, merged_code, "CODE"),
            (clock.magic_map, merged_magic, "MAGIC"),
            (clock.tplparam_map, merged_tpl, "TPLPARAM"),
            (clock.url_map, merged_url, "URL"),
            (clock.iw_map, merged_iw, "IW"),
            (clock.mwpage_map, merged_mw, "MWPAGE"),
            (clock.ident_map, merged_ident, "IDENT"),
        ):
            for tok, val in src_map.items():
                new_tok = _shift_tokens(tok, {prefix: offsets[prefix]})
                dst_map[new_tok] = _shift_tokens(val, local_offsets)
            offsets[prefix] += len(src_map)

        locked_items.append((p.key, final_masked))

    merged_ref_res = RefLockResult(
        masked_text="\n".join(v for _, v in locked_items),
        ref_map=merged_refs,
        total_found=total_refs,
    )
    merged_code_res = CodeLockResult(
        masked_text="\n".join(v for _, v in locked_items),
        code_map=merged_code,
        magic_map=merged_magic,
        tplparam_map=merged_tpl,
        url_map=merged_url,
        iw_map=merged_iw,
        mwpage_map=merged_mw,
        ident_map=merged_ident,
    )
    return locked_items, merged_ref_res, merged_code_res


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
            if fname.lower().startswith(("file:", "image:")):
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

    # Scrub any API key, query credential, or Bearer token pattern unconditionally
    out = re.sub(
        r"AIza[0-9A-Za-z_-]{8,}"
        r"|([?&](?:key|api_key|token|lgpassword|lgtoken)=)[^&\s\"']+"
        r"|(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}",
        lambda m: (
            f"{m.group(1)}***" if m.group(1)
            else (f"{m.group(2)}***" if m.group(2) else "AIza***")
        ),
        out,
        flags=re.I,
    )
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
    if re.search(r"<ref\b|<gallery\b|\[\[(?:File|Image|Category)\s*:", body, re.I):
        return None
    check = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    check = _HTML_WRAPPER_TAG_RE.sub(" ", check)
    check = _SIMPLE_WIKILINK_RE.sub(" ", check)
    check = _BARE_EXT_LINK_RE.sub(" ", check)
    check = re.sub(r"[\s*\-:;,.!?()\[\]{}|/'\"=]+", "", check)
    if check:
        return None
    return f"== {fa_heading} ==\n{body}".strip()


def split_into_sections(wikitext: str, max_section_chars: int = 13_000) -> list[str]:
    """Split standalone wikitext into lead + level-2 sections, keeping braces balanced."""
    raw_chunks = [chunk for chunk in _H2_SPLIT_RE.split(wikitext) if chunk.strip()]
    out_chunks: list[str] = []
    for chunk in raw_chunks:
        if len(chunk) <= max_section_chars:
            out_chunks.append(chunk)
            continue
        subchunks = [sub for sub in _H3_SPLIT_RE.split(chunk) if sub.strip()]
        if len(subchunks) <= 1:
            out_chunks.append(chunk)
            continue
        buf: list[str] = []
        buf_len = 0
        for sub in subchunks:
            buf_joined = "".join(buf)
            balanced_here = (
                buf_joined.count("{{") == buf_joined.count("}}")
                and buf_joined.count("{|") == buf_joined.count("|}")
            )
            if buf and balanced_here and buf_len + len(sub) > max_section_chars:
                out_chunks.append(buf_joined.strip())
                buf = [sub]
                buf_len = len(sub)
            else:
                buf.append(sub)
                buf_len += len(sub)
        if buf:
            out_chunks.append("".join(buf).strip())
    return out_chunks


class GeminiSectionWriter:
    """Writes Persian Dev Wiki documentation using Gemini Series-4 models with fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        delay_seconds: float = 6.0,
        max_retries: int = 5,
        glossary_path: Path = DEFAULT_GLOSSARY_PATH,
        request_timeout_ms: int = 90_000,
        fallback_models: tuple[str, ...] = SERIES_4_FALLBACK_MODELS,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Set it in .env or environment variables.")
        self.api_key = api_key
        self.request_timeout_ms = request_timeout_ms
        self.client = self._new_client()
        self.model = model
        self.fallback_models = tuple(m for m in fallback_models if m and m != model)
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
            raise RuntimeError("All configured Gemini models are exhausted.")

        for model_idx, active_model in enumerate(models_to_try):
            server_failures = 0
            server_max_retries = min(self.max_retries, 2)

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
                        effective_limit = server_max_retries
                        attempt_no = server_failures
                    else:
                        effective_limit = self.max_retries
                        attempt_no = attempt + 1

                    if attempt_no >= effective_limit:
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
                        wait = min(10.0, 2.5 * attempt_no + random.uniform(0.3, 1.0))
                    else:
                        backoff = min(60.0, 5.0 * (2**attempt) + random.uniform(0.5, 2.0))
                        server_wait = _extract_retry_delay_seconds(exc)
                        wait = min(60.0, max(backoff, server_wait + 1.0)) if server_wait else backoff

                    print(
                        f"  [Gemini retry {attempt_no}/{effective_limit}] {active_model}: {short_err} -> sleeping {wait:.1f}s",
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
            issues.append("Missing newline after locked token before heading or File: line")
        if norm_out.count("[[") != norm_out.count("]]"):
            issues.append(f"Unbalanced [[ vs ]] ({norm_out.count('[[')} vs {norm_out.count(']]')})")
        if norm_out.count("{{") != norm_out.count("}}") and (norm_out.count("{{") - norm_out.count("}}")) != (
            src_fragment.count("{{") - src_fragment.count("}}")
        ):
            issues.append(f"Unbalanced {{ vs }} ({norm_out.count('{{')} vs {norm_out.count('}}')})")
        return issues

    def _translate_single_param(self, source_title: str, fa_title: str, key: str, locked_en: str) -> str:
        hints = _match_glossary_hints(locked_en, self.glossary_pairs, limit=25)
        hint_block = "\n".join(f"- {h}" for h in hints) if hints else "- (none)"
        exp_refs = find_tokens(locked_en)
        exp_locks = find_lock_tokens(locked_en)
        prompt = (
            f"Dev Wiki Page: '{source_title}' -> Persian Subpage: '{fa_title}'\n"
            f"Parameter key: {key}\n"
            f"Preserve reference tokens verbatim: {', '.join(exp_refs) if exp_refs else 'None'}\n"
            f"Preserve locked code/page/identifier tokens verbatim: {', '.join(exp_locks) if exp_locks else 'None'}\n\n"
            f"Glossary:\n{hint_block}\n\n"
            f"Translate ONLY the English parameter value below into natural Persian wikitext "
            f"(output ONLY the translated value itself, no key name, no markers):\n\n"
            f"--- VALUE START ---\n{locked_en}\n--- VALUE END ---"
        )
        out = self._call_model(prompt)
        out = normalize_loose_lock_tokens(out, set(exp_locks))
        issues = self._validate_fragment(locked_en, out, exp_refs, exp_locks, check_headings=False)
        if issues:
            repair_prompt = (
                f"{prompt}\n\nFix these validation errors in your previous draft:\n"
                + "\n".join(f"- {iss}" for iss in issues)
                + f"\n\n--- PREVIOUS DRAFT ---\n{out}\n--- END ---"
            )
            cand = normalize_loose_lock_tokens(self._call_model(repair_prompt), set(exp_locks))
            if len(self._validate_fragment(locked_en, cand, exp_refs, exp_locks, check_headings=False)) <= len(issues):
                out = cand
        return out.strip()

    @staticmethod
    def _parse_param_batch_response(raw_out: str, expected_keys: list[str]) -> dict[str, str] | None:
        parsed: dict[str, str] = {}
        pat = re.compile(r"<<<PARAM:([^\n>]+)>>>\s*\n(.*?)\n?\s*<<<END_PARAM>>>", re.S)
        for m in pat.finditer(raw_out):
            k = m.group(1).strip()
            if k in expected_keys and k not in parsed:
                parsed[k] = m.group(2).strip()
        if len(parsed) != len(expected_keys):
            return None
        return parsed

    def _translate_param_batch(
        self,
        source_title: str,
        fa_title: str,
        batch_items: list[tuple[str, str]],
    ) -> dict[str, str]:
        if len(batch_items) == 1:
            k, val = batch_items[0]
            return {k: self._translate_single_param(source_title, fa_title, k, val)}

        combined = "\n".join(v for _, v in batch_items)
        hints = _match_glossary_hints(combined, self.glossary_pairs, limit=30)
        hint_block = "\n".join(f"- {h}" for h in hints) if hints else "- (none)"
        blocks = "\n\n".join(f"<<<PARAM:{k}>>>\n{v}\n<<<END_PARAM>>>" for k, v in batch_items)
        exp_keys = [k for k, _ in batch_items]

        prompt = (
            f"Dev Wiki Page: '{source_title}' -> Persian Subpage: '{fa_title}'\n"
            f"Translate all {len(batch_items)} named transclusion parameters below into natural Persian wikitext.\n"
            f"Keep EVERY delimiter <<<PARAM:...>>> and <<<END_PARAM>>> EXACTLY unchanged.\n"
            f"Keep EVERY __CODE_XXX__, __REF_XXX__, __MWPAGE_XXX__, __IDENT_XXX__, __URL_XXX__, __IW_XXX__, __TPLPARAM_XXX__, __MAGIC_XXX__ token verbatim.\n\n"
            f"Glossary:\n{hint_block}\n\n"
            f"--- PARAMS START ---\n{blocks}\n--- PARAMS END ---"
        )
        raw_out = self._call_model(prompt)
        parsed = self._parse_param_batch_response(raw_out, exp_keys)
        if parsed is not None:
            all_ok = True
            cleaned: dict[str, str] = {}
            for k, src_v in batch_items:
                cand = normalize_loose_lock_tokens(parsed[k], set(find_lock_tokens(src_v)))
                iss = self._validate_fragment(src_v, cand, find_tokens(src_v), find_lock_tokens(src_v), check_headings=False)
                if iss:
                    all_ok = False
                    break
                cleaned[k] = cand
            if all_ok:
                return cleaned

        # Fallback: translate each parameter individually for guaranteed accuracy
        return {
            k: self._translate_single_param(source_title, fa_title, k, src_v)
            for k, src_v in batch_items
        }

    def write_dev_page(
        self,
        doc: DevPageDocument,
        verbose: bool = True,
        enable_batching: bool = True,
    ) -> ArticleWriteResult:
        """Translate either a transclusion-parameter Dev Wiki page or a standalone page."""
        self.models_used.clear()
        if doc.doc_mode == "transclude_params":
            return self._write_transcluded_page(doc, verbose=verbose, enable_batching=enable_batching)
        return self._write_standalone_page(doc, verbose=verbose, enable_batching=enable_batching)

    def _write_transcluded_page(
        self,
        doc: DevPageDocument,
        verbose: bool,
        enable_batching: bool,
    ) -> ArticleWriteResult:
        locked_items, ref_lock, code_lock = lock_document_params(doc)
        batches: list[list[tuple[str, str]]] = []
        if enable_batching:
            cur_group: list[tuple[str, str]] = []
            cur_len = 0
            for k, v in locked_items:
                if cur_group and cur_len + len(v) > _PARAM_BATCH_MAX_CHARS:
                    batches.append(cur_group)
                    cur_group = [(k, v)]
                    cur_len = len(v)
                else:
                    cur_group.append((k, v))
                    cur_len += len(v)
            if cur_group:
                batches.append(cur_group)
        else:
            batches = [[item] for item in locked_items]

        translated_map: dict[str, str] = {}
        batched_calls = 0
        for idx, grp in enumerate(batches, 1):
            if verbose:
                names = ", ".join(k for k, _ in grp[:4]) + (f" (+{len(grp)-4})" if len(grp) > 4 else "")
                print(f"  [ParamBatch {idx}/{len(batches)}] {len(grp)} params ({names})", flush=True)
            res_map = self._translate_param_batch(doc.canonical_title, doc.fa_title, grp)
            if len(grp) > 1:
                batched_calls += 1
            translated_map.update(res_map)

        param_lines: list[str] = []
        for k, _ in locked_items:
            val = translated_map[k].strip()
            if "\n" in val or val.startswith(("*", "#", ";", ":", "{|")):
                param_lines.append(f"| {k} =\n{val}")
            else:
                param_lines.append(f"| {k} = {val}")

        body = f"{{{{:{doc.canonical_title}\n" + "\n".join(param_lines) + "\n}}"
        en_combined = "\n".join(p.default_en for p in doc.params)
        return ArticleWriteResult(
            source_title=doc.canonical_title,
            fa_title=doc.fa_title,
            doc_mode="transclude_params",
            model_used=", ".join(dict.fromkeys(self.models_used)) or self.model,
            persian_wikitext=body,
            en_combined_for_qa=en_combined,
            merged_ref_lock=ref_lock,
            merged_code_lock=code_lock,
            expected_param_keys=[p.key for p in doc.params],
            api_calls=self.api_calls,
            batched_calls=batched_calls,
            used_batching=enable_batching and any(len(g) > 1 for g in batches),
        )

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
            f"Dev Wiki Page: '{source_title}' -> Persian Subpage: '{fa_title}'\n"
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

    def _write_standalone_page(
        self,
        doc: DevPageDocument,
        verbose: bool,
        enable_batching: bool,
    ) -> ArticleWriteResult:
        ref_lock = lock_references(doc.standalone_wikitext)
        code_lock = lock_protected_constructs(ref_lock.masked_text)
        raw_sections = split_into_sections(code_lock.masked_text)

        plan_items: list[tuple[str, Any]] = []
        bypassed_count = 0
        for sec in raw_sections:
            bypassed = try_bypass_template_section(sec)
            if bypassed is not None:
                bypassed_count += 1
                plan_items.append(("bypass", (sec, bypassed)))
            else:
                plan_items.append(("llm", [sec]))

        if enable_batching:
            merged_plan: list[tuple[str, Any]] = []
            buf: list[str] = []
            buf_chars = 0
            for kind, payload in plan_items:
                if kind == "bypass":
                    if buf:
                        merged_plan.append(("llm", buf))
                        buf, buf_chars = [], 0
                    merged_plan.append(("bypass", payload))
                    continue
                sec = payload[0]
                if buf and buf_chars + len(sec) > _DEFAULT_BATCH_MAX_CHARS:
                    merged_plan.append(("llm", buf))
                    buf = [sec]
                    buf_chars = len(sec)
                else:
                    buf.append(sec)
                    buf_chars += len(sec)
            if buf:
                merged_plan.append(("llm", buf))
            plan_items = merged_plan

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
                    doc.canonical_title, doc.fa_title, llm_pos - 1, len(llm_units), sec,
                    find_tokens(sec), find_lock_tokens(sec), verbose,
                )
                results.append(SectionResult(sec_counter, sec.splitlines()[0], sec, out_sec, [], [], att))
                sec_counter += 1
                continue

            batch_src = "\n\n".join(group)
            out_batch, att, issues = self._write_chunk_standalone(
                doc.canonical_title, doc.fa_title, llm_pos - 1, len(llm_units), batch_src,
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
                        doc.canonical_title, doc.fa_title, sub_i - 1, len(group), sec,
                        find_tokens(sec), find_lock_tokens(sec), verbose,
                    )
                    results.append(SectionResult(sec_counter, sec.splitlines()[0], sec, s_out, [], [], s_att))
                    sec_counter += 1

        combined = "\n\n".join(r.persian_wikitext.strip() for r in results).strip() + "\n"
        return ArticleWriteResult(
            source_title=doc.canonical_title,
            fa_title=doc.fa_title,
            doc_mode="standalone",
            model_used=", ".join(dict.fromkeys(self.models_used)) or self.model,
            persian_wikitext=combined,
            en_combined_for_qa=doc.standalone_wikitext,
            merged_ref_lock=ref_lock,
            merged_code_lock=code_lock,
            sections=results,
            api_calls=self.api_calls,
            bypassed_sections=bypassed_count,
            batched_calls=batched_calls,
            used_batching=used_batching,
        )
