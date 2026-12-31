"""Persian article title resolution, validation, and collision detection for dev.fandom.com/fa."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import DEFAULT_GLOSSARY_PATH

if TYPE_CHECKING:
    from .publisher import PipelineStateStore
    from .writer import GeminiSectionWriter

REDIRECT_KEYWORD = "#تغییرمسیر"
PROTECT_LEVELS = "edit=sysop|move=sysop"
PROTECT_EXPIRY = "infinite"
PROTECT_REASON = "قفل تغییرمسیر انگلیسی برای جلوگیری از ویرایش یا خرابکاری"

_ILLEGAL_TITLE_CHARS_RE = re.compile(r"[#<>\[\]|{}\r\n\t\x00-\x1f\x7f]")
_BAD_PATH_SEGMENT_RE = re.compile(r"(?:^|/)\.{1,2}(?:/|$)|//")
_PERCENT_ENC_RE = re.compile(r"%[0-9a-fA-F]{2}")
_PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_FORBIDDEN_NS_PREFIXES = (
    "file:", "image:", "پرونده:", "تصویر:", "فایل:",
    "template:", "الگو:", "category:", "رده:",
    "mediawiki:", "مدیاویکی:", "module:", "پودمان:",
    "user:", "کاربر:", "special:", "ویژه:", "help:", "راهنما:",
)

# Canonical Persian titles aligned with user examples, glossary, and existing live dev.fandom.com/fa pages
CANONICAL_PERSIAN_TITLES: dict[str, str] = {
    "Fandom Developers Wiki": "ویکی توسعه‌دهندگان فن‌دام",
    "Installation": "نصب",
    "Repository": "مخزن کد منبع",
    "List of JavaScript enhancements": "فهرست ابزارهای جاوااسکریپت",
    "List of CSS enhancements": "فهرست ابزارهای CSS",
    "Global Lua Modules": "ماژول‌های سراسری لوآ",
    "Lua templating": "الگوسازی با لوآ",
    "Lua templating/Getting started": "الگوسازی با لوآ/شروع به کار",
    "Lua templating/Basics": "الگوسازی با لوآ/مبانی",
    "Lua templating/Debug console": "الگوسازی با لوآ/کنسول اشکال‌زدایی",
    "Lua templating/Converting Wikitext templates": "الگوسازی با لوآ/تبدیل الگوهای ویکی‌متن",
    "Lua templating/Tips and tricks": "الگوسازی با لوآ/نکات و ترفندها",
    "Lua templating/FAQ": "الگوسازی با لوآ/پرسش‌های متداول",
    "Lua templating/Glossary": "الگوسازی با لوآ/واژه‌نامه",
    "Lua templating/Optimisation": "الگوسازی با لوآ/بهینه‌سازی",
    "Lua templating/Snippets": "الگوسازی با لوآ/قطعه کدها",
    "Lua reference manual": "راهنمای مرجع لوآ",
    "Lua reference manual/Fandom libraries": "راهنمای مرجع لوآ/کتابخانه‌های فندوم",
    "Lua reference manual/Scribunto libraries": "راهنمای مرجع لوآ/کتابخانه‌های اسکریبونتو",
    "Lua reference manual/Standard libraries": "راهنمای مرجع لوآ/کتابخانه‌های استاندارد",
    "Customization policy": "سیاست سفارشی‌سازی",
    "JavaScript review process": "فرایند بازبینی جاوااسکریپت",
}

_CANONICAL_LOWER: dict[str, str] = {k.lower(): v for k, v in CANONICAL_PERSIAN_TITLES.items()}

TITLE_SYSTEM_INSTRUCTION = """You are an expert Persian (Farsi) editor naming articles for the standalone Persian Fandom Developers Wiki (dev.fandom.com/fa).
Convert the given English documentation title into a clean, concise, natural Persian MediaWiki mainspace page title.

MANDATORY RULES:
1. Output ONLY the single-line Persian page title itself — zero quotes («», ""), zero markdown, zero explanations, zero colons/namespaces, zero /fa suffix.
2. Never include illegal MediaWiki title characters: # < > [ ] | { }
3. Use standard Persian ی and ک (NEVER Arabic ي or ك) and clean Persian half-spaces (ZWNJ / نیم‌فاصله).
4. Refer to Fandom as «فندوم» (or «فن‌دام» if matching an existing parent prefix).
5. Use natural descriptive Persian translations for conceptual titles and tools (e.g., Installation -> نصب, List of JavaScript enhancements -> فهرست ابزارهای جاوااسکریپت, Global Lua Modules -> ماژول‌های سراسری لوآ, AjaxBatchDelete -> ابزار حذف گروهی ایجکس, PurgeButton -> دکمه پاک‌سازی).
6. For subpages like Parent/Child, keep the same hierarchical `/` separator and match any provided Persian Parent Title prefix."""


class TitleValidationError(ValueError):
    """Raised when a proposed Persian article title violates MediaWiki naming rules."""


class TitleCollisionError(ValueError):
    """Raised when a proposed Persian article title collides with another queued/published page."""


@dataclass(slots=True)
class TitleResolutionResult:
    """Resolved Persian page title, redirect text, and protection settings."""

    en_title: str
    fa_title: str
    method: str
    needs_redirect: bool
    redirect_wikitext: str
    protect_protections: str = PROTECT_LEVELS
    protect_expiry: str = PROTECT_EXPIRY
    protect_reason: str = PROTECT_REASON


def normalize_persian_title(raw_title: str) -> str:
    """Normalize Persian letters, ZWNJ spacing, quotes, underscores, and outer whitespace."""
    title = (raw_title or "").replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")
    title = title.splitlines()[0].strip() if title.splitlines() else ""
    title = re.sub(r"^[`\"'«»]+|[`\"'«»]+$", "", title).strip()
    title = title.replace("_", " ")
    title = re.sub(r"[\u200e\u200f\u202a-\u202e\ufeff]", "", title)
    title = re.sub(r"\s+", " ", title).strip()
    title = re.sub(r"\s*/\s*", "/", title).strip("/")
    title = re.sub(r"/fa$", "", title, flags=re.I).strip()
    # Apply ZWNJ rules carefully around spaces and delimiters
    zwnj = "\u200c"
    title = re.sub(rf"{zwnj}{{2,}}", zwnj, title)
    title = re.sub(
        rf"(?<=[\s()\[\]{{}}<>/|«»،؛.!?:\"'=-]){zwnj}+|{zwnj}+(?=[\s()\[\]{{}}<>/|«»،؛.!?:\"'=-])",
        "",
        title,
    )
    title = re.sub(r"(?<![\u0600-\u06FF\u200c])(ن?می)\s+(?=[\u0621-\u06FF]{2,})", rf"\1{zwnj}", title)
    title = re.sub(
        r"(?<=[\u0621-\u06FF])\s+(ها(?:ی(?:ی|م|ت|ش|مان|تان|شان)?)?)(?![\u0621-\u06FF\u200c])",
        rf"{zwnj}\1",
        title,
    )
    return title.strip()


def validate_persian_title(title: str, en_title: str = "") -> str:
    """Validate normalized Persian MediaWiki title and return canonical cleaned string."""
    if title != title.strip():
        raise TitleValidationError("Persian title must not have leading or trailing whitespace.")
    cleaned = normalize_persian_title(title)
    if not cleaned:
        raise TitleValidationError("Persian title is empty.")
    if _ILLEGAL_TITLE_CHARS_RE.search(title) or _ILLEGAL_TITLE_CHARS_RE.search(cleaned):
        raise TitleValidationError(f"Illegal MediaWiki title character(s) in '{cleaned}'.")
    if cleaned.startswith(":") or _BAD_PATH_SEGMENT_RE.search(cleaned):
        raise TitleValidationError(f"Invalid relative path or leading colon in title '{cleaned}'.")
    if _PERCENT_ENC_RE.search(cleaned):
        raise TitleValidationError(f"Percent-encoded escape not allowed in title '{cleaned}'.")
    low = cleaned.lower()
    if any(low.startswith(ns) for ns in _FORBIDDEN_NS_PREFIXES):
        raise TitleValidationError(f"Forbidden namespace prefix in mainspace title '{cleaned}'.")
    if len(cleaned.encode("utf-8")) > 255:
        raise TitleValidationError(f"Title exceeds MediaWiki 255-byte limit: '{cleaned[:60]}...'")
    if not _PERSIAN_CHAR_RE.search(cleaned):
        raise TitleValidationError(f"Resolved title '{cleaned}' does not contain Persian script (EN='{en_title}').")
    return cleaned


def _load_glossary_title_map(glossary_path: Path) -> dict[str, str]:
    if not glossary_path.exists():
        return {}
    raw = json.loads(glossary_path.read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for bucket in ("curated_dev_en_to_fa", "curated_en_to_fa"):
        sec = raw.get(bucket)
        if not isinstance(sec, dict):
            continue
        for k, v in sec.items():
            if not isinstance(k, str) or not isinstance(v, str):
                continue
            clean_v = re.sub(r"\s*\([^)]*\)\s*", " ", v).strip()
            clean_v = normalize_persian_title(clean_v)
            if clean_v and _PERSIAN_CHAR_RE.search(clean_v):
                mapping.setdefault(k.strip().lower(), clean_v)
    return mapping


def _offline_glossary_title_fallback(en_title: str, glossary_map: dict[str, str]) -> str:
    """Deterministic glossary-assisted fallback when offline (--dry-run without GEMINI_API_KEY)."""
    low = en_title.strip().lower()
    if low in _CANONICAL_LOWER:
        return _CANONICAL_LOWER[low]
    if low in glossary_map:
        return glossary_map[low]

    if "/" in en_title:
        parent, child = en_title.rsplit("/", 1)
        fa_parent = _offline_glossary_title_fallback(parent, glossary_map)
        child_low = child.strip().lower()
        fa_child = _CANONICAL_LOWER.get(f"{low}") or glossary_map.get(child_low)
        if fa_child and "/" in fa_child:
            fa_child = fa_child.rsplit("/", 1)[-1]
        if not fa_child:
            fa_child = f"بخش {child.strip()}"
        return normalize_persian_title(f"{fa_parent}/{fa_child}")

    return normalize_persian_title(f"مستندات {en_title.strip()}")


def build_redirect_wikitext(fa_title: str) -> str:
    """Return canonical Persian MediaWiki redirect wikitext."""
    return f"{REDIRECT_KEYWORD} [[{fa_title}]]"


def resolve_persian_title(
    en_title: str,
    writer: "GeminiSectionWriter | None" = None,
    state_store: "PipelineStateStore | None" = None,
    glossary_path: Path = DEFAULT_GLOSSARY_PATH,
    existing_fa_hint: str | None = None,
) -> TitleResolutionResult:
    """Resolve, validate, and collision-check the target Persian page title for en_title."""
    clean_en = en_title.strip()
    if not clean_en:
        raise TitleValidationError("Source English title is empty.")

    def _ensure_unique(candidate: str) -> str:
        validated = validate_persian_title(candidate, en_title=clean_en)
        if state_store is not None:
            colliding_en = state_store.find_fa_title_collision(validated, exclude_en_title=clean_en)
            if colliding_en:
                raise TitleCollisionError(
                    f"Proposed fa_title '{validated}' collides with existing entry '{colliding_en}'."
                )
        return validated

    # 1. Explicit pre-resolved valid Persian hint from DB or override
    if existing_fa_hint and existing_fa_hint.strip() != clean_en and _PERSIAN_CHAR_RE.search(existing_fa_hint):
        fa = _ensure_unique(normalize_persian_title(existing_fa_hint))
        return TitleResolutionResult(
            en_title=clean_en,
            fa_title=fa,
            method="existing_db_fa",
            needs_redirect=(clean_en != fa),
            redirect_wikitext=build_redirect_wikitext(fa),
        )

    # 2. Canonical verified title dictionary (zero API cost & guaranteed consistency)
    if clean_en.lower() in _CANONICAL_LOWER:
        fa = _ensure_unique(_CANONICAL_LOWER[clean_en.lower()])
        return TitleResolutionResult(
            en_title=clean_en,
            fa_title=fa,
            method="canonical_map",
            needs_redirect=(clean_en != fa),
            redirect_wikitext=build_redirect_wikitext(fa),
        )

    glossary_map = _load_glossary_title_map(glossary_path)

    # 3. Gemini natural title translation (with collision-aware retry)
    if writer is not None:
        parent_hint = ""
        if "/" in clean_en:
            parent_en = clean_en.rsplit("/", 1)[0]
            if state_store is not None:
                p_row = state_store.get_page(parent_en)
                if p_row and p_row.get("fa_title") and p_row["fa_title"] != parent_en and _PERSIAN_CHAR_RE.search(str(p_row["fa_title"])):
                    parent_hint = str(p_row["fa_title"])
            if not parent_hint and parent_en.lower() in _CANONICAL_LOWER:
                parent_hint = _CANONICAL_LOWER[parent_en.lower()]

        tokens = [t.lower() for t in re.split(r"[^a-zA-Z0-9-]+", clean_en) if len(t) >= 3]
        hints = [f"{t} -> {glossary_map[t]}" for t in dict.fromkeys(tokens) if t in glossary_map][:12]
        hint_block = "\n".join(f"- {h}" for h in hints) if hints else "- (none)"
        parent_line = f"Parent Persian title prefix to keep: {parent_hint}\n" if parent_hint else ""
        base_prompt = (
            f"English Dev Wiki page title: {clean_en}\n"
            f"{parent_line}"
            f"Relevant glossary hints:\n{hint_block}\n\n"
            f"Return ONLY the clean Persian MediaWiki page title:"
        )

        last_err: Exception | None = None
        prompt = base_prompt
        for _attempt in range(2):
            raw_cand = writer._call_model(prompt, system_instruction=TITLE_SYSTEM_INSTRUCTION)
            try:
                fa = _ensure_unique(normalize_persian_title(raw_cand))
                return TitleResolutionResult(
                    en_title=clean_en,
                    fa_title=fa,
                    method="gemini",
                    needs_redirect=(clean_en != fa),
                    redirect_wikitext=build_redirect_wikitext(fa),
                )
            except (TitleValidationError, TitleCollisionError) as exc:
                last_err = exc
                prompt = (
                    f"{base_prompt}\n\nPrevious candidate '{raw_cand.strip()[:80]}' was rejected: {exc}\n"
                    f"Provide a different valid, non-colliding clean Persian title:"
                )
        if last_err is not None:
            raise last_err

    # 4. Deterministic glossary fallback for offline dry-run mode
    fallback_cand = _offline_glossary_title_fallback(clean_en, glossary_map)
    fa = _ensure_unique(fallback_cand)
    return TitleResolutionResult(
        en_title=clean_en,
        fa_title=fa,
        method="glossary_fallback",
        needs_redirect=(clean_en != fa),
        redirect_wikitext=build_redirect_wikitext(fa),
    )
