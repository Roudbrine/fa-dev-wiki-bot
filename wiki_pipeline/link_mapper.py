"""Internal wikilink mapper for separate Persian wiki dev.fandom.com/fa."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .code_protector import _lock_code_blocks

_WIKILINK_RE = re.compile(r"\[\[([^\]|\n]+?)(\|[^\]\n]*)?\]\]")

_UNMAPPED_PREFIXES = (
    "file:",
    "image:",
    "پرونده:",
    "تصویر:",
    "category:",
    "رده:",
    "special:",
    "ویژه:",
    "media:",
    "mediawiki:",
    "مدیاویکی:",
    "module:",
    "پودمان:",
    "template:",
    "الگو:",
    "user:",
    "کاربر:",
    "help:",
    "راهنما:",
    "dev wiki:",
    "project:",
    "ویکی توسعه‌دهندگان فن‌دام:",
    "forum:",
    "board:",
    "w:",
    "mw:",
    "wikipedia:",
    "commons:",
    "github:",
    "community:",
    "fandom:",
    "__",
)


@dataclass(slots=True)
class LinkMapResult:
    """Result of mapping internal links onto renamed Persian pages on dev.fandom.com/fa."""

    wikitext: str
    mapped_links: list[str] = field(default_factory=list)


def _norm_key(title: str) -> str:
    clean = re.sub(r"\s+", " ", title.strip().replace("_", " "))
    if not clean:
        return ""
    return clean[0].lower() + clean[1:]


def map_internal_links(
    wikitext: str,
    target_title_map: dict[str, str],
) -> LinkMapResult:
    """Rewrite [[Target|Label]] links if the target already has a distinct Persian title (e.g. Repository -> مخزن کد منبع).

    Leaves code blocks, File/MediaWiki/Module/Template/Special/interwiki links untouched.
    """
    norm_index = {_norm_key(en): fa for en, fa in target_title_map.items() if en and fa and en != fa}
    if not norm_index:
        return LinkMapResult(wikitext=wikitext)

    masked, code_map = _lock_code_blocks(wikitext)
    mapped_links: list[str] = []

    def _replace(m: re.Match[str]) -> str:
        raw_target = m.group(1).strip()
        pipe_part = m.group(2) or ""
        low = raw_target.lower()
        if not raw_target or raw_target.startswith("#") or low.startswith(_UNMAPPED_PREFIXES):
            return m.group(0)

        if ":" in raw_target:
            prefix = raw_target.split(":", 1)[0].lstrip(":").strip()
            if prefix and len(prefix) <= 8 and prefix.replace("-", "").isalpha():
                return m.group(0)

        if "#" in raw_target:
            page_part, anchor = raw_target.split("#", 1)
            anchor_suffix = f"#{anchor.strip()}"
        else:
            page_part = raw_target
            anchor_suffix = ""

        fa_page = norm_index.get(_norm_key(page_part))
        if not fa_page:
            return m.group(0)

        new_target = f"{fa_page}{anchor_suffix}"
        if not pipe_part:
            pipe_part = f"|{page_part.strip()}"
        mapped_links.append(f"{raw_target} -> {new_target}")
        return f"[[{new_target}{pipe_part}]]"

    updated = _WIKILINK_RE.sub(_replace, masked)
    for tok, orig in code_map.items():
        updated = updated.replace(tok, orig)

    return LinkMapResult(wikitext=updated, mapped_links=mapped_links)
