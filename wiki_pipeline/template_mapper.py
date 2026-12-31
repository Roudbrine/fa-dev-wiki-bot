"""Dev Wiki template preservation and RTL container formatting for /fa pages."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_BOTTOM_CAT_RE = re.compile(r"(?m)^[ \t]*\[\[(?:Category|رده):[^\]\n]+\]\][ \t]*\r?\n?", re.I)
_BAD_FILE_NS_RE = re.compile(r"\[\[(?:فایل|پرونده|تصویر)\s*:", re.I)
_BAD_CATEGORY_NS_RE = re.compile(r"\[\[رده\s*:", re.I)
_UNTRANSLATED_RE = re.compile(r"\{\{\s*Untranslated\s*\}\}\s*\n?", re.I)
_RTL_OPEN_RE = re.compile(r'^<div\b[^>]*\bdir=["\']rtl["\'][^>]*>', re.I)


@dataclass(slots=True)
class TemplateMapResult:
    """Result of Dev Wiki template cleanup and RTL wrapper formatting."""

    wikitext: str
    replacements_applied: list[str] = field(default_factory=list)


def map_templates(wikitext: str) -> TemplateMapResult:
    """Ensure EN Dev Wiki file/category namespaces and strip any leftover {{Untranslated}} tag."""
    applied: list[str] = []
    mapped = wikitext

    if _UNTRANSLATED_RE.search(mapped):
        mapped = _UNTRANSLATED_RE.sub("", mapped)
        applied.append("removed:{{Untranslated}}")

    if _BAD_FILE_NS_RE.search(mapped):
        mapped = _BAD_FILE_NS_RE.sub("[[File:", mapped)
        applied.append("localized-file-ns->File:")

    if _BAD_CATEGORY_NS_RE.search(mapped):
        mapped = _BAD_CATEGORY_NS_RE.sub("[[Category:", mapped)
        applied.append("رده->Category:")

    return TemplateMapResult(wikitext=mapped, replacements_applied=applied)


def wrap_rtl_container(wikitext: str) -> str:
    """Wrap translated /fa page content in <div lang='fa' dir='rtl' class='mw-content-rtl'>.

    Bottom [[Category:...]] lines are placed cleanly outside the wrapper div.
    """
    stripped = wikitext.strip()
    if _RTL_OPEN_RE.match(stripped) and stripped.endswith("</div>"):
        return stripped + "\n"

    categories: list[str] = []

    def _collect_cat(m: re.Match[str]) -> str:
        line = m.group(0).strip()
        if line:
            categories.append(line)
        return ""

    body = _BOTTOM_CAT_RE.sub(_collect_cat, stripped).strip()
    wrapped = f'<div lang="fa" dir="rtl" class="mw-content-rtl">\n{body}\n</div>'
    if categories:
        wrapped += "\n" + "\n".join(categories)
    return wrapped + "\n"
