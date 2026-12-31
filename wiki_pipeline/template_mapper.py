"""Template cleanup and native Persian MediaWiki alias handling for dev.fandom.com/fa."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_BAD_FILE_NS_RE = re.compile(r"\[\[فایل\s*:", re.I)
_UNTRANSLATED_RE = re.compile(r"\{\{\s*Untranslated\s*\}\}\s*\n?", re.I)
_LANG_SHELL_RE = re.compile(r"\{\{\s*(?:LangSelect|Languages)\s*\}\}\s*\n?", re.I)

# Templates that ALREADY exist natively on dev.fandom.com/fa under English or starter aliases
SIMPLE_TEMPLATE_RENAMES: dict[str, str] = {
    "doc": "Documentation",
    "tl": "t",
    "Message box": "MessageBox",
}


@dataclass(slots=True)
class TemplateMapResult:
    """Result of normalizing template calls and namespaces for dev.fandom.com/fa."""

    wikitext: str
    replacements_applied: list[str] = field(default_factory=list)


def map_templates(wikitext: str) -> TemplateMapResult:
    """Strip root-wiki language shells, normalize simple template aliases, and fix invalid file prefixes."""
    applied: list[str] = []
    mapped = wikitext

    if _UNTRANSLATED_RE.search(mapped):
        mapped = _UNTRANSLATED_RE.sub("", mapped)
        applied.append("removed:{{Untranslated}}")

    if _LANG_SHELL_RE.search(mapped):
        mapped = _LANG_SHELL_RE.sub("", mapped)
        applied.append("removed:LangSelect/Languages")

    for src_name, dst_name in SIMPLE_TEMPLATE_RENAMES.items():
        pat = re.compile(rf"(\{{\{{\s*){re.escape(src_name)}(\s*(?:\||\}}))")
        if pat.search(mapped):
            mapped = pat.sub(rf"\1{dst_name}\2", mapped)
            applied.append(f"{src_name}->{dst_name}")

    # MediaWiki FA accepts [[File:...]] and [[پرونده:...]], never [[فایل:...]]
    if _BAD_FILE_NS_RE.search(mapped):
        mapped = _BAD_FILE_NS_RE.sub("[[پرونده:", mapped)
        applied.append("فایل->پرونده")

    return TemplateMapResult(wikitext=mapped, replacements_applied=applied)
