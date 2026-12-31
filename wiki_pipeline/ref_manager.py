"""Extract, lock, and restore <ref> tags using deterministic __REF_XXX__ tokens."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .code_protector import is_single_heading_line

REF_TAG_RE = re.compile(
    r'<ref\b(?:[^>"\']|"[^"]*"|\'[^\']*\')*?/>'
    r'|<ref\b(?:[^>"\']|"[^"]*"|\'[^\']*\')*?(?<!/)>.*?</ref>',
    re.S | re.I,
)

_REF_TOKEN_RE = re.compile(r"__REF_(\d{3,})__")
_LOOSE_REF_TOKEN_RE = re.compile(
    r"(?:\*{1,2}[ \t]*)?__\s*REF[_\s-]*(\d{3,})\s*__(?:[ \t]*\*{1,2})?"
)


@dataclass(slots=True)
class RefLockResult:
    """Result of replacing <ref> tags with immutable __REF_XXX__ tokens."""

    masked_text: str
    ref_map: dict[str, str] = field(default_factory=dict)
    total_found: int = 0


def lock_references(wikitext: str) -> RefLockResult:
    """Extract all <ref> tags and replace them with __REF_001__ tokens."""
    matches = list(REF_TAG_RE.finditer(wikitext))
    ref_map: dict[str, str] = {}
    parts: list[str] = []
    last_idx = 0

    for counter, match in enumerate(matches, 1):
        parts.append(wikitext[last_idx : match.start()])
        token = f"__REF_{counter:03d}__"
        ref_map[token] = match.group(0)
        parts.append(token)
        last_idx = match.end()

    parts.append(wikitext[last_idx:])
    return RefLockResult(
        masked_text="".join(parts),
        ref_map=ref_map,
        total_found=len(matches),
    )


def find_tokens(text: str) -> list[str]:
    """Return ordered list of __REF_XXX__ tokens present in text."""
    return [f"__REF_{m.group(1)}__" for m in _REF_TOKEN_RE.finditer(text)]


def restore_references(
    text: str,
    ref_map: dict[str, str],
) -> tuple[str, list[str], list[str]]:
    """Restore __REF_XXX__ tokens back to real <ref> tags."""
    def _clean_token(match: re.Match[str]) -> str:
        cand = f"__REF_{match.group(1)}__"
        return cand if cand in ref_map else match.group(0)

    normalized = _LOOSE_REF_TOKEN_RE.sub(_clean_token, text)
    fixed_lines: list[str] = []
    for line in normalized.splitlines(keepends=True):
        if re.search(r"__REF_\d{3,}__[ \t]*={2,6}", line) and not is_single_heading_line(line.rstrip("\r\n")):
            line = re.sub(r"(__REF_\d{3,}__)[ \t]*(={2,6})", r"\1\n\n\2", line)
        line = re.sub(r"(__REF_\d{3,}__)[ \t]*((?:File|Image|پرونده)\s*:)", r"\1\n\2", line, flags=re.I)
        fixed_lines.append(line)
    normalized = "".join(fixed_lines)

    present_tokens = set(find_tokens(normalized))
    missing_tokens = [tok for tok in ref_map if tok not in present_tokens]
    unknown_tokens = sorted(tok for tok in present_tokens if tok not in ref_map)

    restored = _REF_TOKEN_RE.sub(
        lambda m: ref_map.get(f"__REF_{m.group(1)}__", m.group(0)),
        normalized,
    )
    return restored, missing_tokens, unknown_tokens
