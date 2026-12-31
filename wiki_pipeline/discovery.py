"""Discover, strictly filter, and prioritize Dev Wiki documentation pages into dev_pipeline_state.db."""

from __future__ import annotations

import argparse
import re
import sys
from typing import TYPE_CHECKING, Any

from .config import DEFAULT_API_URL, DEFAULT_STATE_DB_PATH
from .fetcher import request_json

if TYPE_CHECKING:
    from .publisher import PipelineStateStore

# Static language code baseline (augmented dynamically via MediaWiki siteinfo|languages)
KNOWN_LANGUAGE_CODES: frozenset[str] = frozenset(
    {
        "aa", "ab", "ace", "ady", "af", "ak", "als", "am", "an", "ang", "ar", "arc", "ary", "arz",
        "as", "ast", "atj", "av", "avk", "awa", "ay", "az", "azb", "ba", "ban", "bar", "bat-smg",
        "bcl", "be", "be-tarask", "be-x-old", "bg", "bh", "bi", "bjn", "blk", "bm", "bn", "bo",
        "bpy", "br", "bs", "bug", "bxr", "ca", "cbk-zam", "cdo", "ce", "ceb", "ch", "cho", "chr",
        "chy", "ckb", "co", "cr", "crh", "cs", "csb", "cu", "cv", "cy", "da", "de", "de-at", "de-ch",
        "de-formal", "din", "diq", "dsb", "dty", "dv", "dz", "ee", "el", "eml", "en", "en-ca", "en-gb",
        "eo", "es", "et", "eu", "ext", "fa", "ff", "fi", "fiu-vro", "fj", "fo", "fr", "frp", "frr",
        "fur", "fy", "ga", "gag", "gan", "gcr", "gd", "gl", "glk", "gn", "gom", "gor", "got", "gu",
        "gv", "ha", "hak", "haw", "he", "hi", "hif", "ho", "hr", "hsb", "ht", "hu", "hy", "hyw",
        "hz", "ia", "id", "ie", "ig", "ii", "ik", "ilo", "inh", "io", "is", "it", "iu", "ja", "jam",
        "jbo", "jv", "ka", "kaa", "kab", "kbd", "kbp", "kg", "ki", "kj", "kk", "kl", "km", "kn",
        "ko", "koi", "kr", "krc", "ks", "ksh", "ku", "kv", "kw", "ky", "la", "lad", "lb", "lbe",
        "lez", "lfn", "lg", "li", "lij", "lld", "lmo", "ln", "lo", "lrc", "lt", "ltg", "lv", "mad",
        "mai", "map-bms", "mdf", "mg", "mh", "mhr", "mi", "min", "mk", "ml", "mn", "mni", "mnw",
        "mr", "mrj", "ms", "mt", "mus", "mwl", "my", "myv", "mzn", "na", "nah", "nan", "nap", "nds",
        "nds-nl", "ne", "new", "ng", "nia", "nl", "nn", "no", "nov", "nqo", "nrm", "nso", "nv", "ny",
        "oc", "olo", "om", "or", "os", "pa", "pag", "pam", "pap", "pcd", "pdc", "pfl", "pi", "pih",
        "pl", "pms", "pnb", "pnt", "ps", "pt", "pt-br", "qu", "rm", "rmy", "rn", "ro", "roa-rup",
        "roa-tara", "ru", "rue", "rw", "sa", "sah", "sat", "sc", "scn", "sco", "sd", "se", "sg",
        "sh", "shn", "si", "simple", "sk", "sl", "sm", "smn", "sn", "so", "sq", "sr", "srn", "ss",
        "st", "stq", "su", "sv", "sw", "szl", "szy", "ta", "tay", "tcy", "te", "tet", "tg", "th",
        "ti", "tk", "tl", "tn", "to", "tpi", "tr", "trv", "ts", "tt", "tum", "tw", "ty", "tyv",
        "udm", "ug", "uk", "ur", "uz", "ve", "vec", "vep", "vi", "vls", "vo", "wa", "war", "wo",
        "wuu", "xal", "xh", "xmf", "yi", "yo", "yue", "za", "zea", "zh", "zh-classical", "zh-cn",
        "zh-hans", "zh-hant", "zh-hk", "zh-min-nan", "zh-mo", "zh-my", "zh-sg", "zh-tw", "zh-yue",
        "zu",
    }
)

EXCLUDED_NAMESPACES: tuple[str, ...] = (
    "mediawiki:", "module:", "file:", "image:", "template:", "user:", "user talk:",
    "talk:", "help:", "category:", "special:", "dev wiki:", "project:", "forum:",
    "board:", "thread:", "message wall:", "user blog:", "extension:", "geojson:", "map:",
)

EXCLUDED_SUFFIXES: tuple[str, ...] = (
    ".js", ".css", ".lua", ".json", ".scss", ".less", ".ts", ".txt",
    "/doc", "/code.js", "/code.css", "/styles.css", "/i18n", "/i18n.json",
    "/sandbox", "/demo", "/examples", "/example messages", "/gallery testing",
    "/leaderboard", "/ledger", "/val", "/row",
)

CORE_DEV_PRIORITY_ORDER: tuple[str, ...] = (
    "Fandom Developers Wiki",
    "Installation",
    "List of JavaScript enhancements",
    "List of CSS enhancements",
    "Global Lua Modules",
    "Lua templating",
    "Lua templating/Getting started",
    "Lua templating/Basics",
    "Lua reference manual",
    "I18n-js",
    "AjaxBatchDelete",
    "MassEdit",
    "MassRename",
    "NullEdit",
    "QuickLogs",
    "PurgeButton",
    "Rollback",
    "Discord",
    "DiscordIntegrator",
    "ReferencePopups",
    "UserTags",
    "PortableInfobox",
    "SyntaxHighlight",
)


def should_exclude_title(title: str, lang_codes: set[str] | frozenset[str] | None = None) -> tuple[bool, str]:
    """Return (excluded, reason) strictly enforcing Dev Wiki mainspace doc eligibility."""
    clean = title.strip()
    if not clean:
        return True, "empty title"
    low = clean.lower()

    if any(low.startswith(ns) for ns in EXCLUDED_NAMESPACES):
        return True, "excluded namespace"

    if any(low.endswith(suf) for suf in EXCLUDED_SUFFIXES):
        return True, "excluded code/non-doc suffix"

    if re.search(r"/(?:demo\d+|sandbox|test(?:ing)?)$", low):
        return True, "demo/sandbox subpage"

    if "/" in clean:
        last_seg = clean.rsplit("/", 1)[-1].strip().lower()
        merged_langs = KNOWN_LANGUAGE_CODES if not lang_codes else (KNOWN_LANGUAGE_CODES | set(lang_codes))
        if last_seg in merged_langs:
            return True, f"language subpage (/{last_seg})"
        # Reject language subpage nested children like AjaxBatchDelete/es/foo if ever present
        parts = [p.strip().lower() for p in clean.split("/")]
        if len(parts) >= 2 and parts[1] in merged_langs and clean != "Fandom Developers Wiki":
            return True, f"nested under language code ({parts[1]})"

    return False, ""


def fetch_site_languages(api_url: str = DEFAULT_API_URL) -> set[str]:
    """Fetch official MediaWiki language codes recognized by dev.fandom.com."""
    res = request_json(api_url, {"action": "query", "meta": "siteinfo", "siprop": "languages"})
    return {
        str(item["code"]).lower()
        for item in res.get("query", {}).get("languages", [])
        if item.get("code")
    }


def list_all_mainspace_pages(api_url: str = DEFAULT_API_URL) -> list[str]:
    """List all non-redirect Mainspace (ns=0) page titles on dev.fandom.com."""
    titles: list[str] = []
    cont = ""
    while True:
        params: dict[str, str] = {
            "action": "query",
            "list": "allpages",
            "apnamespace": "0",
            "apfilterredir": "nonredirects",
            "aplimit": "500",
        }
        if cont:
            params["apcontinue"] = cont
        res = request_json(api_url, params)
        for pg in res.get("query", {}).get("allpages", []):
            t = str(pg.get("title", "")).strip()
            if t:
                titles.append(t)
        cont = str(res.get("continue", {}).get("apcontinue", ""))
        if not cont:
            break
    return titles


def sync_discovery_queue(
    store: PipelineStateStore,
    api_url: str = DEFAULT_API_URL,
) -> dict[str, Any]:
    """Scan dev.fandom.com Mainspace docs, mark existing /fa pages complete, and enqueue pending docs."""
    mw_langs = fetch_site_languages(api_url)
    all_ns0 = list_all_mainspace_pages(api_url)

    existing_fa_bases: set[str] = set()
    lang_counts: dict[str, int] = {}

    for t in all_ns0:
        if t.lower().endswith("/fa"):
            existing_fa_bases.add(t[:-3].lower())
        if "/" in t:
            base, seg = t.rsplit("/", 1)
            if seg.lower() in (KNOWN_LANGUAGE_CODES | mw_langs):
                lang_counts[base] = lang_counts.get(base, 0) + 1

    core_rank = {title: idx + 1 for idx, title in enumerate(CORE_DEV_PRIORITY_ORDER)}
    candidates: list[str] = []
    excluded_count = 0

    for title in all_ns0:
        excluded, _ = should_exclude_title(title, lang_codes=mw_langs)
        if excluded:
            excluded_count += 1
            continue
        candidates.append(title)

    # Sort deterministically by tier: Core -> Mainspace docs (most translations first) -> Global Lua Modules
    def _sort_key(t: str) -> tuple[int, int, int, str]:
        if t in core_rank:
            return (0, core_rank[t], -lang_counts.get(t, 0), t.lower())
        if t.startswith("Global Lua Modules/"):
            return (2, 0, -lang_counts.get(t, 0), t.lower())
        return (1, 0, -lang_counts.get(t, 0), t.lower())

    candidates.sort(key=_sort_key)

    existing_complete_n = 0
    pending_n = 0
    glm_n = 0

    for idx, title in enumerate(candidates, 1):
        if title in core_rank:
            prio = core_rank[title]
        elif title.startswith("Global Lua Modules/"):
            prio = 1000 + idx
            glm_n += 1
        else:
            prio = 2000 + idx

        has_fa = title.lower() in existing_fa_bases
        status = "existing_complete" if has_fa else "pending"
        if has_fa:
            existing_complete_n += 1
        else:
            pending_n += 1

        store.enqueue_page(
            en_title=title,
            fa_title=f"{title}/fa",
            priority=prio,
            status=status,
            lang_count=lang_counts.get(title, 0),
        )

    return {
        "total_ns0": len(all_ns0),
        "excluded": excluded_count,
        "eligible_docs": len(candidates),
        "global_lua_modules": glm_n,
        "existing_complete": existing_complete_n,
        "pending": pending_n,
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Seed dev_pipeline_state.db from dev.fandom.com.")
    parser.add_argument("--api", default=DEFAULT_API_URL)
    args = parser.parse_args(argv)

    from .publisher import PipelineStateStore
    store = PipelineStateStore(DEFAULT_STATE_DB_PATH)
    stats = sync_discovery_queue(store, api_url=args.api)
    print(f"Discovery complete: {stats}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
