"""Discover, filter, and prioritize English Dev Wiki docs against standalone dev.fandom.com/fa."""

from __future__ import annotations

import argparse
import re
import sys
from typing import TYPE_CHECKING, Any

from .config import (
    DEFAULT_SOURCE_API,
    DEFAULT_STATE_DB_PATH,
    DEFAULT_TARGET_API,
    assert_safe_target_api,
)
from .fetcher import request_json
from .title_resolver import CANONICAL_PERSIAN_TITLES, normalize_persian_title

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
        parts = [p.strip().lower() for p in clean.split("/")]
        if len(parts) >= 2 and parts[1] in merged_langs and clean != "Fandom Developers Wiki":
            return True, f"nested under language code ({parts[1]})"

    return False, ""


def fetch_site_languages(api_url: str = DEFAULT_SOURCE_API) -> set[str]:
    """Fetch official MediaWiki language codes recognized by source dev.fandom.com."""
    res = request_json(api_url, {"action": "query", "meta": "siteinfo", "siprop": "languages"})
    return {
        str(item["code"]).lower()
        for item in res.get("query", {}).get("languages", [])
        if item.get("code")
    }


def list_all_mainspace_pages(
    api_url: str = DEFAULT_SOURCE_API,
    filterredir: str = "nonredirects",
) -> list[str]:
    """List Mainspace (ns=0) page titles on the given MediaWiki API."""
    titles: list[str] = []
    cont = ""
    while True:
        params: dict[str, str] = {
            "action": "query",
            "list": "allpages",
            "apnamespace": "0",
            "apfilterredir": filterredir,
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


def fetch_existing_target_map(target_api: str = DEFAULT_TARGET_API) -> dict[str, str]:
    """Return lowercase en_title -> live fa_title for pages & redirects already on dev.fandom.com/fa."""
    assert_safe_target_api(target_api)
    en_to_fa: dict[str, str] = {}

    # 1. All existing non-redirect & redirect titles on target FA wiki
    all_target_titles = list_all_mainspace_pages(target_api, filterredir="all")
    canonical_reverse = {normalize_persian_title(v): k for k, v in CANONICAL_PERSIAN_TITLES.items()}
    for t in all_target_titles:
        en_to_fa[t.lower()] = t
        matched_en = canonical_reverse.get(normalize_persian_title(t))
        if matched_en:
            en_to_fa[matched_en.lower()] = t

    # 2. Resolve redirects in batches of 50 so e.g. 'Repository' -> 'مخزن کد منبع'
    redirect_titles = list_all_mainspace_pages(target_api, filterredir="redirects")
    for i in range(0, len(redirect_titles), 50):
        batch = redirect_titles[i : i + 50]
        res = request_json(
            target_api,
            {"action": "query", "titles": "|".join(batch), "redirects": "1"},
        )
        for redir in res.get("query", {}).get("redirects", []):
            src_t = str(redir.get("from", "")).strip()
            dst_t = str(redir.get("to", "")).strip()
            if src_t and dst_t:
                en_to_fa[src_t.lower()] = dst_t

    # 3. Inspect langlinks en on non-redirect Persian pages so manual FA titles match their EN parent
    cont = ""
    while True:
        params: dict[str, str] = {
            "action": "query",
            "generator": "allpages",
            "gapnamespace": "0",
            "gapfilterredir": "nonredirects",
            "gaplimit": "500",
            "prop": "langlinks",
            "lllang": "en",
        }
        if cont:
            params["gapcontinue"] = cont
        res = request_json(target_api, params)
        for pg in res.get("query", {}).get("pages", []):
            fa_title = str(pg.get("title", "")).strip()
            for ll in pg.get("langlinks", []):
                en_title = str(ll.get("title", "")).strip()
                if en_title and fa_title:
                    en_to_fa[en_title.lower()] = fa_title
        cont = str(res.get("continue", {}).get("gapcontinue", ""))
        if not cont:
            break

    return en_to_fa


def sync_discovery_queue(
    store: PipelineStateStore,
    source_api: str = DEFAULT_SOURCE_API,
    target_api: str = DEFAULT_TARGET_API,
) -> dict[str, Any]:
    """Scan English source_api and mark live target_api pages/redirects as existing_complete."""
    assert_safe_target_api(target_api)
    mw_langs = fetch_site_languages(source_api)
    all_ns0 = list_all_mainspace_pages(source_api, filterredir="nonredirects")
    existing_target_map = fetch_existing_target_map(target_api)

    lang_counts: dict[str, int] = {}
    for t in all_ns0:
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

        existing_fa = existing_target_map.get(title.lower())
        existing_row = store.get_page(title)
        if existing_row and existing_row.get("status") == "published":
            # Keep bot-published rows as 'published'
            store.enqueue_page(
                en_title=title,
                fa_title=str(existing_row["fa_title"]),
                priority=prio,
                status="published",
                lang_count=lang_counts.get(title, 0),
            )
            continue

        if existing_fa:
            fa_title = existing_fa
            status = "existing_complete"
            existing_complete_n += 1
        else:
            fa_title = title
            status = "pending"
            pending_n += 1

        store.enqueue_page(
            en_title=title,
            fa_title=fa_title,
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
    parser = argparse.ArgumentParser(description="Seed dev_pipeline_state.db from dev.fandom.com -> dev.fandom.com/fa.")
    parser.add_argument("--source-api", default=DEFAULT_SOURCE_API)
    parser.add_argument("--target-api", default=DEFAULT_TARGET_API)
    args = parser.parse_args(argv)

    from .publisher import PipelineStateStore
    store = PipelineStateStore(DEFAULT_STATE_DB_PATH)
    stats = sync_discovery_queue(store, source_api=args.source_api, target_api=args.target_api)
    print(f"Discovery complete: {stats}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
