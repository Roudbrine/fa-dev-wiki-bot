"""Resumable prioritized batch runner translating dev.fandom.com docs into dev.fandom.com/fa."""

from __future__ import annotations

import argparse
import re
import sys
import time

from .cli import run_single_page
from .config import (
    DEFAULT_BATCH_LIMIT,
    DEFAULT_EDIT_DELAY_SEC,
    DEFAULT_GEMINI_DELAY_SEC,
    DEFAULT_GEMINI_MODEL,
    PipelineConfig,
)
from .discovery import sync_discovery_queue
from .publisher import PipelineStateStore, WikiPublisher
from .writer import GeminiSectionWriter, format_short_api_error, is_daily_quota_error


def _slugify(title: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", title).strip("_").lower() or "page"


def print_state_summary(store: PipelineStateStore) -> dict[str, int]:
    """Print cumulative SQLite queue counts."""
    counts = store.count_by_status()
    print(
        f"[QUEUE STATUS] existing_complete={counts['existing_complete']} | "
        f"published={counts['published']} | qa_failed={counts['qa_failed']} | pending={counts['pending']}",
        flush=True,
    )
    return counts


def run_batch(
    cfg: PipelineConfig,
    limit: int = DEFAULT_BATCH_LIMIT,
    dry_run: bool = False,
    retry_qa_failed: bool = True,
    sync_discovery: bool = False,
) -> int:
    store = PipelineStateStore(cfg.state_db_path)

    if sync_discovery or sum(store.count_by_status().values()) == 0:
        print(f"Syncing Dev Wiki queue ({cfg.source_api} -> {cfg.target_api})...", flush=True)
        stats = sync_discovery_queue(store, source_api=cfg.source_api, target_api=cfg.target_api)
        print(f"  Discovery stats: {stats}", flush=True)

    pending_rows: list[str] = []
    seen_titles: set[str] = set()
    statuses = ("pending", "qa_failed") if retry_qa_failed else ("pending",)
    for status in statuses:
        for row in store.list_by_status(status):
            t = str(row["en_title"])
            if t not in seen_titles:
                seen_titles.add(t)
                pending_rows.append(t)

    batch_items = pending_rows[:limit] if limit > 0 else pending_rows
    print(
        f"Starting Dev Wiki FA batch: {len(batch_items)} pages selected (remaining={len(pending_rows)}, "
        f"source={cfg.source_api}, target={cfg.target_api}, model={cfg.model}, "
        f"edit_delay={cfg.edit_delay_sec}s, dry_run={dry_run})",
        flush=True,
    )
    if not batch_items:
        print_state_summary(store)
        return 0

    writer: GeminiSectionWriter | None = None
    if not dry_run or cfg.gemini_api_key:
        writer = GeminiSectionWriter(
            api_key=cfg.gemini_api_key,
            model=cfg.model,
            delay_seconds=cfg.gemini_delay_sec,
            max_retries=cfg.max_retries,
            glossary_path=cfg.glossary_path,
        )
    publisher = WikiPublisher(
        api_url=cfg.target_api,
        edit_delay_sec=cfg.edit_delay_sec,
        state_store=store,
        bot_user=cfg.bot_user,
        bot_password=cfg.bot_password,
        project_root=cfg.project_root,
    )

    out_dir = cfg.project_root / "wiki_pipeline_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_published = 0
    batch_qa_failed = 0
    batch_errors: list[str] = []

    for idx, en_title in enumerate(batch_items, 1):
        t0 = time.monotonic()
        print(f"\n=== [{idx}/{len(batch_items)}] {en_title} (source={cfg.source_api} -> target={cfg.target_api}) ===", flush=True)
        out_path = out_dir / f"{_slugify(en_title)}.wikitext"
        try:
            rc = run_single_page(
                page_title=en_title,
                cfg=cfg,
                dry_run=dry_run,
                output_path=out_path,
                resume=False,
                writer=writer,
                publisher=publisher,
            )
            elapsed = time.monotonic() - t0
            if rc == 2:
                batch_qa_failed += 1
                row = store.get_page(en_title) or {}
                batch_errors.append(f"{en_title}: QA_FAILED ({str(row.get('error_message', 'see report'))[:140]})")
            elif not dry_run:
                batch_published += 1
                print(f"  [BATCH ITEM DONE] {en_title} ({elapsed:.1f}s)", flush=True)
        except Exception as exc:
            is_quota = is_daily_quota_error(exc)
            short_msg = f"{en_title}: {format_short_api_error(exc)}"
            batch_errors.append(short_msg)
            row = store.get_page(en_title) or {}
            if row.get("status") != "published":
                store.mark_status(
                    en_title=en_title,
                    fa_title=str(row.get("fa_title") or en_title),
                    status="pending",
                    output_path=out_path if out_path.exists() else None,
                    error_message=short_msg,
                    project_root=cfg.project_root,
                )
            print(f"  [ERROR] {short_msg}", flush=True)
            if is_quota:
                print("  [BATCH STOPPED] Gemini daily quota exhausted; exiting cleanly (0).", flush=True)
                break

    print("\n================ BATCH SUMMARY ================")
    print(f"Source API      : {cfg.source_api}")
    print(f"Target API      : {cfg.target_api}")
    print(f"Batch processed : {len(batch_items)}")
    print(f"Batch published : {batch_published}")
    print(f"Batch qa_failed : {batch_qa_failed}")
    print(f"Batch errors    : {len(batch_errors)}")
    for err in batch_errors:
        print(f"  - {err}")
    print_state_summary(store)
    print("===============================================\n", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gentle resumable batch runner from dev.fandom.com to dev.fandom.com/fa.")
    p.add_argument("--limit", type=int, default=DEFAULT_BATCH_LIMIT, help="Pages per run (default: 5)")
    p.add_argument("--delay", type=float, default=DEFAULT_EDIT_DELAY_SEC, help="Seconds between wiki edits (default: 15)")
    p.add_argument("--gemini-delay", type=float, default=DEFAULT_GEMINI_DELAY_SEC, help="Seconds between Gemini calls (default: 6.0)")
    p.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-retry-qa-failed", action="store_true")
    p.add_argument("--sync-discovery", action="store_true", help="Refresh queue from source/target Dev Wiki APIs")
    p.add_argument("--status-only", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = build_parser().parse_args(argv)
    cfg = PipelineConfig.load(
        model=args.model,
        gemini_delay_sec=args.gemini_delay,
        edit_delay_sec=args.delay,
    )
    if args.status_only:
        store = PipelineStateStore(cfg.state_db_path)
        if args.sync_discovery or sum(store.count_by_status().values()) == 0:
            sync_discovery_queue(store, source_api=cfg.source_api, target_api=cfg.target_api)
        print_state_summary(store)
        return 0

    return run_batch(
        cfg,
        limit=args.limit,
        dry_run=args.dry_run,
        retry_qa_failed=not args.no_retry_qa_failed,
        sync_discovery=args.sync_discovery,
    )


if __name__ == "__main__":
    raise SystemExit(main())
