"""CLI entrypoint for single-page Dev Wiki /fa translation and QA verification."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from .code_protector import restore_protected_constructs
from .config import (
    DEFAULT_API_URL,
    DEFAULT_EDIT_DELAY_SEC,
    DEFAULT_GEMINI_DELAY_SEC,
    DEFAULT_GEMINI_MODEL,
    PipelineConfig,
)
from .discovery import should_exclude_title
from .fetcher import fetch_english_dev_page
from .link_mapper import map_internal_links
from .publisher import PipelineStateStore, WikiPublisher
from .qa_gate import QAReport, normalize_persian_wikitext, run_qa_gate
from .ref_manager import restore_references
from .template_mapper import map_templates, wrap_rtl_container
from .writer import GeminiSectionWriter, lock_document_params


def print_qa_report(en_title: str, fa_title: str, revid: int, model: str, report: QAReport) -> None:
    """Print numerical QA and token-integrity summary."""
    status = "PASSED" if report.passed else "FAILED"
    print("\n================ QA GATE REPORT ================")
    print(f"Status                  : {status} (mode={report.doc_mode})")
    print(f"Page                    : {en_title} (revid={revid}) -> {fa_title}")
    print(f"Gemini Model            : {model}")
    print("------------------------------------------------")
    print(f"Words (EN vs FA)        : {report.en_word_count} vs {report.fa_word_count} ({report.word_ratio_pct:.2f}%)")
    print(f"Pure chars (EN vs FA)   : {report.en_pure_chars} vs {report.fa_pure_chars} ({report.length_ratio_pct:.2f}% | min 65.0%)")
    if report.doc_mode == "transclude_params":
        print(f"Params (expected/actual): {report.expected_param_count} vs {report.actual_param_count}")
    else:
        print(f"H2 Headings (EN vs FA)  : {report.en_h2_count} vs {report.fa_h2_count}")
    print(f"Refs (EN vs FA)         : {report.en_refs_count} vs {report.fa_refs_count}")
    print(f"Locked code blocks      : EN={report.en_code_blocks_count} vs FA={report.fa_code_blocks_count}")
    print(f"Unrestored tokens       : {len(report.unrestored_tokens)}")
    print(f"Remaining Arabic ي/ك    : {report.arabic_char_count}")
    if report.warnings:
        print("Warnings                :")
        for w in report.warnings:
            print(f"  - {w}")
    if report.failures:
        print("Failures                :")
        for f in report.failures:
            print(f"  - {f}")
    print("================================================\n", flush=True)


def run_single_page(
    page_title: str,
    cfg: PipelineConfig,
    dry_run: bool = True,
    output_path: Path | None = None,
    resume: bool = False,
    writer: GeminiSectionWriter | None = None,
    publisher: WikiPublisher | None = None,
) -> int:
    """Execute Fetch -> Lock -> Translate -> Map/Restore -> QA Gate -> Publish for <Page>/fa."""
    excluded, reason = should_exclude_title(page_title)
    if excluded:
        print(f"Skipping excluded page '{page_title}': {reason}", flush=True)
        return 0

    state_store = publisher.state_store if publisher else PipelineStateStore(cfg.state_db_path)
    existing = state_store.get_page(page_title)
    if existing and existing.get("status") == "existing_complete":
        print(f"Skipping '{page_title}' (existing human /fa page protected).", flush=True)
        return 0
    if resume and existing and existing.get("status") == "published":
        print(f"Skipping '{page_title}' (already published, revid={existing.get('published_revid')}).", flush=True)
        return 0

    print(f"[1/6] Fetching English source for '{page_title}'...", flush=True)
    doc = fetch_english_dev_page(page_title, api_url=cfg.source_api, retries=cfg.max_retries)
    print(
        f"  Fetched '{doc.canonical_title}' (src='{doc.source_page_used}', revid={doc.revid}, "
        f"mode={doc.doc_mode}, params={len(doc.params)}, raw_chars={len(doc.raw_wikitext)})",
        flush=True,
    )

    if dry_run and not cfg.gemini_api_key:
        # Offline dry-run lock inspection when GEMINI_API_KEY is not present in environment
        if doc.doc_mode == "transclude_params":
            locked_items, ref_lock, code_lock = lock_document_params(doc)
            print(f"[DRY-RUN LOCK PREVIEW] transclude_params={len(locked_items)}, refs={len(ref_lock.ref_map)}, "
                  f"code={len(code_lock.code_map)}, mwpage={len(code_lock.mwpage_map)}, ident={len(code_lock.ident_map)}", flush=True)
        else:
            from .ref_manager import lock_references
            from .code_protector import lock_protected_constructs
            rlock = lock_references(doc.standalone_wikitext)
            clock = lock_protected_constructs(rlock.masked_text)
            print(f"[DRY-RUN LOCK PREVIEW] standalone refs={len(rlock.ref_map)}, code={len(clock.code_map)}, "
                  f"mwpage={len(clock.mwpage_map)}, ident={len(clock.ident_map)}", flush=True)
        return 0

    active_writer = writer or GeminiSectionWriter(
        api_key=cfg.gemini_api_key,
        model=cfg.model,
        delay_seconds=cfg.gemini_delay_sec,
        max_retries=cfg.max_retries,
        glossary_path=cfg.glossary_path,
    )
    print(f"[2/6] Locking constructs and translating ({doc.doc_mode}) via Gemini ({cfg.model})...", flush=True)
    write_result = active_writer.write_dev_page(doc, verbose=True)

    title_map = state_store.get_translated_target_map()

    def _postprocess_and_qa(res_obj: object) -> tuple[str, QAReport]:
        wr = res_obj  # ArticleWriteResult
        tpl_res = map_templates(wr.persian_wikitext)
        prose_norm = normalize_persian_wikitext(tpl_res.wikitext)
        restored_code, missing_code, unknown_code = restore_protected_constructs(prose_norm, wr.merged_code_lock)
        restored_all, missing_refs, unknown_refs = restore_references(restored_code, wr.merged_ref_lock.ref_map)
        link_res = map_internal_links(restored_all, title_map)
        wrapped = wrap_rtl_container(link_res.wikitext)

        final_txt, report = run_qa_gate(
            en_wikitext=wr.en_combined_for_qa,
            fa_wikitext=wrapped,
            expected_ref_map=wr.merged_ref_lock.ref_map,
            expected_code_locks=wr.merged_code_lock,
            doc_mode=wr.doc_mode,
            parent_title=doc.canonical_title,
            expected_param_keys=wr.expected_param_keys,
        )
        if missing_code:
            report.failures.append(f"Missing code/lock tokens: {missing_code[:10]}")
            report.passed = False
        if unknown_code:
            report.failures.append(f"Unknown code/lock tokens: {unknown_code[:10]}")
            report.passed = False
        if missing_refs:
            report.warnings.append(f"Missing ref tokens: {missing_refs}")
        if unknown_refs:
            report.failures.append(f"Unknown ref tokens: {unknown_refs}")
            report.passed = False
        return final_txt, report

    print("[3/6] Restoring locks, mapping /fa links, and running QA Gate...", flush=True)
    final_fa, qa_report = _postprocess_and_qa(write_result)

    if not qa_report.passed and write_result.used_batching:
        print(f"  [Batched QA retry] Retrying '{doc.canonical_title}' without batching...", flush=True)
        write_result = active_writer.write_dev_page(doc, verbose=True, enable_batching=False)
        final_fa, qa_report = _postprocess_and_qa(write_result)

    safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", doc.canonical_title).strip("_").lower() or "page"
    resolved_out = output_path or (cfg.project_root / "wiki_pipeline_outputs" / f"{safe_slug}.wikitext")
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_out.write_text(final_fa, encoding="utf-8")
    print(f"[4/6] Saved Persian /fa draft ({len(final_fa)} chars)", flush=True)

    print_qa_report(doc.canonical_title, doc.fa_title, doc.revid, write_result.model_used, qa_report)

    print("[5/6] Publisher / SQLite state update...", flush=True)
    active_publisher = publisher or WikiPublisher(
        api_url=cfg.target_api,
        edit_delay_sec=cfg.edit_delay_sec,
        state_store=state_store,
        bot_user=cfg.bot_user,
        bot_password=cfg.bot_password,
        project_root=cfg.project_root,
    )
    try:
        revid = active_publisher.publish_page(
            en_title=doc.canonical_title,
            fa_title=doc.fa_title,
            wikitext=final_fa,
            qa_report=qa_report,
            en_revid=doc.revid,
            doc_mode=doc.doc_mode,
            dry_run=dry_run,
            output_path=resolved_out,
        )
    except ValueError as exc:
        print(f"  [BLOCKED BY QA GATE] {exc}", file=sys.stderr)
        return 2
    except PermissionError as exc:
        print(f"  [PROTECTED EXISTING /fa] {exc}", flush=True)
        return 0

    if dry_run:
        print("  DRY RUN complete: 0 edits sent to dev.fandom.com.")
    else:
        print(f"[6/6] Published '{doc.fa_title}' (revid={revid}).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Translate one dev.fandom.com doc page into <Page>/fa.")
    p.add_argument("--page", required=True, help="English page title on dev.fandom.com")
    p.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    p.add_argument("--delay", type=float, default=DEFAULT_EDIT_DELAY_SEC, help="Seconds between MediaWiki edits (default: 15)")
    p.add_argument("--gemini-delay", type=float, default=DEFAULT_GEMINI_DELAY_SEC, help="Seconds between Gemini calls (default: 6.0)")
    p.add_argument("--api", default=DEFAULT_API_URL)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--env", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    cfg = PipelineConfig.load(
        env_path=args.env,
        source_api=args.api,
        target_api=args.api,
        model=args.model,
        gemini_delay_sec=args.gemini_delay,
        edit_delay_sec=args.delay,
    )
    return run_single_page(
        page_title=args.page.strip(),
        cfg=cfg,
        dry_run=args.dry_run,
        output_path=args.output,
        resume=args.resume,
    )


if __name__ == "__main__":
    raise SystemExit(main())
