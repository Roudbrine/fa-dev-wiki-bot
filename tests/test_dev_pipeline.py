"""Comprehensive offline unit tests for Roudbrine/fa-dev-wiki-bot."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from google.genai import errors as genai_errors

from wiki_pipeline.code_protector import (
    find_glued_token_lines,
    lock_protected_constructs,
    restore_protected_constructs,
)
from wiki_pipeline.config import PROJECT_ROOT, SERIES_4_FALLBACK_MODELS
from wiki_pipeline.discovery import should_exclude_title
from wiki_pipeline.fetcher import (
    DevPageDocument,
    extract_transclusion_params,
    prepare_standalone_wikitext,
)
from wiki_pipeline.link_mapper import map_internal_links
from wiki_pipeline.publisher import PipelineStateStore, WikiPublisher
from wiki_pipeline.qa_gate import QAReport, run_qa_gate
from wiki_pipeline.ref_manager import lock_references, restore_references
from wiki_pipeline.template_mapper import map_templates, wrap_rtl_container
from wiki_pipeline.writer import (
    GeminiSectionWriter,
    format_short_api_error,
    lock_document_params,
)


class _DummyResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.candidates = []


class QueueFilterTests(unittest.TestCase):
    """Ensure strict exclusion of code files, subpages, non-mainspace pages, and language subpages."""

    def test_excludes_code_files_and_doc_subpages(self) -> None:
        bad_titles = [
            "AjaxBatchDelete.js",
            "AjaxBatchDelete.css",
            "Global Lua Modules/Navbox.css",
            "ModuleHelper.lua",
            "ActivityAdvanced/ActivityAdvanced.json",
            "AjaxBatchDelete/doc",
            "MassRename/code.js",
            "CustomScript/code.css",
            "Theme/styles.css",
            "Global Lua Modules/row/doc",
            "CollapsibleHeaders/Sandbox",
            "SnowStorm/Demo",
            "RatingMilestones/ledger",
        ]
        for t in bad_titles:
            excluded, _ = should_exclude_title(t)
            self.assertTrue(excluded, f"Expected excluded title: {t}")

    def test_excludes_all_language_subpages(self) -> None:
        langs = (
            "fa", "ar", "de", "es", "fr", "id", "it", "ja", "ko",
            "pl", "pt", "pt-br", "ru", "tr", "uk", "vi", "zh", "zh-hans", "zh-hant",
        )
        for code in langs:
            for sample in (f"AjaxBatchDelete/{code}", f"Global Lua Modules/Base64/{code}"):
                excluded, _ = should_exclude_title(sample)
                self.assertTrue(excluded, f"Expected language subpage excluded: {sample}")

    def test_excludes_non_mainspace_namespaces(self) -> None:
        for t in (
            "MediaWiki:ImportJS",
            "MediaWiki:Common.css",
            "Module:Languages",
            "File:Example.png",
            "Template:Infobox JavaScript",
            "User:Roudbrine",
            "Dev Wiki:Policy",
        ):
            excluded, _ = should_exclude_title(t)
            self.assertTrue(excluded, f"Expected namespace excluded: {t}")

    def test_allows_valid_mainspace_and_global_lua_module_docs(self) -> None:
        for t in (
            "AjaxBatchDelete",
            "DiscordIntegrator",
            "Global Lua Modules",
            "Global Lua Modules/Navbox",
            "Global Lua Modules/Base64",
            "Lua templating/Getting started",
            "Lua reference manual/Standard libraries",
        ):
            excluded, reason = should_exclude_title(t)
            self.assertFalse(excluded, f"False positive exclusion for {t}: {reason}")


class DevProtectorAndExtractionTests(unittest.TestCase):
    """Verify locking for <syntaxhighlight>, {{ImportJS}}, {{Infobox JavaScript}}, and Dev identifiers."""

    def test_locks_and_restores_syntaxhighlight_importjs_code_and_identifiers(self) -> None:
        src = (
            "{{Infobox JavaScript\n"
            "| Status = Stable\n"
            "| Scope = p/s\n"
            "| Updated = {{Updated|MediaWiki:AjaxBatchDelete.js}}\n"
            "}}\n"
            "Add <code>dev:AjaxBatchDelete.js</code> to [[MediaWiki:ImportJS]] using {{ImportJS|AjaxBatchDelete}} "
            "or call {{Code|window.myOption}} and set window.batchDeleteDelay after inspecting AjaxBatchDelete.js and mw.loader.load.\n"
            '<syntaxhighlight lang="javascript">\n'
            "window.batchDeleteDelay = 100;\n"
            "</syntaxhighlight>\n"
            "See [[w:Help:ImportJS|help page]] and [https://github.com/example/repo docs]."
        )
        rlock = lock_references(src)
        clock = lock_protected_constructs(rlock.masked_text)

        self.assertIn("{{ImportJS|AjaxBatchDelete}}", clock.code_map.values())
        self.assertIn("{{Code|window.myOption}}", clock.code_map.values())
        self.assertIn("MediaWiki:AjaxBatchDelete.js", clock.mwpage_map.values())
        self.assertIn("MediaWiki:ImportJS", clock.mwpage_map.values())
        self.assertIn("window.batchDeleteDelay", clock.ident_map.values())
        self.assertIn("AjaxBatchDelete.js", clock.ident_map.values())
        self.assertIn("mw.loader.load", clock.ident_map.values())
        self.assertIn("Updated", clock.tplparam_map.values())
        self.assertIn("w:Help:ImportJS", clock.iw_map.values())
        self.assertIn("https://github.com/example/repo", clock.url_map.values())

        # Ensure sensitive code constructs are hidden from model text
        self.assertNotIn("window.batchDeleteDelay = 100", clock.masked_text)
        self.assertNotIn("MediaWiki:ImportJS", clock.masked_text)
        self.assertNotIn("https://github.com", clock.masked_text)

        restored, miss_c, unk_c = restore_protected_constructs(clock.masked_text, clock)
        self.assertEqual((miss_c, unk_c), ([], []))
        restored, miss_r, unk_r = restore_references(restored, rlock.ref_map)
        self.assertEqual((miss_r, unk_r), ([], []))
        self.assertEqual(restored.strip(), src.strip())

    def test_extract_transclusion_params_handles_nested_templates_and_skips_code_examples(self) -> None:
        trans_doc = (
            "<noinclude>{{LangSelect}}</noinclude><includeonly>{{Languages}}\n"
            "{{Infobox JavaScript\n| Description = {{{description|Simple {{t|tool}} description.}}}\n}}\n"
            "{{{intro|Intro mentioning [[MediaWiki:Common.css]] and <code>window.foo</code>.}}}\n"
            "</includeonly>"
        )
        params = extract_transclusion_params(trans_doc)
        self.assertEqual([p.key for p in params], ["description", "intro"])
        self.assertIn("{{t|tool}}", params[0].default_en)

        standalone_like = (
            "{{Infobox Lua| Description = Module desc}}\n"
            "If unset, <code>{{{<nowiki/>title}}}</code> is shown."
        )
        self.assertEqual(extract_transclusion_params(standalone_like), [])


class QAGateAndWriterTests(unittest.TestCase):
    """Verify QA Gate checks, sanitized error logging, model fallback, and DB relative paths."""

    def test_transclude_params_end_to_end_and_qa_gate(self) -> None:
        raw_en = (
            "<noinclude>{{LangSelect}}</noinclude><includeonly>{{Languages}}\n"
            "{{Infobox JavaScript\n"
            "| Description = {{{description|Adds a purge button to the page menu.}}}\n"
            "}}\n"
            "{{{intro|'''PurgeButton''' calls mw.loader.load and checks MediaWiki:Common.css.}}}\n"
            "</includeonly>"
        )
        params = extract_transclusion_params(raw_en)
        doc = DevPageDocument(
            requested_title="PurgeButton",
            canonical_title="PurgeButton",
            source_page_used="PurgeButton",
            fa_title="PurgeButton/fa",
            doc_mode="transclude_params",
            source_api="https://dev.fandom.com/api.php",
            pageid=1,
            revid=999,
            timestamp="2026-12-31T00:00:00Z",
            raw_wikitext=raw_en,
            params=params,
        )
        locked_items, ref_lock, code_lock = lock_document_params(doc)
        self.assertEqual(len(locked_items), 2)
        self.assertEqual(len(code_lock.mwpage_map), 1)
        self.assertEqual(len(code_lock.ident_map), 1)

        # Simulated Gemini param batch response keeping exact markers & placeholders
        _, d_masked = locked_items[0]
        _, i_masked = locked_items[1]
        mw_tok = next(iter(code_lock.mwpage_map.keys()))
        id_tok = next(iter(code_lock.ident_map.keys()))
        fake_batch_resp = (
            "<<<PARAM:description>>>\n"
            "یک دکمهٔ پاک‌سازی کش به فهرست صفحه اضافه می‌کند.\n"
            "<<<END_PARAM>>>\n\n"
            "<<<PARAM:intro>>>\n"
            f"اسکریپت '''PurgeButton''' تابع {id_tok} را فراخوانی کرده و صفحهٔ [[{mw_tok}]] را بررسی می‌کند.\n"
            "<<<END_PARAM>>>"
        )
        writer = GeminiSectionWriter(api_key="dummy-key", delay_seconds=0.0)
        writer.client.models.generate_content = lambda **kw: _DummyResponse(fake_batch_resp)  # type: ignore[method-assign]
        res = writer.write_dev_page(doc, verbose=False)

        restored_code, mc, uc = restore_protected_constructs(res.persian_wikitext, res.merged_code_lock)
        self.assertEqual((mc, uc), ([], []))
        wrapped = wrap_rtl_container(map_templates(restored_code).wikitext)

        final_fa, report = run_qa_gate(
            en_wikitext=res.en_combined_for_qa,
            fa_wikitext=wrapped,
            expected_ref_map=ref_lock.ref_map,
            expected_code_locks=code_lock,
            doc_mode="transclude_params",
            parent_title="PurgeButton",
            expected_param_keys=["description", "intro"],
        )
        self.assertTrue(report.passed, f"Unexpected QA failures: {report.failures}")
        self.assertIn("{{:PurgeButton", final_fa)
        self.assertIn("mw.loader.load", final_fa)
        self.assertIn("MediaWiki:Common.css", final_fa)
        self.assertIn('dir="rtl"', final_fa)

    def test_qa_gate_rejects_broken_file_ns_or_altered_code_token(self) -> None:
        raw = '<div lang="fa" dir="rtl" class="mw-content-rtl">{{Languages}}\n[[پرونده:Example.png]]\nاین متن آزمایشی کافی برای تست گیت است.</div>'
        _, rep = run_qa_gate(
            en_wikitext="{{Languages}}\n[[File:Example.png]]\nEnough sample English prose here to verify gate.",
            fa_wikitext=raw,
            expected_ref_map={},
            doc_mode="standalone",
        )
        self.assertFalse(rep.passed)
        self.assertTrue(any("File namespace" in f for f in rep.failures))

    def test_error_sanitization_redacts_secrets_in_logs_and_runtime_error(self) -> None:
        secret = "AIza" + "SyTestDummyValue1234567890"
        exc = RuntimeError(f"GET https://example.com?key={secret} Bearer dummy_bearer_token_99 failed")
        sanitized = format_short_api_error(exc)
        self.assertNotIn(secret, sanitized)
        self.assertNotIn("dummy_bearer_token_99", sanitized)
        self.assertIn("***", sanitized)

        writer = GeminiSectionWriter(api_key="dummy-key", delay_seconds=0.0, fallback_models=())
        writer._exhausted_models.add(writer.model)
        with self.assertRaises(RuntimeError):
            writer._call_model("hi")

        # Verify fallback chain order matches Series-4 policy
        self.assertEqual(SERIES_4_FALLBACK_MODELS, ("gemini-4-helium", "gemini-helium", "gemini-4-hydrogen"))

        # Check ServerError capping and immediate limit:0 skip
        w2 = GeminiSectionWriter(
            api_key="dummy-key",
            model="gemini-4-helium",
            delay_seconds=0.0,
            max_retries=5,
            fallback_models=("gemini-4-helium", "gemini-helium"),
        )
        calls: list[str] = []

        def fake_gen(*, model: str, contents: str, config: object) -> _DummyResponse:
            calls.append(model)
            if model == "gemini-4-helium":
                raise genai_errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}})
            return _DummyResponse("پاسخ")

        w2.client.models.generate_content = fake_gen  # type: ignore[method-assign]
        with patch("wiki_pipeline.writer.time.sleep", return_value=None), redirect_stdout(io.StringIO()):
            out = w2._call_model("hello")
        self.assertEqual(out, "پاسخ")
        self.assertEqual(calls, ["gemini-4-helium", "gemini-4-helium", "gemini-helium"])

    def test_state_db_stores_relative_paths_and_protects_existing_fa(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            db_path = root / "dev_pipeline_state.db"
            out_file = root / "wiki_pipeline_outputs" / "sample.wikitext"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text('<div lang="fa" dir="rtl" class="mw-content-rtl">متن</div>', encoding="utf-8")

            store = PipelineStateStore(db_path)
            store.enqueue_page("SampleDoc", priority=100, status="existing_complete")
            store.mark_status(
                en_title="OtherDoc",
                fa_title="OtherDoc/fa",
                status="pending",
                output_path=out_file,
                project_root=root,
            )
            row = store.get_page("OtherDoc")
            assert row is not None
            self.assertEqual(row["output_path"], "wiki_pipeline_outputs/sample.wikitext")
            self.assertNotIn(":\\", str(row["output_path"]))

            pub = WikiPublisher(state_store=store, project_root=root)
            with self.assertRaises(PermissionError):
                pub.publish_page(
                    en_title="SampleDoc",
                    fa_title="SampleDoc/fa",
                    wikitext="text",
                    qa_report=QAReport(passed=True),
                    dry_run=False,
                )

    def test_workflow_hardening_and_link_mapper(self) -> None:
        yml = (PROJECT_ROOT / ".github" / "workflows" / "dev_sync.yml").read_text(encoding="utf-8")
        active = [l for l in yml.splitlines() if l.strip() and not l.strip().startswith("#")]
        joined = "\n".join(active)
        self.assertIn("workflow_dispatch:", joined)
        self.assertIn("contents: write", joined)
        self.assertNotIn("pull_request", joined)
        self.assertNotIn("schedule:", joined)
        # Ensure zero ${{ expressions inside any run: block
        in_run = False
        for line in yml.splitlines():
            if line.strip().startswith("run:"):
                in_run = True
                continue
            if in_run:
                if line and not line.startswith(" " * 10):
                    in_run = False
                else:
                    self.assertNotIn("${{", line, f"Unsafe expression interpolation in run step: {line}")

        mapped = map_internal_links(
            "See [[Lua templating/Basics|basics]] and [[MediaWiki:Common.css]] and [[UntranslatedPage|page]].",
            {"Lua templating/Basics": "Lua templating/Basics/fa"},
        )
        self.assertIn("[[Lua templating/Basics/fa|basics]]", mapped.wikitext)
        self.assertIn("[[MediaWiki:Common.css]]", mapped.wikitext)
        self.assertIn("[[UntranslatedPage|page]]", mapped.wikitext)
        self.assertFalse(find_glued_token_lines("== __CODE_001__ ==\nText"))
        self.assertIn("{{Languages}}", prepare_standalone_wikitext("Test"))


if __name__ == "__main__":
    unittest.main()
