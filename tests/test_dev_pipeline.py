"""Comprehensive offline unit tests for Roudbrine/fa-dev-wiki-bot (standalone EN -> /fa wiki)."""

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
from wiki_pipeline.config import (
    DEFAULT_SOURCE_API,
    DEFAULT_TARGET_API,
    PROJECT_ROOT,
    SERIES_4_FALLBACK_MODELS,
    PipelineConfig,
    assert_safe_target_api,
)
from wiki_pipeline.discovery import should_exclude_title, sync_discovery_queue
from wiki_pipeline.fetcher import (
    FetchedPage,
    prepare_standalone_wikitext,
    unwrap_transclusion_defaults,
)
from wiki_pipeline.link_mapper import map_internal_links
from wiki_pipeline.mw_client import MediaWikiClient
from wiki_pipeline.publisher import PipelineStateStore, WikiPublisher
from wiki_pipeline.qa_gate import QAReport, run_qa_gate
from wiki_pipeline.ref_manager import lock_references, restore_references
from wiki_pipeline.template_mapper import map_templates
from wiki_pipeline.writer import (
    GeminiSectionWriter,
    format_short_api_error,
)


class _DummyResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.candidates = []


class TargetSafetyGuardTests(unittest.TestCase):
    """Ensure accidental login/edits against English dev.fandom.com/api.php are strictly impossible."""

    def test_accepts_only_verified_persian_target_api(self) -> None:
        self.assertEqual(assert_safe_target_api(DEFAULT_TARGET_API), "https://dev.fandom.com/fa/api.php")
        self.assertEqual(
            assert_safe_target_api("https://dev.fandom.com/fa/api.php/"),
            "https://dev.fandom.com/fa/api.php",
        )

    def test_blocks_english_dev_wiki_and_other_endpoints(self) -> None:
        bad_urls = (
            DEFAULT_SOURCE_API,
            "https://dev.fandom.com/api.php",
            "http://dev.fandom.com/fa/api.php",
            "https://community.fandom.com/fa/api.php",
            "https://dev.fandom.com/es/api.php",
            "",
        )
        for url in bad_urls:
            with self.assertRaises(RuntimeError, msg=f"Should block target URL: {url}"):
                assert_safe_target_api(url)

    def test_blocks_direct_and_mutated_client_and_publisher_targets(self) -> None:
        with self.assertRaises(RuntimeError):
            PipelineConfig(target_api="https://dev.fandom.com/api.php")

        with patch.dict("os.environ", {"DEV_TARGET_API": "https://dev.fandom.com/api.php"}):
            with self.assertRaises(RuntimeError):
                PipelineConfig.load()

        with self.assertRaises(RuntimeError):
            MediaWikiClient(api_url="https://dev.fandom.com/api.php")

        client = MediaWikiClient(api_url=DEFAULT_TARGET_API)
        client.api_url = "https://dev.fandom.com/api.php"
        with self.assertRaises(RuntimeError):
            client.login("bot", "secret")
        with self.assertRaises(RuntimeError):
            client.request({"action": "edit"})

        with tempfile.TemporaryDirectory() as tmpdir:
            store = PipelineStateStore(Path(tmpdir) / "state.db")
            with self.assertRaises(RuntimeError):
                WikiPublisher(api_url="https://dev.fandom.com/api.php", state_store=store, project_root=Path(tmpdir))

            pub = WikiPublisher(api_url=DEFAULT_TARGET_API, state_store=store, project_root=Path(tmpdir))
            pub.api_url = "https://dev.fandom.com/api.php"
            with self.assertRaises(RuntimeError):
                pub.publish_page(
                    en_title="AjaxBatchDelete",
                    fa_title="AjaxBatchDelete",
                    wikitext="متن",
                    qa_report=QAReport(passed=True),
                    dry_run=True,
                )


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
    """Verify code locking and standalone conversion of English transclusion templates."""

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

        self.assertNotIn("window.batchDeleteDelay = 100", clock.masked_text)
        self.assertNotIn("MediaWiki:ImportJS", clock.masked_text)
        self.assertNotIn("https://github.com", clock.masked_text)

        restored, miss_c, unk_c = restore_protected_constructs(clock.masked_text, clock)
        self.assertEqual((miss_c, unk_c), ([], []))
        restored, miss_r, unk_r = restore_references(restored, rlock.ref_map)
        self.assertEqual((miss_r, unk_r), ([], []))
        self.assertEqual(restored.strip(), src.strip())

    def test_unwrap_transclusion_defaults_and_standalone_cleanup(self) -> None:
        raw = (
            "<noinclude>{{LangSelect}}</noinclude><includeonly>{{Languages}}\n"
            "{{Infobox JavaScript\n| Description = {{{description|Simple {{t|tool}} description.}}}\n}}\n"
            "{{{intro|Intro mentioning [[MediaWiki:Common.css]] and <code>{{{<nowiki/>title}}}</code>.}}}\n"
            "== {{i18n|getMsg|Documentation|installation}} ==\n"
            "Install it now.\n"
            "</includeonly>\n"
            "{{Untranslated}}\n"
        )
        unwrapped = unwrap_transclusion_defaults(raw)
        self.assertIn("Simple {{t|tool}} description.", unwrapped)
        self.assertIn("<code>{{{<nowiki/>title}}}</code>", unwrapped)
        self.assertNotIn("{{{description|", unwrapped)

        standalone = prepare_standalone_wikitext(raw)
        self.assertNotIn("LangSelect", standalone)
        self.assertNotIn("Languages", standalone)
        self.assertNotIn("Untranslated", standalone)
        self.assertNotIn("<includeonly>", standalone)
        self.assertIn("== Installation ==", standalone)


class QAGateAndWriterTests(unittest.TestCase):
    """Verify standalone writer, QA Gate without dir=rtl wrapper, sanitized error logs, and queue discovery."""

    def test_standalone_end_to_end_writer_and_qa_gate(self) -> None:
        raw_en = (
            "{{Infobox JavaScript\n"
            "| Description = Adds a purge button to the page menu.\n"
            "}}\n"
            "'''PurgeButton''' calls mw.loader.load and checks [[MediaWiki:Common.css]]<ref name=\"r1\">https://dev.fandom.com</ref>.\n\n"
            "== Usage ==\n"
            "Click the purge option in your menu and see [[Repository|the repo]].\n"
        )
        standalone_en = prepare_standalone_wikitext(raw_en)
        fetched = FetchedPage(
            requested_title="PurgeButton",
            canonical_title="PurgeButton",
            source_page_used="PurgeButton",
            source_api=DEFAULT_SOURCE_API,
            pageid=1,
            revid=999,
            timestamp="2026-12-31T00:00:00Z",
            raw_wikitext=raw_en,
            standalone_wikitext=standalone_en,
        )
        rlock = lock_references(standalone_en)
        clock = lock_protected_constructs(rlock.masked_text)
        tp_tok = next(iter(clock.tplparam_map.keys()))
        id_tok = next(iter(clock.ident_map.keys()))
        mw_tok = next(iter(clock.mwpage_map.keys()))
        ref_tok = next(iter(rlock.ref_map.keys()))

        fake_persian = (
            "{{Infobox JavaScript\n"
            f"| {tp_tok}= یک دکمه پاک‌سازی به فهرست صفحه اضافه می‌کند.\n"
            "}}\n"
            f"اسکریپت '''PurgeButton''' تابع {id_tok} را فراخوانی می‌کند و صفحه [[{mw_tok}]] را بررسی می‌نماید{ref_tok}.\n\n"
            "== کاربرد ==\n"
            "گزینه پاک‌سازی را در فهرست خود بزنید و صفحه [[Repository|مخزن کد]] را ببینید."
        )
        writer = GeminiSectionWriter(api_key="dummy-key", delay_seconds=0.0)
        writer.client.models.generate_content = lambda **kw: _DummyResponse(fake_persian)  # type: ignore[method-assign]
        res = writer.write_article(fetched, fa_title="PurgeButton", verbose=False)

        tpl_res = map_templates(res.persian_wikitext)
        restored_code, mc, uc = restore_protected_constructs(tpl_res.wikitext, res.merged_code_lock)
        self.assertEqual((mc, uc), ([], []))
        restored_all, mr, ur = restore_references(restored_code, res.merged_ref_lock.ref_map)
        self.assertEqual((mr, ur), ([], []))
        linked = map_internal_links(restored_all, {"Repository": "مخزن کد منبع"})

        final_fa, report = run_qa_gate(
            en_wikitext=res.en_combined_for_qa,
            fa_wikitext=linked.wikitext,
            expected_ref_map=res.merged_ref_lock.ref_map,
            expected_code_locks=res.merged_code_lock,
        )
        self.assertTrue(report.passed, f"Unexpected QA failures: {report.failures}")
        self.assertNotIn('dir="rtl"', final_fa)
        self.assertNotIn("{{:PurgeButton", final_fa)
        self.assertIn("mw.loader.load", final_fa)
        self.assertIn("MediaWiki:Common.css", final_fa)
        self.assertIn("[[مخزن کد منبع|مخزن کد]]", final_fa)
        self.assertIn("[[en:PurgeButton]]", final_fa)

    def test_qa_gate_allows_parvandeh_and_file_but_rejects_fayl_and_lang_shells(self) -> None:
        _, ok_rep = run_qa_gate(
            en_wikitext="[[File:Example.png]]\nEnough sample English prose here to verify gate check.",
            fa_wikitext="[[پرونده:Example.png]]\nاین متن آزمایشی کافی برای تست دروازه کیفیت است.",
            expected_ref_map={},
        )
        self.assertTrue(ok_rep.passed, f"Unexpected failure on پرونده: {ok_rep.failures}")

        _, bad_rep = run_qa_gate(
            en_wikitext="[[File:Example.png]]\nEnough sample English prose here to verify gate check.",
            fa_wikitext="{{Languages}}\n[[فایل:Example.png]]\nاین متن آزمایشی کافی برای تست دروازه کیفیت است.",
            expected_ref_map={},
        )
        self.assertFalse(bad_rep.passed)
        self.assertTrue(any("فایل" in f for f in bad_rep.failures))
        self.assertTrue(any("language shell" in f for f in bad_rep.failures))

        tpl_fixed = map_templates("{{Languages}}\n{{doc}}\n{{tl|For}}\n{{Message box|test}}\n[[فایل:A.png]]")
        self.assertNotIn("Languages", tpl_fixed.wikitext)
        self.assertIn("{{Documentation}}", tpl_fixed.wikitext)
        self.assertIn("{{t|For}}", tpl_fixed.wikitext)
        self.assertIn("{{MessageBox|test}}", tpl_fixed.wikitext)
        self.assertIn("[[پرونده:A.png]]", tpl_fixed.wikitext)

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

        self.assertEqual(SERIES_4_FALLBACK_MODELS, ("gemini-4-helium", "gemini-helium", "gemini-4-hydrogen"))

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

    def test_state_db_discovery_without_fa_suffix_and_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            db_path = root / "dev_pipeline_state.db"
            out_file = root / "wiki_pipeline_outputs" / "sample.wikitext"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text("متن نمونه", encoding="utf-8")

            store = PipelineStateStore(db_path)
            with (
                patch("wiki_pipeline.discovery.fetch_site_languages", return_value={"fa", "es"}),
                patch(
                    "wiki_pipeline.discovery.list_all_mainspace_pages",
                    return_value=[
                        "Fandom Developers Wiki",
                        "Repository",
                        "List of JavaScript enhancements",
                        "AjaxBatchDelete",
                        "AjaxBatchDelete/es",
                    ],
                ),
                patch(
                    "wiki_pipeline.discovery.fetch_existing_target_map",
                    return_value={
                        "fandom developers wiki": "ویکی توسعه‌دهندگان فن‌دام",
                        "repository": "مخزن کد منبع",
                        "list of javascript enhancements": "List of JavaScript enhancements",
                    },
                ),
            ):
                stats = sync_discovery_queue(store, source_api=DEFAULT_SOURCE_API, target_api=DEFAULT_TARGET_API)

            self.assertEqual(stats["existing_complete"], 3)
            self.assertEqual(stats["pending"], 1)
            self.assertEqual(store.get_page("Repository")["fa_title"], "مخزن کد منبع")  # type: ignore[index]
            self.assertEqual(store.get_page("AjaxBatchDelete")["fa_title"], "AjaxBatchDelete")  # type: ignore[index]
            self.assertEqual(store.get_page("AjaxBatchDelete")["status"], "pending")  # type: ignore[index]

            store.mark_status(
                en_title="AjaxBatchDelete",
                fa_title="AjaxBatchDelete",
                status="pending",
                output_path=out_file,
                project_root=root,
            )
            row = store.get_page("AjaxBatchDelete")
            assert row is not None
            self.assertEqual(row["output_path"], "wiki_pipeline_outputs/sample.wikitext")
            self.assertNotIn(":\\", str(row["output_path"]))

            pub = WikiPublisher(api_url=DEFAULT_TARGET_API, state_store=store, project_root=root)
            with self.assertRaises(PermissionError):
                pub.publish_page(
                    en_title="Repository",
                    fa_title="مخزن کد منبع",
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
        self.assertIn("https://dev.fandom.com/fa/api.php", joined)
        self.assertNotIn("pull_request", joined)
        self.assertNotIn("schedule:", joined)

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
            "See [[Repository|repo]] and [[AjaxBatchDelete|tool]] and [[MediaWiki:Common.css]].",
            {"Repository": "مخزن کد منبع", "AjaxBatchDelete": "AjaxBatchDelete"},
        )
        self.assertIn("[[مخزن کد منبع|repo]]", mapped.wikitext)
        self.assertIn("[[AjaxBatchDelete|tool]]", mapped.wikitext)
        self.assertIn("[[MediaWiki:Common.css]]", mapped.wikitext)
        self.assertFalse(find_glued_token_lines("== __CODE_001__ ==\nText"))


if __name__ == "__main__":
    unittest.main()
