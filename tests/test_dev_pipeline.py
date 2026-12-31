"""Comprehensive offline unit tests for Roudbrine/fa-dev-wiki-bot."""

from __future__ import annotations

import io
import sqlite3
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
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_TIMEOUT_MS,
    DEFAULT_SOURCE_API,
    DEFAULT_TARGET_API,
    MIN_GEMINI_TIMEOUT_MS,
    PROJECT_ROOT,
    SERIES_4_FALLBACK_MODELS,
    PipelineConfig,
    assert_safe_target_api,
    validate_gemini_4_plus_model,
)
from wiki_pipeline.discovery import should_exclude_title, sync_discovery_queue
from wiki_pipeline.fetcher import (
    FetchedPage,
    prepare_standalone_wikitext,
    unwrap_transclusion_defaults,
)
from wiki_pipeline.link_mapper import map_internal_links
from wiki_pipeline.mw_client import MediaWikiClient, MediaWikiError
from wiki_pipeline.publisher import PipelineStateStore, WikiPublisher
from wiki_pipeline.qa_gate import QAReport, run_qa_gate
from wiki_pipeline.ref_manager import lock_references, restore_references
from wiki_pipeline.template_mapper import map_templates
from wiki_pipeline.title_resolver import (
    PROTECT_EXPIRY,
    PROTECT_LEVELS,
    PROTECT_REASON,
    TitleCollisionError,
    TitleValidationError,
    build_redirect_wikitext,
    normalize_persian_title,
    resolve_persian_title,
    validate_persian_title,
)
from wiki_pipeline.writer import (
    GeminiSectionWriter,
    format_short_api_error,
    split_into_sections,
)


class _DummyResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.candidates = []


class TargetSafetyGuardTests(unittest.TestCase):
    """Ensure accidental login/edit/protect calls against dev.fandom.com/api.php are impossible."""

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

    def test_blocks_direct_and_mutated_client_protect_and_publisher_targets(self) -> None:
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
            client.edit_page("Installation", "text", "sum", "tok")
        with self.assertRaises(RuntimeError):
            client.protect_page("Installation", "tok")

        with tempfile.TemporaryDirectory() as tmpdir:
            store = PipelineStateStore(Path(tmpdir) / "state.db")
            with self.assertRaises(RuntimeError):
                WikiPublisher(api_url="https://dev.fandom.com/api.php", state_store=store, project_root=Path(tmpdir))

            pub = WikiPublisher(api_url=DEFAULT_TARGET_API, state_store=store, project_root=Path(tmpdir))
            pub.api_url = "https://dev.fandom.com/api.php"
            with self.assertRaises(RuntimeError):
                pub.publish_page(
                    en_title="AjaxBatchDelete",
                    fa_title="ابزار حذف گروهی ایجکس",
                    wikitext="متن",
                    qa_report=QAReport(passed=True),
                    dry_run=True,
                )


class PersianTitleAndRedirectTests(unittest.TestCase):
    """Test canonical Persian title validation, DB collision prevention, redirect, and protect."""

    def test_title_validation_and_normalization(self) -> None:
        self.assertEqual(normalize_persian_title(" «ماشين كد» "), "ماشین کد")
        self.assertEqual(validate_persian_title("نصب"), "نصب")

        bad_titles = (
            "",
            " نصب",
            "نصب ",
            "عنوان #بخش",
            "عنوان <تگ>",
            "عنوان [لینک]",
            "عنوان | لوله",
            "عنوان {الگو}",
            "Installation",
            "File:نصب",
            "رده:ابزارها",
            "صفحه/../تست",
            "عنوان%20تست",
        )
        for bad in bad_titles:
            with self.assertRaises(TitleValidationError, msg=f"Should reject invalid title: {bad!r}"):
                validate_persian_title(bad, en_title="Test")

    def test_collision_detection_and_gemini_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PipelineStateStore(Path(tmpdir) / "state.db")
            store.enqueue_page("Global Lua Modules", fa_title="ماژول‌های سراسری لوآ", status="published")

            with self.assertRaises(TitleCollisionError):
                validate_persian_title("ماژول‌های سراسری لوآ")
                if store.find_fa_title_collision("ماژول‌های سراسری لوآ", exclude_en_title="OtherPage"):
                    raise TitleCollisionError("collided")

            writer = GeminiSectionWriter(api_key="dummy-key", delay_seconds=0.0)
            replies = iter(["ماژول‌های سراسری لوآ", "ماژول‌های کمکی لوآ"])
            writer._call_model = lambda prompt, system_instruction="": next(replies)  # type: ignore[method-assign]

            res = resolve_persian_title("Lua Helpers", writer=writer, state_store=store)
            self.assertEqual(res.fa_title, "ماژول‌های کمکی لوآ")
            self.assertEqual(res.redirect_wikitext, "#تغییرمسیر [[ماژول‌های کمکی لوآ]]")

    def test_three_step_publish_redirect_and_protect_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            store = PipelineStateStore(root / "state.db")
            store.enqueue_page("Installation", status="pending")

            pub = WikiPublisher(
                api_url=DEFAULT_TARGET_API,
                edit_delay_sec=1.0,
                state_store=store,
                bot_user="Bot",
                bot_password="Pass",
                project_root=root,
            )

            recorded_calls: list[dict[str, object]] = []

            class FakeClient:
                api_url = DEFAULT_TARGET_API

                def refresh_csrf_token(self) -> str:
                    return "csrf+\\"

                def request(self, params: dict[str, object], method: str = "POST") -> dict[str, object]:
                    return {"query": {"pages": [{"missing": True, "title": params["titles"]}]}}

                def edit_page(self, title: str, text: str, summary: str, token: str, bot: bool = True) -> dict[str, object]:
                    recorded_calls.append({"action": "edit", "title": title, "text": text, "summary": summary, "token": token})
                    rev = 500 if title == "نصب" else 501
                    return {"edit": {"result": "Success", "newrevid": rev}}

                def protect_page(self, title: str, token: str, protections: str, expiry: str, reason: str) -> dict[str, object]:
                    recorded_calls.append(
                        {"action": "protect", "title": title, "protections": protections, "expiry": expiry, "reason": reason, "token": token}
                    )
                    return {"protect": {"title": title}}

            pub._client = FakeClient()  # type: ignore[assignment]
            pub._csrf_token = "csrf+\\"

            with patch("wiki_pipeline.publisher.time.sleep", return_value=None):
                res = pub.publish_page(
                    en_title="Installation",
                    fa_title="نصب",
                    wikitext="متن صفحه نصب\n\n[[en:Installation]]",
                    qa_report=QAReport(passed=True),
                    en_revid=216538,
                    dry_run=False,
                )

            assert res is not None
            self.assertEqual(res.published_revid, 500)
            self.assertTrue(res.redirect_created)
            self.assertTrue(res.redirect_protected)
            self.assertIsNone(res.redirect_error)

            self.assertEqual(len(recorded_calls), 3)
            self.assertEqual(recorded_calls[0]["action"], "edit")
            self.assertEqual(recorded_calls[0]["title"], "نصب")

            self.assertEqual(recorded_calls[1]["action"], "edit")
            self.assertEqual(recorded_calls[1]["title"], "Installation")
            self.assertEqual(recorded_calls[1]["text"], build_redirect_wikitext("نصب"))
            self.assertEqual(recorded_calls[1]["text"], "#تغییرمسیر [[نصب]]")

            self.assertEqual(recorded_calls[2]["action"], "protect")
            self.assertEqual(recorded_calls[2]["title"], "Installation")
            self.assertEqual(recorded_calls[2]["protections"], PROTECT_LEVELS)
            self.assertEqual(recorded_calls[2]["expiry"], PROTECT_EXPIRY)
            self.assertEqual(recorded_calls[2]["reason"], PROTECT_REASON)

            row = store.get_page("Installation")
            assert row is not None
            self.assertEqual(row["status"], "published")
            self.assertEqual(row["fa_title"], "نصب")
            self.assertEqual(row["redirect_created"], 1)
            self.assertEqual(row["redirect_protected"], 1)
            self.assertIsNone(row["redirect_error"])

    def test_graceful_handling_when_protect_returns_permissiondenied(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            store = PipelineStateStore(root / "state.db")
            pub = WikiPublisher(
                api_url=DEFAULT_TARGET_API,
                edit_delay_sec=1.0,
                state_store=store,
                bot_user="Bot",
                bot_password="Pass",
                project_root=root,
            )

            class FakeClientNoProtect:
                api_url = DEFAULT_TARGET_API

                def refresh_csrf_token(self) -> str:
                    return "csrf+\\"

                def request(self, params: dict[str, object], method: str = "POST") -> dict[str, object]:
                    return {"query": {"pages": [{"missing": True, "title": params["titles"]}]}}

                def edit_page(self, title: str, text: str, summary: str, token: str, bot: bool = True) -> dict[str, object]:
                    return {"edit": {"result": "Success", "newrevid": 600}}

                def protect_page(self, title: str, token: str, protections: str, expiry: str, reason: str) -> dict[str, object]:
                    raise MediaWikiError("permissiondenied", "You don't have permission to protect pages.")

            pub._client = FakeClientNoProtect()  # type: ignore[assignment]
            pub._csrf_token = "csrf+\\"

            buf = io.StringIO()
            with patch("wiki_pipeline.publisher.time.sleep", return_value=None), redirect_stdout(buf):
                res = pub.publish_page(
                    en_title="Global Lua Modules",
                    fa_title="ماژول‌های سراسری لوآ",
                    wikitext="متن",
                    qa_report=QAReport(passed=True),
                    en_revid=1234,
                    dry_run=False,
                )

            assert res is not None
            self.assertEqual(res.published_revid, 600)
            self.assertTrue(res.redirect_created)
            self.assertFalse(res.redirect_protected)
            self.assertIsNotNone(res.redirect_error)
            self.assertIn("Special:BotPasswords", res.redirect_error or "")

            row = store.get_page("Global Lua Modules")
            assert row is not None
            self.assertEqual(row["status"], "published")
            self.assertEqual(row["redirect_created"], 1)
            self.assertEqual(row["redirect_protected"], 0)
            self.assertIn("Special:BotPasswords", str(row["redirect_error"]))

    def test_sqlite_schema_migration_preserves_existing_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                CREATE TABLE pages (
                    en_title TEXT PRIMARY KEY,
                    fa_title TEXT NOT NULL,
                    doc_mode TEXT,
                    priority INTEGER NOT NULL DEFAULT 2000,
                    status TEXT NOT NULL,
                    en_revid INTEGER,
                    lang_count INTEGER NOT NULL DEFAULT 0,
                    qa_report_json TEXT,
                    output_path TEXT,
                    published_revid INTEGER,
                    error_message TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT INTO pages (en_title, fa_title, status, updated_at) VALUES (?, ?, ?, ?)",
                ("Repository", "مخزن کد منبع", "existing_complete", "2026-12-31T00:00:00Z"),
            )
            conn.commit()
            conn.close()

            store = PipelineStateStore(db_path)
            row = store.get_page("Repository")
            assert row is not None
            self.assertEqual(row["fa_title"], "مخزن کد منبع")
            self.assertEqual(row["status"], "existing_complete")
            self.assertEqual(row["redirect_created"], 0)
            self.assertEqual(row["redirect_protected"], 0)
            self.assertIsNone(row["redirect_error"])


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
        res = writer.write_article(fetched, fa_title="دکمه پاک‌سازی", verbose=False)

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

        self.assertEqual(DEFAULT_GEMINI_MODEL, "gemini-4-helium")
        self.assertEqual(SERIES_4_FALLBACK_MODELS, ("gemini-4-helium", "gemini-4-hydrogen"))
        self.assertNotIn("gemini-helium", SERIES_4_FALLBACK_MODELS)
        self.assertGreaterEqual(DEFAULT_GEMINI_TIMEOUT_MS, 180_000)
        self.assertEqual(MIN_GEMINI_TIMEOUT_MS, 180_000)

        for bad in (
            "",
            "gemini-helium",
            "gemini-2.5-flash",
            "gemini-3-pro",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-4-flash",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject model: {bad!r}"):
                validate_gemini_4_plus_model(bad)
            with self.assertRaises(ValueError):
                PipelineConfig(model=bad)
            with self.assertRaises(ValueError):
                GeminiSectionWriter(api_key="dummy-key", model=bad)

        with self.assertRaises(ValueError):
            GeminiSectionWriter(
                api_key="dummy-key",
                model="gemini-4-helium",
                fallback_models=("gemini-4-helium", "gemini-3.5-flash-lite"),
            )

        for good in ("gemini-4-helium", "gemini-4-hydrogen", "models/gemini-4-helium", "gemini-5-pro"):
            self.assertTrue(validate_gemini_4_plus_model(good).startswith("gemini-"))

        w2 = GeminiSectionWriter(
            api_key="dummy-key",
            model="gemini-4-helium",
            delay_seconds=0.0,
            max_retries=5,
            request_timeout_ms=60_000,
            fallback_models=("gemini-4-helium", "gemini-4-hydrogen"),
        )
        self.assertGreaterEqual(w2.request_timeout_ms, 180_000)
        calls: list[str] = []
        sleeps: list[float] = []

        def fake_gen(*, model: str, contents: str, config: object) -> _DummyResponse:
            calls.append(model)
            if model == "gemini-4-helium":
                raise genai_errors.ServerError(504, {"error": {"code": 504, "status": "DEADLINE_EXCEEDED", "message": "timeout"}})
            return _DummyResponse("پاسخ")

        w2.client.models.generate_content = fake_gen  # type: ignore[method-assign]
        with (
            patch("wiki_pipeline.writer.time.sleep", side_effect=lambda s: sleeps.append(s)),
            redirect_stdout(io.StringIO()),
        ):
            out = w2._call_model("hello")
        self.assertEqual(out, "پاسخ")
        self.assertEqual(calls, ["gemini-4-helium"] * 4 + ["gemini-4-hydrogen"])
        self.assertEqual(len(sleeps), 3)
        self.assertGreaterEqual(sleeps[0], 15.0)
        self.assertGreaterEqual(sleeps[1], 35.0)
        self.assertGreaterEqual(sleeps[2], 60.0)

        # Verify exhausted 429 models are skipped and stop cleanly when both exhaust
        w3 = GeminiSectionWriter(
            api_key="dummy-key",
            model="gemini-4-helium",
            delay_seconds=0.0,
            max_retries=5,
            fallback_models=("gemini-4-helium", "gemini-4-hydrogen"),
        )
        q_calls: list[str] = []

        def quota_gen(*, model: str, contents: str, config: object) -> _DummyResponse:
            q_calls.append(model)
            if model == "gemini-4-helium":
                raise genai_errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "perday quota"}})
            return _DummyResponse("متن")

        w3.client.models.generate_content = quota_gen  # type: ignore[method-assign]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(w3._call_model("q1"), "متن")
            self.assertEqual(w3._call_model("q2"), "متن")
        self.assertEqual(q_calls, ["gemini-4-helium", "gemini-4-hydrogen", "gemini-4-hydrogen"])

        def quota_all(*, model: str, contents: str, config: object) -> _DummyResponse:
            q_calls.append(model)
            raise genai_errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "exceeded your current quota"}})

        w3.client.models.generate_content = quota_all  # type: ignore[method-assign]
        with self.assertRaises(genai_errors.ClientError), redirect_stdout(io.StringIO()):
            w3._call_model("q3")
        before = len(q_calls)
        with self.assertRaises(genai_errors.ClientError):
            w3._call_model("q4")
        self.assertEqual(len(q_calls), before)

        # Smart chunking test: small stays 1 request, heavy splits cleanly <= ~5000 chars
        small_doc = "Intro prose.\n\n== Usage ==\nShort usage guide.\n\n== Examples ==\nSimple call."
        self.assertEqual(len([p for p in w3.plan_section_requests(small_doc) if p[0] == "llm"]), 1)

        para = "Technical Fandom Dev Wiki documentation paragraph covering Lua module configuration.\n\n"
        huge_doc = "== Configuration ==\n" + (para * 95)
        parts = split_into_sections(huge_doc)
        self.assertGreaterEqual(len(parts), 2)
        for p in parts:
            self.assertLessEqual(len(p), 5300)
        self.assertGreaterEqual(len([p for p in w3.plan_section_requests(huge_doc) if p[0] == "llm"]), 2)

    def test_state_db_discovery_and_relative_paths(self) -> None:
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

            store.mark_status(
                en_title="AjaxBatchDelete",
                fa_title="ابزار حذف گروهی ایجکس",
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
        self.assertIn("schedule:", joined)
        self.assertIn("'45 10 * * *'", joined)
        self.assertIn("'0 7 * * *'", joined)
        self.assertIn("contents: write", joined)
        self.assertIn("https://dev.fandom.com/fa/api.php", joined)
        self.assertIn("gemini-4-helium", joined)
        self.assertNotIn("gemini-3", joined.lower())
        self.assertNotIn("flash", joined.lower())
        self.assertNotIn("gemini-helium", joined)
        self.assertNotIn("pull_request", joined)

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
            {"Repository": "مخزن کد منبع", "AjaxBatchDelete": "ابزار حذف گروهی ایجکس"},
        )
        self.assertIn("[[مخزن کد منبع|repo]]", mapped.wikitext)
        self.assertIn("[[ابزار حذف گروهی ایجکس|tool]]", mapped.wikitext)
        self.assertIn("[[MediaWiki:Common.css]]", mapped.wikitext)
        self.assertFalse(find_glued_token_lines("== __CODE_001__ ==\nText"))


if __name__ == "__main__":
    unittest.main()
