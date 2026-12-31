"""SQLite state store and safe, gentle MediaWiki publisher strictly locked to dev.fandom.com/fa."""

from __future__ import annotations

import contextlib
import os
import sqlite3
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_EDIT_DELAY_SEC,
    DEFAULT_STATE_DB_PATH,
    DEFAULT_TARGET_API,
    PROJECT_ROOT,
    assert_safe_target_api,
    to_relative_project_path,
)
from .mw_client import MediaWikiClient
from .qa_gate import QAReport

VALID_STATUSES = ("pending", "qa_failed", "published", "existing_complete")


class PipelineStateStore:
    """SQLite state store in dev_pipeline_state.db (strictly relative output paths)."""

    def __init__(self, db_path: Path = DEFAULT_STATE_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pages (
                    en_title TEXT PRIMARY KEY,
                    fa_title TEXT NOT NULL,
                    doc_mode TEXT,
                    priority INTEGER NOT NULL DEFAULT 2000,
                    status TEXT NOT NULL CHECK(status IN ('pending', 'qa_failed', 'published', 'existing_complete')),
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
            conn.commit()

    def enqueue_page(
        self,
        en_title: str,
        fa_title: str | None = None,
        priority: int | None = None,
        status: str = "pending",
        lang_count: int = 0,
    ) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'; expected one of {VALID_STATUSES}")
        target_fa = (fa_title or en_title).strip()
        prio = 2000 if priority is None else int(priority)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pages (en_title, fa_title, doc_mode, priority, status, lang_count, updated_at)
                VALUES (?, ?, 'standalone', ?, ?, ?, ?)
                ON CONFLICT(en_title) DO UPDATE SET
                    fa_title = excluded.fa_title,
                    doc_mode = 'standalone',
                    priority = CASE
                        WHEN ? IS NOT NULL THEN excluded.priority
                        ELSE pages.priority
                    END,
                    status = CASE
                        WHEN excluded.status = 'existing_complete' THEN 'existing_complete'
                        WHEN pages.status = 'existing_complete' THEN 'existing_complete'
                        WHEN pages.status = 'published' THEN 'published'
                        ELSE excluded.status
                    END,
                    lang_count = MAX(pages.lang_count, excluded.lang_count),
                    updated_at = excluded.updated_at
                """,
                (en_title, target_fa, prio, status, int(lang_count), now, priority),
            )
            conn.commit()

    def get_page(self, en_title: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pages WHERE en_title = ?", (en_title,)).fetchone()
            return dict(row) if row else None

    def list_by_status(self, status: str) -> list[dict[str, Any]]:
        if status not in VALID_STATUSES:
            raise ValueError(f"Unsupported status: {status}")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pages WHERE status = ? ORDER BY priority ASC, lang_count DESC, rowid ASC",
                (status,),
            ).fetchall()
            return [dict(r) for r in rows]

    def count_by_status(self) -> dict[str, int]:
        counts = {s: 0 for s in VALID_STATUSES}
        with self._connect() as conn:
            for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM pages GROUP BY status").fetchall():
                counts[str(r["status"])] = int(r["cnt"])
        return counts

    def get_translated_target_map(self) -> dict[str, str]:
        """Return en_title -> fa_title for already translated pages on dev.fandom.com/fa."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT en_title, fa_title FROM pages WHERE status IN ('published', 'existing_complete')"
            ).fetchall()
        return {str(r["en_title"]): str(r["fa_title"]) for r in rows}

    def mark_status(
        self,
        en_title: str,
        fa_title: str,
        status: str,
        doc_mode: str | None = "standalone",
        en_revid: int | None = None,
        qa_report: QAReport | None = None,
        output_path: Path | None = None,
        published_revid: int | None = None,
        error_message: str | None = None,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'; expected one of {VALID_STATUSES}")
        now = datetime.now(timezone.utc).isoformat()
        rel_out = to_relative_project_path(output_path, project_root=project_root)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pages (
                    en_title, fa_title, doc_mode, status, en_revid, qa_report_json,
                    output_path, published_revid, error_message, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(en_title) DO UPDATE SET
                    fa_title = excluded.fa_title,
                    doc_mode = COALESCE(excluded.doc_mode, pages.doc_mode),
                    status = excluded.status,
                    en_revid = COALESCE(excluded.en_revid, pages.en_revid),
                    qa_report_json = excluded.qa_report_json,
                    output_path = COALESCE(excluded.output_path, pages.output_path),
                    published_revid = COALESCE(excluded.published_revid, pages.published_revid),
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (
                    en_title,
                    fa_title,
                    doc_mode,
                    status,
                    en_revid,
                    qa_report.to_json() if qa_report else None,
                    rel_out,
                    published_revid,
                    error_message,
                    now,
                ),
            )
            conn.commit()


class WikiPublisher:
    """Publishes QA-verified standalone Persian pages exclusively to dev.fandom.com/fa."""

    def __init__(
        self,
        api_url: str = DEFAULT_TARGET_API,
        edit_delay_sec: float = DEFAULT_EDIT_DELAY_SEC,
        state_store: PipelineStateStore | None = None,
        bot_user: str = "",
        bot_password: str = "",
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.api_url = assert_safe_target_api(api_url)
        self.edit_delay_sec = max(1.0, float(edit_delay_sec))
        self.state_store = state_store or PipelineStateStore()
        self.bot_user = bot_user
        self.bot_password = bot_password
        self.project_root = project_root
        self._client: MediaWikiClient | None = None
        self._csrf_token: str | None = None
        self._last_edit_ts = 0.0

    def _ensure_client(self) -> tuple[MediaWikiClient, str]:
        self.api_url = assert_safe_target_api(self.api_url)
        if self._client is None:
            username = (
                self.bot_user
                or os.getenv("FANDOM_BOT_USER", "").strip()
                or os.getenv("FANDOM_USERNAME", "").strip()
                or os.getenv("WIKI_BOT_USERNAME", "").strip()
            )
            password = (
                self.bot_password
                or os.getenv("FANDOM_BOT_PASSWORD", "").strip()
                or os.getenv("FANDOM_PASSWORD", "").strip()
                or os.getenv("WIKI_BOT_PASSWORD", "").strip()
            )
            if not (username and password):
                raise RuntimeError(
                    "Fandom bot credentials missing. Set FANDOM_BOT_USER and FANDOM_BOT_PASSWORD environment variables."
                )
            client = MediaWikiClient(api_url=self.api_url, timeout=60, retries=6)
            client.login(username, password)
            self._csrf_token = client.refresh_csrf_token()
            self._client = client
        if not self._csrf_token:
            self._csrf_token = self._client.refresh_csrf_token()
        return self._client, self._csrf_token

    def _respect_edit_delay(self) -> None:
        if self._last_edit_ts > 0:
            rem = self.edit_delay_sec - (time.monotonic() - self._last_edit_ts)
            if rem > 0:
                time.sleep(rem)

    def _page_exists_live(self, client: MediaWikiClient, title: str) -> bool:
        resp = client.request(
            {
                "action": "query",
                "titles": title,
                "prop": "info",
                "format": "json",
                "formatversion": "2",
            },
            method="GET",
        )
        pg = (resp.get("query", {}).get("pages") or [{}])[0]
        return not bool(pg.get("missing"))

    def publish_page(
        self,
        en_title: str,
        fa_title: str,
        wikitext: str,
        qa_report: QAReport,
        en_revid: int = 0,
        doc_mode: str = "standalone",
        dry_run: bool = False,
        output_path: Path | None = None,
        force: bool = False,
    ) -> int | None:
        """Enforce hard target safety guard, eligibility, QA gate, and publish cleanly."""
        self.api_url = assert_safe_target_api(self.api_url)

        from .discovery import should_exclude_title

        excluded, reason = should_exclude_title(en_title)
        if excluded:
            raise ValueError(f"Refusing excluded title '{en_title}': {reason}")

        existing_row = self.state_store.get_page(en_title)
        if not dry_run and not force and existing_row and existing_row.get("status") == "existing_complete":
            raise PermissionError(f"Refusing to overwrite existing manual page '{fa_title}' on dev.fandom.com/fa.")

        if not qa_report.passed:
            err = "; ".join(qa_report.failures)
            self.state_store.mark_status(
                en_title=en_title,
                fa_title=fa_title,
                doc_mode=doc_mode,
                en_revid=en_revid,
                status="qa_failed",
                qa_report=qa_report,
                output_path=output_path,
                error_message=err,
                project_root=self.project_root,
            )
            raise ValueError(f"QA Gate blocked upload for '{en_title}' -> '{fa_title}': {err}")

        if dry_run:
            target_status = (
                "existing_complete"
                if existing_row and existing_row.get("status") == "existing_complete"
                else "pending"
            )
            self.state_store.mark_status(
                en_title=en_title,
                fa_title=fa_title,
                doc_mode=doc_mode,
                en_revid=en_revid,
                status=target_status,
                qa_report=qa_report,
                output_path=output_path,
                error_message=None,
                project_root=self.project_root,
            )
            return None

        client, token = self._ensure_client()
        if not force and self._page_exists_live(client, fa_title) and (
            not existing_row or existing_row.get("status") != "published"
        ):
            self.state_store.mark_status(
                en_title=en_title,
                fa_title=fa_title,
                doc_mode=doc_mode,
                en_revid=en_revid,
                status="existing_complete",
                output_path=output_path,
                error_message=None,
                project_root=self.project_root,
            )
            raise PermissionError(f"Live page '{fa_title}' already exists on dev.fandom.com/fa; marked existing_complete.")

        self._respect_edit_delay()
        edit_summary = (
            f"Persian translation synchronized from English revision {en_revid}"
            if en_revid > 0
            else "Persian translation synchronized from English documentation"
        )
        resp = client.request(
            {
                "action": "edit",
                "title": fa_title,
                "text": wikitext,
                "summary": edit_summary,
                "bot": "1",
                "token": token,
                "format": "json",
            }
        )
        self._last_edit_ts = time.monotonic()
        new_revid = int(resp.get("edit", {}).get("newrevid", 0) or 0)

        self.state_store.mark_status(
            en_title=en_title,
            fa_title=fa_title,
            doc_mode=doc_mode,
            en_revid=en_revid,
            status="published",
            qa_report=qa_report,
            output_path=output_path,
            published_revid=new_revid,
            error_message=None,
            project_root=self.project_root,
        )
        return new_revid
