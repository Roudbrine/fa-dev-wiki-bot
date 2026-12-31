"""SQLite state store and 3-step Persian-title + locked-redirect publisher on dev.fandom.com/fa."""

from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_EDIT_DELAY_SEC,
    DEFAULT_STATE_DB_PATH,
    DEFAULT_TARGET_API,
    PROJECT_ROOT,
    assert_safe_target_api,
    redact_secrets,
    to_relative_project_path,
)
from .mw_client import MediaWikiClient, MediaWikiError
from .qa_gate import QAReport
from .title_resolver import (
    PROTECT_EXPIRY,
    PROTECT_LEVELS,
    PROTECT_REASON,
    TitleCollisionError,
    build_redirect_wikitext,
    validate_persian_title,
)

VALID_STATUSES = ("pending", "qa_failed", "published", "existing_complete")
_PROTECT_PERMISSION_ERROR_CODES = {
    "permissiondenied",
    "badaccess-groups",
    "badaccess-group0",
    "protect-cantedit",
    "cantprotect",
    "readapidenied",
}


@dataclass(slots=True)
class PublishResult:
    """Detailed outcome of publishing the Persian page, English redirect, and protection."""

    en_title: str
    fa_title: str
    published_revid: int
    redirect_created: bool
    redirect_protected: bool
    redirect_error: str | None = None


class PipelineStateStore:
    """SQLite state store in dev_pipeline_state.db with schema migration and collision lookup."""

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
                    redirect_created INTEGER NOT NULL DEFAULT 0,
                    redirect_protected INTEGER NOT NULL DEFAULT 0,
                    redirect_error TEXT,
                    error_message TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(pages)").fetchall()
            }
            migrations: tuple[tuple[str, str], ...] = (
                ("fa_title", "TEXT NOT NULL DEFAULT ''"),
                ("redirect_created", "INTEGER NOT NULL DEFAULT 0"),
                ("redirect_protected", "INTEGER NOT NULL DEFAULT 0"),
                ("redirect_error", "TEXT"),
            )
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE pages ADD COLUMN {col_name} {col_def}")
            conn.commit()

    @staticmethod
    def _norm_title_key(title: str) -> str:
        return re.sub(r"\s+", " ", (title or "").replace("_", " ").strip()).lower()

    def find_fa_title_collision(self, fa_title: str, exclude_en_title: str | None = None) -> str | None:
        """Return colliding en_title if fa_title already belongs to a different entry in DB."""
        norm_target = self._norm_title_key(fa_title)
        if not norm_target:
            return None
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT en_title, fa_title, status FROM pages WHERE (? IS NULL OR en_title != ?)",
                (exclude_en_title, exclude_en_title),
            ).fetchall()
        for row in rows:
            other_en = str(row["en_title"])
            other_fa = str(row["fa_title"] or "")
            other_status = str(row["status"] or "")
            if other_fa and (other_status != "pending" or other_fa != other_en):
                if self._norm_title_key(other_fa) == norm_target:
                    return other_en
            if other_status in ("published", "existing_complete"):
                if self._norm_title_key(other_en) == norm_target:
                    return other_en
        return None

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
                    fa_title = CASE
                        WHEN pages.status = 'published' THEN pages.fa_title
                        WHEN excluded.status = 'existing_complete' THEN excluded.fa_title
                        WHEN pages.status = 'pending' AND pages.fa_title != pages.en_title THEN pages.fa_title
                        ELSE excluded.fa_title
                    END,
                    doc_mode = 'standalone',
                    priority = CASE
                        WHEN ? IS NOT NULL THEN excluded.priority
                        ELSE pages.priority
                    END,
                    status = CASE
                        WHEN pages.status = 'published' THEN 'published'
                        WHEN pages.status = 'existing_complete' THEN 'existing_complete'
                        WHEN excluded.status = 'existing_complete' THEN 'existing_complete'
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
        redirect_created: bool | int | None = None,
        redirect_protected: bool | int | None = None,
        redirect_error: str | None = None,
        reset_redirect_error: bool = False,
        error_message: str | None = None,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'; expected one of {VALID_STATUSES}")
        now = datetime.now(timezone.utc).isoformat()
        rel_out = to_relative_project_path(output_path, project_root=project_root)
        rc_val = None if redirect_created is None else int(bool(redirect_created))
        rp_val = None if redirect_protected is None else int(bool(redirect_protected))
        sanitized_redir_err = redact_secrets(redirect_error)[:240] if redirect_error is not None else None
        sanitized_err = redact_secrets(error_message)[:240] if error_message is not None else None

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pages (
                    en_title, fa_title, doc_mode, status, en_revid, qa_report_json,
                    output_path, published_revid, redirect_created, redirect_protected,
                    redirect_error, error_message, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, COALESCE(?, 0), COALESCE(?, 0), ?, ?, ?)
                ON CONFLICT(en_title) DO UPDATE SET
                    fa_title = excluded.fa_title,
                    doc_mode = COALESCE(excluded.doc_mode, pages.doc_mode),
                    status = excluded.status,
                    en_revid = COALESCE(excluded.en_revid, pages.en_revid),
                    qa_report_json = COALESCE(excluded.qa_report_json, pages.qa_report_json),
                    output_path = COALESCE(excluded.output_path, pages.output_path),
                    published_revid = COALESCE(excluded.published_revid, pages.published_revid),
                    redirect_created = COALESCE(?, pages.redirect_created),
                    redirect_protected = COALESCE(?, pages.redirect_protected),
                    redirect_error = CASE
                        WHEN ? = 1 THEN NULL
                        WHEN excluded.redirect_error IS NOT NULL THEN excluded.redirect_error
                        ELSE pages.redirect_error
                    END,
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
                    rc_val,
                    rp_val,
                    sanitized_redir_err,
                    sanitized_err,
                    now,
                    rc_val,
                    rp_val,
                    1 if reset_redirect_error else 0,
                ),
            )
            conn.commit()


class WikiPublisher:
    """Publishes Persian articles at <fa_title>, creates #تغییرمسیر at <en_title>, and locks it."""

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

    def _page_info_live(self, client: MediaWikiClient, title: str) -> dict[str, Any]:
        assert_safe_target_api(self.api_url)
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
        return {
            "exists": not bool(pg.get("missing")),
            "is_redirect": bool(pg.get("redirect")),
            "title": str(pg.get("title", title)),
        }

    def _edit_with_token_retry(
        self,
        client: MediaWikiClient,
        title: str,
        text: str,
        summary: str,
    ) -> dict[str, Any]:
        token = self._csrf_token or client.refresh_csrf_token()
        try:
            resp = client.edit_page(title=title, text=text, summary=summary, token=token, bot=True)
        except MediaWikiError as exc:
            if exc.code == "badtoken":
                token = client.refresh_csrf_token()
                self._csrf_token = token
                resp = client.edit_page(title=title, text=text, summary=summary, token=token, bot=True)
            else:
                raise
        self._last_edit_ts = time.monotonic()
        return resp

    def _protect_with_token_retry(
        self,
        client: MediaWikiClient,
        title: str,
    ) -> dict[str, Any]:
        token = self._csrf_token or client.refresh_csrf_token()
        try:
            return client.protect_page(
                title=title,
                token=token,
                protections=PROTECT_LEVELS,
                expiry=PROTECT_EXPIRY,
                reason=PROTECT_REASON,
            )
        except MediaWikiError as exc:
            if exc.code == "badtoken":
                token = client.refresh_csrf_token()
                self._csrf_token = token
                return client.protect_page(
                    title=title,
                    token=token,
                    protections=PROTECT_LEVELS,
                    expiry=PROTECT_EXPIRY,
                    reason=PROTECT_REASON,
                )
            raise

    @staticmethod
    def _is_protect_permission_error(exc: Exception) -> bool:
        if isinstance(exc, MediaWikiError):
            if exc.code.lower() in _PROTECT_PERMISSION_ERROR_CODES:
                return True
        low = str(exc).lower()
        return any(tok in low for tok in ("permissiondenied", "badaccess", "protect pages", "not allowed to execute"))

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
    ) -> PublishResult | None:
        """Enforce target safety guard, validate fa_title, publish article, create EN redirect, and lock redirect."""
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

        validated_fa = validate_persian_title(fa_title, en_title=en_title)
        colliding_en = self.state_store.find_fa_title_collision(validated_fa, exclude_en_title=en_title)
        if colliding_en:
            raise TitleCollisionError(
                f"Persian title '{validated_fa}' collides with existing entry '{colliding_en}'."
            )

        if dry_run:
            target_status = (
                "existing_complete"
                if existing_row and existing_row.get("status") == "existing_complete"
                else "pending"
            )
            self.state_store.mark_status(
                en_title=en_title,
                fa_title=validated_fa,
                doc_mode=doc_mode,
                en_revid=en_revid,
                status=target_status,
                qa_report=qa_report,
                output_path=output_path,
                error_message=None,
                project_root=self.project_root,
            )
            return None

        client, _ = self._ensure_client()
        fa_live = self._page_info_live(client, validated_fa)
        if not force and fa_live["exists"] and (not existing_row or existing_row.get("status") != "published"):
            self.state_store.mark_status(
                en_title=en_title,
                fa_title=validated_fa,
                doc_mode=doc_mode,
                en_revid=en_revid,
                status="existing_complete",
                output_path=output_path,
                error_message=None,
                project_root=self.project_root,
            )
            raise PermissionError(
                f"Live page '{validated_fa}' already exists on dev.fandom.com/fa; marked existing_complete."
            )

        # Step 1: Publish the full translated Persian article at <fa_title>
        self._respect_edit_delay()
        article_summary = (
            f"ترجمه فارسی هماهنگ‌شده از نسخه انگلیسی (revision {en_revid})"
            if en_revid > 0
            else "ترجمه فارسی هماهنگ‌شده از مستندات انگلیسی"
        )
        resp = self._edit_with_token_retry(client, title=validated_fa, text=wikitext, summary=article_summary)
        new_revid = int(resp.get("edit", {}).get("newrevid", 0) or 0)

        # Immediately persist published Persian article before redirect/protect steps
        self.state_store.mark_status(
            en_title=en_title,
            fa_title=validated_fa,
            doc_mode=doc_mode,
            en_revid=en_revid,
            status="published",
            qa_report=qa_report,
            output_path=output_path,
            published_revid=new_revid,
            redirect_created=0,
            redirect_protected=0,
            reset_redirect_error=True,
            error_message=None,
            project_root=self.project_root,
        )

        redirect_created = False
        redirect_protected = False
        redirect_error: str | None = None

        # Step 2: Create/update English redirect <en_title> -> #تغییرمسیر [[<fa_title>]]
        if en_title.strip() != validated_fa:
            try:
                en_live = self._page_info_live(client, en_title)
                already_bot_owned = bool(existing_row and int(existing_row.get("redirect_created") or 0) == 1)
                if en_live["exists"] and not en_live["is_redirect"] and not already_bot_owned and not force:
                    redirect_error = (
                        f"Skipped redirect: '{en_title}' already exists as a non-redirect page on dev.fandom.com/fa."
                    )
                    print(f"  [WARNING] {redirect_error}", flush=True)
                else:
                    self._respect_edit_delay()
                    redir_text = build_redirect_wikitext(validated_fa)
                    redir_summary = f"ایجاد تغییرمسیر خودکار به عنوان فارسی [[{validated_fa}]]"
                    self._edit_with_token_retry(client, title=en_title, text=redir_text, summary=redir_summary)
                    redirect_created = True
            except Exception as exc:
                redirect_error = redact_secrets(f"Redirect edit failed ({type(exc).__name__}): {exc}")[:240]
                print(f"  [WARNING] Redirect step failed for '{en_title}' (article remains published): {redirect_error}", flush=True)

        # Step 3: Protect English redirect against edit/move cleanly (non-fatal on permissiondenied)
        if redirect_created:
            try:
                self._protect_with_token_retry(client, title=en_title)
                redirect_protected = True
                redirect_error = None
            except Exception as exc:
                if self._is_protect_permission_error(exc):
                    redirect_error = (
                        "Protect permission denied on action=protect "
                        "(enable 'Protect and unprotect pages' in Special:BotPasswords); "
                        "redirect_protected=0 recorded."
                    )
                else:
                    redirect_error = redact_secrets(f"Protect failed ({type(exc).__name__}): {exc}")[:240]
                print(f"  [WARNING] {redirect_error}", flush=True)

        self.state_store.mark_status(
            en_title=en_title,
            fa_title=validated_fa,
            doc_mode=doc_mode,
            en_revid=en_revid,
            status="published",
            qa_report=qa_report,
            output_path=output_path,
            published_revid=new_revid,
            redirect_created=redirect_created,
            redirect_protected=redirect_protected,
            redirect_error=redirect_error,
            reset_redirect_error=(redirect_error is None),
            error_message=None,
            project_root=self.project_root,
        )
        return PublishResult(
            en_title=en_title,
            fa_title=validated_fa,
            published_revid=new_revid,
            redirect_created=redirect_created,
            redirect_protected=redirect_protected,
            redirect_error=redirect_error,
        )
