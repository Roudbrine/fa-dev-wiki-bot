"""Configuration, separate EN->FA endpoints, and hard safety validation for dev.fandom.com/fa."""

from __future__ import annotations

import os
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_GLOSSARY_PATH = PROJECT_ROOT / "dev_glossary.json"
DEFAULT_STATE_DB_PATH = PROJECT_ROOT / "dev_pipeline_state.db"

DEFAULT_SOURCE_API = "https://dev.fandom.com/api.php"
DEFAULT_TARGET_API = "https://dev.fandom.com/fa/api.php"
DEFAULT_GEMINI_MODEL = "gemini-4-helium"
SERIES_4_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-4-helium",
    "gemini-helium",
    "gemini-4-hydrogen",
)
DEFAULT_BATCH_LIMIT = 5
DEFAULT_GEMINI_DELAY_SEC = 6.0
DEFAULT_EDIT_DELAY_SEC = 15.0
USER_AGENT = "DevWikiFaBot/1.0 (MediaWiki Action API)"


def assert_safe_target_api(api_url: str) -> str:
    """Strictly verify write/login target endpoint is https://dev.fandom.com/fa/api.php.

    Raises RuntimeError immediately for the English main wiki (https://dev.fandom.com/api.php)
    or any unverified endpoint so accidental English-wiki edits are impossible.
    """
    cleaned = (api_url or "").strip()
    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path

    if scheme != "https" or netloc != "dev.fandom.com" or path.rstrip("/") != "/fa/api.php":
        raise RuntimeError(
            f"SAFETY GUARD BLOCKED: Refusing login/write to unverified target API '{api_url}'. "
            f"Only '{DEFAULT_TARGET_API}' is allowed."
        )
    return DEFAULT_TARGET_API


def to_relative_project_path(path: Path | None, project_root: Path = PROJECT_ROOT) -> str | None:
    """Convert any project path to a portable forward-slash relative path for SQLite storage."""
    if path is None:
        return None
    try:
        rel = path.resolve().relative_to(project_root.resolve())
        return rel.as_posix()
    except ValueError:
        return Path(path.name).as_posix()


def redact_secrets(text: str) -> str:
    """Scrub API keys, query passwords/tokens, and Bearer headers before logging or DB storage."""
    import re

    return re.sub(
        r"AIza[0-9A-Za-z_-]{8,}"
        r"|([?&](?:key|api_key|token|lgpassword|lgtoken)=)[^&\s\"']+"
        r"|(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}",
        lambda m: (
            f"{m.group(1)}***" if m.group(1)
            else (f"{m.group(2)}***" if m.group(2) else "AIza***")
        ),
        text,
        flags=re.I,
    )


@dataclass(slots=True)
class PipelineConfig:
    """Runtime configuration loaded from environment variables / local .env without secret exposure."""

    project_root: Path = PROJECT_ROOT
    env_path: Path = DEFAULT_ENV_PATH
    glossary_path: Path = DEFAULT_GLOSSARY_PATH
    state_db_path: Path = DEFAULT_STATE_DB_PATH
    source_api: str = DEFAULT_SOURCE_API
    target_api: str = DEFAULT_TARGET_API
    model: str = DEFAULT_GEMINI_MODEL
    gemini_delay_sec: float = DEFAULT_GEMINI_DELAY_SEC
    edit_delay_sec: float = DEFAULT_EDIT_DELAY_SEC
    max_retries: int = 5
    gemini_api_key: str = field(default="", repr=False)
    bot_user: str = field(default="", repr=False)
    bot_password: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        self.target_api = assert_safe_target_api(self.target_api)

    @classmethod
    def load(cls, env_path: Path | None = None, **overrides: object) -> "PipelineConfig":
        """Load GEMINI_API_KEY, FANDOM_BOT_USER, and FANDOM_BOT_PASSWORD strictly from env / .env."""
        resolved_env = env_path or DEFAULT_ENV_PATH
        if resolved_env.exists():
            load_dotenv(resolved_env, override=False)

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        source_api = os.getenv("DEV_SOURCE_API", "").strip() or DEFAULT_SOURCE_API
        target_api = assert_safe_target_api(os.getenv("DEV_TARGET_API", "").strip() or DEFAULT_TARGET_API)
        bot_user = (
            os.getenv("FANDOM_BOT_USER", "").strip()
            or os.getenv("FANDOM_USERNAME", "").strip()
            or os.getenv("WIKI_BOT_USERNAME", "").strip()
        )
        bot_pass = (
            os.getenv("FANDOM_BOT_PASSWORD", "").strip()
            or os.getenv("FANDOM_PASSWORD", "").strip()
            or os.getenv("WIKI_BOT_PASSWORD", "").strip()
        )

        cfg = cls(
            env_path=resolved_env,
            source_api=source_api,
            target_api=target_api,
            gemini_api_key=api_key,
            bot_user=bot_user,
            bot_password=bot_pass,
        )
        for key, value in overrides.items():
            if value is not None and hasattr(cfg, key):
                setattr(cfg, key, value)
        cfg.target_api = assert_safe_target_api(cfg.target_api)
        return cfg
