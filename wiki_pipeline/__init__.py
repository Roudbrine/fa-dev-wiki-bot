"""Automated EN -> FA standalone translation pipeline from dev.fandom.com to dev.fandom.com/fa."""

from .code_protector import CodeLockResult, lock_protected_constructs, restore_protected_constructs
from .config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_SOURCE_API,
    DEFAULT_TARGET_API,
    SERIES_4_FALLBACK_MODELS,
    PipelineConfig,
    assert_safe_target_api,
    validate_gemini_4_plus_model,
)
from .fetcher import FetchedPage, fetch_english_dev_page
from .link_mapper import LinkMapResult, map_internal_links
from .publisher import PipelineStateStore, PublishResult, WikiPublisher
from .qa_gate import QAReport, normalize_persian_wikitext, run_qa_gate
from .ref_manager import RefLockResult, lock_references, restore_references
from .template_mapper import TemplateMapResult, map_templates
from .title_resolver import (
    TitleCollisionError,
    TitleResolutionResult,
    TitleValidationError,
    build_redirect_wikitext,
    normalize_persian_title,
    resolve_persian_title,
    validate_persian_title,
)
from .writer import ArticleWriteResult, GeminiSectionWriter

__all__ = [
    "ArticleWriteResult",
    "CodeLockResult",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_SOURCE_API",
    "DEFAULT_TARGET_API",
    "FetchedPage",
    "GeminiSectionWriter",
    "LinkMapResult",
    "PipelineConfig",
    "PipelineStateStore",
    "PublishResult",
    "QAReport",
    "RefLockResult",
    "SERIES_4_FALLBACK_MODELS",
    "TemplateMapResult",
    "TitleCollisionError",
    "TitleResolutionResult",
    "TitleValidationError",
    "WikiPublisher",
    "assert_safe_target_api",
    "build_redirect_wikitext",
    "fetch_english_dev_page",
    "lock_protected_constructs",
    "lock_references",
    "map_internal_links",
    "map_templates",
    "normalize_persian_title",
    "normalize_persian_wikitext",
    "resolve_persian_title",
    "restore_protected_constructs",
    "restore_references",
    "run_qa_gate",
    "validate_gemini_4_plus_model",
    "validate_persian_title",
]
