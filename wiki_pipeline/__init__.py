"""Automated EN -> FA standalone translation pipeline from dev.fandom.com to dev.fandom.com/fa."""

from .code_protector import CodeLockResult, lock_protected_constructs, restore_protected_constructs
from .config import (
    DEFAULT_SOURCE_API,
    DEFAULT_TARGET_API,
    PipelineConfig,
    assert_safe_target_api,
)
from .fetcher import FetchedPage, fetch_english_dev_page
from .link_mapper import LinkMapResult, map_internal_links
from .publisher import PipelineStateStore, WikiPublisher
from .qa_gate import QAReport, normalize_persian_wikitext, run_qa_gate
from .ref_manager import RefLockResult, lock_references, restore_references
from .template_mapper import TemplateMapResult, map_templates
from .writer import ArticleWriteResult, GeminiSectionWriter

__all__ = [
    "ArticleWriteResult",
    "CodeLockResult",
    "DEFAULT_SOURCE_API",
    "DEFAULT_TARGET_API",
    "FetchedPage",
    "GeminiSectionWriter",
    "LinkMapResult",
    "PipelineConfig",
    "PipelineStateStore",
    "QAReport",
    "RefLockResult",
    "TemplateMapResult",
    "WikiPublisher",
    "assert_safe_target_api",
    "fetch_english_dev_page",
    "lock_protected_constructs",
    "lock_references",
    "map_internal_links",
    "map_templates",
    "normalize_persian_wikitext",
    "restore_protected_constructs",
    "restore_references",
    "run_qa_gate",
]
