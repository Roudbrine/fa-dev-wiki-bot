"""Automated EN -> FA (/fa) translation pipeline for dev.fandom.com."""

from .code_protector import CodeLockResult, lock_protected_constructs, restore_protected_constructs
from .config import PipelineConfig
from .fetcher import DevPageDocument, fetch_english_dev_page
from .link_mapper import LinkMapResult, map_internal_links
from .publisher import PipelineStateStore, WikiPublisher
from .qa_gate import QAReport, normalize_persian_wikitext, run_qa_gate
from .ref_manager import RefLockResult, lock_references, restore_references
from .template_mapper import TemplateMapResult, map_templates
from .writer import ArticleWriteResult, GeminiSectionWriter

__all__ = [
    "ArticleWriteResult",
    "CodeLockResult",
    "DevPageDocument",
    "GeminiSectionWriter",
    "LinkMapResult",
    "PipelineConfig",
    "PipelineStateStore",
    "QAReport",
    "RefLockResult",
    "TemplateMapResult",
    "WikiPublisher",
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
