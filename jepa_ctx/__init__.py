"""jepa-context —— 用 JEPA 表征坍缩理论管理 Agent 上下文。

零依赖，纯 Python 3.9+。

    from jepa_ctx import JepaContextManager
    mgr = JepaContextManager()
    mgr.set_goal("...")
    mgr.add("...")
    print(mgr.diagnose())
    result = mgr.pack(budget=8)
    print(result.render())
"""

from .manager import ContextItem, JepaContextManager, PackResult, merge_cluster_texts
from .geometry import Geometry, diagnose, item_novelty
from .embed import (
    embed, tokenize, split_aspects, extract_aspects, aspects_from_messages,
    set_embedder, clear_cache, cache_size,
)
from .tokens import estimate_tokens, estimate_items_tokens
from .guard import ContextGuard, GuardReport
from .embedders import CorpusSemanticEmbedder, OpenAICompatEmbedder, normalize_synonyms, resolve_embedder
from .summarize import (
    extractive_summary, summarize_texts, set_summarizer, get_summarizer,
    OpenAICompatSummarizer, env_summarizer,
)
from .taskstore import TaskStore
from .ledger import (
    Requirement, RequirementLedger, CheckItem, parse_requirements,
    classify_requirement, split_requirement,
)
from .outline import Section, OutlinePlan
from .facts import Fact, FactLedger, normalize_value
from .kb import KnowledgeBase, chunk_document, parse_document
from .longtask import LongTaskContext
from .autoguard import AutoGuard, AgentLoop, LoopStep, default_parse_tool_call
from .llm_client import OpenAICompatLLM, env_llm, scripted_llm, LLMError
from .audit_api import audit_context, AuditServer, serve
from .foldguard import FoldGuard, FoldPlan, ProtectedBlock, plan_fold, verify_fold

__all__ = [
    "JepaContextManager",
    "ContextItem",
    "PackResult",
    "Geometry",
    "diagnose",
    "item_novelty",
    "embed",
    "tokenize",
    "split_aspects",
    "extract_aspects",
    "aspects_from_messages",
    "set_embedder",
    "clear_cache",
    "cache_size",
    "estimate_tokens",
    "estimate_items_tokens",
    "merge_cluster_texts",
    "ContextGuard",
    "GuardReport",
    "CorpusSemanticEmbedder",
    "OpenAICompatEmbedder",
    "normalize_synonyms",
    "resolve_embedder",
    "extractive_summary",
    "summarize_texts",
    "set_summarizer",
    "get_summarizer",
    "OpenAICompatSummarizer",
    "env_summarizer",
    "TaskStore",
    "Requirement",
    "RequirementLedger",
    "CheckItem",
    "split_requirement",
    "parse_requirements",
    "classify_requirement",
    "Section",
    "OutlinePlan",
    "Fact",
    "FactLedger",
    "normalize_value",
    "KnowledgeBase",
    "chunk_document",
    "parse_document",
    "LongTaskContext",
    "AutoGuard",
    "OpenAICompatLLM",
    "env_llm",
    "scripted_llm",
    "LLMError",
    "AgentLoop",
    "LoopStep",
    "default_parse_tool_call",
    "audit_context",
    "AuditServer",
    "serve",
    "FoldGuard",
    "FoldPlan",
    "ProtectedBlock",
    "plan_fold",
    "verify_fold",
]

__version__ = "0.10.0"
