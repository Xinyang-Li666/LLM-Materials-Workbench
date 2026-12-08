"""Integrated scientific knowledge contracts and services."""

from .assets import LocalKnowledgeLayout
from .backend import LocalKnowledgeBackend, ScientificKnowledgeBase
from .chunking import KnowledgeChunker
from .extractors import (
    BookExtraction,
    ExtractedField,
    ExtractedFieldStatus,
    ManualCommandExtraction,
    PaperExtraction,
    SourceExtractor,
    ThesisExtraction,
    WebEvidenceExtraction,
    extraction_contract_for,
    parse_extraction,
)
from .health import LocalKnowledgeHealth, inspect_knowledge_health
from .ingest import (
    IngestCoordinator,
    IngestRequest,
    IngestResult,
    KnowledgePreparationCoordinator,
    PrepareRequest,
    PrepareResult,
)
from .manuals import (
    ManualFetchResponse,
    ManualVerificationRecord,
    ManualVerificationRequest,
    verify_manual_page,
)
from .method_cards import (
    ComputationalMethodCard,
    EvidenceRole,
    MethodCardMerger,
    render_method_card_markdown,
)
from .migration import MigrationPlan, MigrationReport, apply_migration, plan_migration
from .models import (
    EvidenceGrade,
    IngestRecord,
    IngestState,
    KnowledgeChunk,
    KnowledgeSource,
    KnowledgeSourceKind,
)
from .parsers import (
    DocumentParseError,
    DocumentParserRegistry,
    ParsedDocument,
    ParsedSection,
)
from .prompts import prompt_for_source
from .retrieval import (
    KnowledgeRetriever,
    RetrievalHit,
    RetrievalResult,
    RetrievalStopReason,
    RetrievalTrace,
)
from .source_registry import (
    RedistributionStatus,
    SourceAssetMetadata,
    SourceAssetRecord,
    SourceDiscoveryReport,
    SourceDiscoveryStatus,
    SourceRegistry,
    SourceStorageMode,
    UnregisteredSourceCandidate,
)
from .store import (
    KnowledgeStore,
    KnowledgeSyncResult,
    KnowledgeSyncStatus,
    StoreCommitResult,
    UnsafeKnowledgePathError,
)
from .sync import (
    KnowledgeSyncAction,
    KnowledgeSyncItem,
    KnowledgeSyncPlan,
    KnowledgeSyncReport,
    apply_scicrucible_sync,
    plan_scicrucible_sync,
)

__all__ = [
    "EvidenceGrade",
    "BookExtraction",
    "ExtractedField",
    "ExtractedFieldStatus",
    "ComputationalMethodCard",
    "EvidenceRole",
    "IngestRecord",
    "IngestCoordinator",
    "IngestRequest",
    "IngestResult",
    "IngestState",
    "KnowledgePreparationCoordinator",
    "KnowledgeChunk",
    "KnowledgeSource",
    "KnowledgeSourceKind",
    "KnowledgeChunker",
    "LocalKnowledgeBackend",
    "LocalKnowledgeLayout",
    "LocalKnowledgeHealth",
    "KnowledgeRetriever",
    "ManualCommandExtraction",
    "ManualFetchResponse",
    "ManualVerificationRecord",
    "ManualVerificationRequest",
    "MethodCardMerger",
    "MigrationPlan",
    "MigrationReport",
    "PaperExtraction",
    "PrepareRequest",
    "PrepareResult",
    "SourceExtractor",
    "ScientificKnowledgeBase",
    "DocumentParseError",
    "DocumentParserRegistry",
    "ParsedDocument",
    "ParsedSection",
    "RetrievalHit",
    "RetrievalResult",
    "RetrievalStopReason",
    "RetrievalTrace",
    "ThesisExtraction",
    "WebEvidenceExtraction",
    "extraction_contract_for",
    "parse_extraction",
    "prompt_for_source",
    "inspect_knowledge_health",
    "render_method_card_markdown",
    "apply_migration",
    "plan_migration",
    "KnowledgeStore",
    "KnowledgeSyncResult",
    "KnowledgeSyncStatus",
    "StoreCommitResult",
    "UnsafeKnowledgePathError",
    "RedistributionStatus",
    "SourceAssetMetadata",
    "SourceAssetRecord",
    "SourceDiscoveryReport",
    "SourceDiscoveryStatus",
    "SourceRegistry",
    "SourceStorageMode",
    "UnregisteredSourceCandidate",
    "KnowledgeSyncAction",
    "KnowledgeSyncItem",
    "KnowledgeSyncPlan",
    "KnowledgeSyncReport",
    "apply_scicrucible_sync",
    "plan_scicrucible_sync",
    "verify_manual_page",
]
