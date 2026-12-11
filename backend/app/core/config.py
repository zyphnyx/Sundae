"""
SUNDAE Backend — Application Settings

All configuration is loaded from environment variables via pydantic-settings.
"""

from pathlib import Path
from datetime import datetime
from typing import Literal

from pydantic_settings import BaseSettings
from pydantic import Field, model_validator


BACKEND_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    """Central configuration loaded from .env or environment variables."""

    # ── Application ──────────────────────────────────────────────
    app_name: str = "SUNDAE API"
    debug: bool = False
    cors_origins: str = Field(
        default="http://localhost:3000,http://localhost:5173,http://127.0.0.1:5500,http://localhost:5500",
        description="Comma-separated allowed CORS origins",
    )

    # ── Supabase (Self-Hosted) ───────────────────────────────────
    supabase_url: str = Field(..., description="Supabase project URL")
    supabase_service_role_key: str = Field(
        ..., description="Service-role key (bypasses RLS — use with caution)"
    )
    supabase_jwt_secret: str = Field(
        ..., description="JWT secret for local token verification (Dashboard → Settings → API)"
    )
    supabase_db_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/postgres",
        description="Direct PostgreSQL connection string (for migrations)",
    )

    widget_session_hmac_secret: str = ""
    widget_session_hmac_previous_secret: str = ""
    widget_session_hmac_previous_secret_expires_at: datetime | None = None

    # ── Email (Resend) ───────────────────────────────────────────
    resend_api_key: str = Field(
        default="",
        description="Resend API key for transactional emails (re_xxxxx). Get from resend.com",
    )
    email_from: str = Field(
        default="onboarding@resend.dev",
        description="Sender address shown in outgoing emails",
    )
    frontend_url: str = Field(
        default="http://localhost:5173",
        description="Public-facing frontend URL used in invitation email links",
    )

    # ── LINE Platform ────────────────────────────────────────────
    line_channel_secret: str = Field(
        default="", description="LINE Channel Secret for webhook signature verification"
    )
    line_encryption_key: str = Field(
        default="",
        description="32-byte hex key for AES-GCM encryption of LINE secrets in DB. "
                    "Generate with: python -c \"import secrets; print(secrets.token_hex(32))\"",
    )
    public_api_url: str = Field(
        default="",
        description="Public-facing API base URL used to generate LINE webhook URLs (e.g. https://api.example.com)",
    )

    # ── Ollama / LLM ────────────────────────────────────────────
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama HTTP API base URL",
    )
    llm_model: str = Field(
        default="qwen3.5:9b",
        description="Ollama model tag for generation",
    )
    ollama_num_ctx: int = Field(
        default=8192,
        description="Context window size in tokens for Ollama models.",
    )

    # ── Embedding ────────────────────────────────────────────────
    embedding_model: str = Field(
        default="BAAI/bge-m3",
        description="Sentence-Transformers model used for embedding",
    )
    embedding_model_revision: str = Field(
        default="5617a9f61b028005a4858fdac845db406aefb181",
        description="Immutable Hugging Face commit for the embedding model",
    )
    embedding_dimension: int = 1024

    # ── Reranker ─────────────────────────────────────────────────
    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        description="Cross-encoder model used for reranking",
    )
    reranker_model_revision: str = Field(
        default="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        description="Immutable Hugging Face commit for the reranker model",
    )
    reranker_score_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Optional raw reranker cutoff for direct callers. The shared RAG "
            "pipeline uses the reranker for ordering and applies its evidence "
            "gate to retrieval scores instead."
        ),
    )
    rag_retrieval_score_threshold: float = Field(
        default=0.3,
        ge=-1.0,
        le=1.0,
        description=(
            "Minimum strongest dense/lexical/hybrid retrieval signal accepted "
            "as document evidence. Identifier queries must also match the "
            "normalized code in context."
        ),
    )
    rag_reranker_fallback_top_k: int = Field(
        default=3,
        ge=1,
        le=20,
        description=(
            "Maximum evidence-qualified retrieval candidates used when the "
            "reranker returns no usable indices or fails."
        ),
    )
    retrieval_child_pool_multiplier: int = Field(
        default=4,
        ge=1,
        le=8,
        description=(
            "Bounded internal child pool per requested unique parent candidate."
        ),
    )
    retrieval_children_per_parent: int = Field(
        default=2,
        ge=1,
        le=4,
        description="Maximum representative child hits retained per parent.",
    )
    rag_context_max_chars: int = Field(
        default=32_000,
        ge=1_000,
        le=250_000,
        description=(
            "Maximum fully assembled document-context characters. Evidence "
            "units are never partially truncated to meet this budget."
        ),
    )
    rag_structural_window_size: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Parent rows fetched per structural-navigation step.",
    )
    rag_structural_max_parents: int = Field(
        default=24,
        ge=1,
        le=64,
        description="Hard parent-row cap for one structural evidence group.",
    )
    rag_structural_generation_window_chars: int = Field(
        default=12_000,
        ge=2_000,
        le=64_000,
        description=(
            "Maximum source characters per grounded structural map window. "
            "Every window is processed before hierarchical synthesis."
        ),
    )
    rag_structural_synthesis_fan_in: int = Field(
        default=4,
        ge=2,
        le=8,
        description="Maximum grounded intermediate summaries per reduce call.",
    )
    rag_retrieval_rollout_mode: Literal["legacy", "candidate", "shadow"] = Field(
        default="candidate",
        description=(
            "Retrieval architecture rollout path. Candidate is the current "
            "parent-aware/locator-aware path; shadow evaluates it while "
            "returning legacy evidence."
        ),
    )
    rag_retrieval_rollout_percent: int = Field(
        default=100,
        ge=0,
        le=100,
        description=(
            "Stable organization/bot percentage admitted to candidate or "
            "shadow retrieval. The query is never part of assignment."
        ),
    )

    rag_answer_path: Literal["legacy", "lean"] = Field(
        default="legacy",
        description="Answer implementation; environment changes require a process restart.",
    )
    rag_answer_lean_percent: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Stable organization/bot percentage admitted to the lean answer path.",
    )
    rag_lean_max_claims: int = Field(default=24, ge=1, le=24)
    rag_lean_output_tokens: int = Field(default=2048, ge=256, le=4096)
    rag_lean_timeout_seconds: float = Field(default=120.0, ge=10.0, le=900.0)
    rag_lean_semantic_review: bool = True
    rag_lean_prose_synthesis: bool = False
    rag_lean_lite_mode: bool = False
    reviewer_model: str | None = None
    rag_lean_top_k: int = Field(default=9, ge=1, le=20)
    rag_lean_min_rerank_score: float = Field(default=0.0, ge=0.0, le=1.0)

    # ── Chunking (Parent-Child) ──────────────────────────────────
    parent_chunk_size: int = 1500
    parent_chunk_overlap: int = 200
    child_chunk_size: int = 400
    child_chunk_overlap: int = 50

    # ── Document Parsing ─────────────────────────────────────────
    document_parser_mode: Literal["docling"] = Field(
        default="docling",
        description="Production document parser. Docling is the only supported ingestion path.",
    )
    document_max_extracted_chars: int = Field(
        default=10 * 1024 * 1024,
        ge=1,
        le=100 * 1024 * 1024,
        description="Maximum total extracted text accepted from one document.",
    )
    document_max_child_chunks: int = Field(
        default=10_000,
        ge=1,
        le=100_000,
        description="Maximum retrieval child chunks produced by one document.",
    )
    document_embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=256,
        description="Maximum child texts embedded and retained in memory at once.",
    )
    document_ingestion_lease_seconds: int = Field(
        default=300,
        ge=60,
        le=3600,
        description="Database claim lease for a document-ingestion worker.",
    )
    document_ingestion_heartbeat_seconds: int = Field(
        default=30,
        ge=5,
        le=300,
        description="Interval used to renew an active document-ingestion lease.",
    )
    document_ingestion_runtime: Literal["embedded", "external"] = Field(
        default="embedded",
        description=(
            "Temporary rollout mode. Embedded starts the compatibility consumer "
            "inside FastAPI; external leaves execution to the standalone worker."
        ),
    )
    ingestion_global_queue_soft_limit: int = Field(
        default=50,
        ge=0,
        le=1_000_000,
        description="Queue depth that emits a warning without rejecting admission.",
    )
    ingestion_global_queue_hard_limit: int = Field(
        default=100,
        ge=1,
        le=1_000_000,
        description="Maximum global pending/processing document queue depth.",
    )
    ingestion_org_queue_hard_limit: int = Field(
        default=20,
        ge=1,
        le=1_000_000,
        description="Maximum pending/processing document queue depth per organization.",
    )
    ingestion_no_worker_grace_seconds: int = Field(
        default=120,
        ge=1,
        le=86_400,
        description="Maximum worker-registry silence before an operational warning.",
    )
    ingestion_retry_after_seconds: int = Field(
        default=30,
        ge=1,
        le=3_600,
        description="Deterministic Retry-After value for queue-capacity rejection.",
    )
    ingestion_eta_min_samples: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Successful historical attempts required before exposing ETA.",
    )
    ingestion_eta_history_limit: int = Field(
        default=200,
        ge=10,
        le=5_000,
        description="Recent successful attempts considered by the ETA model.",
    )
    document_ingestion_max_crash_attempts: int = Field(
        default=3,
        ge=1,
        le=100,
        description="Expired worker leases allowed before crash exhaustion.",
    )
    document_worker_concurrency: int | None = Field(
        default=None,
        ge=1,
        le=64,
        description=(
            "Whole-job standalone-worker concurrency. If unset, derive a "
            "conservative CPU value or use one job for CUDA."
        ),
    )
    document_worker_poll_min_seconds: float = Field(
        default=0.5,
        gt=0,
        le=60,
        description="Minimum database polling delay when no job is claimable.",
    )
    document_worker_poll_max_seconds: float = Field(
        default=5.0,
        gt=0,
        le=300,
        description="Maximum database polling delay before jitter.",
    )
    document_worker_heartbeat_seconds: float = Field(
        default=10.0,
        gt=0,
        le=300,
        description="Worker-registry heartbeat interval (separate from job leases).",
    )
    document_worker_shutdown_grace_seconds: float = Field(
        default=30.0,
        ge=0,
        le=3600,
        description="Grace period for active jobs after standalone worker shutdown.",
    )
    document_worker_version: str | None = Field(
        default=None,
        description="Optional standalone worker release/version identifier.",
    )
    document_worker_build_sha: str | None = Field(
        default=None,
        description="Optional standalone worker source build SHA.",
    )
    docling_device: str = Field(
        default="cpu",
        description="Docling accelerator device: 'cpu' or 'cuda'.",
    )
    docling_num_threads: int = Field(
        default=4,
        ge=1,
        le=32,
        description="CPU thread limit used by Docling.",
    )
    docling_timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        le=600,
        description="Maximum time allowed for each bounded Docling conversion batch.",
    )
    docling_process_isolation: bool = Field(
        default=True,
        description=(
            "Run each Docling job in a spawned subprocess so timeout and "
            "cancellation can stop native OCR work. Disable only for focused "
            "tests or local debugging."
        ),
    )
    docling_job_timeout_seconds: float = Field(
        default=1200.0,
        gt=0,
        le=7200,
        description="Whole-job timeout enforced by the parent OCR worker process.",
    )
    docling_max_pages: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum pages Docling may process from a single upload.",
    )
    docling_native_batch_size: int = Field(
        default=12,
        ge=1,
        le=100,
        description="Maximum consecutive native-text PDF pages in one Docling batch.",
    )
    docling_scanned_batch_size: int = Field(
        default=1,
        ge=1,
        le=20,
        description=(
            "Maximum consecutive scanned PDF pages in one Docling batch. CPU OCR "
            "defaults to one page so a slow page stays below the per-batch timeout."
        ),
    )
    docling_native_text_min_chars: int = Field(
        default=32,
        ge=1,
        le=10000,
        description=(
            "Minimum non-whitespace text-layer characters used to classify a PDF "
            "page as native rather than scanned."
        ),
    )
    docling_chunk_max_tokens: int = Field(
        default=160,
        ge=32,
        le=1024,
        description="Maximum BGE-M3 tokenizer tokens in each Docling child segment.",
    )
    docling_tokenizer_local_files_only: bool = Field(
        default=False,
        description=(
            "Require the Docling chunk tokenizer to use pre-cached local files; "
            "enable in offline/on-prem deployments after baking model assets."
        ),
    )
    docling_artifacts_path: str | None = Field(
        default=None,
        description="Optional pre-downloaded Docling model-artifacts directory.",
    )
    docling_paddleocr_detection_model_directory: str | None = Field(
        default=None,
        description="Optional local PP-OCRv5 text-detection model directory.",
    )
    docling_paddleocr_recognition_model_directory: str | None = Field(
        default=None,
        description="Optional local th_PP-OCRv5_mobile_rec model directory.",
    )
    docling_paddleocr_confidence_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Minimum PP-OCRv5 recognition confidence retained as text.",
    )
    docling_paddleocr_recognition_batch_size: int = Field(
        default=6,
        ge=1,
        le=128,
        description="Text-line batch size used by the PP-OCRv5 recognizer.",
    )
    docling_enable_heading_recovery: bool = Field(
        default=False,
        description=(
            "Enable an optional bounded PP-OCRv5 re-read of incomplete headings. "
            "It uses the same OCR model as the primary Docling path."
        ),
    )

    # ── Vector Search ────────────────────────────────────────────
    vector_search_top_k: int = 24
    retrieval_mode: str = Field(
        default="hybrid",
        description="Retrieval mode for RAG: 'hybrid' or 'dense'",
    )
    query_transform_mode: str = Field(
        default="hybrid",
        description="Query transformation mode: 'off', 'rules', 'hybrid', or 'llm'",
    )
    query_transform_model: str | None = Field(
        default=None,
        description="Ollama model tag for query transformation. Defaults to llm_model.",
    )
    query_transform_timeout_seconds: float = Field(
        default=90.0,
        description="Timeout for the single semantic query-planning model call.",
    )
    query_transform_max_keywords: int = Field(
        default=5,
        description="Maximum filtered lexical keywords appended to transformed queries.",
    )
    log_raw_queries: bool = Field(
        default=False,
        description="Log raw/transformed query text for dev or staging debugging only.",
    )

    # ── Chunk Insert Batch Sizes ─────────────────────────────────
    parent_chunk_batch_size: int = Field(default=100, description="DB insert batch size for parent chunks")
    child_chunk_batch_size: int = Field(default=50, description="DB insert batch size for child chunks (smaller due to embedding vectors)")

    # ── Auth Cache ───────────────────────────────────────────────
    redis_url: str | None = Field(
        default=None,
        description="Redis URL for distributed auth profile cache (e.g. redis://localhost:6379/0). "
                    "Required for multi-worker deployments. Falls back to in-memory cache if not set.",
    )
    cache_ttl_seconds: int = Field(
        default=300,
        description="Auth profile cache TTL in seconds (default 5 min)",
    )

    model_config = {
        # Resolve the application dotenv file from this module rather than
        # from the process CWD.  Qualification and production traces can be
        # launched from the repository root, backend/, or a task runner
        # directory without silently dropping Supabase credentials.
        "env_file": (str(ENV_FILE),),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    @model_validator(mode="after")
    def validate_widget_key_rotation(self) -> "Settings":
        previous = bool(self.widget_session_hmac_previous_secret)
        deadline = self.widget_session_hmac_previous_secret_expires_at
        if previous != (deadline is not None):
            raise ValueError("widget previous HMAC secret and expiry must be configured together")
        if previous and not self.widget_session_hmac_secret:
            raise ValueError("widget previous HMAC secret requires a current dedicated secret")
        if deadline is not None and (deadline.tzinfo is None or deadline.utcoffset() is None):
            raise ValueError("widget previous HMAC expiry must include a timezone")
        return self

    @model_validator(mode="after")
    def validate_ingestion_lease_timing(self) -> "Settings":
        """Keep enough renewal attempts inside every ingestion lease."""
        if (
            self.document_ingestion_heartbeat_seconds * 3
            > self.document_ingestion_lease_seconds
        ):
            raise ValueError(
                "DOCUMENT_INGESTION_HEARTBEAT_SECONDS must be no more than "
                "one-third of DOCUMENT_INGESTION_LEASE_SECONDS"
            )
        if (
            self.document_worker_poll_min_seconds
            > self.document_worker_poll_max_seconds
        ):
            raise ValueError(
                "DOCUMENT_WORKER_POLL_MIN_SECONDS must be no greater than "
                "DOCUMENT_WORKER_POLL_MAX_SECONDS"
            )
        if (
            self.ingestion_global_queue_soft_limit
            > self.ingestion_global_queue_hard_limit
        ):
            raise ValueError(
                "INGESTION_GLOBAL_QUEUE_SOFT_LIMIT must be no greater than "
                "INGESTION_GLOBAL_QUEUE_HARD_LIMIT"
            )
        if (
            self.ingestion_org_queue_hard_limit
            > self.ingestion_global_queue_hard_limit
        ):
            raise ValueError(
                "INGESTION_ORG_QUEUE_HARD_LIMIT must be no greater than "
                "INGESTION_GLOBAL_QUEUE_HARD_LIMIT"
            )
        if self.ingestion_eta_min_samples > self.ingestion_eta_history_limit:
            raise ValueError(
                "INGESTION_ETA_MIN_SAMPLES must be no greater than "
                "INGESTION_ETA_HISTORY_LIMIT"
            )
        return self


# ── Lazy singleton ───────────────────────────────────────────────
_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the cached Settings instance, creating it on first call.

    Using a function (instead of a module-level instance) avoids import-time
    errors in test environments where env vars may not be set.
    """
    global _settings
    if _settings is None:
        _settings = Settings()  # type: ignore[call-arg]
    return _settings

