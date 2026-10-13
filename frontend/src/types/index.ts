/**
 * SUNDAE Frontend — TypeScript Interfaces
 *
 * Synced with the current Database Schema.
 * Source of truth: user_profiles (3-tier roles), bots (is_web_enabled),
 * chat_sessions (platform_source, platform_user_id, status).
 */

// ── Identity ────────────────────────────────────────────────────

export interface Organization {
    id: string;
    name: string;
    slug?: string;
    status?: string;
    logo_url?: string | null;
    created_at: string;
    updated_at?: string;
}

/** Maps to user_profiles table — extends Supabase auth.users */
export type UserRole = "user" | "support" | "admin";
export type OrgRole = "admin" | "member";

export interface UserProfile {
    id: string;                         // maps to auth.users.id
    organization_id: string | null;     // DEPRECATED — use org_members
    email: string;                      // also in user_profiles table
    first_name: string | null;
    last_name: string | null;
    avatar_url: string | null;
    role: UserRole;
    is_approved: boolean;
    created_at: string;
}

// ── Organization Membership (many-to-many) ──────────────────────

export interface OrgMembership {
    id: string;
    name: string;
    slug?: string | null;
    logo_url?: string | null;
    org_role: OrgRole;
    created_at: string;
    is_member?: boolean;
}

export interface OrgMember {
    user_id: string;
    email: string;
    first_name: string | null;
    last_name: string | null;
    avatar_url: string | null;
    role: string | null;  // platform role (admin/support/user)
    org_role: OrgRole;
    joined_at: string;
}

export interface OrgInvitation {
    id: string;
    organization_id: string;
    invited_email: string;
    invited_by: string;
    invited_by_email?: string | null;
    status: "pending" | "accepted" | "declined" | "expired" | "revoked";
    created_at: string;
}

export interface MyInvitation {
    id: string;
    organization_id: string;
    org_name: string;
    org_logo_url?: string | null;
    invited_email: string;
    status: "pending" | "accepted" | "revoked";
    created_at: string;
}

export interface PendingUser {
    id: string;
    email: string;
    first_name: string | null;
    last_name: string | null;
    avatar_url: string | null;
    role: string;
    is_approved: boolean;
    created_at: string;
}

export interface ApprovedUser {
    id: string;
    email: string;
    first_name: string | null;
    last_name: string | null;
    avatar_url: string | null;
    role: string;
    is_approved: boolean;
    approved_by: string | null;
    approved_by_email: string | null;
    approved_at: string | null;
    created_at: string;
}

// ── Bot Management ──────────────────────────────────────────────

export interface Bot {
    id: string;
    organization_id: string;
    name: string;
    description: string | null;
    system_prompt: string | null;
    is_active: boolean;
    is_web_enabled: boolean;
    visibility: "all" | "restricted";
    visible_to: string[];
    visibility_label: string | null;
    access_group_ids: string[];
    created_at: string;
    updated_at: string;
}

export interface AccessGroup {
    id: string;
    organization_id: string;
    name: string;
    description: string | null;
    member_ids: string[];
    member_count: number;
    bot_count: number;
    created_at: string;
    updated_at: string;
}

// ── Knowledge Base ──────────────────────────────────────────────

export type DocumentStatus = "pending" | "processing" | "ready" | "error";

export interface DocumentProcessingDetail {
    pages_completed?: number;
    pages_total?: number;
    native_pages?: number;
    ocr_pages?: number;
    batch_number?: number;
    batches_total?: number;
    current_page_start?: number;
    current_page_end?: number;
    chunks_completed?: number;
    chunks_total?: number;
}

export interface Document {
    id: string;
    organization_id: string;
    bot_ids: string[];
    name: string;                       // renamed from filename
    file_path: string | null;
    file_size_bytes: number | null;
    storage_bytes: number | null;       // actual DB storage (chunks + embeddings)
    mime_type: string | null;
    status: DocumentStatus;
    /** Machine-readable background-ingestion stage (for example: parsing or embedding). */
    processing_stage?: string | null;
    /** Best-effort completion percentage reported by the ingestion worker. */
    progress_percent?: number | null;
    processing_detail?: DocumentProcessingDetail | null;
    processing_updated_at?: string | null;
    last_heartbeat_at?: string | null;
    is_stalled?: boolean;
    /** Stable machine-readable failure code for support and tailored recovery guidance. */
    error_code?: string | null;
    /** Safe user-facing detail persisted when background ingestion fails. */
    error_message?: string | null;
    processing_started_at?: string | null;
    processing_finished_at?: string | null;
    parser_name?: string | null;
    parser_version?: string | null;
    page_count?: number | null;
    failed_pages?: number[] | null;
    text_char_count?: number | null;
    ingestion_attempt?: number | null;
    /** One-based position among globally claimable FIFO jobs. */
    queue_position?: number | null;
    estimated_start_at?: string | null;
    estimated_finish_at?: string | null;
    /** Conservative seconds until estimated completion; null means insufficient evidence. */
    eta_seconds?: number | null;
    healthy_worker_count?: number | null;
    available_capacity?: number | null;
    retryable?: boolean;
    eta_sample_count?: number;
    eta_basis?: string | null;
    tags: string[];
    uploaded_by: string | null;
    uploader_name: string | null;
    created_at: string;
}

// ── Chat ────────────────────────────────────────────────────────

export type PlatformSource = "line" | "web" | "other";
export type SessionStatus = "active" | "human_takeover" | "helped" | "resolved";

export interface ChatSession {
    id: string;
    organization_id: string;
    bot_id: string | null;
    platform_user_id: string | null;
    platform_source: PlatformSource;
    status: SessionStatus;
    started_at: string | null;
    last_message_at: string | null;
    user_name: string | null;
}

export type MessageRole = "user" | "assistant" | "system" | "admin";

export interface ChatMessage {
    id: string;
    session_id: string;
    organization_id: string;
    role: MessageRole;
    content: string;
    metadata: Record<string, unknown>;
    created_at: string;
}

// ── API Responses ───────────────────────────────────────────────

export interface SourceReference {
    document_id: string;
    document_name: string | null;
    chunk_id: string;
    chunk_index: number;
    page_start: number | null;
    page_end: number | null;
    score: number;
}

export interface SystemNotice { code: string; message: string; }

export interface ChatAskResponse {
    notices?: SystemNotice[];
    answer: string;
    sources: SourceReference[];
    session_id: string | null;
}

export interface DocumentUploadResponse {
    document_id: string;
    filename: string;
    status: DocumentStatus;
    processing_stage?: string | null;
    progress_percent?: number | null;
    // Present on legacy synchronous responses and once processing has completed.
    total_parent_chunks?: number;
    total_child_chunks?: number;
}

export interface PagedSessionsResponse {
    sessions: ChatSession[];
    total: number;
    page: number;
    page_size: number;
}

export type ChatPipelineStage =
    | "classifying"
    | "rewriting"
    | "embedding_query"
    | "retrieving"
    | "generating"
    | "finalizing"
    | "persisting"
    | "complete";

export interface ChatStreamStatus {
    stage: ChatPipelineStage;
    trace_id: string;
    elapsed_ms: number;
}

export interface DocumentRetryResponse {
    document_id: string;
    status: DocumentStatus;
    processing_stage: string;
    progress_percent: number;
}

/** Lightweight response used while a document is being ingested. */
export interface DocumentProcessingStatus {
    id: string;
    status: DocumentStatus;
    processing_stage: string | null;
    progress_percent: number;
    processing_detail: DocumentProcessingDetail | null;
    processing_updated_at: string | null;
    last_heartbeat_at: string | null;
    is_stalled: boolean;
    error_code: string | null;
    error_message: string | null;
    processing_started_at: string | null;
    processing_finished_at: string | null;
    parser_name: string | null;
    parser_version: string | null;
    page_count: number | null;
    failed_pages: number[] | null;
    text_char_count: number | null;
    ingestion_attempt: number | null;
    queue_position: number | null;
    estimated_start_at: string | null;
    estimated_finish_at: string | null;
    eta_seconds: number | null;
    healthy_worker_count: number | null;
    available_capacity: number | null;
    retryable: boolean;
    eta_sample_count: number;
    eta_basis: string | null;
}

/** Aggregate, content-free ingestion operations view for organization admins. */
export interface IngestionOverview {
    queued_count: number;
    active_count: number;
    error_count: number;
    retryable_error_count: number;
    stalled_count: number;
    oldest_queued_age_seconds: number | null;
    global_queue_depth: number;
    organization_queue_depth: number;
    healthy_worker_count: number;
    stale_worker_count: number;
    total_concurrency: number;
    active_jobs: number;
    available_capacity: number;
    successful_sample_count: number;
    p50_processing_seconds: number | null;
    p95_processing_seconds: number | null;
    throughput_last_hour: number;
    no_healthy_worker: boolean;
    global_soft_limit: number;
    global_hard_limit: number;
    organization_hard_limit: number;
    soft_limit_exceeded: boolean;
}
