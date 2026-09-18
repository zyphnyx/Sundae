/* Hallmark · pre-emit critique: P5 H5 E5 S5 R5 V4 */
/**
 * KnowledgeBasePage — Knowledge document index
 *
 * Displays organization knowledge documents as a searchable index.
 * Allows uploading PDFs, viewing status, and deleting documents.
 * Supports tags for categorization and filtering.
 *
 * Visual system: SUNDAE Quiet / Index-First
 * API: documentsApi (endpoints.ts)
 */

import { useState, useEffect, useRef, useCallback } from "react";
import { createPortal } from "react-dom";
import { documentsApi, botsApi } from "../api/endpoints";
import { useAuthStore } from "../store/authStore";
import { useOrgStore } from "../store/orgStore";
import { useToastStore } from "../store/toastStore";
import type { Document, DocumentProcessingStatus, IngestionOverview, Bot } from "../types";
import { useLocaleStore, useT } from "../i18n";
import DocumentViewer from "../components/DocumentViewer";
import "./KnowledgeBasePage.css";

// ── Icons ───────────────────────────────────────────────────────

function SearchIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4" aria-hidden="true">
            <path fillRule="evenodd" d="M9 3.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11ZM2 9a7 7 0 1 1 12.452 4.391l3.328 3.329a.75.75 0 1 1-1.06 1.06l-3.329-3.328A7 7 0 0 1 2 9Z" clipRule="evenodd" />
        </svg>
    );
}

function PlusIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4" aria-hidden="true">
            <path d="M10.75 4.75a.75.75 0 0 0-1.5 0v4.5h-4.5a.75.75 0 0 0 0 1.5h4.5v4.5a.75.75 0 0 0 1.5 0v-4.5h4.5a.75.75 0 0 0 0-1.5h-4.5v-4.5Z" />
        </svg>
    );
}

function TrashIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4" aria-hidden="true">
            <path fillRule="evenodd" d="M8.75 1A2.75 2.75 0 0 0 6 3.75v.443c-.795.077-1.584.176-2.365.298a.75.75 0 1 0 .23 1.482l.149-.022.841 10.518A2.75 2.75 0 0 0 7.596 19h4.807a2.75 2.75 0 0 0 2.742-2.53l.841-10.519.149.023a.75.75 0 0 0 .23-1.482A41.03 41.03 0 0 0 14 4.193V3.75A2.75 2.75 0 0 0 11.25 1h-2.5ZM10 4c.84 0 1.673.025 2.5.075V3.75c0-.69-.56-1.25-1.25-1.25h-2.5c-.69 0-1.25.56-1.25 1.25v.325C8.327 4.025 9.16 4 10 4ZM8.58 7.72a.75.75 0 0 1 .7.797l-.5 6a.75.75 0 0 1-1.497-.124l.5-6a.75.75 0 0 1 .797-.672ZM12.2 7.72a.75.75 0 0 1 .797.672l.5 6a.75.75 0 1 1-1.497.124l-.5-6a.75.75 0 0 1 .7-.797ZM10 7.75a.75.75 0 0 1 .75.75v6a.75.75 0 0 1-1.5 0v-6a.75.75 0 0 1 .75-.75Z" clipRule="evenodd" />
        </svg>
    );
}

function DocumentIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-5 h-5" aria-hidden="true">
            <path fillRule="evenodd" d="M4.5 2A1.5 1.5 0 0 0 3 3.5v13A1.5 1.5 0 0 0 4.5 18h11a1.5 1.5 0 0 0 1.5-1.5V7.621a1.5 1.5 0 0 0-.44-1.06l-4.12-4.122A1.5 1.5 0 0 0 11.378 2H4.5Zm2.25 8.5a.75.75 0 0 0 0 1.5h6.5a.75.75 0 0 0 0-1.5h-6.5Zm0 3a.75.75 0 0 0 0 1.5h6.5a.75.75 0 0 0 0-1.5h-6.5Z" clipRule="evenodd" />
        </svg>
    );
}

function ImageIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-5 h-5" aria-hidden="true">
            <path fillRule="evenodd" d="M1.5 5.5A2.5 2.5 0 0 1 4 3h12a2.5 2.5 0 0 1 2.5 2.5v9A2.5 2.5 0 0 1 16 17H4a2.5 2.5 0 0 1-2.5-2.5v-9ZM4 4.5a1 1 0 0 0-1 1v9a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-9a1 1 0 0 0-1-1H4Zm2.25 2.25a1.75 1.75 0 1 0 0 3.5 1.75 1.75 0 0 0 0-3.5Zm0 1.5a.25.25 0 1 1 0 .5.25.25 0 0 1 0-.5ZM4.5 14h11l-3.25-3.75a.75.75 0 0 0-1.12-.02L8.5 13.13l-1.37-1.64a.75.75 0 0 0-1.15 0L4.5 13.26V14Z" clipRule="evenodd" />
        </svg>
    );
}

const SUPPORTED_DOCUMENT_FILE_PATTERN = /\.pdf$/i;
const MAX_DOCUMENT_FILE_SIZE_BYTES = 50 * 1024 * 1024;
const MAX_TAG_LENGTH = 40;

function isSupportedDocumentFile(file: File): boolean {
    return file.type === "application/pdf" || SUPPORTED_DOCUMENT_FILE_PATTERN.test(file.name);
}

const PROCESSING_POLL_INITIAL_DELAY_MS = 1_000;
const PROCESSING_POLL_INTERVAL_MS = 2_500;
const PROCESSING_POLL_MAX_INTERVAL_MS = 20_000;

function mergeProcessingStatus(document: Document, snapshot: DocumentProcessingStatus): Document {
    return {
        ...document,
        status: snapshot.status,
        processing_stage: snapshot.processing_stage,
        progress_percent: snapshot.progress_percent,
        processing_detail: snapshot.processing_detail,
        processing_updated_at: snapshot.processing_updated_at,
        last_heartbeat_at: snapshot.last_heartbeat_at,
        is_stalled: snapshot.is_stalled,
        error_code: snapshot.error_code,
        error_message: snapshot.error_message,
        processing_started_at: snapshot.processing_started_at,
        processing_finished_at: snapshot.processing_finished_at,
        parser_name: snapshot.parser_name,
        parser_version: snapshot.parser_version,
        page_count: snapshot.page_count,
        failed_pages: snapshot.failed_pages,
        text_char_count: snapshot.text_char_count,
        ingestion_attempt: snapshot.ingestion_attempt,
        queue_position: snapshot.queue_position,
        estimated_start_at: snapshot.estimated_start_at,
        estimated_finish_at: snapshot.estimated_finish_at,
        eta_seconds: snapshot.eta_seconds,
        healthy_worker_count: snapshot.healthy_worker_count,
        available_capacity: snapshot.available_capacity,
        retryable: snapshot.retryable,
        eta_sample_count: snapshot.eta_sample_count,
        eta_basis: snapshot.eta_basis,
    };
}

function UploadCloudIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.5} className="w-12 h-12 text-steel-300" aria-hidden="true">
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 16.5V9.75m0 0 3 3m-3-3-3 3M6.75 19.5a4.5 4.5 0 0 1-1.41-8.775 5.25 5.25 0 0 1 10.233-2.33 3 3 0 0 1 3.758 3.848A3.752 3.752 0 0 1 18 19.5H6.75Z" />
        </svg>
    );
}

function LinkIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4" aria-hidden="true">
            <path fillRule="evenodd" d="M12.232 4.232a2.5 2.5 0 0 1 3.536 3.536l-1.225 1.224a.75.75 0 0 0 1.061 1.06l1.224-1.224a4 4 0 0 0-5.656-5.656l-3 3a4 4 0 0 0 .225 5.865.75.75 0 0 0 .977-1.138 2.5 2.5 0 0 1-.142-3.667l3-3Zm-6.464 11.535a2.5 2.5 0 0 1-3.536-3.535l1.225-1.224a.75.75 0 0 0-1.06-1.061L1.171 10.17a4 4 0 1 0 5.657 5.657l3-3a4 4 0 0 0-.225-5.865.75.75 0 0 0-.977 1.138 2.5 2.5 0 0 1 .142 3.667l-3 3Z" clipRule="evenodd" />
        </svg>
    );
}

function TagIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4" aria-hidden="true">
            <path fillRule="evenodd" d="M5.5 3A2.5 2.5 0 0 0 3 5.5v2.879a2.5 2.5 0 0 0 .732 1.767l6.5 6.5a2.5 2.5 0 0 0 3.536 0l2.878-2.878a2.5 2.5 0 0 0 0-3.536l-6.5-6.5A2.5 2.5 0 0 0 8.38 3H5.5ZM6 7a1 1 0 1 0 0-2 1 1 0 0 0 0 2Z" clipRule="evenodd" />
        </svg>
    );
}

// ── Status Badge ────────────────────────────────────────────────

function PreviewIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4" aria-hidden="true">
            <path d="M10 3c-4.37 0-7.13 3.42-8.13 5.02a3.66 3.66 0 0 0 0 3.96C2.87 13.58 5.63 17 10 17s7.13-3.42 8.13-5.02a3.66 3.66 0 0 0 0-3.96C17.13 6.42 14.37 3 10 3Zm0 11.5a4.5 4.5 0 1 1 0-9 4.5 4.5 0 0 1 0 9Zm0-1.5a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z" />
        </svg>
    );
}

function DownloadIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4" aria-hidden="true">
            <path d="M10.75 2.75a.75.75 0 0 0-1.5 0v8.614L6.295 8.235a.75.75 0 1 0-1.09 1.03l4.25 4.5a.75.75 0 0 0 1.09 0l4.25-4.5a.75.75 0 0 0-1.09-1.03l-2.955 3.129V2.75Z" />
            <path d="M3.5 12.75a.75.75 0 0 0-1.5 0v2.5A2.75 2.75 0 0 0 4.75 18h10.5A2.75 2.75 0 0 0 18 15.25v-2.5a.75.75 0 0 0-1.5 0v2.5c0 .69-.56 1.25-1.25 1.25H4.75c-.69 0-1.25-.56-1.25-1.25v-2.5Z" />
        </svg>
    );
}

function CloseIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4" aria-hidden="true">
            <path d="M6.28 5.22a.75.75 0 0 0-1.06 1.06L8.94 10l-3.72 3.72a.75.75 0 1 0 1.06 1.06L10 11.06l3.72 3.72a.75.75 0 1 0 1.06-1.06L11.06 10l3.72-3.72a.75.75 0 0 0-1.06-1.06L10 8.94 6.28 5.22Z" />
        </svg>
    );
}

function StatusBadge({ status, t }: { status: string; t: (key: string) => string }) {
    const config: Record<string, { labelKey: string; statusClass: string }> = {
        pending: { labelKey: "kb.statusPending", statusClass: "pending" },
        processing: { labelKey: "kb.statusProcessing", statusClass: "processing" },
        ready: { labelKey: "kb.statusReady", statusClass: "ready" },
        error: { labelKey: "kb.statusError", statusClass: "error" },
    };
    const { labelKey, statusClass } = config[status] || config.pending;
    return (
        <span className={`knowledge-status knowledge-status--${statusClass}`}>
            <span className="knowledge-status__dot" aria-hidden="true" />
            {t(labelKey)}
        </span>
    );
}

function getProcessingStageLabel(stage: string | null | undefined, t: (key: string) => string): string {
    const normalized = stage?.trim().toLowerCase().replace(/[\s-]+/g, "_") ?? "";
    const stageKeys: Record<string, string> = {
        queued: "kb.stageQueued",
        pending: "kb.stageQueued",
        uploading: "kb.stageUploading",
        downloading: "kb.stageDownloading",
        preflight: "kb.stageAnalyzing",
        analyzing: "kb.stageAnalyzing",
        analysing: "kb.stageAnalyzing",
        parsing: "kb.stageExtracting",
        extracting: "kb.stageExtracting",
        extracting_native: "kb.stageExtracting",
        native_text: "kb.stageExtracting",
        ocr: "kb.stageOcr",
        chunking: "kb.stageChunking",
        embedding: "kb.stageEmbedding",
        indexing: "kb.stageIndexing",
        storing: "kb.stageIndexing",
        finalizing: "kb.stageFinalizing",
        finalizing_extraction: "kb.stageFinalizing",
        publishing: "kb.stagePublishing",
    };
    return t(stageKeys[normalized] ?? "kb.stageProcessing");
}

function getFailureGuidance(errorCode: string | null | undefined, t: (key: string) => string): string {
    const code = errorCode?.trim().toUpperCase() ?? "";
    if (code.includes("TIMEOUT")) return t("kb.errorTimeoutGuidance");
    if (code.includes("ORIGINAL_FILE_UNAVAILABLE")) return t("kb.errorOriginalFileGuidance");
    if (code.includes("NO_EXTRACTABLE_TEXT") || code.includes("NO_INDEXABLE_TEXT") || code.includes("EMPTY_DOCUMENT")) {
        return t("kb.errorNoTextGuidance");
    }
    if (code.includes("FILE_TOO_LARGE") || code.includes("EXTRACTED_TEXT_TOO_LARGE")) {
        return t("kb.errorFileSizeGuidance");
    }
    if (code.includes("DOCUMENT_PARSE_FAILED") || code.includes("PARSER_CONFIGURATION_ERROR")) {
        return t("kb.errorParserGuidance");
    }
    if (code.includes("EMBEDDING_FAILED") || code.includes("CHUNK_STORAGE_FAILED")) {
        return t("kb.errorIndexingGuidance");
    }
    if (code.includes("INTERRUPT") || code.includes("WORKER")) return t("kb.errorInterruptedGuidance");
    return t("kb.errorGenericGuidance");
}

function getSafeProcessingErrorMessage(message: string | null | undefined, t: (key: string) => string): string {
    const normalized = message?.replace(/\s+/g, " ").trim() ?? "";
    if (!normalized) return t("kb.processingFailed");

    // The API is expected to persist a user-safe message. Keep a defensive
    // boundary here so an accidental traceback or server path is not rendered.
    const looksInternal = /traceback|\bfile\s+["'][^"']+\.py|\/(?:app|usr|home)\/|[a-z]:\\.*\.py|\bat\s+\w+[.(]/i;
    if (looksInternal.test(normalized)) return t("kb.processingFailed");
    return normalized.length > 400 ? `${normalized.slice(0, 397)}...` : normalized;
}

function formatDuration(seconds: number, t: (key: string) => string): string {
    const bounded = Math.max(0, Math.ceil(seconds));
    if (bounded < 60) return t("kb.durationSeconds").replace("{n}", String(bounded));
    if (bounded < 3_600) {
        return t("kb.durationMinutes").replace("{n}", String(Math.ceil(bounded / 60)));
    }
    return t("kb.durationHours").replace("{n}", String(Math.ceil(bounded / 3_600)));
}

function useProcessingClock(enabled: boolean): number {
    const [nowMs, setNowMs] = useState(0);

    useEffect(() => {
        if (!enabled) return undefined;
        const refresh = () => setNowMs(Date.now());
        const initialFrame = window.requestAnimationFrame(refresh);
        const interval = window.setInterval(refresh, 5_000);
        return () => {
            window.cancelAnimationFrame(initialFrame);
            window.clearInterval(interval);
        };
    }, [enabled]);

    return nowMs;
}

function ProcessingDetails({
    doc,
    t,
    onRetry,
    retrying = false,
}: {
    doc: Document;
    t: (key: string) => string;
    onRetry?: () => void;
    retrying?: boolean;
}) {
    const isActive = doc.status === "pending" || doc.status === "processing";
    const nowMs = useProcessingClock(isActive);

    if (isActive) {
        const waitingForWorker = doc.status === "pending"
            && doc.eta_basis === "no_healthy_worker";
        const progress = typeof doc.progress_percent === "number"
            ? Math.min(100, Math.max(0, Math.round(doc.progress_percent)))
            : null;
        const detail = doc.processing_detail ?? {};
        const pagesCompleted = detail.pages_completed;
        const pagesTotal = detail.pages_total ?? doc.page_count ?? undefined;
        const hasPageProgress = typeof pagesCompleted === "number"
            && typeof pagesTotal === "number"
            && pagesTotal > 0;
        const hasPageMix = typeof detail.native_pages === "number"
            && typeof detail.ocr_pages === "number";
        const startedAt = doc.processing_started_at
            ? new Date(doc.processing_started_at).getTime()
            : null;
        const elapsedSeconds = startedAt && Number.isFinite(startedAt) && nowMs > 0
            ? Math.max(0, Math.floor((nowMs - startedAt) / 1000))
            : null;
        const heartbeatAt = doc.last_heartbeat_at
            ? new Date(doc.last_heartbeat_at).getTime()
            : null;
        const heartbeatSecondsAgo = heartbeatAt && Number.isFinite(heartbeatAt) && nowMs > 0
            ? Math.max(0, Math.floor((nowMs - heartbeatAt) / 1000))
            : null;
        return (
            <div
                className={`knowledge-processing ${doc.is_stalled ? "knowledge-processing--stalled" : ""}`}
                role="status"
                aria-live="polite"
            >
                <div className="knowledge-processing__head">
                    <span>{getProcessingStageLabel(doc.processing_stage, t)}</span>
                    {progress !== null && <span className="knowledge-processing__percent">{progress}%</span>}
                </div>
                <div
                    className="knowledge-progress"
                    role="progressbar"
                    aria-label={getProcessingStageLabel(doc.processing_stage, t)}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={progress ?? undefined}
                >
                    <span
                        className={`knowledge-progress__bar ${progress === null ? "knowledge-progress__bar--indeterminate" : ""}`}
                        style={progress === null ? undefined : { width: `${progress}%` }}
                    />
                </div>
                <div className="knowledge-processing__meta">
                    {doc.status === "pending" && typeof doc.queue_position === "number" && (
                        <span>{t("kb.queuePosition").replace("{n}", String(doc.queue_position))}</span>
                    )}
                    {hasPageProgress && (
                        <span>
                            {t("kb.pagesProgress")
                                .replace("{done}", String(pagesCompleted))
                                .replace("{total}", String(pagesTotal))}
                        </span>
                    )}
                    {hasPageMix && (
                        <span>
                            {t("kb.pageMix")
                                .replace("{native}", String(detail.native_pages))
                                .replace("{ocr}", String(detail.ocr_pages))}
                        </span>
                    )}
                    {elapsedSeconds !== null && (
                        <span>{t("kb.elapsedSeconds").replace("{n}", String(elapsedSeconds))}</span>
                    )}
                    {heartbeatSecondsAgo !== null && (
                        <span>{t("kb.heartbeatSecondsAgo").replace("{n}", String(heartbeatSecondsAgo))}</span>
                    )}
                    {typeof doc.eta_seconds === "number" ? (
                        <span>
                            {t("kb.estimatedCompletion").replace(
                                "{duration}",
                                formatDuration(doc.eta_seconds, t),
                            )}
                        </span>
                    ) : !waitingForWorker ? (
                        <span>{t("kb.etaEstimating")}</span>
                    ) : null}
                </div>
                {waitingForWorker && (
                    <p className="knowledge-processing__worker-warning">
                        {t("kb.noHealthyWorker")}
                    </p>
                )}
                {doc.is_stalled && (
                    <p className="knowledge-processing__stalled">{t("kb.processingStalled")}</p>
                )}
                <p className="knowledge-processing__note">{t("kb.backgroundProcessingNote")}</p>
            </div>
        );
    }

    if (doc.status === "error") {
        return (
            <div className="knowledge-processing knowledge-processing--error" role="alert">
                <div className="knowledge-processing__error-layout">
                    <div className="knowledge-processing__error-copy">
                        <p className="knowledge-processing__error-title">
                            {getSafeProcessingErrorMessage(doc.error_message, t)}
                        </p>
                        <p className="knowledge-processing__error-guidance">{getFailureGuidance(doc.error_code, t)}</p>
                        {doc.error_code && (
                            <p className="knowledge-processing__error-code">
                                {t("kb.errorCode")}: {doc.error_code}
                            </p>
                        )}
                    </div>
                    {onRetry && (
                        <button
                            type="button"
                            onClick={onRetry}
                            disabled={retrying}
                            className="knowledge-retry"
                        >
                            {retrying && (
                                <span className="knowledge-spinner knowledge-spinner--small" aria-hidden="true" />
                            )}
                            {t(retrying ? "kb.retrying" : "kb.retry")}
                        </button>
                    )}
                </div>
            </div>
        );
    }

    return null;
}

function IngestionOperationsPanel({
    overview,
    unavailable,
    t,
}: {
    overview: IngestionOverview | null;
    unavailable: boolean;
    t: (key: string) => string;
}) {
    if (!overview) {
        return (
            <section className="knowledge-operations knowledge-operations--muted" aria-live="polite">
                <div>
                    <h2>{t("kb.operationsTitle")}</h2>
                    <p>{t(unavailable ? "kb.operationsUnavailable" : "kb.operationsLoading")}</p>
                </div>
            </section>
        );
    }

    const attentionCount = overview.stalled_count + overview.error_count;
    const isActivelyProcessing = overview.active_count > 0;
    const isWaitingWithoutWorker = overview.no_healthy_worker
        && overview.queued_count > 0
        && !isActivelyProcessing;
    const status = attentionCount > 0 || overview.soft_limit_exceeded
        ? "warning"
        : isActivelyProcessing
            ? "processing"
            : isWaitingWithoutWorker
            ? "offline"
            : overview.no_healthy_worker
                ? "idle"
                : "healthy";
    const statusMessageKey = status === "warning"
        ? "kb.operationsStatusMessage.warning"
        : status === "processing"
            ? "kb.operationsStatusMessage.processing"
        : status === "offline"
            ? "kb.operationsStatusMessage.offline"
            : status === "idle"
                ? "kb.operationsStatusMessage.idle"
                : "kb.operationsStatusMessage.healthy";
    const typicalDuration = overview.p50_processing_seconds === null
        ? null
        : formatDuration(overview.p50_processing_seconds, t);
    const durationSummary = typicalDuration === null
        ? t("kb.etaEstimating")
        : t("kb.operationsDurationTypical")
            .replace("{typical}", typicalDuration);
    const mostJobsSummary = overview.p95_processing_seconds === null
        ? null
        : t("kb.operationsDurationMost")
            .replace("{most}", formatDuration(overview.p95_processing_seconds, t));

    return (
        <section
            className={`knowledge-operations knowledge-operations--${status}`}
            aria-labelledby="knowledge-operations-heading"
        >
            <div className="knowledge-operations__head">
                <div className="knowledge-operations__identity">
                    <span className="knowledge-operations__status-dot" aria-hidden="true" />
                    <div>
                        <h2 id="knowledge-operations-heading">{t("kb.operationsTitle")}</h2>
                        <p>{t(statusMessageKey)}</p>
                    </div>
                </div>
                <span className="knowledge-operations__status">
                    {t(`kb.operationsStatus.${status}`)}
                </span>
            </div>
            <details className="knowledge-operations__details">
                <summary>{t("kb.operationsDetails")}</summary>
                <div className="knowledge-operations__details-body">
                    <dl className="knowledge-operations__metrics">
                        <div>
                            <dt>{t("kb.operationsOrgQueue")}</dt>
                            <dd>{overview.organization_queue_depth}/{overview.organization_hard_limit}</dd>
                            <small>
                                {t("kb.operationsGlobalQueue")}: {overview.global_queue_depth}/{overview.global_hard_limit}
                                {overview.oldest_queued_age_seconds !== null && (
                                    <> · {t("kb.operationsOldestQueued")}: {formatDuration(overview.oldest_queued_age_seconds, t)}</>
                                )}
                            </small>
                        </div>
                        <div>
                            <dt>{t("kb.operationsWorkers")}</dt>
                            <dd>{overview.healthy_worker_count}</dd>
                            <small>
                                {t("kb.operationsCapacity")}: {overview.available_capacity}/{overview.total_concurrency}
                                {overview.stale_worker_count > 0 && (
                                    <> · {t("kb.operationsStaleWorkers")}: {overview.stale_worker_count}</>
                                )}
                            </small>
                        </div>
                        <div>
                            <dt>{t("kb.operationsAttention")}</dt>
                            <dd>{overview.stalled_count + overview.error_count}</dd>
                            <small>
                                {t("kb.operationsStalled")}: {overview.stalled_count} · {t("kb.operationsErrors")}: {overview.error_count}
                                {overview.retryable_error_count > 0 && (
                                    <> · {t("kb.operationsRetryable")}: {overview.retryable_error_count}</>
                                )}
                            </small>
                        </div>
                        <div>
                            <dt>{t("kb.operationsDuration")}</dt>
                            <dd>{durationSummary}</dd>
                            <small>
                                {mostJobsSummary && <>{mostJobsSummary} · </>}
                                {t("kb.operationsThroughput").replace("{n}", String(overview.throughput_last_hour))}
                            </small>
                        </div>
                    </dl>
                </div>
            </details>
            {isWaitingWithoutWorker && (
                <p className="knowledge-operations__alert">{t("kb.noHealthyWorker")}</p>
            )}
            {!overview.no_healthy_worker && overview.soft_limit_exceeded && (
                <p className="knowledge-operations__alert">{t("kb.softLimitWarning")}</p>
            )}
        </section>
    );
}

function getApiErrorDetail(error: unknown): string | null {
    const detail = (error as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail;
    if (typeof detail === "string" && detail.trim()) return detail.trim();
    if (Array.isArray(detail)) {
        const messages = detail
            .map((item) => (item && typeof item === "object" && "msg" in item ? String(item.msg) : ""))
            .filter(Boolean);
        if (messages.length > 0) return messages.join("; ");
    }
    if (detail && typeof detail === "object" && "message" in detail && typeof detail.message === "string") {
        return detail.message.trim() || null;
    }
    return null;
}

// ── Date Format ────────────────────────────────────────────────

function formatDate(dateStr: string, locale: "th" | "en"): string {
    const d = new Date(dateStr);
    if (isNaN(d.getTime())) return "-";
    return d.toLocaleDateString(locale === "th" ? "th-TH" : "en-US", {
        day: "numeric",
        month: "short",
        year: "numeric",
    });
}

function formatFileSize(bytes: number | null | undefined, locale: "th" | "en"): string | null {
    if (!bytes || bytes <= 0) return null;
    const units = ["B", "KB", "MB", "GB"];
    const unitIndex = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    const value = bytes / (1024 ** unitIndex);
    const formatter = new Intl.NumberFormat(locale === "th" ? "th-TH" : "en-US", {
        maximumFractionDigits: value >= 10 || unitIndex === 0 ? 0 : 1,
    });
    return `${formatter.format(value)} ${units[unitIndex]}`;
}

function getDocumentType(doc: Document): string {
    if (doc.mime_type === "application/pdf") return "PDF";
    if (doc.mime_type?.startsWith("image/")) return doc.mime_type.split("/")[1]?.toUpperCase() || "IMAGE";
    const extension = doc.name.split(".").pop();
    return extension && extension !== doc.name ? extension.toUpperCase() : "DOC";
}

type KnowledgeStatusFilter = "all" | "ready" | "processing" | "error";
type KnowledgeSort = "newest" | "oldest" | "name" | "status";

// ── Component ───────────────────────────────────────────────────

export default function KnowledgeBasePage() {
    const t = useT();
    const locale = useLocaleStore((state) => state.locale);
    const [documents, setDocuments] = useState<Document[]>([]);
    const [bots, setBots] = useState<Bot[]>([]);
    const [loading, setLoading] = useState(true);
    const [loadError, setLoadError] = useState(false);
    const [searchQuery, setSearchQuery] = useState("");
    const [statusFilter, setStatusFilter] = useState<KnowledgeStatusFilter>("all");
    const [sortOrder, setSortOrder] = useState<KnowledgeSort>("newest");
    const [uploading, setUploading] = useState(false);
    const [retryingDocIds, setRetryingDocIds] = useState<Set<string>>(new Set());
    const [ingestionOverview, setIngestionOverview] = useState<IngestionOverview | null>(null);
    const [ingestionOverviewUnavailable, setIngestionOverviewUnavailable] = useState(false);
    const [deleteConfirm, setDeleteConfirm] = useState<string | null>(null);
    const [deletingDocId, setDeletingDocId] = useState<string | null>(null);
    const [previewDocId, setPreviewDocId] = useState<string | null>(null);
    const [linkDocId, setLinkDocId] = useState<string | null>(null);
    const [linkSelection, setLinkSelection] = useState<Set<string>>(new Set());
    const [linkSaving, setLinkSaving] = useState(false);
    const fileInputRef = useRef<HTMLInputElement>(null);
    const tagDialogRef = useRef<HTMLDivElement>(null);
    const linkDialogRef = useRef<HTMLDivElement>(null);
    const deleteConfirmButtonRef = useRef<HTMLButtonElement>(null);
    const deleteTriggerRef = useRef<HTMLButtonElement>(null);
    const deleteTriggerIdRef = useRef<string | null>(null);
    const restoreDeleteFocusRef = useRef(false);

    // Tag state
    const [allTags, setAllTags] = useState<string[]>([]);
    const [selectedTag, setSelectedTag] = useState<string | null>(null);
    const [tagManagerOpen, setTagManagerOpen] = useState(false);
    const [editTagDocId, setEditTagDocId] = useState<string | null>(null);
    const [editTagInput, setEditTagInput] = useState("");
    const [editTags, setEditTags] = useState<string[]>([]);
    const [tagSaving, setTagSaving] = useState(false);
    const tagSavingRef = useRef(tagSaving);
    const linkSavingRef = useRef(linkSaving);
    tagSavingRef.current = tagSaving;
    linkSavingRef.current = linkSaving;

    // Tag rename state
    const [renameTag, setRenameTag] = useState<string | null>(null);
    const [renameTagInput, setRenameTagInput] = useState("");
    const [renameTagSaving, setRenameTagSaving] = useState(false);

    const user = useAuthStore((s) => s.user);
    const toast = useToastStore((s) => s.addToast);
    const activeOrgId = useOrgStore((s) => s.activeOrgId);
    const isOrgAdmin = useOrgStore((s) => s.activeOrgRole) === "admin";
    const orgId = (activeOrgId ?? user?.organization_id ?? import.meta.env.VITE_DEFAULT_ORG_ID) as string;

    useEffect(() => {
        const focusFrame = window.requestAnimationFrame(() => {
            if (deleteConfirm) {
                deleteConfirmButtonRef.current?.focus();
            } else if (restoreDeleteFocusRef.current) {
                deleteTriggerRef.current?.focus();
                restoreDeleteFocusRef.current = false;
            }
        });
        return () => window.cancelAnimationFrame(focusFrame);
    }, [deleteConfirm]);

    // ── Load documents ──────────────────────────────────────────
    useEffect(() => {
        if (!editTagDocId && !linkDocId) return;
        const previousOverflow = document.body.style.overflow;
        const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
        const dialog = editTagDocId ? tagDialogRef.current : linkDialogRef.current;
        const focusableSelector = "button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [href], [tabindex]:not([tabindex='-1'])";
        const focusableElements = () => Array.from(dialog?.querySelectorAll<HTMLElement>(focusableSelector) ?? []);
        const handleModalKeyDown = (event: KeyboardEvent) => {
            if (event.key === "Escape") {
                if (editTagDocId && !tagSavingRef.current) setEditTagDocId(null);
                if (linkDocId && !linkSavingRef.current) setLinkDocId(null);
                return;
            }
            if (event.key !== "Tab") return;
            const elements = focusableElements();
            if (elements.length === 0) {
                event.preventDefault();
                return;
            }
            const first = elements[0];
            const last = elements[elements.length - 1];
            if (event.shiftKey && document.activeElement === first) {
                event.preventDefault();
                last.focus();
            } else if (!event.shiftKey && document.activeElement === last) {
                event.preventDefault();
                first.focus();
            }
        };
        const focusFrame = window.requestAnimationFrame(() => {
            if (dialog && !dialog.contains(document.activeElement)) focusableElements()[0]?.focus();
        });
        document.body.style.overflow = "hidden";
        document.addEventListener("keydown", handleModalKeyDown);
        return () => {
            window.cancelAnimationFrame(focusFrame);
            document.body.style.overflow = previousOverflow;
            document.removeEventListener("keydown", handleModalKeyDown);
            previousFocus?.focus();
        };
    }, [editTagDocId, linkDocId]);

    const loadDocuments = useCallback(async (showLoading = true) => {
        if (!orgId) {
            if (showLoading) setLoading(false);
            return false;
        }
        if (showLoading) {
            setLoading(true);
            setLoadError(false);
        }
        try {
            const res = await documentsApi.list(orgId);
            setDocuments(res.data);
            setLoadError(false);
            return true;
        } catch (err) {
            console.error("[Knowledge] Failed to load documents:", err);
            if (showLoading) setLoadError(true);
            return false;
        } finally {
            if (showLoading) setLoading(false);
        }
    }, [orgId]);

    const loadBots = useCallback(async () => {
        if (!orgId) return;
        try {
            const res = await botsApi.list(orgId);
            setBots(res.data);
        } catch (err) {
            console.error("[Knowledge] Failed to load bots:", err);
        }
    }, [orgId]);

    const loadTags = useCallback(async () => {
        if (!orgId) return;
        try {
            const res = await documentsApi.listTags(orgId);
            setAllTags(res.data.tags);
        } catch (err) {
            console.error("[Knowledge] Failed to load tags:", err);
        }
    }, [orgId]);

    const loadIngestionOverview = useCallback(async () => {
        if (!orgId || !isOrgAdmin) return;
        try {
            const response = await documentsApi.getIngestionOverview(orgId);
            setIngestionOverview(response.data);
            setIngestionOverviewUnavailable(false);
        } catch (err) {
            console.error("[Knowledge] Failed to load ingestion overview:", err);
            setIngestionOverviewUnavailable(true);
        }
    }, [isOrgAdmin, orgId]);

    const openLinkModal = (doc: Document) => {
        setLinkDocId(doc.id);
        setLinkSelection(new Set(doc.bot_ids || []));
    };

    const toggleBotSelection = (botId: string) => {
        setLinkSelection((prev) => {
            const next = new Set(prev);
            if (next.has(botId)) next.delete(botId);
            else next.add(botId);
            return next;
        });
    };

    const handleSaveLinks = async () => {
        if (!linkDocId || !orgId) return;
        setLinkSaving(true);
        try {
            const nextBotIds = Array.from(linkSelection);
            await documentsApi.linkBots(linkDocId, orgId, nextBotIds);
            setDocuments((current) => current.map((document) => (
                document.id === linkDocId ? { ...document, bot_ids: nextBotIds } : document
            )));
            setLinkDocId(null);
            await loadDocuments(false);
        } catch (err) {
            console.error("[Knowledge] Link bots failed:", err);
            toast("error", t("kb.linkFailed"));
        } finally {
            setLinkSaving(false);
        }
    };

    // ── Tag edit handlers ───────────────────────────────────────
    const openTagModal = (doc: Document) => {
        setEditTagDocId(doc.id);
        setEditTags(doc.tags || []);
        setEditTagInput("");
    };

    const handleAddTag = () => {
        const tag = editTagInput.trim();
        if (tag && !editTags.includes(tag)) {
            setEditTags((prev) => [...prev, tag]);
        }
        setEditTagInput("");
    };

    const handleRemoveTag = (tag: string) => {
        setEditTags((prev) => prev.filter((t) => t !== tag));
    };

    const handleSaveTags = async () => {
        if (!editTagDocId || !orgId) return;
        setTagSaving(true);
        try {
            await documentsApi.updateTags(editTagDocId, orgId, editTags);
            setDocuments((current) => current.map((document) => (
                document.id === editTagDocId ? { ...document, tags: editTags } : document
            )));
            setAllTags((current) => Array.from(new Set([...current, ...editTags])));
            setEditTagDocId(null);
            await loadDocuments(false);
            await loadTags();
        } catch (err) {
            console.error("[Knowledge] Save tags failed:", err);
            toast("error", t("kb.tagsFailed"));
        } finally {
            setTagSaving(false);
        }
    };

    const handleRenameTag = async () => {
        if (!renameTag || !orgId) return;
        const newName = renameTagInput.trim();
        if (!newName || newName === renameTag) { setRenameTag(null); return; }
        setRenameTagSaving(true);
        try {
            await documentsApi.renameTag(orgId, renameTag, newName);
            setDocuments((current) => current.map((document) => ({
                ...document,
                tags: Array.from(new Set(
                    (document.tags ?? []).map((tag) => tag === renameTag ? newName : tag),
                )),
            })));
            setAllTags((current) => Array.from(new Set(
                current.map((tag) => tag === renameTag ? newName : tag),
            )));
            if (selectedTag === renameTag) setSelectedTag(newName);
            setRenameTag(null);
            await loadDocuments(false);
            await loadTags();
        } catch {
            toast("error", t("kb.renameTagFailed"));
        } finally {
            setRenameTagSaving(false);
        }
    };

    useEffect(() => {
        loadDocuments();
        loadBots();
        loadTags();
    }, [loadDocuments, loadBots, loadTags]);

    const activeProcessingKey = documents
        .filter((document) => document.status === "pending" || document.status === "processing")
        .map((document) => document.id)
        .sort()
        .join(",");

    useEffect(() => {
        if (!isOrgAdmin || !orgId) {
            setIngestionOverview(null);
            setIngestionOverviewUnavailable(false);
            return;
        }
        setIngestionOverview(null);
        setIngestionOverviewUnavailable(false);
        void loadIngestionOverview();
        const refreshInterval = activeProcessingKey ? 10_000 : 30_000;
        const interval = window.setInterval(() => {
            void loadIngestionOverview();
        }, refreshInterval);
        return () => window.clearInterval(interval);
    }, [activeProcessingKey, isOrgAdmin, loadIngestionOverview, orgId]);

    // Background ingestion can outlive both the upload request and this page.
    // Poll lightweight per-document status only while work is active. A full
    // refresh happens once when a document reaches a terminal state so that
    // storage size and other list-only metadata are reconciled.
    useEffect(() => {
        if (!orgId || !activeProcessingKey) return;

        const documentIds = activeProcessingKey.split(",");
        let cancelled = false;
        let timer: ReturnType<typeof setTimeout> | undefined;
        let consecutiveFailures = 0;

        const schedule = (delayMs: number) => {
            timer = setTimeout(poll, delayMs);
        };

        const poll = async () => {
            const result = await documentsApi.getStatuses(documentIds, orgId)
                .then((response) => response.data)
                .catch(() => [] as DocumentProcessingStatus[]);
            if (cancelled) return;
            const snapshots = result;

            if (snapshots.length > 0) {
                consecutiveFailures = 0;
                const snapshotsById = new Map(snapshots.map((snapshot) => [snapshot.id, snapshot]));
                setDocuments((current) => current.map((document) => {
                    const snapshot = snapshotsById.get(document.id);
                    return snapshot ? mergeProcessingStatus(document, snapshot) : document;
                }));
            } else {
                consecutiveFailures += 1;
            }

            const reachedTerminalState = snapshots.some(
                (snapshot) => snapshot.status !== "pending" && snapshot.status !== "processing",
            );
            if (reachedTerminalState) {
                await loadDocuments(false);
                return;
            }

            if (!cancelled) {
                const retryDelay = snapshots.length > 0
                    ? PROCESSING_POLL_INTERVAL_MS
                    : Math.min(
                        PROCESSING_POLL_MAX_INTERVAL_MS,
                        PROCESSING_POLL_INTERVAL_MS * (2 ** consecutiveFailures),
                    );
                schedule(retryDelay);
            }
        };

        schedule(PROCESSING_POLL_INITIAL_DELAY_MS);
        return () => {
            cancelled = true;
            if (timer) clearTimeout(timer);
        };
    }, [activeProcessingKey, loadDocuments, orgId]);

    // ── Upload handler ──────────────────────────────────────────
    const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0];
        if (!file || !orgId) return;

        if (!isSupportedDocumentFile(file)) {
            toast("error", t("kb.onlyPdfWarning"));
            e.target.value = "";
            return;
        }
        if (file.size > MAX_DOCUMENT_FILE_SIZE_BYTES) {
            toast("error", t("kb.fileTooLarge"));
            e.target.value = "";
            return;
        }

        setUploading(true);
        try {
            await documentsApi.upload(file, [], orgId);
            const refreshed = await loadDocuments(false);
            if (!refreshed) toast("success", t("kb.uploadQueued"));
        } catch (err: unknown) {
            console.error("[Knowledge] Upload failed:", err);
            const detail = getApiErrorDetail(err);
            if (detail?.toLowerCase().includes("no extractable text")) {
                toast("error", t("kb.scannedPdfError"));
            } else {
                toast("error", detail || t("kb.uploadFailed"), 8_000);
            }
        } finally {
            setUploading(false);
            if (fileInputRef.current) fileInputRef.current.value = "";
        }
    };

    // ── Delete handler ──────────────────────────────────────────
    const handleDelete = async (docId: string) => {
        if (!orgId || deletingDocId) return;
        setDeletingDocId(docId);
        try {
            await documentsApi.delete(docId, orgId);
            setDeleteConfirm(null);
            setDocuments((current) => current.filter((document) => document.id !== docId));
        } catch (err) {
            console.error("[Knowledge] Delete failed:", err);
            toast("error", t("kb.deleteFailed"));
        } finally {
            setDeletingDocId(null);
        }
    };

    const handleRetry = async (docId: string) => {
        if (!orgId || retryingDocIds.has(docId)) return;
        setRetryingDocIds((current) => new Set(current).add(docId));
        try {
            const response = await documentsApi.retry(docId, orgId);
            setDocuments((current) => current.map((document) => (
                document.id === docId
                    ? {
                        ...document,
                        status: response.data.status,
                        processing_stage: response.data.processing_stage ?? "queued",
                        progress_percent: response.data.progress_percent ?? 0,
                        error_code: null,
                        error_message: null,
                    }
                    : document
            )));
            await loadDocuments(false);
        } catch (err: unknown) {
            console.error("[Knowledge] Retry failed:", err);
            toast("error", getApiErrorDetail(err) || t("kb.retryFailed"), 8_000);
        } finally {
            setRetryingDocIds((current) => {
                const next = new Set(current);
                next.delete(docId);
                return next;
            });
        }
    };

    // ── Drag & Drop ─────────────────────────────────────────────
    const [dragOver, setDragOver] = useState(false);

    const handleDrop = async (e: React.DragEvent) => {
        e.preventDefault();
        setDragOver(false);
        if (uploading) return;
        const file = e.dataTransfer.files?.[0];
        if (!file || !orgId) return;
        if (!isSupportedDocumentFile(file)) {
            toast("warning", t("kb.onlyPdfWarning"));
            return;
        }
        if (file.size > MAX_DOCUMENT_FILE_SIZE_BYTES) {
            toast("error", t("kb.fileTooLarge"));
            return;
        }
        setUploading(true);
        try {
            await documentsApi.upload(file, [], orgId);
            const refreshed = await loadDocuments(false);
            if (!refreshed) toast("success", t("kb.uploadQueued"));
        } catch (err: unknown) {
            console.error("[Knowledge] Drop upload failed:", err);
            const detail = getApiErrorDetail(err);
            if (detail?.toLowerCase().includes("no extractable text")) {
                toast("error", t("kb.scannedPdfError"));
            } else {
                toast("error", detail || t("kb.uploadFailedShort"), 8_000);
            }
        } finally {
            setUploading(false);
        }
    };

    // ── Filtered list ───────────────────────────────────────────
    const statusCounts = {
        all: documents.length,
        ready: documents.filter((document) => document.status === "ready").length,
        processing: documents.filter((document) => document.status === "pending" || document.status === "processing").length,
        error: documents.filter((document) => document.status === "error").length,
    };
    const botNameById = new Map(bots.map((bot) => [bot.id, bot.name]));
    const normalizedSearch = searchQuery.trim().toLocaleLowerCase(locale === "th" ? "th" : "en");
    const filtered = documents
        .filter((document) => {
            const linkedBotNames = (document.bot_ids ?? [])
                .map((botId) => botNameById.get(botId) ?? "")
                .filter(Boolean);
            const searchableText = [
                document.name,
                document.uploader_name ?? "",
                ...(document.tags ?? []),
                ...linkedBotNames,
            ].join(" ").toLocaleLowerCase(locale === "th" ? "th" : "en");
            const matchesSearch = !normalizedSearch || searchableText.includes(normalizedSearch);
            const matchesTag = !selectedTag || (document.tags ?? []).includes(selectedTag);
            const matchesStatus = statusFilter === "all"
                || document.status === statusFilter
                || (statusFilter === "processing" && document.status === "pending");
            return matchesSearch && matchesTag && matchesStatus;
        })
        .sort((a, b) => {
            if (sortOrder === "oldest") return new Date(a.created_at).getTime() - new Date(b.created_at).getTime();
            if (sortOrder === "name") return a.name.localeCompare(b.name, locale === "th" ? "th" : "en", { sensitivity: "base" });
            if (sortOrder === "status") {
                const priority = { error: 0, processing: 1, pending: 2, ready: 3 };
                return priority[a.status] - priority[b.status];
            }
            return new Date(b.created_at).getTime() - new Date(a.created_at).getTime();
        });
    const hasActiveFilters = Boolean(normalizedSearch || selectedTag || statusFilter !== "all");

    const clearFilters = () => {
        setSearchQuery("");
        setSelectedTag(null);
        setStatusFilter("all");
    };

    // ── Render ───────────────────────────────────────────────────
    return (
        <main
            className={`knowledge-index ${dragOver ? "knowledge-index--dragging" : ""}`}
            aria-hidden={editTagDocId || linkDocId || previewDocId ? true : undefined}
            inert={Boolean(editTagDocId || linkDocId || previewDocId)}
            onDragOver={(event) => {
                event.preventDefault();
                if (!uploading && isOrgAdmin) setDragOver(true);
            }}
            onDragLeave={(event) => {
                if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragOver(false);
            }}
            onDrop={isOrgAdmin ? handleDrop : undefined}
        >
            <header className="knowledge-hero">
                <div className="knowledge-hero__copy">
                    <h1>{t("kb.title")}</h1>
                    <p>{t("kb.libraryLead")}</p>
                </div>
                {isOrgAdmin && (
                    <div className="knowledge-upload">
                        <button
                            type="button"
                            onClick={() => fileInputRef.current?.click()}
                            disabled={uploading}
                            className="knowledge-primary-action"
                        >
                            {uploading ? <span className="knowledge-spinner" aria-hidden="true" /> : <PlusIcon />}
                            {uploading ? t("kb.uploading") : t("kb.addCollection")}
                        </button>
                        <p>{t("kb.pdfOnlyNotice")}</p>
                    </div>
                )}
                <input
                    ref={fileInputRef}
                    type="file"
                    accept=".pdf,application/pdf"
                    className="knowledge-visually-hidden"
                    onChange={handleUpload}
                    tabIndex={-1}
                />
            </header>

            <dl className="knowledge-summary" aria-label={t("kb.summaryLabel")} aria-busy={loading}>
                {([
                    ["all", "kb.summaryTotal"],
                    ["ready", "kb.summaryReady"],
                    ["processing", "kb.summaryProcessing"],
                    ["error", "kb.summaryAttention"],
                ] as const).map(([status, labelKey]) => (
                    <div key={status} className={`knowledge-summary__item knowledge-summary__item--${status}`}>
                        <dt><span aria-hidden="true" />{t(labelKey)}</dt>
                        <dd>{loading || loadError ? "—" : statusCounts[status]}</dd>
                    </div>
                ))}
            </dl>

            {isOrgAdmin && (
                <IngestionOperationsPanel
                    overview={ingestionOverview}
                    unavailable={ingestionOverviewUnavailable}
                    t={t}
                />
            )}

            <section className="knowledge-discovery" aria-label={t("kb.discoveryLabel")}>
                <div className="knowledge-discovery__primary">
                    <label className="knowledge-search">
                        <span className="knowledge-visually-hidden">{t("kb.searchLabel")}</span>
                        <span className="knowledge-search__icon" aria-hidden="true"><SearchIcon /></span>
                        <input
                            type="search"
                            placeholder={t("kb.searchPlaceholder")}
                            value={searchQuery}
                            onChange={(event) => setSearchQuery(event.target.value)}
                        />
                    </label>
                    <div className="knowledge-status-filter" role="group" aria-label={t("kb.filterStatusLabel")}>
                        {(["all", "ready", "processing", "error"] as KnowledgeStatusFilter[]).map((status) => (
                            <button
                                key={status}
                                type="button"
                                className={statusFilter === status ? "is-active" : ""}
                                aria-pressed={statusFilter === status}
                                onClick={() => setStatusFilter(status)}
                            >
                                <span>{t(`kb.filterStatus.${status}`)}</span>
                                <strong>{loading || loadError ? "—" : statusCounts[status]}</strong>
                            </button>
                        ))}
                    </div>
                </div>

                <div className="knowledge-discovery__secondary">
                    <label className="knowledge-select-field">
                        <span>{t("kb.filterByTag")}</span>
                        <select value={selectedTag ?? ""} onChange={(event) => setSelectedTag(event.target.value || null)}>
                            <option value="">{t("kb.allTags")}</option>
                            {allTags.map((tag) => <option key={tag} value={tag}>{tag}</option>)}
                        </select>
                    </label>
                    <label className="knowledge-select-field">
                        <span>{t("kb.sortLabel")}</span>
                        <select value={sortOrder} onChange={(event) => setSortOrder(event.target.value as KnowledgeSort)}>
                            <option value="newest">{t("kb.sortNewest")}</option>
                            <option value="oldest">{t("kb.sortOldest")}</option>
                            <option value="name">{t("kb.sortName")}</option>
                            <option value="status">{t("kb.sortStatus")}</option>
                        </select>
                    </label>
                    {isOrgAdmin && allTags.length > 0 && (
                        <button
                            type="button"
                            className="knowledge-secondary-action"
                            aria-expanded={tagManagerOpen}
                            aria-controls="knowledge-tag-manager"
                            onClick={() => setTagManagerOpen((open) => !open)}
                        >
                            <TagIcon />
                            {t("kb.manageTags")}
                        </button>
                    )}
                    {hasActiveFilters && (
                        <button type="button" className="knowledge-clear-action" onClick={clearFilters}>
                            {t("kb.clearFilters")}
                        </button>
                    )}
                </div>

                {tagManagerOpen && isOrgAdmin && (
                    <div id="knowledge-tag-manager" className="knowledge-tag-manager">
                        <div>
                            <h2>{t("kb.manageTags")}</h2>
                            <p>{t("kb.manageTagsDesc")}</p>
                        </div>
                        <ul>
                            {allTags.map((tag) => (
                                <li key={tag}>
                                    {renameTag === tag ? (
                                        <div className="knowledge-tag-manager__edit">
                                            <label>
                                                <span className="knowledge-visually-hidden">{t("kb.renameTag")}</span>
                                                <input
                                                    type="text"
                                                    value={renameTagInput}
                                                    maxLength={MAX_TAG_LENGTH}
                                                    onChange={(event) => setRenameTagInput(event.target.value)}
                                                    onKeyDown={(event) => {
                                                        if (event.key === "Enter") { event.preventDefault(); handleRenameTag(); }
                                                        if (event.key === "Escape") setRenameTag(null);
                                                    }}
                                                    autoFocus
                                                    disabled={renameTagSaving}
                                                    placeholder={t("kb.renameTagPlaceholder")}
                                                />
                                            </label>
                                            <button type="button" onClick={handleRenameTag} disabled={renameTagSaving}>{t("common.save")}</button>
                                            <button type="button" onClick={() => setRenameTag(null)} disabled={renameTagSaving}>{t("common.cancel")}</button>
                                        </div>
                                    ) : (
                                        <>
                                            <span>{tag}</span>
                                            <button
                                                ref={deleteConfirmButtonRef}
                                                type="button"
                                                onClick={() => { setRenameTag(tag); setRenameTagInput(tag); }}
                                                aria-label={`${t("kb.renameTag")}: ${tag}`}
                                            >
                                                {t("kb.renameTag")}
                                            </button>
                                        </>
                                    )}
                                </li>
                            ))}
                        </ul>
                    </div>
                )}
            </section>

            <section className="knowledge-library" aria-labelledby="knowledge-library-heading">
                <div className="knowledge-library__head">
                    <div>
                        <h2 id="knowledge-library-heading">{t("kb.libraryTitle")}</h2>
                        <p aria-live="polite">
                            {loading
                                ? t("kb.loadingDocuments")
                                : loadError
                                    ? t("kb.loadFailedTitle")
                                    : t("kb.resultsCount")
                                        .replace("{shown}", String(filtered.length))
                                        .replace("{total}", String(documents.length))}
                        </p>
                    </div>
                    {selectedTag && <span className="knowledge-active-filter"><TagIcon />{selectedTag}</span>}
                </div>

            {/* Loading */}
            {loading && (
                <div className="knowledge-skeleton" role="status" aria-live="polite">
                    <span className="knowledge-visually-hidden">{t("kb.loadingDocuments")}</span>
                    {[0, 1, 2].map((row) => (
                        <div key={row} className="knowledge-skeleton__row" aria-hidden="true">
                            <span />
                            <span />
                            <span />
                        </div>
                    ))}
                </div>
            )}

            {!loading && loadError && (
                <div className="knowledge-load-error" role="alert">
                    <h3>{t("kb.loadFailedTitle")}</h3>
                    <p>{t("kb.loadFailedDesc")}</p>
                    <button type="button" className="knowledge-secondary-action" onClick={() => loadDocuments()}>
                        {t("kb.reload")}
                    </button>
                </div>
            )}

            {/* Empty State */}
            {!loading && !loadError && filtered.length === 0 && (
                <div className="knowledge-empty">
                    <div className="knowledge-empty__icon" aria-hidden="true"><UploadCloudIcon /></div>
                    <h3>{hasActiveFilters ? t("kb.noResults") : t("kb.empty")}</h3>
                    <p>{hasActiveFilters ? t("kb.noResultsDesc") : t("kb.noDocumentsDesc")}</p>
                    {hasActiveFilters ? (
                        <button type="button" className="knowledge-secondary-action" onClick={clearFilters}>
                            {t("kb.clearFilters")}
                        </button>
                    ) : isOrgAdmin ? (
                        <button
                            type="button"
                            onClick={() => fileInputRef.current?.click()}
                            className="knowledge-primary-action"
                        >
                            <PlusIcon />
                            {t("kb.uploadFirst")}
                        </button>
                    ) : null}
                </div>
            )}

            {/* Document Cards */}
            {!loading && !loadError && filtered.length > 0 && (
                <div className="knowledge-document-index">
                    {filtered.map((doc) => (
                        <div
                            key={doc.id}
                            className={`knowledge-document-row knowledge-document-row--${doc.status}`}
                        >
                            <article className="knowledge-document">
                                <div className="knowledge-document__body">
                                    <div className="knowledge-document__icon" aria-hidden="true">
                                        {doc.mime_type?.startsWith("image/") ? <ImageIcon /> : <DocumentIcon />}
                                    </div>
                                    <div className="knowledge-document__content">
                                        {doc.file_path ? (
                                            <button type="button" onClick={() => setPreviewDocId(doc.id)} className="knowledge-document__name">
                                                {doc.name}
                                            </button>
                                        ) : (
                                            <h3 className="knowledge-document__name knowledge-document__name--static">{doc.name}</h3>
                                        )}
                                        <p className="knowledge-document__meta">
                                            {[getDocumentType(doc), formatFileSize(doc.file_size_bytes ?? doc.storage_bytes, locale), doc.page_count ? t("kb.pageCount").replace("{n}", String(doc.page_count)) : null]
                                                .filter(Boolean)
                                                .join(" · ")}
                                            <span>{t("kb.uploadedBy")} {doc.uploader_name || t("kb.uploaderUnknown")}</span>
                                        </p>
                                        <div className="knowledge-document__details">
                                            <StatusBadge status={doc.status} t={t} />
                                            <span className="knowledge-document__date">
                                                {t("kb.uploadedAt")} <time dateTime={doc.created_at}>{formatDate(doc.created_at, locale)}</time>
                                            </span>
                                            {/* Tags */}
                                            {(doc.tags ?? []).length > 0 && (
                                                <div className="knowledge-document__tags" role="group" aria-label={t("kb.tags")}>
                                                    {(doc.tags ?? []).slice(0, 3).map((tag) => (
                                                        <span
                                                            key={tag}
                                                            className="knowledge-document__tag"
                                                        >
                                                            <TagIcon />
                                                            {tag}
                                                        </span>
                                                    ))}
                                                    {(doc.tags ?? []).length > 3 && (
                                                        <span className="knowledge-document__more">+{(doc.tags ?? []).length - 3}</span>
                                                    )}
                                                </div>
                                            )}
                                            {/* Linked bots (skip deleted bots) */}
                                            {(() => {
                                                const validBots = (doc.bot_ids ?? [])
                                                    .map((bid) => ({ bid, bot: bots.find((x) => x.id === bid) }))
                                                    .filter((x) => x.bot);
                                                if (validBots.length === 0) return null;
                                                return (
                                                    <div className="knowledge-document__bots" role="group" aria-label={t("kb.linkBots")}>
                                                        {validBots.slice(0, 3).map(({ bid, bot }) => (
                                                            <span
                                                                key={bid}
                                                                className="knowledge-document__bot"
                                                                title={bot!.name}
                                                            >
                                                                <span aria-hidden="true" />
                                                                <span className="knowledge-document__bot-name">{bot!.name}</span>
                                                            </span>
                                                        ))}
                                                        {validBots.length > 3 && (
                                                            <span className="knowledge-document__more">
                                                                +{validBots.length - 3}
                                                            </span>
                                                        )}
                                                    </div>
                                                );
                                            })()}
                                        </div>
                                        <ProcessingDetails
                                            doc={doc}
                                            t={t}
                                            onRetry={isOrgAdmin && doc.status === "error" && doc.retryable !== false
                                                ? () => handleRetry(doc.id)
                                                : undefined}
                                            retrying={retryingDocIds.has(doc.id)}
                                        />
                                    </div>
                                </div>

                                {/* Action Buttons */}
                                <div className="knowledge-document__actions" role="group" aria-label={t("kb.actionsFor").replace("{name}", doc.name)}>
                                    {doc.file_path && (
                                        <button
                                            type="button"
                                            className="knowledge-preview-action"
                                            onClick={() => setPreviewDocId(doc.id)}
                                            title={t("kb.preview")}
                                        >
                                            <PreviewIcon />
                                            <span>{t("kb.preview")}</span>
                                        </button>
                                    )}
                                    {/* Edit Tags — Org Admin only */}
                                    {isOrgAdmin && (
                                        <button
                                            type="button"
                                            onClick={() => openTagModal(doc)}
                                            className="knowledge-icon-action"
                                            aria-label={`${t("kb.editTags")}: ${doc.name}`}
                                            data-tooltip={t("kb.editTags")}
                                        >
                                            <TagIcon />
                                        </button>
                                    )}

                                    {/* Link Bots — Org Admin only */}
                                    {isOrgAdmin && (
                                        <button
                                            type="button"
                                            onClick={() => openLinkModal(doc)}
                                            className="knowledge-icon-action"
                                            aria-label={`${t("kb.linkBots")}: ${doc.name}`}
                                            data-tooltip={t("kb.linkBots")}
                                        >
                                            <LinkIcon />
                                        </button>
                                    )}

                                    {/* Download — Org Admin only */}
                                    {isOrgAdmin && doc.file_path && (
                                        <button
                                            type="button"
                                            onClick={async () => {
                                                const downloadWindow = window.open("", "_blank");
                                                try {
                                                    const res = await documentsApi.getPreviewUrl(doc.id, orgId, true);
                                                    if (downloadWindow) {
                                                        downloadWindow.opener = null;
                                                        downloadWindow.location.href = res.data.url;
                                                    } else {
                                                        window.location.assign(res.data.url);
                                                    }
                                                } catch {
                                                    downloadWindow?.close();
                                                    toast("error", t("kb.previewFailed"));
                                                }
                                            }}
                                            className="knowledge-icon-action"
                                            aria-label={`${t("kb.download")}: ${doc.name}`}
                                            data-tooltip={t("kb.download")}
                                        >
                                            <DownloadIcon />
                                        </button>
                                    )}

                                    {/* Delete */}
                                    {isOrgAdmin && (deleteConfirm === doc.id ? (
                                        <div className="knowledge-delete-confirm" role="alert">
                                            <p>{t("kb.deleteConfirm").replace("{name}", doc.name)}</p>
                                            <div>
                                            <button
                                                type="button"
                                                onClick={() => handleDelete(doc.id)}
                                                className="knowledge-danger-action"
                                                disabled={deletingDocId === doc.id}
                                            >
                                                {deletingDocId === doc.id ? t("kb.deleting") : t("common.confirmDelete")}
                                            </button>
                                            <button
                                                type="button"
                                                onClick={() => {
                                                    restoreDeleteFocusRef.current = true;
                                                    setDeleteConfirm(null);
                                                }}
                                                className="knowledge-secondary-action"
                                                disabled={deletingDocId === doc.id}
                                            >
                                                {t("common.cancel")}
                                            </button>
                                            </div>
                                        </div>
                                    ) : (
                                        <button
                                            ref={deleteTriggerIdRef.current === doc.id ? deleteTriggerRef : undefined}
                                            type="button"
                                            onClick={(event) => {
                                                deleteTriggerIdRef.current = doc.id;
                                                deleteTriggerRef.current = event.currentTarget;
                                                setDeleteConfirm(doc.id);
                                            }}
                                            className="knowledge-icon-action knowledge-icon-action--danger"
                                            aria-label={`${t("kb.deleteDoc")}: ${doc.name}`}
                                            data-tooltip={t("kb.deleteDoc")}
                                        >
                                            <TrashIcon />
                                        </button>
                                    ))}
                                </div>
                            </article>
                        </div>
                    ))}

                </div>
            )}

            {dragOver && isOrgAdmin && (
                <div className="knowledge-drop-notice" role="status" aria-live="polite">
                    <UploadCloudIcon />
                    <p>{t("kb.dropHere")}</p>
                </div>
            )}
            </section>

            {/* Upload progress — floating toast (top-right, non-blocking) */}
            {uploading && createPortal(
                <div className="knowledge-upload-status" role="status" aria-live="polite">
                    <div>
                        <span className="knowledge-spinner" aria-hidden="true" />
                        <div>
                            <p>{t("kb.uploadSending")}</p>
                            <span>{t("kb.uploadSendingNote")}</span>
                        </div>
                    </div>
                </div>,
                document.body
            )}

            {/* Edit Tags Modal */}
            {editTagDocId && createPortal(
                <div
                    className="knowledge-modal-backdrop"
                    onClick={() => !tagSaving && setEditTagDocId(null)}
                >
                    <div
                        ref={tagDialogRef}
                        className="knowledge-modal"
                        onClick={(e) => e.stopPropagation()}
                        role="dialog"
                        aria-modal="true"
                        aria-labelledby="knowledge-edit-tags-title"
                    >
                        <div className="knowledge-modal__head">
                            <h3 id="knowledge-edit-tags-title">{t("kb.editTags")}</h3>
                            <p className="text-xs text-steel-400 mt-0.5">{t("kb.tagPlaceholder")}</p>
                            <button type="button" onClick={() => setEditTagDocId(null)} disabled={tagSaving} aria-label={t("common.close")}>
                                <CloseIcon />
                            </button>
                        </div>
                        <div className="knowledge-modal__body">
                            {/* Tag input */}
                            <div className="knowledge-modal__tag-entry">
                                <label>
                                    <span>{t("kb.addTag")}</span>
                                    <input
                                        type="text"
                                        value={editTagInput}
                                        maxLength={MAX_TAG_LENGTH}
                                        onChange={(e) => setEditTagInput(e.target.value)}
                                        onKeyDown={(e) => {
                                            if (e.key === "Enter") { e.preventDefault(); handleAddTag(); }
                                        }}
                                        autoFocus
                                        placeholder={t("kb.tagPlaceholder")}
                                    />
                                </label>
                                <button
                                    type="button"
                                    onClick={handleAddTag}
                                    className="px-3 py-2 bg-brand-400 text-steel-900 rounded-xl text-sm font-bold hover:bg-brand-500 transition-colors cursor-pointer"
                                >
                                    {t("kb.addTag")}
                                </button>
                            </div>
                            {/* Existing tag suggestions */}
                            {allTags.filter((t) => !editTags.includes(t)).length > 0 && (
                                <div className="mb-3">
                                    <p className="text-[11px] text-steel-400 mb-1.5">{t("kb.existingTags")}</p>
                                    <div className="knowledge-modal__tag-suggestions flex flex-wrap gap-1.5">
                                        {allTags.filter((t) => !editTags.includes(t)).map((tag) => (
                                            <button
                                                type="button"
                                                key={tag}
                                                onClick={() => setEditTags((prev) => [...prev, tag])}
                                                className="knowledge-modal__tag-suggestion inline-flex items-center gap-1 text-xs text-brand-700 bg-brand-50 border border-brand-200 px-2.5 py-1 rounded-full hover:bg-brand-100 transition-colors cursor-pointer"
                                            >
                                                <PlusIcon />
                                                {tag}
                                            </button>
                                        ))}
                                    </div>
                                </div>
                            )}
                            {/* Current tags on this document */}
                            <div>
                                <p className="text-[11px] text-steel-400 mb-1.5">{t("kb.currentTags")}</p>
                                <div className="flex flex-wrap gap-2 min-h-[32px]">
                                    {editTags.length === 0 && (
                                        <span className="text-xs text-steel-400 italic">{t("kb.noTags")}</span>
                                    )}
                                    {editTags.map((tag) => (
                                        <span
                                            key={tag}
                                            className="knowledge-modal__current-tag inline-flex items-center gap-1 text-xs text-steel-700 bg-steel-100 border border-steel-200 px-2.5 py-1 rounded-full"
                                        >
                                            <span className="knowledge-modal__current-tag-name">{tag}</span>
                                            <button
                                                type="button"
                                                onClick={() => handleRemoveTag(tag)}
                                                className="text-steel-400 hover:text-red-500 cursor-pointer ml-0.5"
                                                aria-label={`${t("common.delete")}: ${tag}`}
                                            >
                                                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor" className="w-3 h-3" aria-hidden="true">
                                                    <path d="M5.28 4.22a.75.75 0 0 0-1.06 1.06L6.94 8l-2.72 2.72a.75.75 0 1 0 1.06 1.06L8 9.06l2.72 2.72a.75.75 0 1 0 1.06-1.06L9.06 8l2.72-2.72a.75.75 0 0 0-1.06-1.06L8 6.94 5.28 4.22Z" />
                                                </svg>
                                            </button>
                                        </span>
                                    ))}
                                </div>
                            </div>
                        </div>
                        <div className="knowledge-modal__footer">
                            <button
                                type="button"
                                onClick={() => setEditTagDocId(null)}
                                disabled={tagSaving}
                                className="px-4 py-2 text-sm text-steel-600 hover:text-steel-900 cursor-pointer disabled:opacity-50"
                            >
                                {t("common.cancel")}
                            </button>
                            <button
                                type="button"
                                onClick={handleSaveTags}
                                disabled={tagSaving}
                                className="px-4 py-2 bg-brand-400 text-steel-900 rounded-full text-sm font-bold hover:bg-brand-500 transition-colors cursor-pointer disabled:opacity-50"
                            >
                                {tagSaving ? t("kb.saving") : t("common.save")}
                            </button>
                        </div>
                    </div>
                </div>,
                document.body
            )}

            {/* Link Bots Modal */}
            {linkDocId && createPortal(
                <div
                    className="knowledge-modal-backdrop"
                    onClick={() => !linkSaving && setLinkDocId(null)}
                >
                    <div
                        ref={linkDialogRef}
                        className="knowledge-modal knowledge-modal--scrollable"
                        onClick={(e) => e.stopPropagation()}
                        role="dialog"
                        aria-modal="true"
                        aria-labelledby="knowledge-link-bots-title"
                    >
                        <div className="knowledge-modal__head">
                            <h3 id="knowledge-link-bots-title">{t("kb.linkModalTitle")}</h3>
                            <p className="text-xs text-steel-400 mt-0.5">{t("kb.linkModalDesc")}</p>
                            <button type="button" onClick={() => setLinkDocId(null)} disabled={linkSaving} aria-label={t("common.close")}>
                                <CloseIcon />
                            </button>
                        </div>
                        <div className="knowledge-modal__body knowledge-modal__body--list">
                            {bots.length === 0 ? (
                                <div className="py-10 text-center text-sm text-steel-400">{t("kb.noBots")}</div>
                            ) : (
                                <ul className="divide-y divide-steel-100">
                                    {bots.map((b, index) => {
                                        const checked = linkSelection.has(b.id);
                                        return (
                                            <li key={b.id}>
                                                <label className="flex items-center gap-3 px-3 py-2.5 hover:bg-steel-50 rounded-lg cursor-pointer">
                                                    <input
                                                        type="checkbox"
                                                        autoFocus={index === 0}
                                                        checked={checked}
                                                        onChange={() => toggleBotSelection(b.id)}
                                                        className="w-4 h-4 accent-brand-500 cursor-pointer"
                                                    />
                                                    <div className="min-w-0 flex-1">
                                                        <p className="text-sm font-medium text-steel-800 truncate">{b.name}</p>
                                                        {b.description && (
                                                            <p className="text-xs text-steel-400 truncate">{b.description}</p>
                                                        )}
                                                    </div>
                                                    {!b.is_active && (
                                                        <span className="text-[10px] text-steel-400 bg-steel-100 px-1.5 py-0.5 rounded">
                                                            {t("bots.inactive")}
                                                        </span>
                                                    )}
                                                </label>
                                            </li>
                                        );
                                    })}
                                </ul>
                            )}
                        </div>
                        <div className="knowledge-modal__footer">
                            <button
                                type="button"
                                onClick={() => setLinkDocId(null)}
                                disabled={linkSaving}
                                className="px-4 py-2 text-sm text-steel-600 hover:text-steel-900 cursor-pointer disabled:opacity-50"
                            >
                                {t("common.cancel")}
                            </button>
                            <button
                                type="button"
                                onClick={handleSaveLinks}
                                disabled={linkSaving}
                                className="px-4 py-2 bg-brand-400 text-steel-900 rounded-full text-sm font-bold hover:bg-brand-500 transition-colors cursor-pointer disabled:opacity-50"
                            >
                                {linkSaving ? t("kb.saving") : t("common.save")}
                            </button>
                        </div>
                    </div>
                </div>,
                document.body
            )}

            {/* Document Preview Modal — portal to body for perfect centering */}
            {previewDocId && createPortal(
                <DocumentViewer
                    documentId={previewDocId}
                    organizationId={orgId}
                    showActions={isOrgAdmin}
                    onClose={() => setPreviewDocId(null)}
                />,
                document.body
            )}
        </main>
    );
}
