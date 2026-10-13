/**
 * InboxPage — Unified Chat Session Management
 *
 * Two-panel layout:
 * - Left: Session list with search, status badges, and platform icons
 * - Right: Chat messages view with status controls
 *
 * API: inboxApi (endpoints.ts)
 */

import { useState, useEffect, useCallback, useRef } from "react";
import { inboxApi } from "../api/endpoints";
import { useAuthStore } from "../store/authStore";
import { useOrgStore } from "../store/orgStore";
import { useT } from "../i18n";
import DocumentViewer from "../components/DocumentViewer";
import "./InboxPage.css";

// ── Types ───────────────────────────────────────────────────────

interface Session {
    id: string;
    organization_id: string;
    bot_id: string | null;
    platform_user_id: string | null;
    platform_source: string;
    status: string;
    started_at: string | null;
    last_message_at: string | null;
    user_name: string | null;
}

interface SourceRef {
    document_id: string;
    document_name?: string;
    chunk_id: string;
    chunk_index: number;
    page_start: number | null;
    page_end: number | null;
    score: number;
}

interface Message {
    id: string;
    session_id: string;
    organization_id: string;
    role: string;
    content: string;
    metadata: { notices?: { code: string; message: string }[]; sources?: SourceRef[]; [key: string]: unknown } | null;
    created_at: string;
}

// ── Icons ───────────────────────────────────────────────────────

function SearchIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
            <path fillRule="evenodd" d="M9 3.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11ZM2 9a7 7 0 1 1 12.452 4.391l3.328 3.329a.75.75 0 1 1-1.06 1.06l-3.329-3.328A7 7 0 0 1 2 9Z" clipRule="evenodd" />
        </svg>
    );
}

// ── Platform Badge ───────────────────────────────────────────────

function PlatformBadge({ source }: { source: string }) {
    if (source === "line") {
        return (
            <span className="inline-flex items-center justify-center w-5 h-5 rounded-md bg-emerald-500 text-white text-[9px] font-bold shrink-0">
                L
            </span>
        );
    }
    if (source === "web") {
        return (
            <span className="inline-flex items-center justify-center w-5 h-5 rounded-md bg-blue-500 text-white shrink-0">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor" className="w-3 h-3">
                    <path d="M8 1a7 7 0 1 0 0 14A7 7 0 0 0 8 1Zm-.75 1.56a5.5 5.5 0 0 0-4.69 4.69H4.5a.75.75 0 0 0 0-1.5H2.56c.27-.72.67-1.37 1.17-1.93L4.5 5.09a.75.75 0 1 0 1.06-1.06l-.77-.77a5.53 5.53 0 0 1 2.46-.7ZM9.5 3.09a5.53 5.53 0 0 1 2.46.7l-.77.77a.75.75 0 1 0 1.06 1.06l.77-.76a5.5 5.5 0 0 1 1.17 1.93H12.5a.75.75 0 0 0 0 1.5h1.94a5.5 5.5 0 0 1-4.69 4.69V11.5a.75.75 0 0 0-1.5 0v1.94a5.5 5.5 0 0 1-4.69-4.69H4.5a.75.75 0 0 0 0-1.5H2.56A5.5 5.5 0 0 1 7.25 2.56V4.5a.75.75 0 0 0 1.5 0V3.09Z" />
                </svg>
            </span>
        );
    }
    return (
        <span className="inline-flex items-center justify-center w-5 h-5 rounded-md bg-steel-400 text-white text-[9px] font-bold shrink-0">
            API
        </span>
    );
}

// ── Helpers ──────────────────────────────────────────────────────

function statusConfig(status: string) {
    switch (status) {
        case "active":
            return { labelKey: "inbox.statusActive", className: "bg-emerald-50 text-emerald-600", dot: "bg-emerald-500" };
        case "human_takeover":
            return { labelKey: "inbox.statusTakeover", className: "bg-amber-50 text-amber-600", dot: "bg-amber-500" };
        case "helped":
            return { labelKey: "inbox.statusHelped", className: "bg-blue-50 text-blue-600", dot: "bg-blue-500" };
        case "resolved":
            return { labelKey: "inbox.statusResolved", className: "bg-steel-100 text-steel-500", dot: "bg-steel-400" };
        default:
            return { labelKey: status, className: "bg-steel-100 text-steel-500", dot: "bg-steel-400" };
    }
}

interface TimeAgoLabels { justNow: string; minutesAgo: string; hoursAgo: string; daysAgo: string; }

function timeAgo(dateStr: string | null, labels: TimeAgoLabels): string {
    if (!dateStr) return "—";
    const parsed = new Date(dateStr).getTime();
    if (isNaN(parsed)) return "—";
    const diff = Date.now() - parsed;
    const mins = Math.floor(diff / 60000);
    if (mins < 1) return labels.justNow;
    if (mins < 60) return `${mins} ${labels.minutesAgo}`;
    const hours = Math.floor(mins / 60);
    if (hours < 24) return `${hours} ${labels.hoursAgo}`;
    const days = Math.floor(hours / 24);
    return `${days} ${labels.daysAgo}`;
}

// ── Component ───────────────────────────────────────────────────

// Typed poll response (replaces (pollData as any) casts)
interface PollResponse {
    messages: Message[];
    session_status: string;
}

export default function InboxPage() {
    const t = useT();
    const [sessions, setSessions] = useState<Session[]>([]);
    const [totalSessions, setTotalSessions] = useState(0);
    const [loadingMore, setLoadingMore] = useState(false);
    const [currentPage, setCurrentPage] = useState(1);
    const [messages, setMessages] = useState<Message[]>([]);
    const [selectedSession, setSelectedSession] = useState<Session | null>(null);
    const [loading, setLoading] = useState(true);
    const [loadingMessages, setLoadingMessages] = useState(false);
    const [searchQuery, setSearchQuery] = useState("");
    const [platformFilter, setPlatformFilter] = useState<"all" | "line" | "web">("all");
    const [replyText, setReplyText] = useState("");
    const [sendingReply, setSendingReply] = useState(false);
    const [viewerState, setViewerState] = useState<{ documentId: string; pageStart: number | null } | null>(null);
    const messagesEndRef = useRef<HTMLDivElement>(null);
    const replyInputRef = useRef<HTMLTextAreaElement>(null);
    const lastPollTimestampRef = useRef<string | null>(null);
    const hasLoadedSessionsOnceRef = useRef(false);

    const renderWithCitations = (content: string, sources?: SourceRef[]) => {
        if (!sources || sources.length === 0) {
            return <span className="whitespace-pre-wrap">{content}</span>;
        }

        const parts = [];
        const regex = /\[(\d+)\]/g;
        let lastIndex = 0;
        let match;

        while ((match = regex.exec(content)) !== null) {
            const index = match.index;
            const fullMatch = match[0];
            const numStr = match[1];
            const num = parseInt(numStr, 10);

            // Append text before match
            if (index > lastIndex) {
                parts.push(content.substring(lastIndex, index));
            }

            // Check if N matches a valid source
            if (num >= 1 && num <= sources.length) {
                const src = sources[num - 1];
                parts.push(
                    <span
                        key={`cit-${index}`}
                        className="citation-marker cursor-pointer hover:scale-110 transition-transform"
                        title={`${src.document_name ?? `เอกสาร [${num}]`}`}
                        onClick={() => setViewerState({ documentId: src.document_id, pageStart: src.page_start })}
                    >
                        {num}
                    </span>
                );
            } else {
                // Out of range or invalid: render as plain text
                parts.push(fullMatch);
            }

            lastIndex = regex.lastIndex;
        }

        if (lastIndex < content.length) {
            parts.push(content.substring(lastIndex));
        }

        return <span className="whitespace-pre-wrap">{parts.length > 0 ? parts : content}</span>;
    };

    const user = useAuthStore((s) => s.user);
    const activeOrgId = useOrgStore((s) => s.activeOrgId);
    const orgId = (activeOrgId ?? user?.organization_id ?? import.meta.env.VITE_DEFAULT_ORG_ID) as string;

    // ── Load sessions (page 1) — replaces current list ─────────────
    const loadSessions = useCallback(async (opts?: { silent?: boolean }) => {
        const silent = opts?.silent ?? false;
        if (!orgId) {
            if (!silent) setLoading(false);
            return;
        }
        if (!silent && !hasLoadedSessionsOnceRef.current) setLoading(true);
        try {
            const res = await inboxApi.listSessions(orgId, 1, 20);
            const data = res.data;
            setSessions(data.sessions ?? data);
            setTotalSessions(data.total ?? (data.sessions ?? data).length);
            setCurrentPage(1);
            hasLoadedSessionsOnceRef.current = true;
        } catch (err) {
            console.error("[Inbox] Failed to load sessions:", err);
        } finally {
            if (!silent) setLoading(false);
        }
    }, [orgId]);

    // ── Load more sessions — appends next page ──────────────────
    const loadMoreSessions = async () => {
        if (!orgId || loadingMore) return;
        setLoadingMore(true);
        try {
            const nextPage = currentPage + 1;
            const res = await inboxApi.listSessions(orgId, nextPage, 20);
            const data = res.data;
            setSessions((prev) => [...prev, ...(data.sessions ?? [])]);
            setCurrentPage(nextPage);
        } catch (err) {
            console.error("[Inbox] Failed to load more sessions:", err);
        } finally {
            setLoadingMore(false);
        }
    };

    useEffect(() => {
        loadSessions();
    }, [loadSessions]);

    // ── Real-time: Poll sessions list every 10s (reduced from 3s) ──
    useEffect(() => {
        if (!orgId) return;
        const interval = setInterval(() => {
            if (document.hidden) return; // skip polling when tab is not visible
            loadSessions({ silent: true });
        }, 10_000);
        return () => clearInterval(interval);
    }, [orgId, loadSessions]);

    // ── Load messages for selected session ──────────────────────
    const loadMessages = useCallback(async (session: Session) => {
        if (!orgId) return;
        setLoadingMessages(true);
        try {
            const res = await inboxApi.getMessages(session.id, orgId);
            setMessages(res.data);
            // initialize poll cursor to the last message timestamp (or now if empty)
            const last = res.data?.[res.data.length - 1];
            lastPollTimestampRef.current = last?.created_at ?? new Date().toISOString();
        } catch (err) {
            console.error("[Inbox] Failed to load messages:", err);
        } finally {
            setLoadingMessages(false);
        }
    }, [orgId]);

    const selectSession = (session: Session) => {
        lastPollTimestampRef.current = null; // reset cursor before loading new session
        setSelectedSession(session);
        loadMessages(session);
    };

    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }, [messages]);

    // ── Status update ───────────────────────────────────────────
    const handleStatusChange = async (newStatus: string) => {
        if (!selectedSession || !orgId) return;
        try {
            await inboxApi.updateStatus(selectedSession.id, orgId, newStatus);
            setSelectedSession((prev) => (prev ? { ...prev, status: newStatus } : prev));
            // Refresh session list (silent to avoid loading spinner)
            await loadSessions({ silent: true });
        } catch (err) {
            console.error("[Inbox] Status update failed:", err);
        }
    };

    // ── Real-time: Poll only NEW messages every 5s + sync session status ──
    useEffect(() => {
        if (!selectedSession || !orgId) return;

        let cancelled = false;

        const interval = setInterval(async () => {
            if (cancelled || document.hidden) return; // skip if unmounted or tab hidden
            if (!lastPollTimestampRef.current) return; // skip until loadMessages completes
            try {
                const after = lastPollTimestampRef.current;
                const res = await inboxApi.getNewMessages(selectedSession.id, orgId, after);
                if (cancelled) return; // check again after await
                const pollData = res.data as PollResponse;

                // Sync current session status (backend may change it)
                const backendStatus = pollData?.session_status;
                if (backendStatus && backendStatus !== selectedSession.status) {
                    setSelectedSession((prev) => (prev ? { ...prev, status: backendStatus } : prev));
                    // Also refresh list so badge updates (silent to avoid loading spinner)
                    loadSessions({ silent: true });
                }

                const newMsgs = pollData?.messages;
                if (newMsgs && newMsgs.length > 0) {
                    setMessages((prev) => {
                        const existingIds = new Set(prev.map((m) => m.id));
                        const unique = newMsgs.filter((m) => !existingIds.has(m.id));
                        return unique.length > 0 ? [...prev, ...unique] : prev;
                    });
                    lastPollTimestampRef.current = newMsgs[newMsgs.length - 1].created_at;
                    // sessions list should reflect last_message_at (silent to avoid loading spinner)
                    loadSessions({ silent: true });
                }
            } catch (err) {
                if (!cancelled) console.error("[Inbox] Poll new messages failed:", err);
            }
        }, 5000);

        return () => {
            cancelled = true;
            clearInterval(interval);
        };
    }, [selectedSession, orgId, loadSessions]);

    // ── Send admin reply ─────────────────────────────────────────
    const handleSendReply = async () => {
        const text = replyText.trim();
        if (!text || !selectedSession || !orgId || sendingReply) return;
        setSendingReply(true);
        try {
            const res = await inboxApi.sendMessage(selectedSession.id, orgId, text);
            setMessages((prev) => [...prev, res.data]);
            lastPollTimestampRef.current = res.data.created_at;
            setReplyText("");
            if (replyInputRef.current) replyInputRef.current.style.height = "auto";
            // Update session status locally if it changed
            setSelectedSession((prev) =>
                prev && prev.status === "active" ? { ...prev, status: "human_takeover" } : prev
            );
        } catch (err) {
            console.error("[Inbox] Failed to send reply:", err);
        } finally {
            setSendingReply(false);
        }
    };

    const handleReplyKeyDown = (e: React.KeyboardEvent) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSendReply();
        }
    };

    // ── Filtered sessions ───────────────────────────────────────
    const filtered = sessions.filter((s) => {
        const matchesPlatform = platformFilter === "all" || s.platform_source === platformFilter;
        const matchesSearch = !searchQuery ||
            (s.user_name || "").toLowerCase().includes(searchQuery.toLowerCase()) ||
            s.platform_source.toLowerCase().includes(searchQuery.toLowerCase());
        return matchesPlatform && matchesSearch;
    });
    const selectedParticipantName = selectedSession?.user_name?.trim()
        || selectedSession?.platform_user_id?.trim()
        || t("inbox.customerLabel");
    const selectedParticipantInitial = selectedParticipantName.charAt(0).toUpperCase();

    return (
        <main className="inbox-page">
            <header className="inbox-page__header">
                <div className="inbox-page__intro">
                    <h1>{t("inbox.title")}</h1>
                    <p>{t("inbox.desc")}</p>
                </div>
                <p className="inbox-page__summary" aria-live="polite">
                    <span aria-hidden="true" />
                    {totalSessions}
                </p>
            </header>
            <div className="inbox-workspace">
            {/* ── Left Panel: Session List ────────────────── */}
            <aside className="inbox-queue" aria-label={t("inbox.title")}>
                <div className="inbox-queue__head">
                    <div className="inbox-queue__title-row">
                        <h2>{t("inbox.title")}</h2>
                        <span>{totalSessions}</span>
                    </div>
                    <div className="inbox-search">
                        <label className="inbox-visually-hidden" htmlFor="inbox-session-search">{t("inbox.searchPlaceholder")}</label>
                        <span className="absolute left-3 top-1/2 -translate-y-1/2 text-steel-400">
                            <SearchIcon />
                        </span>
                        <input
                            id="inbox-session-search"
                            type="text"
                            placeholder={t("inbox.searchPlaceholder")}
                            value={searchQuery}
                            onChange={(e) => setSearchQuery(e.target.value)}
                            className="inbox-search__input"
                        />
                    </div>
                    {/* Platform filter tabs */}
                    <div className="inbox-filter-tabs" aria-label={t("inbox.title")}>
                        {(["all", "line", "web"] as const).map((f) => (
                            <button
                                key={f}
                                onClick={() => setPlatformFilter(f)}
                                aria-pressed={platformFilter === f}
                                className={`inbox-filter-tab ${
                                    platformFilter === f
                                        ? "bg-brand-400 text-steel-900"
                                        : "bg-steel-100 text-steel-500 hover:bg-steel-200"
                                }`}
                            >
                                {f === "all" ? t("inbox.filterAll") : f === "line" ? t("inbox.filterLine") : t("inbox.filterWeb")}
                            </button>
                        ))}
                    </div>
                </div>

                <div className="inbox-queue__list">
                    {loading ? (
                        <div className="inbox-queue__state" aria-live="polite">
                            <svg className="w-5 h-5 animate-spin" viewBox="0 0 24 24" fill="none">
                                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                            </svg>
                        </div>
                    ) : filtered.length === 0 ? (
                        <div className="inbox-queue__empty">
                            {searchQuery ? t("inbox.noResults") : t("inbox.empty")}
                        </div>
                    ) : (
                        filtered.map((session) => {
                            const sc = statusConfig(session.status);
                            const isSelected = selectedSession?.id === session.id;
                            return (
                                <button
                                    key={session.id}
                                    onClick={() => selectSession(session)}
                                    aria-current={isSelected ? "true" : undefined}
                                    className={`inbox-session ${isSelected ? "inbox-session--selected" : ""
                                        }`}
                                >
                                    <div className="inbox-session__top">
                                        <div className="flex items-center gap-2">
                                            <PlatformBadge source={session.platform_source} />
                                            <span className="text-xs font-medium text-steel-800 truncate max-w-[140px]">
                                                {session.user_name || "Anonymous"}
                                            </span>
                                        </div>
                                        <span className="inbox-session__time">
                                            {timeAgo(session.last_message_at, { justNow: t("common.justNow"), minutesAgo: t("common.minutesAgo"), hoursAgo: t("common.hoursAgo"), daysAgo: t("common.daysAgo") })}
                                        </span>
                                    </div>
                                    <div className="inbox-session__meta">
                                        <span className={`inbox-status ${sc.className}`}>
                                            <span className={`w-1 h-1 rounded-full ${sc.dot}`} />
                                            {t(sc.labelKey)}
                                        </span>
                                    </div>
                                </button>
                            );
                        })
                    )}
                    {/* Load More — shown when more sessions exist beyond current page */}
                    {sessions.length < totalSessions && (
                        <div className="inbox-queue__more">
                            <button
                                onClick={loadMoreSessions}
                                disabled={loadingMore}
                                className="inbox-load-more"
                            >
                                {loadingMore
                                    ? t("common.loading")
                                    : `${t("inbox.loadMore")} (${totalSessions - sessions.length} ${t("inbox.remaining")})`}
                            </button>
                        </div>
                    )}
                </div>
            </aside>

            {/* ── Right Panel: Chat View ──────────────────── */}
            <section className="inbox-conversation" aria-live="polite">
                {!selectedSession ? (
                    <div className="inbox-empty-desk">
                        <div>
                            <div className="inbox-empty-desk__icon">
                                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" className="w-6 h-6 text-steel-400"><path strokeLinecap="round" strokeLinejoin="round" d="M8.625 12a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0H8.25m4.125 0a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0H12m4.125 0a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0h-.375M21 12c0 4.556-4.03 8.25-9 8.25a9.764 9.764 0 0 1-2.555-.337A5.972 5.972 0 0 1 5.41 20.97a5.969 5.969 0 0 1-.474-.065 4.48 4.48 0 0 0 .978-2.025c.09-.457-.133-.901-.467-1.226C3.93 16.178 3 14.189 3 12c0-4.556 4.03-8.25 9-8.25s9 3.694 9 8.25Z" /></svg>
                            </div>
                            <p>{t("inbox.selectSession")}</p>
                        </div>
                    </div>
                ) : (
                    <>
                        {/* Header */}
                        <div className="inbox-conversation__header">
                            <div className="inbox-conversation__identity">
                                <PlatformBadge source={selectedSession.platform_source} />
                                <div className="inbox-conversation__identity-copy">
                                    <p>
                                        {selectedParticipantName}
                                    </p>
                                    <p>
                                        {selectedSession.platform_source} · {selectedSession.id.slice(0, 8)}
                                    </p>
                                </div>
                                <span className={`inbox-status ${statusConfig(selectedSession.status).className}`}>
                                    <span className={`w-1.5 h-1.5 rounded-full ${statusConfig(selectedSession.status).dot}`} />
                                    {t(statusConfig(selectedSession.status).labelKey)}
                                </span>
                            </div>

                            {/* Action Buttons */}
                            <div className="inbox-actions">
                                {selectedSession.status === "active" && (
                                    <button
                                        onClick={() => handleStatusChange("human_takeover")}
                                        className="inbox-action inbox-action--takeover"
                                    >
                                        {t("inbox.takeover")}
                                    </button>
                                )}
                                {selectedSession.status === "human_takeover" && (
                                    <button
                                        onClick={() => handleStatusChange("active")}
                                        className="inbox-action inbox-action--return"
                                    >
                                        {t("inbox.returnToAI")}
                                    </button>
                                )}
                                {selectedSession.status !== "resolved" && selectedSession.status !== "helped" && (
                                    <button
                                        onClick={() => handleStatusChange("helped")}
                                        className="inbox-action inbox-action--helped"
                                    >
                                        {t("inbox.markHelped")}
                                    </button>
                                )}
                                {selectedSession.status === "helped" && (
                                    <button
                                        onClick={() => handleStatusChange("active")}
                                        className="inbox-action inbox-action--return"
                                    >
                                        {t("inbox.needMoreHelp")}
                                    </button>
                                )}
                                {selectedSession.status === "resolved" && (
                                    <button
                                        onClick={() => handleStatusChange("active")}
                                        className="inbox-action inbox-action--return"
                                    >
                                        {t("inbox.reopen")}
                                    </button>
                                )}
                            </div>
                        </div>

                        {/* Messages */}
                        <div className="inbox-thread">
                            {loadingMessages ? (
                                <div className="inbox-thread__state">
                                    <svg className="w-5 h-5 animate-spin" viewBox="0 0 24 24" fill="none">
                                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                                    </svg>
                                </div>
                            ) : messages.length === 0 ? (
                                <div className="inbox-thread__empty">{t("inbox.noMessages")}</div>
                            ) : (
                                <div className="inbox-message-stack">
                                    {messages.map((msg, msgIdx) => {
                                        // Hide user_read and admin_seen system messages
                                        if (msg.role === "system" && (msg.content === "user_read" || msg.content === "admin_seen")) {
                                            return null;
                                        }

                                        // System messages — centered banner
                                        if (msg.role === "system") {
                                            return (
                                                <div key={msg.id} className="inbox-system-message">
                                                    <div>
                                                        {msg.content}
                                                    </div>
                                                </div>
                                            );
                                        }

                                        const isAdmin = msg.role === "admin";
                                        // Admin perspective: AI + admin replies on right, customer on left
                                        const isRight = isAdmin || msg.role === "assistant";

                                        // Check if this admin message has been read by the user
                                        const hasUserRead = isAdmin && messages.slice(msgIdx + 1).some(
                                            (m) => m.content === "user_read" && m.role === "system"
                                        );

                                        return (
                                        <div
                                            key={msg.id}
                                            className={`inbox-message ${isRight ? "inbox-message--right" : "inbox-message--left"}`}
                                        >
                                            {/* Left avatar (assistant or user) */}
                                            {!isRight && (
                                                <div className={`inbox-message__avatar ${
                                                    msg.role === "assistant"
                                                        ? "bg-brand-400 text-steel-900"
                                                        : "bg-steel-200 text-steel-600"
                                                }`}>
                                                        {msg.role === "assistant" ? "S" : selectedParticipantInitial}
                                                </div>
                                            )}
                                            <div
                                                className={`inbox-message__bubble ${
                                                    isAdmin
                                                        ? "bg-blue-500 text-white rounded-2xl rounded-br-md"
                                                        : msg.role === "assistant"
                                                            ? "bg-brand-50 text-steel-800 rounded-2xl rounded-br-md border border-brand-200"
                                                            : "bg-white text-steel-800 rounded-2xl rounded-bl-md border border-steel-200 shadow-sm"
                                                }`}
                                            >
                                                {!isRight && (
                                                    <p className="inbox-message__role">
                                                        {msg.role === "assistant" ? t("inbox.aiLabel") : selectedParticipantName}
                                                    </p>
                                                )}
                                                {msg.metadata?.notices?.map((notice, i) => <p key={`${notice.code}-${i}`} role="note" className="mb-2 text-sm text-amber-700">⚠ {notice.message}</p>)}
                                                {renderWithCitations(msg.content, msg.metadata?.sources)}
                                                {/* Source References */}
                                                {msg.role === "assistant" && msg.metadata?.sources && msg.metadata.sources.length > 0 && (
                                                    <div className="inbox-message__sources">
                                                        <p>{t("inbox.sourcesLabel")}</p>
                                                        <div>
                                                            {msg.metadata.sources.map((src, i) => {
                                                                const docLabel = src.document_name ?? `${src.document_id.slice(0, 8)}…`;
                                                                const pageLabel = src.page_start != null
                                                                    ? src.page_start === src.page_end || src.page_end == null
                                                                        ? `${t("inbox.page")} ${src.page_start}`
                                                                        : `${t("inbox.page")} ${src.page_start}–${src.page_end}`
                                                                    : null;
                                                                return (
                                                                    <button
                                                                        type="button"
                                                                        key={i}
                                                                        className="inbox-source"
                                                                        title={`${docLabel}${pageLabel ? ` — ${pageLabel}` : ""} (${(src.score * 100).toFixed(0)}%)`}
                                                                        onClick={() => setViewerState({ documentId: src.document_id, pageStart: src.page_start })}
                                                                    >
                                                                        <span className="inbox-source__number">{i + 1}</span>
                                                                        <span className="inbox-source__label">{docLabel}</span>
                                                                        {pageLabel && <span className="inbox-source__page">{pageLabel}</span>}
                                                                    </button>
                                                                );
                                                            })}
                                                        </div>
                                                    </div>
                                                )}
                                                <p className={`inbox-message__time ${isAdmin ? "inbox-message__time--admin" : ""}`}>
                                                    {new Date(msg.created_at).toLocaleTimeString("th-TH", { hour: "2-digit", minute: "2-digit" })}
                                                    {isAdmin && (
                                                        <span className={`inbox-message__delivery ${hasUserRead ? "inbox-message__delivery--read" : ""}`}>
                                                            {hasUserRead ? (
                                                                <>
                                                                    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor" className="w-3 h-3 inline">
                                                                        <path fillRule="evenodd" d="M12.416 3.376a.75.75 0 0 1 .208 1.04l-5 7.5a.75.75 0 0 1-1.154.114l-3-3a.75.75 0 0 1 1.06-1.06l2.353 2.353 4.493-6.74a.75.75 0 0 1 1.04-.207Z" clipRule="evenodd" />
                                                                    </svg>
                                                                    {" "}{t("chat.userRead")}
                                                                </>
                                                            ) : (
                                                                <>· {t("chat.sent")}</>
                                                            )}
                                                        </span>
                                                    )}
                                                </p>
                                            </div>
                                            {/* Right avatar (AI or admin) */}
                                            {isRight && (
                                                <div className={`inbox-message__avatar ${
                                                    isAdmin ? "bg-blue-600 text-white" : "bg-brand-400 text-steel-900"
                                                }`}>
                                                    {isAdmin ? "A" : "S"}
                                                </div>
                                            )}
                                        </div>
                                        );
                                    })}
                                    <div ref={messagesEndRef} />
                                </div>
                            )}
                        </div>

                        {/* ── Admin Reply Composer ─────────────────── */}
                        {selectedSession.status === "human_takeover" && (
                            <div className="inbox-composer">
                                <div className="inbox-composer__field">
                                    <textarea
                                        ref={replyInputRef}
                                        value={replyText}
                                        onChange={(e) => {
                                            setReplyText(e.target.value);
                                            const el = e.target;
                                            el.style.height = "auto";
                                            el.style.height = Math.min(el.scrollHeight, 120) + "px";
                                        }}
                                        onKeyDown={handleReplyKeyDown}
                                        placeholder={t("inbox.replyPlaceholder")}
                                        disabled={sendingReply}
                                        rows={1}
                                        className="inbox-composer__input"
                                    />
                                    <button
                                        onClick={handleSendReply}
                                        disabled={sendingReply || !replyText.trim()}
                                        className="inbox-composer__send"
                                    >
                                        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
                                            <path d="M3.105 2.288a.75.75 0 0 0-.826.95l1.414 4.926A1.5 1.5 0 0 0 5.135 9.25h6.115a.75.75 0 0 1 0 1.5H5.135a1.5 1.5 0 0 0-1.442 1.086l-1.414 4.926a.75.75 0 0 0 .826.95 28.897 28.897 0 0 0 15.293-7.155.75.75 0 0 0 0-1.114A28.897 28.897 0 0 0 3.105 2.288Z" />
                                        </svg>
                                    </button>
                                </div>
                                <p className="inbox-composer__hint">
                                    {t("inbox.replyHint")}
                                </p>
                            </div>
                        )}
                    </>
                )}
            </section>
            {viewerState && (
                <DocumentViewer
                    documentId={viewerState.documentId}
                    organizationId={orgId}
                    page={viewerState.pageStart}
                    onClose={() => setViewerState(null)}
                />
            )}
            </div>
        </main>
    );
}
