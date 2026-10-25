/**
 * WebChatPage — Chat with Bot Selector (Figma-matched)
 *
 * Features:
 * - Bot selector dropdown (top-left, matches Figma HomePage1.png)
 * - Dynamic org_id and user_id from auth store
 * - RAG chat via chatApi.askStream() (SSE streaming)
 * - Source citations with confidence scores
 * - Human handoff: request human → admin replies via polling
 * - Session persistence across refresh (localStorage + DB reload)
 * - Session status sync (admin status changes reflected in real-time)
 * - "New Chat" button to start fresh conversations
 *
 * Figma ref: HomePage1.png
 */

import { useState, useRef, useEffect, useCallback } from "react";
import { chatApi, botsApi, inboxApi, documentsApi } from "../api/endpoints";
import { useAuthStore } from "../store/authStore";
import { useOrgStore } from "../store/orgStore";
import type { Bot, ChatPipelineStage, SessionStatus, SourceReference } from "../types";
import { useT } from "../i18n";
import DocumentViewer from "../components/DocumentViewer";
import "./WebChatPage.css";

// ── Types ───────────────────────────────────────────────────────

interface ChatBubble {
    id: string;
    role: "user" | "assistant" | "admin" | "system";
    content: string;
    sources?: SourceReference[];
    notices?: { code: string; message: string }[];
    timestamp: Date;
}

const CHAT_STAGE_KEYS: Record<ChatPipelineStage, string> = {
    classifying: "chat.stageClassifying",
    rewriting: "chat.stageRewriting",
    embedding_query: "chat.stageEmbedding",
    retrieving: "chat.stageRetrieving",
    generating: "chat.stageGenerating",
    finalizing: "chat.stageFinalizing",
    persisting: "chat.stagePersisting",
    complete: "chat.stageComplete",
};

// ── Helpers ──────────────────────────────────────────────────────

/** localStorage key per bot+org+user for session persistence.
 * User ID is included so different users on the same browser don't share sessions. */
const sessionKey = (botId: string, orgId?: string, userId?: string) =>
    `sundae_chat_session_${userId || "anon"}_${orgId || ""}_${botId}`;

interface TimeAgoLabels {
    justNow: string;
    minutesAgo: string;
    hoursAgo: string;
    daysAgo: string;
}

function timeAgo(dateStr: string | null, labels: TimeAgoLabels): string {
    if (!dateStr) return "";
    const d = new Date(dateStr);
    if (isNaN(d.getTime())) return "";
    const diff = Date.now() - d.getTime();
    const mins = Math.floor(diff / 60000);
    if (mins < 1) return labels.justNow;
    if (mins < 60) return labels.minutesAgo.replace("{n}", String(mins));
    const hrs = Math.floor(mins / 60);
    if (hrs < 24) return labels.hoursAgo.replace("{n}", String(hrs));
    const days = Math.floor(hrs / 24);
    return labels.daysAgo.replace("{n}", String(days));
}

// ── Icons ───────────────────────────────────────────────────────

function SendIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-5 h-5">
            <path d="M3.105 2.288a.75.75 0 0 0-.826.95l1.414 4.926A1.5 1.5 0 0 0 5.135 9.25h6.115a.75.75 0 0 1 0 1.5H5.135a1.5 1.5 0 0 0-1.442 1.086l-1.414 4.926a.75.75 0 0 0 .826.95 28.897 28.897 0 0 0 15.293-7.155.75.75 0 0 0 0-1.114A28.897 28.897 0 0 0 3.105 2.288Z" />
        </svg>
    );
}

function StopIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
            <rect x="4" y="4" width="12" height="12" rx="2" />
        </svg>
    );
}

function StaffIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="none" className="w-4 h-4" aria-hidden="true">
            <path d="M4 10a6 6 0 0 1 12 0v4.25A2.75 2.75 0 0 1 13.25 17H11" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
            <path d="M4 10H3.5A1.5 1.5 0 0 0 2 11.5v1A1.5 1.5 0 0 0 3.5 14H4v-4ZM16 10h.5a1.5 1.5 0 0 1 1.5 1.5v1a1.5 1.5 0 0 1-1.5 1.5H16v-4Z" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" />
            <path d="M11 17a1 1 0 1 1-2 0 1 1 0 0 1 2 0Z" fill="currentColor" />
        </svg>
    );
}

function SourceIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor" className="w-3 h-3">
            <path d="M2.5 3A1.5 1.5 0 0 0 1 4.5v.793c.026.009.051.02.076.032L7.674 8.52c.18.085.37.13.562.138V4H9.5v4.658a1.48 1.48 0 0 0 .562-.138l6.598-3.195A1.5 1.5 0 0 0 15 4.5v-.793a1.5 1.5 0 0 0-1.5-1.5h-11Z" />
            <path d="M16 6.832v4.668a1.5 1.5 0 0 1-1.5 1.5h-11A1.5 1.5 0 0 1 2 11.5V6.832l6.274 3.04a2.5 2.5 0 0 0 2.252-.02L16 6.833Z" />
        </svg>
    );
}

function ChevronDownIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
            <path fillRule="evenodd" d="M5.22 8.22a.75.75 0 0 1 1.06 0L10 11.94l3.72-3.72a.75.75 0 1 1 1.06 1.06l-4.25 4.25a.75.75 0 0 1-1.06 0L5.22 9.28a.75.75 0 0 1 0-1.06Z" clipRule="evenodd" />
        </svg>
    );
}

function BotAvatar() {
    return (
        <span className="chat-bot-avatar" aria-hidden="true">
            <svg viewBox="0 0 40 40" fill="none">
                <rect x="8" y="11" width="24" height="20" rx="7" stroke="currentColor" strokeWidth="2" />
                <path d="M20 7v4M15 21h.01M25 21h.01M15 26c1.5 1 3.2 1.5 5 1.5s3.5-.5 5-1.5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
                <circle cx="20" cy="6" r="2" fill="currentColor" />
            </svg>
        </span>
    );
}

// ── Component ───────────────────────────────────────────────────

export default function WebChatPage() {
    const t = useT();
    const tRef = useRef(t);
    useEffect(() => { tRef.current = t; }, [t]);
    const [messages, setMessages] = useState<ChatBubble[]>([]);
    const [input, setInput] = useState("");
    const [isLoading, setIsLoading] = useState(false);
    const [isStreaming, setIsStreaming] = useState(false);
    const [loadingSeconds, setLoadingSeconds] = useState(0);
    const [pipelineStage, setPipelineStage] = useState<ChatPipelineStage | null>(null);
    const [pipelineTraceId, setPipelineTraceId] = useState<string | null>(null);
    const [sessionId, setSessionId] = useState<string>("");
    const messagesEndRef = useRef<HTMLDivElement>(null);
    const messagesContainerRef = useRef<HTMLDivElement>(null);
    const inputRef = useRef<HTMLTextAreaElement>(null);
    const abortControllerRef = useRef<AbortController | null>(null);
    const userScrolledUpRef = useRef(false);

    // Auth store
    const user = useAuthStore((s) => s.user);
    const activeOrgId = useOrgStore((s) => s.activeOrgId);
    const activeOrgLogo = useOrgStore((s) => s.orgs.find((o) => o.id === s.activeOrgId)?.logo_url);
    const activeOrgName = useOrgStore((s) => s.orgs.find((o) => o.id === s.activeOrgId)?.name);
    const userAvatarUrl = user?.avatar_url;
    const orgId = activeOrgId || user?.organization_id || import.meta.env.VITE_DEFAULT_ORG_ID || "";
    const [anonymousPlatformUserId] = useState(() => `web-${crypto.randomUUID()}`);
    const platformUserId = user?.id ?? anonymousPlatformUserId;

    // Bot selector
    const [bots, setBots] = useState<Bot[]>([]);
    const [selectedBotId, setSelectedBotId] = useState<string>(import.meta.env.VITE_DEFAULT_BOT_ID || "");
    const [botDropdownOpen, setBotDropdownOpen] = useState(false);

    // Human handoff
    const [sessionStatus, setSessionStatus] = useState<SessionStatus>("active");
    const [handoffRequesting, setHandoffRequesting] = useState(false);
    const [handoffFailed, setHandoffFailed] = useState(false);
    const lastPollTimestampRef = useRef<string | null>(null);

    // Chat history sidebar
    interface HistorySession {
        id: string;
        bot_id: string | null;
        bot_name: string | null;
        status: string;
        last_message_at: string | null;
    }
    const [historySessions, setHistorySessions] = useState<HistorySession[]>([]);
    const [sidebarOpen, setSidebarOpen] = useState(() =>
        typeof window === "undefined" || window.innerWidth >= 960
    );

    // Document preview
    const [viewerState, setViewerState] = useState<{ documentId: string; pageStart: number | null } | null>(null);

    const renderWithCitations = (content: string, sources?: SourceReference[]) => {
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
                    <button
                        type="button"
                        key={`cit-${index}`}
                        onClick={() => setViewerState({ documentId: src.document_id, pageStart: src.page_start })}
                        className="citation-marker"
                        title={`${src.document_name ?? `เอกสาร [${num}]`}`}
                        aria-label={`${t("chat.sourcesLabel")} ${num}: ${src.document_name ?? `เอกสาร ${num}`}`}
                    >
                        {num}
                    </button>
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

    // Load chat history
    const historyLoadedRef = useRef(false);
    const loadHistory = useCallback(async () => {
        if (!orgId) return;
        try {
            const res = await inboxApi.mySessions(orgId);
            const sessions: HistorySession[] = res.data || [];
            setHistorySessions(sessions);

            // History loaded — but do NOT auto-select old sessions.
            // User always starts with a fresh chat. They can click a
            // history item to resume an old conversation if they want.
            if (!historyLoadedRef.current) {
                historyLoadedRef.current = true;
            }
        } catch (err) {
            console.error("[Chat] Failed to load history:", err);
        }
    }, [orgId]);

    useEffect(() => {
        const timer = setTimeout(() => void loadHistory(), 0);
        return () => clearTimeout(timer);
    }, [loadHistory]);

    // Load bots — only show active, web-enabled bots that have ≥1 document linked
    const loadBots = useCallback(async () => {
        if (!orgId) return;
        try {
            const [botsRes, docsRes] = await Promise.all([
                botsApi.list(orgId),
                documentsApi.list(orgId),
            ]);
            const botsWithDocs = new Set<string>();
            for (const d of docsRes.data) {
                for (const bid of d.bot_ids ?? []) botsWithDocs.add(bid);
            }
            const usable = botsRes.data.filter(
                (b) => b.is_active && b.is_web_enabled && botsWithDocs.has(b.id)
            );
            setBots(usable);
            // Auto-select first usable bot if none selected yet
            setSelectedBotId((prev) => {
                if (prev && usable.some((b) => b.id === prev)) return prev;
                return usable.length > 0 ? usable[0].id : prev;
            });
        } catch (err) {
            console.error("[Chat] Failed to load bots:", err);
        }
    }, [orgId]);

    useEffect(() => {
        const timer = setTimeout(() => void loadBots(), 0);
        return () => clearTimeout(timer);
    }, [loadBots]);

    const selectedBot = bots.find((b) => b.id === selectedBotId);

    // ── Fix 2: Session persistence — load or create sessionId per bot+org ──
    useEffect(() => {
        if (!selectedBotId) return;
        const timer = setTimeout(() => {
        const stored = localStorage.getItem(sessionKey(selectedBotId, orgId, platformUserId));
        if (stored && sessionId === stored) {
            // Session already set (e.g. user clicked a history item) — keep it
            return;
        }
        // Always start fresh — create a new session ID
        const newId = crypto.randomUUID();
        localStorage.setItem(sessionKey(selectedBotId, orgId, platformUserId), newId);
        setSessionId(newId);
        // Reset messages — will be loaded from DB by the next useEffect
        setMessages([]);
        setSessionStatus("active");
        lastPollTimestampRef.current = null;
        }, 0);
        return () => clearTimeout(timer);
    }, [selectedBotId, orgId, platformUserId, sessionId]);

    // ── Fix 2: Reload messages + session status from DB on mount ────────
    useEffect(() => {
        if (!sessionId || !orgId) return;
        let cancelled = false;
        const restore = async () => {
            try {
                // Load messages from DB
                const msgRes = await inboxApi.getMessages(sessionId, orgId);
                if (cancelled) return;
                if (msgRes.data && msgRes.data.length > 0) {
                    const loaded: ChatBubble[] = msgRes.data.map(
                        (m: { id: string; role: string; content: string; metadata?: { sources?: SourceReference[]; notices?: { code: string; message: string }[] }; created_at: string }) => ({
                            id: m.id,
                            role: m.role as ChatBubble["role"],
                            content: m.content,
                            sources: m.metadata?.sources,
                            notices: m.metadata?.notices ?? [],
                            timestamp: new Date(m.created_at),
                        })
                    );
                    setMessages(loaded);
                }

                // Check current session status via polling endpoint
                // Use epoch only to read status — but cap at "now" so poll doesn't re-fetch
                const pollRes = await inboxApi.getNewMessages(sessionId, orgId, "1970-01-01T00:00:00Z");
                if (cancelled) return;
                if (pollRes.data?.session_status) {
                    setSessionStatus(pollRes.data.session_status as SessionStatus);
                    // Anchor poll timestamp to latest message, or to now if none
                    const msgs = pollRes.data.messages;
                    lastPollTimestampRef.current = (msgs && msgs.length > 0)
                        ? msgs[msgs.length - 1].created_at
                        : new Date().toISOString();
                } else {
                    // No status returned — anchor to now so first poll doesn't fetch all history
                    if (!lastPollTimestampRef.current) {
                        lastPollTimestampRef.current = new Date().toISOString();
                    }
                }
            } catch (err) {
                // Session doesn't exist in DB yet — that's fine, first message will create it
                console.warn("[Chat] Failed to restore session messages:", err);
            }
        };
        restore();
        return () => { cancelled = true; };
    }, [sessionId, orgId]);

    // Loading timer — show elapsed seconds while waiting for AI
    useEffect(() => {
        if (!isLoading) {
            const resetTimer = setTimeout(() => setLoadingSeconds(0), 0);
            return () => clearTimeout(resetTimer);
        }
        const interval = setInterval(() => setLoadingSeconds((s) => s + 1), 1000);
        return () => clearInterval(interval);
    }, [isLoading]);

    // Auto-scroll to bottom only if user hasn't scrolled up
    useEffect(() => {
        if (!userScrolledUpRef.current) {
            messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
        }
    }, [messages]);

    // Detect if user scrolled up in the messages container
    useEffect(() => {
        const container = messagesContainerRef.current;
        if (!container) return;
        const handleScroll = () => {
            const { scrollTop, scrollHeight, clientHeight } = container;
            // Consider "at bottom" if within 100px of the bottom
            userScrolledUpRef.current = scrollHeight - scrollTop - clientHeight > 100;
        };
        container.addEventListener("scroll", handleScroll, { passive: true });
        return () => container.removeEventListener("scroll", handleScroll);
    }, []);

    useEffect(() => {
        inputRef.current?.focus();
    }, []);

    // Close bot dropdown when clicking outside
    useEffect(() => {
        if (!botDropdownOpen) return;
        const handleClickOutside = () => setBotDropdownOpen(false);
        // Delay to avoid closing immediately on the same click that opens it
        const timer = setTimeout(() => {
            document.addEventListener("click", handleClickOutside);
        }, 0);
        return () => {
            clearTimeout(timer);
            document.removeEventListener("click", handleClickOutside);
        };
    }, [botDropdownOpen]);

    // ── Fix 1: Poll for admin replies + sync session status ─────────────
    // Use a ref to read sessionStatus inside the interval without
    // re-creating the interval every time the status changes.
    const sessionStatusRef = useRef(sessionStatus);
    useEffect(() => { sessionStatusRef.current = sessionStatus; }, [sessionStatus]);

    // Poll in any non-terminal status so we catch admin-initiated changes
    useEffect(() => {
        if (!orgId || !sessionId) return;

        // aborted flag prevents state updates from in-flight requests
        // that complete after the effect cleanup runs
        let aborted = false;

        const interval = setInterval(async () => {
            // No need to poll terminal statuses
            if (sessionStatusRef.current === "resolved") return;
            if (document.hidden) return; // skip polling when tab is not visible
            if (aborted) return;
            try {
                // Use current time as fallback — prevents fetching entire history
                // on first poll when session was just created
                const after = lastPollTimestampRef.current ?? new Date().toISOString();
                const res = await inboxApi.getNewMessages(sessionId, orgId, after);
                if (aborted) return;
                const pollData = res.data;

                // Process new messages
                const newMsgs = pollData?.messages || pollData;
                if (Array.isArray(newMsgs) && newMsgs.length > 0) {
                    const bubbles: ChatBubble[] = newMsgs
                        .filter((m: { role: string }) => m.role === "admin" || m.role === "system")
                        .map((m: { id: string; role: string; content: string; created_at: string }) => ({
                            id: m.id,
                            role: m.role as "admin" | "system",
                            content: m.content,
                            timestamp: new Date(m.created_at),
                        }));
                    if (bubbles.length > 0) {
                        setMessages((prev) => {
                            const existingIds = new Set(prev.map((p) => p.id));
                            const unique = bubbles.filter((b) => !existingIds.has(b.id));
                            return unique.length > 0 ? [...prev, ...unique] : prev;
                        });
                    }
                    const lastMsg = newMsgs[newMsgs.length - 1];
                    lastPollTimestampRef.current = lastMsg.created_at;
                }

                // Sync session status from backend — only react when it actually changes
                const backendStatus = pollData?.session_status;
                if (backendStatus && backendStatus !== sessionStatusRef.current) {
                    setSessionStatus(backendStatus as SessionStatus);
                    if (backendStatus === "active") {
                        setMessages((prev) => [
                            ...prev,
                            {
                                id: crypto.randomUUID(),
                                role: "system",
                                content: tRef.current("chat.staffReturnedAI"),
                                timestamp: new Date(),
                            },
                        ]);
                    } else if (backendStatus === "helped") {
                        setMessages((prev) => [
                            ...prev,
                            {
                                id: crypto.randomUUID(),
                                role: "system",
                                content: tRef.current("chat.staffHelped"),
                                timestamp: new Date(),
                            },
                        ]);
                    } else if (backendStatus === "resolved") {
                        setMessages((prev) => [
                            ...prev,
                            {
                                id: crypto.randomUUID(),
                                role: "system",
                                content: tRef.current("chat.staffClosed"),
                                timestamp: new Date(),
                            },
                        ]);
                    }
                }
            } catch (err) {
                if (aborted) return;
                console.error("[Poll] Failed to fetch new messages:", err);
            }
        }, 3000);

        return () => {
            aborted = true;
            clearInterval(interval);
        };
    }, [sessionId, orgId]);

    // Request human handoff
    const handleRequestHuman = async () => {
        if (!selectedBotId || !orgId || handoffRequesting) return;
        setHandoffFailed(false);
        setHandoffRequesting(true);
        try {
            await chatApi.requestHuman(sessionId, orgId, selectedBotId);
        } catch (err) {
            console.error("[Handoff] Failed:", err);
            // Show error to user and allow retry
            setMessages((prev) => [
                ...prev,
                {
                    id: crypto.randomUUID(),
                    role: "system",
                    content: tRef.current("chat.handoffFailed"),
                    timestamp: new Date(),
                },
            ]);
            setHandoffFailed(true);
            setHandoffRequesting(false);
            return;
        }

        // Success — update state
        setSessionStatus("human_takeover");
        setHandoffFailed(false);
        lastPollTimestampRef.current = new Date().toISOString();
        setHandoffRequesting(false);

        // Show system message locally
        setMessages((prev) => [
            ...prev,
            {
                id: crypto.randomUUID(),
                role: "system",
                content: t("chat.callingStaff"),
                timestamp: new Date(),
            },
        ]);
    };

    // Cancel human handoff — revert to bot mode
    const handleCancelHuman = async () => {
        if (!orgId) return;
        try {
            await chatApi.cancelHuman(sessionId, orgId);
            setSessionStatus("active");
            setMessages((prev) => [
                ...prev,
                {
                    id: crypto.randomUUID(),
                    role: "system",
                    content: t("chat.cancelledHandoff"),
                    timestamp: new Date(),
                },
            ]);
        } catch (err) {
            console.error("[CancelHandoff] Failed:", err);
        }
    };

    // ── Fix 3: Start a new chat ─────────────────────────────────────────
    const handleNewChat = () => {
        if (!selectedBotId) return;
        const newId = crypto.randomUUID();
        localStorage.setItem(sessionKey(selectedBotId, orgId, platformUserId), newId);
        setSessionId(newId);
        setMessages([]);
        setSessionStatus("active");
        setHandoffFailed(false);
        setInput("");
        lastPollTimestampRef.current = null;
        inputRef.current?.focus();
    };

    // Switch to a history session
    const handleSelectSession = (hist: HistorySession) => {
        if (hist.bot_id) {
            setSelectedBotId(hist.bot_id);
            localStorage.setItem(sessionKey(hist.bot_id, orgId, platformUserId), hist.id);
        }
        setSessionId(hist.id);
        setMessages([]);
        setSessionStatus((hist.status || "active") as SessionStatus);
        setHandoffFailed(false);
        lastPollTimestampRef.current = null;
    };

    const handleInputChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
        setInput(e.target.value);
        const el = e.target;
        el.style.height = "auto";
        el.style.height = Math.min(el.scrollHeight, 150) + "px";
    };

    const handleSend = async () => {
        const query = input.trim();
        if (!query || !selectedBotId || !sessionId) return;
        if (isLoading && sessionStatus !== "human_takeover") return;
        userScrolledUpRef.current = false;

        const userMsg: ChatBubble = {
            id: crypto.randomUUID(),
            role: "user",
            content: query,
            timestamp: new Date(),
        };
        setMessages((prev) => [...prev, userMsg]);
        setInput("");
        if (inputRef.current) inputRef.current.style.height = "auto";

        // During human_takeover, send a plain message (no RAG)
        if (sessionStatus === "human_takeover") {
            try {
                await chatApi.sendMessage(sessionId, orgId, query);
            } catch (err) {
                console.error("[Chat] Failed to send message during handoff:", err);
            }
            inputRef.current?.focus();
            return;
        }

        setIsLoading(true);
        setIsStreaming(false);
        setPipelineStage("classifying");
        setPipelineTraceId(null);

        const assistantId = crypto.randomUUID();
        let created = false;
        let finished = false;
        // Buffer sources — they arrive before the first token (before bubble exists)
        let pendingNotices: { code: string; message: string }[] = [];
        let pendingSources: SourceReference[] | null = null;
        // Keep a durable copy so onDone can always re-apply sources
        let finalSources: SourceReference[] | null = null;

        const markFinished = () => {
            if (finished) return; // Prevent double-call
            finished = true;
            setIsLoading(false);
            setIsStreaming(false);
            setPipelineStage(null);
            abortControllerRef.current = null;
            inputRef.current?.focus();
            loadHistory(); // Refresh sidebar after chat completes
        };

        abortControllerRef.current = chatApi.askStream(
            {
                userQuery: query,
                organizationId: orgId,
                botId: selectedBotId,
                platformUserId,
                platformSource: "web",
                sessionId,
            },
            // onToken — create bubble on first token, then append
            (token) => {
                if (!created) {
                    created = true;
                    setIsStreaming(true);
                    setMessages((prev) => [
                        ...prev,
                        {
                            id: assistantId,
                            role: "assistant",
                            content: token,
                            sources: pendingSources ?? undefined,
                            notices: pendingNotices,
                            timestamp: new Date(),
                        },
                    ]);
                    pendingSources = null;
                } else {
                    setMessages((prev) =>
                        prev.map((m) =>
                            m.id === assistantId
                                ? { ...m, content: m.content + token }
                                : m
                        )
                    );
                }
            },
            // onSources — buffer if bubble doesn't exist yet
            (sources) => {
                finalSources = sources; // always keep a copy
                if (!created) {
                    pendingSources = sources;
                } else {
                    setMessages((prev) =>
                        prev.map((m) =>
                            m.id === assistantId ? { ...m, sources } : m
                        )
                    );
                }
            },
            // onDone — re-apply sources to guarantee they're on the final message
            () => {
                const hadAnswer = created;
                if (!created) {
                    created = true;
                    setMessages((prev) => [
                        ...prev,
                        {
                            id: assistantId,
                            role: "assistant",
                            content: t("chat.emptyResponse"),
                            timestamp: new Date(),
                        },
                    ]);
                }
                if (hadAnswer && finalSources && finalSources.length > 0) {
                    setMessages((prev) =>
                        prev.map((m) =>
                            m.id === assistantId ? { ...m, sources: finalSources! } : m
                        )
                    );
                }
                markFinished();
            },
            // onError
            (error) => {
                if (!created) {
                    setMessages((prev) => [
                        ...prev,
                        {
                            id: assistantId,
                            role: "assistant",
                            content: `${t("chat.connectionError")} ${error}`,
                            timestamp: new Date(),
                        },
                    ]);
                } else {
                    setMessages((prev) =>
                        prev.map((m) =>
                            m.id === assistantId
                                ? { ...m, content: m.content + `\n\n(Error: ${error})` }
                                : m
                        )
                    );
                }
                markFinished();
            },
            // onReplace
            (correctedContent) => {
                setMessages((prev) =>
                    prev.map((m) =>
                        m.id === assistantId ? { ...m, content: correctedContent } : m
                    )
                );
            },
            // onStatus — server-reported pipeline state, never timer guesses
            (status) => {
                setPipelineStage(status.stage);
                setPipelineTraceId(status.trace_id);
            },
            (notices) => {
                pendingNotices = notices;
                setMessages(prev => prev.map(m => m.id === assistantId ? { ...m, notices } : m));
            }
        );
    };

    const handleKeyDown = (e: React.KeyboardEvent) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    };

    const handleCancel = () => {
        abortControllerRef.current?.abort();
        abortControllerRef.current = null;
    };

    // Abort streaming on unmount to prevent memory leaks
    useEffect(() => {
        return () => {
            abortControllerRef.current?.abort();
        };
    }, []);

    const handoffButtonLabel = handoffRequesting
        ? t("chat.requestingHuman")
        : handoffFailed
            ? t("chat.handoffFailed")
            : t("chat.contactStaff");

    return (
        <div className="chat-workspace -m-6 lg:-m-8">
            {/* ── Chat History Sidebar ────────────────────────────── */}
            {sidebarOpen && (
                <aside className="chat-history-rail w-72 border-r border-steel-100 bg-white flex flex-col shrink-0" aria-label={t("chat.history")}>
                    {/* Sidebar Header */}
                    <div className="chat-history-header px-4 h-14 border-b border-steel-100 flex items-center justify-between">
                        <h2 className="text-sm font-semibold text-steel-800">{t("chat.history")}</h2>
                        <div className="flex items-center gap-1">
                            <button
                                onClick={() => setSidebarOpen(false)}
                                className="chat-icon-button p-1.5 text-steel-400 hover:text-steel-600 transition-colors cursor-pointer"
                                title={t("chat.hideSidebar")}
                                aria-label={t("chat.hideSidebar")}
                            >
                                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor" className="w-4 h-4">
                                    <path fillRule="evenodd" d="M12.78 7.47a.75.75 0 0 1 0 1.06l-4.25 4.25a.75.75 0 0 1-1.06 0L3.22 8.53a.75.75 0 0 1 1.06-1.06L8 11.19l3.72-3.72a.75.75 0 0 1 1.06 0Z" clipRule="evenodd" transform="rotate(90 8 8)" />
                                </svg>
                            </button>
                        </div>
                    </div>

                    {/* Session List */}
                    <div className="chat-history-list flex-1 overflow-y-auto">
                        {historySessions.length === 0 ? (
                            <p className="px-4 py-8 text-xs text-steel-400 text-center">{t("chat.noHistory")}</p>
                        ) : (
                            historySessions.map((hist) => (
                                <button
                                    key={hist.id}
                                    onClick={() => handleSelectSession(hist)}
                                    className={`chat-session-row w-full text-left px-4 py-3 border-b border-steel-50 hover:bg-steel-50 transition-colors cursor-pointer ${hist.id === sessionId ? "is-active bg-brand-50 border-l-2 border-l-brand-400" : ""}`}
                                    aria-current={hist.id === sessionId ? "true" : undefined}
                                >
                                    <div className="flex items-center justify-between mb-1">
                                        <span className="chat-session-name text-sm font-medium text-steel-700 truncate max-w-[140px]">
                                            {hist.bot_name || "Bot"}
                                        </span>
                                        <span className={`chat-session-status text-xs px-1.5 py-0.5 rounded-full font-medium ${hist.status === "active" ? "bg-emerald-50 text-emerald-600" :
                                            hist.status === "human_takeover" ? "bg-amber-50 text-amber-600" :
                                                "bg-steel-100 text-steel-500"
                                            }`}>
                                            {hist.status === "active" ? t("chat.statusActive") : hist.status === "human_takeover" ? t("chat.statusTakeover") : t("chat.statusResolved")}
                                        </span>
                                    </div>
                                    <p className="chat-session-meta text-xs text-steel-400">
                                        {timeAgo(hist.last_message_at, { justNow: t("chat.justNow"), minutesAgo: t("chat.minutesAgo"), hoursAgo: t("chat.hoursAgo"), daysAgo: t("chat.daysAgo") })}
                                    </p>
                                </button>
                            ))
                        )}
                    </div>
                </aside>
            )}

            {/* ── Main Chat Area ──────────────────────────────────── */}
            <div className="chat-main flex-1 flex flex-col min-w-0">
                {/* ── Messages ────────────────────────────────────────── */}
                <div ref={messagesContainerRef} className="chat-scroll flex-1 overflow-y-auto">
                    <div className="chat-context-bar" aria-label={t("chat.activeBotLabel")}>
                        {!sidebarOpen && (
                            <button
                                onClick={() => setSidebarOpen(true)}
                                className="chat-icon-button p-1.5 text-steel-400 hover:text-steel-600 transition-colors cursor-pointer"
                                title={t("chat.showHistory")}
                                aria-label={t("chat.showHistory")}
                            >
                                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor" className="w-4 h-4">
                                    <path fillRule="evenodd" d="M2 3.75A.75.75 0 0 1 2.75 3h10.5a.75.75 0 0 1 0 1.5H2.75A.75.75 0 0 1 2 3.75ZM2 8a.75.75 0 0 1 .75-.75h10.5a.75.75 0 0 1 0 1.5H2.75A.75.75 0 0 1 2 8Zm0 4.25a.75.75 0 0 1 .75-.75h10.5a.75.75 0 0 1 0 1.5H2.75a.75.75 0 0 1-.75-.75Z" clipRule="evenodd" />
                                </svg>
                            </button>
                        )}
                        <div className="chat-bot-picker relative">
                            <button
                                onClick={() => setBotDropdownOpen(!botDropdownOpen)}
                                className="chat-bot-trigger flex items-center gap-2 px-3 py-1.5 border border-steel-200 rounded-lg text-sm font-medium text-steel-800 hover:border-brand-400 transition-colors cursor-pointer"
                                aria-expanded={botDropdownOpen}
                                aria-haspopup="true"
                                aria-label={`${t("chat.activeBotLabel")}: ${selectedBot?.name || t("chat.selectBot")}`}
                            >
                                <BotAvatar />
                                <span className="chat-bot-context-copy">
                                    <span className="chat-bot-context-label">{t("chat.activeBotLabel")}</span>
                                    <span className="chat-bot-context-name">{selectedBot?.name || t("chat.selectBot")}</span>
                                </span>
                                <ChevronDownIcon />
                            </button>

                            {botDropdownOpen && (
                                <div className="chat-bot-menu absolute top-full left-0 mt-1 w-64 bg-white border border-steel-200 rounded-xl shadow-lg z-20 py-1 animate-fade-in">
                                    {bots.length === 0 ? (
                                        <p className="px-4 py-3 text-xs text-steel-400">{t("chat.noBots")}</p>
                                    ) : (
                                        bots.map((bot) => (
                                            <button
                                                key={bot.id}
                                                onClick={() => {
                                                    setSelectedBotId(bot.id);
                                                    setBotDropdownOpen(false);
                                                }}
                                                className={`w-full text-left px-4 py-2.5 text-sm hover:bg-steel-50 transition-colors cursor-pointer ${bot.id === selectedBotId ? "bg-brand-50 text-brand-700 font-medium" : "text-steel-700"
                                                    }`}
                                                aria-pressed={bot.id === selectedBotId}
                                            >
                                                <p className="font-medium">{bot.name}</p>
                                                {bot.description && (
                                                    <p className="text-[11px] text-steel-400 truncate mt-0.5">{bot.description}</p>
                                                )}
                                            </button>
                                        ))
                                    )}
                                </div>
                            )}
                        </div>

                        {messages.length > 0 && (
                            <button
                                onClick={handleNewChat}
                                className="chat-new-button flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-steel-600 bg-steel-50 border border-steel-200 rounded-lg hover:bg-steel-100 hover:text-steel-800 transition-colors cursor-pointer"
                            >
                                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor" className="w-3.5 h-3.5">
                                    <path d="M8.75 3.75a.75.75 0 0 0-1.5 0v3.5h-3.5a.75.75 0 0 0 0 1.5h3.5v3.5a.75.75 0 0 0 1.5 0v-3.5h3.5a.75.75 0 0 0 0-1.5h-3.5v-3.5Z" />
                                </svg>
                                {t("chat.newChat")}
                            </button>
                        )}
                    </div>
                    <div className="chat-transcript max-w-3xl mx-auto px-4 sm:px-6 py-6">
                        {/* Welcome State */}
                        {messages.length === 0 && (
                            <div className="chat-empty flex flex-col items-center justify-center min-h-[60vh] text-center animate-fade-in">
                                <img
                                    src="/sundae-icecream-logo.png"
                                    alt="Sundae"
                                    width={220}
                                    height={150}
                                    className="chat-empty-logo"
                                />
                                <h2 className="text-xl font-bold text-steel-900 mb-2">
                                    {t("chat.welcome")}
                                </h2>
                                <p className="text-sm text-steel-500 max-w-sm mb-8 leading-relaxed">
                                    {selectedBot
                                        ? (selectedBot.description || t("chat.welcomeBot").replace("{name}", selectedBot.name))
                                        : t("chat.welcomeSelectBot")}
                                </p>

                                {/* Suggestion Cards */}
                                <div className="chat-prompts grid grid-cols-1 sm:grid-cols-3 gap-3 w-full max-w-lg">
                                    {[
                                        { text: t("chat.suggestion1") },
                                        { text: t("chat.suggestion2") },
                                        { text: t("chat.suggestion3") },
                                    ].map((s) => (
                                        <button
                                            key={s.text}
                                            onClick={() => {
                                                const q = s.text.replace(/\n/g, "");
                                                setInput(q);
                                                inputRef.current?.focus();
                                            }}
                                            className="chat-prompt group flex flex-col items-start gap-2 p-4 bg-white rounded-2xl border border-steel-200 transition-colors duration-200 cursor-pointer text-left"
                                        >
                                            <span className="text-xs text-steel-600 group-hover:text-steel-800 transition-colors leading-relaxed whitespace-pre-line">
                                                {s.text}
                                            </span>
                                        </button>
                                    ))}
                                </div>
                            </div>
                        )}

                        {/* Chat Messages */}
                        <div className="chat-message-list space-y-6" role="log" aria-live="polite" aria-relevant="additions">
                            {messages.map((msg, msgIdx) => {
                                // Hide user_read and admin_seen system messages
                                if (msg.role === "system" && (msg.content === "user_read" || msg.content === "admin_seen")) {
                                    return null;
                                }

                                // System messages — centered banner
                                if (msg.role === "system") {
                                    return (
                                        <div key={msg.id} className="flex justify-center animate-fade-in">
                                            <div className="bg-amber-50 text-amber-700 text-xs font-medium px-4 py-2 rounded-full border border-amber-200">
                                                {msg.content}
                                            </div>
                                        </div>
                                    );
                                }

                                const isUser = msg.role === "user";
                                const isAdmin = msg.role === "admin";

                                // Read receipt: user's message seen by admin?
                                const hasAdminSeen = isUser && messages.slice(msgIdx + 1).some(
                                    (m) => m.content === "admin_seen" && m.role === "system"
                                );

                                return (
                                    <div
                                        key={msg.id}
                                        className={`chat-message-row flex gap-3 animate-fade-in ${isUser ? "is-user justify-end" : isAdmin ? "is-admin justify-start" : "is-assistant justify-start"}`}
                                    >
                                        {/* AI / Admin Avatar */}
                                        {msg.role === "assistant" && (
                                            activeOrgLogo ? (
                                                <img src={activeOrgLogo} alt="" className="w-8 h-8 rounded-xl object-cover shrink-0 mt-0.5 shadow-sm" onError={(e) => { (e.currentTarget as HTMLImageElement).style.display = "none"; }} />
                                            ) : (
                                                <div className="w-8 h-8 rounded-xl bg-brand-400 flex items-center justify-center text-steel-900 text-xs font-bold shrink-0 mt-0.5 shadow-sm">
                                                    {(activeOrgName || "S")[0].toUpperCase()}
                                                </div>
                                            )
                                        )}
                                        {isAdmin && (
                                            <div className="w-8 h-8 rounded-xl bg-blue-500 flex items-center justify-center text-white text-xs font-bold shrink-0 mt-0.5 shadow-sm">
                                                A
                                            </div>
                                        )}

                                        <div
                                            className={`chat-bubble max-w-[75%] ${isUser
                                                ? "bg-steel-800 text-white rounded-2xl rounded-br-lg px-4 py-3 shadow-md shadow-steel-300"
                                                : isAdmin
                                                    ? "bg-blue-50 text-steel-800 rounded-2xl rounded-bl-lg px-4 py-3 border border-blue-200 shadow-sm"
                                                    : "bg-white text-steel-800 rounded-2xl rounded-bl-lg px-4 py-3 border border-steel-200 shadow-sm"
                                                }`}
                                        >
                                            {isAdmin && (
                                                <p className="text-[10px] font-semibold text-blue-500 mb-1">{t("chat.staffLabel")}</p>
                                            )}
                                            {msg.notices?.map((notice, i) => <p key={`${notice.code}-${i}`} role="note" className="mb-2 text-sm text-amber-700">⚠ {notice.message}</p>)}
                                            <p className="text-[14px] leading-relaxed">{renderWithCitations(msg.content, msg.sources)}</p>

                                            {/* Source Pills */}
                                            {msg.role === "assistant" && msg.sources && msg.sources.length > 0 && (
                                                <div className="mt-3 pt-3 border-t border-steel-100">
                                                    <div className="flex items-center gap-1.5 mb-2">
                                                        <SourceIcon />
                                                        <span className="text-[11px] font-medium text-steel-400">{t("chat.sourcesLabel")}</span>
                                                    </div>
                                                    <div className="flex flex-wrap gap-1.5">
                                                        {msg.sources.map((src, i) => {
                                                            const docLabel = src.document_name ?? `${src.document_id.slice(0, 8)}…`;
                                                            const pageLabel = src.page_start != null
                                                                ? src.page_start === src.page_end || src.page_end == null
                                                                    ? `${t("chat.page")} ${src.page_start}`
                                                                    : `${t("chat.page")} ${src.page_start}–${src.page_end}`
                                                                : null;
                                                            return (
                                                                <button
                                                                    type="button"
                                                                    key={i}
                                                                    onClick={() => setViewerState({ documentId: src.document_id, pageStart: src.page_start })}
                                                                    className="chat-source-pill inline-flex items-center gap-1.5 text-[10px] font-medium bg-steel-50 text-steel-500 pl-1 pr-2.5 py-0.5 rounded-full border border-steel-200 cursor-pointer transition-colors"
                                                                    title={`${docLabel}${pageLabel ? ` — ${pageLabel}` : ""} (${(src.score * 100).toFixed(0)}%)`}
                                                                >
                                                                    <span className="inline-flex items-center justify-center bg-brand-400 text-steel-900 font-bold text-[9px] w-3.5 h-3.5 rounded-full shrink-0">{i + 1}</span>
                                                                    <span className="truncate max-w-[120px]">{docLabel}</span>
                                                                    {pageLabel && (
                                                                        <span className="text-steel-400 shrink-0">{pageLabel}</span>
                                                                    )}
                                                                </button>
                                                            );
                                                        })}
                                                    </div>
                                                </div>
                                            )}

                                            <p className={`text-[10px] mt-2 flex items-center gap-1 ${isUser ? "text-steel-400" : "text-steel-400"}`}>
                                                {msg.timestamp.toLocaleTimeString("th-TH", { hour: "2-digit", minute: "2-digit" })}
                                                {isUser && sessionStatus === "human_takeover" && (
                                                    <span className={`font-medium ${hasAdminSeen ? "text-blue-500" : ""}`}>
                                                        {hasAdminSeen ? (
                                                            <>
                                                                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor" className="w-3 h-3 inline">
                                                                    <path fillRule="evenodd" d="M12.416 3.376a.75.75 0 0 1 .208 1.04l-5 7.5a.75.75 0 0 1-1.154.114l-3-3a.75.75 0 0 1 1.06-1.06l2.353 2.353 4.493-6.74a.75.75 0 0 1 1.04-.207Z" clipRule="evenodd" />
                                                                </svg>
                                                                {" "}{t("chat.adminSeen")}
                                                            </>
                                                        ) : (
                                                            <>· {t("chat.sent")}</>
                                                        )}
                                                    </span>
                                                )}
                                            </p>
                                        </div>

                                        {/* User Avatar */}
                                        {isUser && (
                                            userAvatarUrl ? (
                                                <img src={userAvatarUrl} alt="" className="w-8 h-8 rounded-xl object-cover shrink-0 mt-0.5" onError={(e) => { (e.currentTarget as HTMLImageElement).style.display = "none"; }} />
                                            ) : (
                                                <div className="w-8 h-8 rounded-xl bg-steel-700 flex items-center justify-center text-white text-xs font-semibold shrink-0 mt-0.5">
                                                    {(user?.first_name || user?.email)?.[0]?.toUpperCase() || "U"}
                                                </div>
                                            )
                                        )}
                                    </div>
                                );
                            })}

                            {/* Typing Indicator — hide once streaming starts */}
                            {isLoading && !isStreaming && (
                                <div className="flex gap-3 animate-fade-in">
                                    {activeOrgLogo ? (
                                        <img src={activeOrgLogo} alt="" className="w-8 h-8 rounded-xl object-cover shrink-0 shadow-sm" onError={(e) => { (e.currentTarget as HTMLImageElement).style.display = "none"; }} />
                                    ) : (
                                        <div className="w-8 h-8 rounded-xl bg-brand-400 flex items-center justify-center text-steel-900 text-xs font-bold shrink-0 shadow-sm">
                                            {(activeOrgName || "S")[0].toUpperCase()}
                                        </div>
                                    )}
                                    <div className="bg-white rounded-2xl rounded-bl-lg px-5 py-4 border border-steel-200 shadow-sm">
                                        <div className="flex items-center gap-2">
                                            <div className="flex items-center gap-1.5">
                                                <span className="w-2 h-2 bg-steel-400 rounded-full animate-pulse-dot-1"></span>
                                                <span className="w-2 h-2 bg-steel-400 rounded-full animate-pulse-dot-2"></span>
                                                <span className="w-2 h-2 bg-steel-400 rounded-full animate-pulse-dot-3"></span>
                                            </div>
                                            <span
                                                className="text-[11px] text-steel-400 ml-1"
                                                title={pipelineTraceId ? `Trace ${pipelineTraceId}` : undefined}
                                            >
                                                {t(CHAT_STAGE_KEYS[pipelineStage ?? "classifying"])}
                                                {` · ${loadingSeconds}s`}
                                            </span>
                                        </div>
                                    </div>
                                </div>
                            )}

                            {/* Fix 3: Resolved state — show "start new chat" prompt */}
                            {sessionStatus === "resolved" && (
                                <div className="flex flex-col items-center gap-3 py-6 animate-fade-in">
                                    <div className="bg-steel-50 text-steel-500 text-xs font-medium px-4 py-2 rounded-full border border-steel-200">
                                        {t("chat.caseResolved")}
                                    </div>
                                    <button
                                        onClick={handleNewChat}
                                        className="flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-brand-400 rounded-xl hover:bg-brand-500 transition-colors cursor-pointer shadow-sm shadow-brand-200"
                                    >
                                        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor" className="w-4 h-4">
                                            <path d="M8.75 3.75a.75.75 0 0 0-1.5 0v3.5h-3.5a.75.75 0 0 0 0 1.5h3.5v3.5a.75.75 0 0 0 1.5 0v-3.5h3.5a.75.75 0 0 0 0-1.5h-3.5v-3.5Z" />
                                        </svg>
                                        {t("chat.startNewChat")}
                                    </button>
                                </div>
                            )}

                            <div ref={messagesEndRef} />
                        </div>
                    </div>
                </div>

                {/* ── Human Takeover Banner ─────────────────────────── */}
                {sessionStatus === "human_takeover" && (
                    <div className="chat-handoff-banner bg-blue-50 border-t border-blue-200 px-4 py-2.5 flex flex-col items-center gap-1.5" role="status">
                        <div className="flex items-center justify-center gap-3">
                            <span className="text-xs font-medium text-blue-700">
                                {t("chat.staffCaring")}
                            </span>
                            <button
                                onClick={handleCancelHuman}
                                className="text-[11px] font-medium text-red-600 bg-red-50 border border-red-200 px-3 py-1 rounded-full hover:bg-red-100 transition-colors cursor-pointer"
                            >
                                {t("chat.cancelHuman")}
                            </button>
                        </div>
                    </div>
                )}

                {/* ── Composer and contextual actions ──────────────────── */}
                {sessionStatus !== "resolved" && (
                    <div className="chat-composer-shell bg-white/80 border-t border-steel-100">
                        <div className="chat-composer-wrap max-w-3xl mx-auto px-4 sm:px-6 py-4">
                            <div className="chat-composer flex items-end gap-3 bg-white rounded-2xl border-2 border-brand-400 transition-colors duration-200 px-4 py-2.5">
                                <textarea
                                    ref={inputRef}
                                    value={input}
                                    onChange={handleInputChange}
                                    onKeyDown={handleKeyDown}
                                    placeholder={sessionStatus === "human_takeover" ? t("chat.placeholderHuman") : t("chat.placeholder")}
                                    disabled={(isLoading && sessionStatus !== "human_takeover") || !selectedBotId || !sessionId}
                                    rows={1}
                                    className="chat-composer-input flex-1 bg-transparent text-sm text-steel-800 placeholder:text-steel-400 resize-none outline-none max-h-[150px] py-1 leading-relaxed disabled:opacity-50"
                                    aria-label={sessionStatus === "human_takeover" ? t("chat.placeholderHuman") : t("chat.placeholder")}
                                />
                                {isLoading && sessionStatus !== "human_takeover" ? (
                                    <button
                                        onClick={handleCancel}
                                        className="w-9 h-9 bg-red-500 text-white rounded-xl flex items-center justify-center hover:bg-red-600 transition-colors duration-200 cursor-pointer shrink-0"
                                        title={t("chat.cancelRequest")}
                                        aria-label={t("chat.cancelRequest")}
                                    >
                                        <StopIcon />
                                    </button>
                                ) : (
                                    <button
                                        onClick={handleSend}
                                        disabled={isLoading || !input.trim() || !selectedBotId || !sessionId}
                                        className="chat-send-button w-9 h-9 bg-brand-400 text-steel-900 rounded-xl flex items-center justify-center disabled:bg-steel-200 disabled:text-steel-400 transition-colors duration-200 cursor-pointer disabled:cursor-not-allowed shrink-0"
                                        aria-label={t("chat.sendMessage")}
                                    >
                                        <SendIcon />
                                    </button>
                                )}
                            </div>
                            <div className="chat-composer-meta">
                                {messages.length > 0 && (sessionStatus === "active" || sessionStatus === "helped") && !isLoading && (
                                    <button
                                        type="button"
                                        onClick={handleRequestHuman}
                                        disabled={handoffRequesting}
                                        className="chat-human-button"
                                        data-state={handoffRequesting ? "loading" : handoffFailed ? "error" : "idle"}
                                        aria-label={handoffButtonLabel}
                                        aria-busy={handoffRequesting}
                                    >
                                        <span className="chat-human-button__icon">
                                            {handoffRequesting ? <span className="chat-human-button__spinner" aria-hidden="true" /> : <StaffIcon />}
                                        </span>
                                        <span className="chat-human-button__label" aria-live="polite">
                                            {handoffButtonLabel}
                                        </span>
                                    </button>
                                )}
                                <p className="chat-composer-note">
                                    {t("chat.footer")}
                                </p>
                            </div>
                        </div>
                    </div>
                )}
            </div> {/* end Main Chat Area */}

            {/* Document Preview Modal */}
            {viewerState && (
                <DocumentViewer
                    documentId={viewerState.documentId}
                    organizationId={orgId}
                    page={viewerState.pageStart}
                    onClose={() => setViewerState(null)}
                />
            )}
        </div>
    );
}
