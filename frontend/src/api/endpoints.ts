/**
 * SUNDAE Frontend — API Endpoint Definitions
 *
 * Centralized API calls matching the FastAPI backend endpoints.
 * Updated for Omnichannel support (Web + LINE).
 */

import apiClient, { getValidToken, refreshTokenOnce } from "./axios";
import type {
    AccessGroup,
    Bot,
    ChatAskResponse,
    SystemNotice,
    Document,
    IngestionOverview,
    DocumentProcessingStatus,
    ChatStreamStatus,
    DocumentRetryResponse,
    DocumentUploadResponse,
    OrgInvitation,
    OrgMember,
    SourceReference,
    OrgMembership,
    MyInvitation,
    PendingUser,
    ApprovedUser,
    ChatMessage,
    PagedSessionsResponse,
    Organization,
    PlatformSource,
} from "../types";

// ── Documents ───────────────────────────────────────────────────

export const documentsApi = {
    /** Store and enqueue a document. Processing status is observed via list/getStatus. */
    upload: (file: File, botIds: string[], organizationId: string, tags: string[] = []) => {
        const formData = new FormData();
        formData.append("file", file);
        if (botIds.length > 0) formData.append("bot_ids", botIds.join(","));
        if (tags.length > 0) formData.append("tags", tags.join(","));
        formData.append("organization_id", organizationId);

        return apiClient.post<DocumentUploadResponse>(
            "/api/documents/upload",
            formData,
            {
                headers: { "Content-Type": "multipart/form-data" },
                // This covers file transfer only; background OCR is not part of
                // the request lifecycle once the server accepts the upload.
                timeout: 300_000,
            }
        );
    },

    /** List all documents for an organization. */
    list: (organizationId: string) =>
        apiClient.get<Document[]>("/api/documents", {
            params: { organization_id: organizationId },
        }),

    /** Get lightweight processing status without loading the document list. */
    getStatus: (documentId: string, organizationId: string) =>
        apiClient.get<DocumentProcessingStatus>(`/api/documents/${documentId}/status`, {
            params: { organization_id: organizationId },
        }),

    /** Get all active processing snapshots in one tenant-scoped request. */
    getStatuses: (documentIds: string[], organizationId: string) => {
        const params = new URLSearchParams();
        params.set("organization_id", organizationId);
        documentIds.forEach((documentId) => params.append("document_ids", documentId));
        return apiClient.get<DocumentProcessingStatus[]>("/api/documents/status/batch", {
            params,
        });
    },

    /** Aggregate queue, worker, and duration health for organization admins. */
    getIngestionOverview: (organizationId: string) =>
        apiClient.get<IngestionOverview>("/api/documents/ingestion/overview", {
            params: { organization_id: organizationId },
        }),

    /** Re-enqueue a failed document using its already-stored original file. */
    retry: (documentId: string, organizationId: string) =>
        apiClient.post<DocumentRetryResponse>(`/api/documents/${documentId}/retry`, null, {
            params: { organization_id: organizationId },
        }),

    /** Delete a document. */
    delete: (documentId: string, organizationId: string) =>
        apiClient.delete(`/api/documents/${documentId}`, {
            params: { organization_id: organizationId },
        }),

    /** Replace the full list of bots linked to a document. */
    linkBots: (documentId: string, organizationId: string, botIds: string[]) =>
        apiClient.patch(`/api/documents/${documentId}/link-bots`, { bot_ids: botIds }, {
            params: { organization_id: organizationId },
        }),

    /** Get a signed preview/download URL for the original uploaded file. */
    getPreviewUrl: (documentId: string, organizationId: string, download = false) =>
        apiClient.get<{ url: string; filename: string; mime_type: string }>(`/api/documents/${documentId}/preview`, {
            params: { organization_id: organizationId, download },
        }),

    /** Update tags for a document. */
    updateTags: (documentId: string, organizationId: string, tags: string[]) =>
        apiClient.patch(`/api/documents/${documentId}/tags`, { tags }, {
            params: { organization_id: organizationId },
        }),

    /** Get all unique tags in an organization. */
    listTags: (organizationId: string) =>
        apiClient.get<{ tags: string[] }>("/api/documents/tags/all", {
            params: { organization_id: organizationId },
        }),

    /** Rename a tag across all documents in an organization. */
    renameTag: (organizationId: string, oldName: string, newName: string) =>
        apiClient.patch("/api/documents/tags/rename", { old_name: oldName, new_name: newName }, {
            params: { organization_id: organizationId },
        }),
};

// ── Chat (Omnichannel) ──────────────────────────────────────────

export interface ChatAskParams {
    userQuery: string;
    organizationId: string;
    botId: string;
    platformUserId: string;
    platformSource?: PlatformSource;
    sessionId?: string;
}

export const chatApi = {
    /** Send a question to the RAG pipeline (omnichannel). */
    ask: ({
        userQuery,
        organizationId,
        botId,
        platformUserId,
        platformSource = "web",
        sessionId,
    }: ChatAskParams) =>
        apiClient.post<ChatAskResponse>("/api/chat/ask", {
            user_query: userQuery,
            organization_id: organizationId,
            bot_id: botId,
            platform_user_id: platformUserId,
            platform_source: platformSource,
            session_id: sessionId,
            supports_notices: true,
        }, {
            timeout: 300_000,
        }),

    /** Stream a response from the RAG pipeline via SSE.
     *  Returns an AbortController so the caller can cancel the request. */
    askStream: (
        params: ChatAskParams,
        onToken: (token: string) => void,
        onSources: (sources: SourceReference[]) => void,
        onDone: () => void,
        onError: (error: string) => void,
        onReplace?: (content: string) => void,
        onStatus?: (status: ChatStreamStatus) => void,
        onNotices?: (notices: SystemNotice[]) => void,
    ): AbortController => {
        // Create controller upfront so caller can abort before the async work starts
        const controller = new AbortController();
        let timeoutId: ReturnType<typeof setTimeout> | null = null;
        let timedOut = false;
        const armTimeout = (milliseconds: number) => {
            if (timeoutId !== null) clearTimeout(timeoutId);
            timeoutId = setTimeout(() => {
                timedOut = true;
                controller.abort();
            }, milliseconds);
        };
        // Allow model loading/retrieval to start, then use an idle timeout that
        // is refreshed by every SSE byte (including server heartbeats).
        armTimeout(120_000);

        // Fire-and-forget the async work (outer try/catch guarantees onError is always called)
        (async () => {
            try {
                if (controller.signal.aborted) {
                    onError("ยกเลิกคำขอแล้ว");
                    return;
                }

                // Get token — uses shared getValidToken() which auto-refreshes if near expiry
                const token = await getValidToken();

                if (!token) {
                    try {
                        const { useToastStore } = await import("../store/toastStore");
                        useToastStore.getState().addToast(
                            "warning",
                            "เซสชันหมดอายุ กรุณาเข้าสู่ระบบใหม่",
                            8000,
                        );
                    } catch { /* ignore if toast not available */ }
                    await new Promise((r) => setTimeout(r, 1500));
                    window.location.href = "/login";
                    onError("Not authenticated");
                    return;
                }

                if (controller.signal.aborted) {
                    onError("ยกเลิกคำขอแล้ว");
                    return;
                }

                const baseUrl = import.meta.env.VITE_API_BASE_URL || "http://localhost:8001";

                const payload = {
                    user_query: params.userQuery,
                    organization_id: params.organizationId,
                    bot_id: params.botId,
                    platform_user_id: params.platformUserId,
                    platform_source: params.platformSource || "web",
                    session_id: params.sessionId,
                    supports_notices: true,
                };

                const doFetch = async (accessToken: string) => {
                    const headers: Record<string, string> = {
                        "Content-Type": "application/json",
                        "Authorization": `Bearer ${accessToken}`,
                    };
                    try {
                        const activeOrgId = localStorage.getItem("sundae_active_org_id");
                        if (activeOrgId) headers["X-Active-Org"] = activeOrgId;
                    } catch { /* ignore */ }
                    return await fetch(`${baseUrl}/api/chat/ask/stream`, {
                        method: "POST",
                        headers,
                        body: JSON.stringify(payload),
                        signal: controller.signal,
                    });
                };

                let response = await doFetch(token);

                // Retry once on 401 (expired access token) — align behavior with axios interceptor
                if (response.status === 401) {
                    const freshToken = await refreshTokenOnce();
                    if (!freshToken) {
                        try {
                            const { useToastStore } = await import("../store/toastStore");
                            useToastStore.getState().addToast(
                                "warning",
                                "เซสชันหมดอายุ กรุณาเข้าสู่ระบบใหม่",
                                8000,
                            );
                        } catch { /* ignore if toast not available */ }
                        // Small delay so the toast is visible before redirect
                        await new Promise((r) => setTimeout(r, 1500));
                        window.location.href = "/login";
                        onError("Session expired (401)");
                        return;
                    }
                    response = await doFetch(freshToken);
                }

                if (!response.ok) {
                    let errorMessage = `HTTP ${response.status}`;
                    try {
                        const errorBody = await response.json();
                        if (errorBody?.detail) {
                            errorMessage = typeof errorBody.detail === "string"
                                ? `${errorMessage} (${errorBody.detail})`
                                : `${errorMessage} (${JSON.stringify(errorBody.detail)})`;
                        }
                    } catch {
                        // Fall back to HTTP status if body is not JSON
                    }
                    onError(errorMessage);
                    return;
                }

                const reader = response.body?.getReader();
                if (!reader) {
                    onError("No response body");
                    return;
                }
                // The backend starts SSE before query planning and refreshes
                // this idle window with status events and heartbeats.
                armTimeout(60_000);

                const decoder = new TextDecoder();
                let buffer = "";
                let doneSignaled = false;

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    armTimeout(60_000);

                    buffer += decoder.decode(value, { stream: true });
                    const lines = buffer.split("\n");
                    buffer = lines.pop() || "";

                    for (const line of lines) {
                        if (!line.startsWith("data: ")) continue;
                        try {
                            const data = JSON.parse(line.slice(6));
                            if (data.type === "token") {
                                onToken(data.content);
                            } else if (data.type === "metadata") {
                                onNotices?.(data.notices ?? []);
                            } else if (data.type === "sources") {
                                onSources(data.sources);
                            } else if (data.type === "replace") {
                                if (onReplace) onReplace(data.content);
                            } else if (data.type === "status") {
                                if (onStatus) onStatus(data as ChatStreamStatus);
                            } else if (data.type === "error") {
                                const traceSuffix = data.trace_id
                                    ? ` (trace: ${data.trace_id})`
                                    : "";
                                onError(`${data.message || "Pipeline failed"}${traceSuffix}`);
                            } else if (data.type === "done") {
                                doneSignaled = true;
                                if (timeoutId !== null) clearTimeout(timeoutId);
                                onDone();
                                // `done` is authoritative. Closing the local
                                // reader is best-effort and must not turn a
                                // successful response into a later onError.
                                try {
                                    await reader.cancel();
                                } catch { /* stream is already complete */ }
                                return;
                            }
                        } catch { /* skip malformed */ }
                    }
                }
                if (!doneSignaled) {
                    onError("Connection closed before the response completed.");
                }
            } catch (err: unknown) {
                console.error("[askStream] Error:", err);
                if (err instanceof Error && err.name === "AbortError") {
                    onError(
                        timedOut
                            ? "Response timed out. Please try again."
                            : "ยกเลิกคำขอแล้ว",
                    );
                } else {
                    onError(err instanceof Error ? err.message : "เกิดข้อผิดพลาด");
                }
            } finally {
                if (timeoutId !== null) clearTimeout(timeoutId);
            }
        })();

        return controller;
    },

    /** User requests a human agent to take over the session. */
    requestHuman: (sessionId: string, organizationId: string, botId: string) =>
        apiClient.post("/api/chat/request-human", {
            session_id: sessionId,
            organization_id: organizationId,
            bot_id: botId,
        }),

    /** User cancels a pending human handoff request. */
    cancelHuman: (sessionId: string, organizationId: string) =>
        apiClient.post("/api/chat/cancel-human", {
            session_id: sessionId,
            organization_id: organizationId,
        }),

    /** Send a plain user message (no RAG) — used during human_takeover. */
    sendMessage: (sessionId: string, organizationId: string, content: string) =>
        apiClient.post("/api/chat/send-message", {
            session_id: sessionId,
            organization_id: organizationId,
            content,
        }),
};

// ── Bots ────────────────────────────────────────────────────────

export const accessGroupsApi = {
    /** List reusable access groups for an organization. */
    list: (organizationId: string) =>
        apiClient.get<AccessGroup[]>(`/api/orgs/${organizationId}/access-groups`),

    /** Create a reusable access group. */
    create: (organizationId: string, data: {
        name: string;
        description?: string | null;
        member_ids: string[];
    }) => apiClient.post<AccessGroup>(`/api/orgs/${organizationId}/access-groups`, data),

    /** Replace group metadata and membership. */
    update: (organizationId: string, groupId: string, data: {
        name?: string;
        description?: string | null;
        member_ids?: string[];
    }) => apiClient.put<AccessGroup>(`/api/orgs/${organizationId}/access-groups/${groupId}`, data),

    /** Delete a group and revoke all bot assignments that reference it. */
    delete: (organizationId: string, groupId: string) =>
        apiClient.delete<{ message: string; group_id: string; bots_unlinked: number }>(
            `/api/orgs/${organizationId}/access-groups/${groupId}`,
        ),
};

export const botsApi = {
    /** Create a new bot. */
    create: (data: {
        name: string;
        organization_id: string;
        description?: string;
        system_prompt?: string;
        is_web_enabled?: boolean;
        visibility?: string;
        visible_to?: string[];
        visibility_label?: string | null;
        access_group_ids?: string[];
    }) => apiClient.post<Bot>("/api/bots", data),

    /** List all bots for an organization. */
    list: (organizationId: string) =>
        apiClient.get<Bot[]>("/api/bots", {
            params: { organization_id: organizationId },
        }),

    /** Get a single bot. */
    get: (botId: string, organizationId: string) =>
        apiClient.get<Bot>(`/api/bots/${botId}`, {
            params: { organization_id: organizationId },
        }),

    /** Update bot fields. */
    update: (botId: string, organizationId: string, data: Partial<Bot>) =>
        apiClient.put<Bot>(`/api/bots/${botId}`, data, {
            params: { organization_id: organizationId },
        }),

    /** Delete a bot. */
    delete: (botId: string, organizationId: string) =>
        apiClient.delete(`/api/bots/${botId}`, {
            params: { organization_id: organizationId },
        }),

    /** Rename a visibility label across all bots in an organization. */
    renameVisibilityLabel: (organizationId: string, oldName: string, newName: string) =>
        apiClient.patch("/api/bots/visibility-label/rename", { old_name: oldName, new_name: newName }, {
            params: { organization_id: organizationId },
        }),
};

// ── Inbox ───────────────────────────────────────────────────────

export const inboxApi = {
    /** List chat sessions for an organization. */
    listSessions: (organizationId: string, page = 1, pageSize = 20) =>
        apiClient.get<PagedSessionsResponse>("/api/inbox/sessions", {
            params: { organization_id: organizationId, page, page_size: pageSize },
        }),

    /** Get messages for a specific session. */
    getMessages: (sessionId: string, organizationId: string) =>
        apiClient.get<ChatMessage[]>(`/api/inbox/sessions/${sessionId}/messages`, {
            params: { organization_id: organizationId, supports_notices: true },
        }),

    /** Update session status. */
    updateStatus: (sessionId: string, organizationId: string, status: string) =>
        apiClient.put(
            `/api/inbox/sessions/${sessionId}/status`,
            { status },
            { params: { organization_id: organizationId } }
        ),

    /** Admin sends a reply message into a session. */
    sendMessage: (sessionId: string, organizationId: string, content: string) =>
        apiClient.post(
            `/api/inbox/sessions/${sessionId}/messages`,
            { content },
            { params: { organization_id: organizationId } }
        ),

    /** Poll for new messages after a given timestamp. */
    getNewMessages: (sessionId: string, organizationId: string, after: string) =>
        apiClient.get(`/api/inbox/sessions/${sessionId}/messages/new`, {
            params: { organization_id: organizationId, after, supports_notices: true },
        }),

    /** List current user's own chat sessions (any approved role). */
    mySessions: (organizationId: string) =>
        apiClient.get("/api/inbox/my-sessions", {
            params: { organization_id: organizationId },
        }),

    /** Count sessions with human_takeover status (for badge). */
    takeoverCount: (organizationId: string) =>
        apiClient.get<{ count: number }>("/api/inbox/takeover-count", {
            params: { organization_id: organizationId },
        }),

    /** Get dashboard summary metrics for an organization. */
    dashboard: (organizationId: string) =>
        apiClient.get<{
            days: { date: string; count: number }[];
            today_count: number;
            waiting_count: number;
            unknown_wait_count: number;
            oldest_waiting_since: string | null;
            timezone: string;
            updated_at: string;
        }>("/api/inbox/dashboard", {
            params: { organization_id: organizationId },
        }),
};

// ── Admin (User Approval) ────────────────────────────────────────

export const adminApi = {
    /** List pending (unapproved) users (Platform Admin). */
    listPending: () =>
        apiClient.get<PendingUser[]>("/api/admin/pending-users"),

    /** List approved users with approval history (Platform Admin). */
    listApproved: () =>
        apiClient.get<ApprovedUser[]>("/api/admin/approved-users"),

    /** Approve a user (Platform Admin). */
    approve: (userId: string) =>
        apiClient.post<{ message: string; user_id: string }>(
            `/api/admin/approve/${userId}`
        ),

    /** Reject a pending user (Platform Admin). */
    reject: (userId: string) =>
        apiClient.post<{ message: string; user_id: string }>(
            `/api/admin/reject/${userId}`
        ),

    /** List pending members in an org (Org Admin). */
    listOrgPending: (orgId: string) =>
        apiClient.get<PendingUser[]>(`/api/orgs/${orgId}/pending-members`),

    /** Approve a member in an org (Org Admin). */
    orgApprove: (orgId: string, userId: string) =>
        apiClient.post<{ message: string; user_id: string }>(
            `/api/orgs/${orgId}/approve/${userId}`
        ),

    /** Reject a member's invitation in an org (Org Admin). */
    orgReject: (orgId: string, userId: string) =>
        apiClient.post<{ message: string; user_id: string }>(
            `/api/orgs/${orgId}/reject/${userId}`
        ),

    /** Get count of pending members in an org (for badge). */
    orgPendingCount: (orgId: string) =>
        apiClient.get<{ count: number }>(`/api/orgs/${orgId}/pending-count`),
};

// ── Organizations (Multi-tenant) ────────────────────────────────

export const orgApi = {
    /** Create a new organization. First invited user becomes Org Admin. */
    create: (name: string) =>
        apiClient.post<{ id: string; name: string; slug: string }>("/api/orgs", { name }),

    /** List user's organizations (via org_members). */
    list: () =>
        apiClient.get<OrgMembership[]>("/api/orgs"),

    /** Get organization details. */
    get: (orgId: string) =>
        apiClient.get<Organization & { slug: string; status: string; created_at: string }>(
            `/api/orgs/${orgId}`
        ),

    /** Update organization name. */
    update: (orgId: string, name: string) =>
        apiClient.put(`/api/orgs/${orgId}`, { name }),

    /** Upload org logo (jpg/png/webp, max 2MB). */
    uploadLogo: (orgId: string, file: File) => {
        const form = new FormData();
        form.append("file", file);
        return apiClient.put<{ message: string }>(`/api/orgs/${orgId}/logo`, form, {
            headers: { "Content-Type": "multipart/form-data" },
        });
    },

    /** Request organization deletion. */
    requestDeletion: (orgId: string) =>
        apiClient.post(`/api/orgs/${orgId}/request-deletion`),

    /** Confirm organization deletion (other party). */
    confirmDeletion: (orgId: string) =>
        apiClient.post(`/api/orgs/${orgId}/confirm-deletion`),

    /** List members of an organization. */
    listMembers: (orgId: string) =>
        apiClient.get<OrgMember[]>(`/api/orgs/${orgId}/members`),

    /** Invite a user by email. */
    invite: (orgId: string, email: string, confirmApprove = false) =>
        apiClient.post<OrgInvitation>(`/api/orgs/${orgId}/invite`, { email, confirm_approve: confirmApprove }),

    /** Remove a member from an organization. */
    removeMember: (orgId: string, userId: string) =>
        apiClient.delete(`/api/orgs/${orgId}/members/${userId}`),

    /** List invitations sent to current user. */
    myInvitations: () =>
        apiClient.get<MyInvitation[]>("/api/orgs/invitations"),

    /** Accept an invitation. */
    acceptInvitation: (invitationId: string) =>
        apiClient.post(`/api/orgs/invitations/${invitationId}/accept`),

    /** Decline an invitation. */
    declineInvitation: (invitationId: string) =>
        apiClient.post(`/api/orgs/invitations/${invitationId}/decline`),

    /** List invitations for an org (Org Admin). */
    listOrgInvitations: (orgId: string) =>
        apiClient.get<OrgInvitation[]>(`/api/orgs/${orgId}/invitations`),

    /** Revoke a pending invitation. Org Admin only. */
    revokeInvitation: (orgId: string, invitationId: string) =>
        apiClient.post(`/api/orgs/${orgId}/invitations/${invitationId}/revoke`),

    /** Leave an organization. Last Org Admin cannot leave. */
    leave: (orgId: string) =>
        apiClient.post(`/api/orgs/${orgId}/leave`),

    /** Promote a member to Org Admin. */
    promoteMember: (orgId: string, userId: string) =>
        apiClient.post(`/api/orgs/${orgId}/members/${userId}/promote`),

    /** Demote an Org Admin to member. */
    demoteMember: (orgId: string, userId: string) =>
        apiClient.post(`/api/orgs/${orgId}/members/${userId}/demote`),

    /** Cancel pending deletion request. */
    cancelDeletion: (orgId: string) =>
        apiClient.post(`/api/orgs/${orgId}/cancel-deletion`),

    /** Update current user's profile (name + avatar). */
    updateProfile: (firstName: string, lastName: string, avatarUrl?: string | null) =>
        apiClient.put<{ first_name: string | null; last_name: string | null; avatar_url: string | null; email: string }>(
            "/api/orgs/profile/me",
            { first_name: firstName, last_name: lastName, ...(avatarUrl !== undefined ? { avatar_url: avatarUrl } : {}) },
        ),

    /** Get LINE integration config for an org. */
    getLineConfig: (orgId: string) =>
        apiClient.get<{ is_line_enabled: boolean; has_credentials: boolean; webhook_url: string }>(
            `/api/orgs/${orgId}/line-config`
        ),

    /** Update LINE integration credentials / toggle. */
    updateLineConfig: (orgId: string, data: {
        line_channel_secret?: string;
        line_access_token?: string;
        is_line_enabled?: boolean;
    }) =>
        apiClient.put<{ is_line_enabled: boolean; has_credentials: boolean; webhook_url: string }>(
            `/api/orgs/${orgId}/line-config`,
            data,
        ),

    /** Generate a 6-digit LINE binding code. */
    createLineBindingCode: (orgId: string) =>
        apiClient.post<{ code: string; expires_in: number }>(`/api/orgs/${orgId}/line-binding/code`),

    /** Check LINE binding status. */
    getLineBindingStatus: (orgId: string) =>
        apiClient.get<{ is_linked: boolean; line_user_id: string | null }>(`/api/orgs/${orgId}/line-binding`),

    /** Remove LINE binding. */
    unbindLine: (orgId: string) =>
        apiClient.delete(`/api/orgs/${orgId}/line-binding`),
};
