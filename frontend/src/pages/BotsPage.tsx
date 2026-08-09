/**
 * BotsPage — Bot Management with Create/Edit (Figma-matched)
 *
 * List view: Bot cards with search + "Create bot +" button
 * Create/Edit view: Form with name, description, system prompt, knowledge link
 *
 * Figma ref: Bots Page.png, Create Bots Page.png
 * API: botsApi (endpoints.ts)
 */

import { useState, useEffect, useCallback } from "react";
import { createPortal } from "react-dom";
import { accessGroupsApi, botsApi, documentsApi, orgApi } from "../api/endpoints";
import { useAuthStore } from "../store/authStore";
import { useOrgStore } from "../store/orgStore";
import { useToastStore } from "../store/toastStore";
import type { AccessGroup, Bot, Document, OrgMember } from "../types";
import { useT } from "../i18n";
import BotAccessSection, { type AudienceMode } from "../components/bots/BotAccessSection";
import AccessGroupManager from "../components/bots/AccessGroupManager";
import "./BotsPage.css";

// ── Icons ───────────────────────────────────────────────────────

function SearchIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
            <path fillRule="evenodd" d="M9 3.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11ZM2 9a7 7 0 1 1 12.452 4.391l3.328 3.329a.75.75 0 1 1-1.06 1.06l-3.329-3.328A7 7 0 0 1 2 9Z" clipRule="evenodd" />
        </svg>
    );
}

function PlusIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
            <path d="M10.75 4.75a.75.75 0 0 0-1.5 0v4.5h-4.5a.75.75 0 0 0 0 1.5h4.5v4.5a.75.75 0 0 0 1.5 0v-4.5h4.5a.75.75 0 0 0 0-1.5h-4.5v-4.5Z" />
        </svg>
    );
}

function BackIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-5 h-5">
            <path fillRule="evenodd" d="M17 10a.75.75 0 0 1-.75.75H5.612l4.158 3.96a.75.75 0 1 1-1.04 1.08l-5.5-5.25a.75.75 0 0 1 0-1.08l5.5-5.25a.75.75 0 1 1 1.04 1.08L5.612 9.25H16.25A.75.75 0 0 1 17 10Z" clipRule="evenodd" />
        </svg>
    );
}

function TrashIcon() {
    return (
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
            <path fillRule="evenodd" d="M8.75 1A2.75 2.75 0 0 0 6 3.75v.443c-.795.077-1.584.176-2.365.298a.75.75 0 1 0 .23 1.482l.149-.022.841 10.518A2.75 2.75 0 0 0 7.596 19h4.807a2.75 2.75 0 0 0 2.742-2.53l.841-10.519.149.023a.75.75 0 0 0 .23-1.482A41.03 41.03 0 0 0 14 4.193V3.75A2.75 2.75 0 0 0 11.25 1h-2.5ZM10 4c.84 0 1.673.025 2.5.075V3.75c0-.69-.56-1.25-1.25-1.25h-2.5c-.69 0-1.25.56-1.25 1.25v.325C8.327 4.025 9.16 4 10 4ZM8.58 7.72a.75.75 0 0 1 .7.797l-.5 6a.75.75 0 0 1-1.497-.124l.5-6a.75.75 0 0 1 .797-.672ZM12.2 7.72a.75.75 0 0 1 .797.672l.5 6a.75.75 0 1 1-1.497.124l-.5-6a.75.75 0 0 1 .7-.797ZM10 7.75a.75.75 0 0 1 .75.75v6a.75.75 0 0 1-1.5 0v-6a.75.75 0 0 1 .75-.75Z" clipRule="evenodd" />
        </svg>
    );
}

function BotAvatar() {
    return (
        <div className="bot-avatar" aria-hidden="true">
            <svg viewBox="0 0 40 40" fill="none">
                <rect x="8" y="11" width="24" height="20" rx="7" stroke="currentColor" strokeWidth="2" />
                <path d="M20 7v4M15 21h.01M25 21h.01M15 26c1.5 1 3.2 1.5 5 1.5s3.5-.5 5-1.5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
                <circle cx="20" cy="6" r="2" fill="currentColor" />
            </svg>
        </div>
    );
}

function ArrowRightIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.7">
            <path strokeLinecap="round" strokeLinejoin="round" d="M4 10h11m-4-4 4 4-4 4" />
        </svg>
    );
}

function CloseIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.7">
            <path strokeLinecap="round" d="m6 6 8 8m0-8-8 8" />
        </svg>
    );
}

function DocumentIcon() {
    return (
        <svg aria-hidden="true" className="w-5 h-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <path strokeLinecap="round" strokeLinejoin="round" d="M7 3h7l4 4v14H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Z" />
            <path strokeLinecap="round" strokeLinejoin="round" d="M14 3v5h5M9 13h6M9 17h5" />
        </svg>
    );
}

function GlobeIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <circle cx="12" cy="12" r="9" />
            <path strokeLinecap="round" d="M3 12h18M12 3c2.2 2.5 3.3 5.5 3.3 9S14.2 18.5 12 21M12 3C9.8 5.5 8.7 8.5 8.7 12S9.8 18.5 12 21" />
        </svg>
    );
}

// ── Component ───────────────────────────────────────────────────

type ViewMode = "list" | "create" | "edit";

export default function BotsPage() {
    const t = useT();
    const [bots, setBots] = useState<Bot[]>([]);
    const [loading, setLoading] = useState(true);
    const [loadError, setLoadError] = useState(false);
    const [searchQuery, setSearchQuery] = useState("");
    const [viewMode, setViewMode] = useState<ViewMode>("list");
    const [editingBot, setEditingBot] = useState<Bot | null>(null);
    const [saving, setSaving] = useState(false);
    const [deleteConfirm, setDeleteConfirm] = useState<string | null>(null);

    // Form state
    const [formName, setFormName] = useState("");
    const [formDescription, setFormDescription] = useState("");
    const [formPrompt, setFormPrompt] = useState("");
    const [formWebEnabled, setFormWebEnabled] = useState(true);

    // Visibility state — the API has two values, while the editor exposes the
    // three effective audiences people actually need to reason about.
    const [audienceMode, setAudienceMode] = useState<AudienceMode>("all");
    const [formVisibleTo, setFormVisibleTo] = useState<string[]>([]);
    const [formAccessGroupIds, setFormAccessGroupIds] = useState<string[]>([]);
    const [orgMembers, setOrgMembers] = useState<OrgMember[]>([]);
    const [membersLoading, setMembersLoading] = useState(false);
    const [membersLoaded, setMembersLoaded] = useState(false);
    const [membersError, setMembersError] = useState("");
    const [memberSearch, setMemberSearch] = useState("");
    const [accessGroups, setAccessGroups] = useState<AccessGroup[]>([]);
    const [groupsLoading, setGroupsLoading] = useState(false);
    const [groupsLoaded, setGroupsLoaded] = useState(false);
    const [groupsError, setGroupsError] = useState("");
    const [showGroupManager, setShowGroupManager] = useState(false);
    const [nameTouched, setNameTouched] = useState(false);
    const [saveAttempted, setSaveAttempted] = useState(false);

    // Knowledge selection state
    const [showKnowledgeModal, setShowKnowledgeModal] = useState(false);
    const [allDocuments, setAllDocuments] = useState<Document[]>([]);
    const [linkedDocIds, setLinkedDocIds] = useState<Set<string>>(new Set());
    const [docsLoading, setDocsLoading] = useState(false);
    const [linkingDocId, setLinkingDocId] = useState<string | null>(null);

    const user = useAuthStore((s) => s.user);
    const toast = useToastStore((s) => s.addToast);
    const activeOrgId = useOrgStore((s) => s.activeOrgId);
    const isOrgAdmin = useOrgStore((s) => s.activeOrgRole) === "admin";
    const orgId = (activeOrgId ?? user?.organization_id ?? import.meta.env.VITE_DEFAULT_ORG_ID) as string;

    // ── Load bots ───────────────────────────────────────────────
    const loadBots = useCallback(async () => {
        if (!orgId) { setLoading(false); return; }
        setLoading(true);
        setLoadError(false);
        try {
            const res = await botsApi.list(orgId);
            setBots(res.data);
        } catch (err) {
            console.error("[Bots] Failed to load bots:", err);
            setLoadError(true);
        } finally {
            setLoading(false);
        }
    }, [orgId]);

    useEffect(() => {
        loadBots();
    }, [loadBots]);

    // ── Load documents for knowledge modal ──────────────────────
    const loadDocuments = useCallback(async (botId?: string) => {
        if (!orgId) return;
        setDocsLoading(true);
        try {
            const res = await documentsApi.list(orgId);
            setAllDocuments(res.data);
            // Pre-select documents already linked to this bot
            if (botId) {
                const alreadyLinked = new Set(
                    res.data
                        .filter((d: Document) => (d.bot_ids ?? []).includes(botId))
                        .map((d: Document) => d.id)
                );
                setLinkedDocIds(alreadyLinked);
            } else {
                setLinkedDocIds(new Set());
            }
        } catch (err) {
            console.error("[Bots] Failed to load documents:", err);
        } finally {
            setDocsLoading(false);
        }
    }, [orgId]);

    // ── Load org members for visibility modal ────────────────────
    const loadMembers = useCallback(async () => {
        if (!orgId) return;
        setMembersLoading(true);
        setMembersError("");
        try {
            const res = await orgApi.listMembers(orgId);
            setOrgMembers(res.data);
            setMembersLoaded(true);
        } catch (err) {
            console.error("[Bots] Failed to load members:", err);
            setMembersLoaded(false);
            setMembersError(t("bots.membersLoadFailed"));
        } finally {
            setMembersLoading(false);
        }
    }, [orgId, t]);

    // ── Load reusable organization access groups ───────────────
    const loadAccessGroups = useCallback(async () => {
        if (!orgId) return;
        setGroupsLoading(true);
        setGroupsError("");
        try {
            const response = await accessGroupsApi.list(orgId);
            setAccessGroups(response.data);
            setGroupsLoaded(true);
        } catch (err) {
            console.error("[Bots] Failed to load access groups:", err);
            setGroupsLoaded(false);
            setGroupsError(t("bots.groupsLoadFailed"));
        } finally {
            setGroupsLoading(false);
        }
    }, [orgId, t]);

    useEffect(() => {
        void loadAccessGroups();
    }, [loadAccessGroups]);

    // Drop stale IDs after the member directory loads. This also removes users
    // promoted to Org Admin because their access is implicit and should not be
    // represented as an additional selected member.
    useEffect(() => {
        if (!membersLoaded) return;
        const eligibleIds = new Set(
            orgMembers
                .filter((member) => member.org_role !== "admin")
                .map((member) => member.user_id),
        );
        setFormVisibleTo((previous) => {
            const sanitized = Array.from(new Set(previous.filter((id) => eligibleIds.has(id))));
            const unchanged = sanitized.length === previous.length
                && sanitized.every((id, index) => id === previous[index]);
            return unchanged ? previous : sanitized;
        });
    }, [membersLoaded, orgMembers]);

    // Remove references to groups deleted from the central registry while the
    // bot editor is open. Existing IDs are preserved until the registry loads.
    useEffect(() => {
        if (!groupsLoaded) return;
        const validIds = new Set(accessGroups.map((group) => group.id));
        setFormAccessGroupIds((current) => current.filter((id) => validIds.has(id)));
    }, [accessGroups, groupsLoaded]);

    // ── Toggle document link ────────────────────────────────────
    const toggleDocLink = async (docId: string) => {
        if (!editingBot || linkingDocId) return;
        setLinkingDocId(docId);
        try {
            const isLinked = linkedDocIds.has(docId);
            const doc = allDocuments.find((d) => d.id === docId);
            const current = new Set<string>(doc?.bot_ids ?? []);
            if (isLinked) current.delete(editingBot.id);
            else current.add(editingBot.id);
            const nextBotIds = Array.from(current);
            await documentsApi.linkBots(docId, orgId, nextBotIds);
            // Update local state — keep allDocuments in sync so subsequent toggles work
            setAllDocuments((prev) =>
                prev.map((d) => (d.id === docId ? { ...d, bot_ids: nextBotIds } : d))
            );
            setLinkedDocIds((prev) => {
                const next = new Set(prev);
                if (isLinked) next.delete(docId);
                else next.add(docId);
                return next;
            });
        } catch (err) {
            console.error("[Bots] Failed to toggle document link:", err);
            toast("error", t("bots.linkFailed"));
        } finally {
            setLinkingDocId(null);
        }
    };

    // ── Form helpers ────────────────────────────────────────────
    const resetForm = () => {
        setFormName("");
        setFormDescription("");
        setFormPrompt("");
        setFormWebEnabled(true);
        setAudienceMode("all");
        setFormVisibleTo([]);
        setFormAccessGroupIds([]);
        setOrgMembers([]);
        setMembersLoaded(false);
        setMembersError("");
        setMemberSearch("");
        setNameTouched(false);
        setSaveAttempted(false);
        setEditingBot(null);
        setAllDocuments([]);
        setLinkedDocIds(new Set());
    };

    const openCreate = () => {
        resetForm();
        setViewMode("create");
    };

    const openEdit = (bot: Bot) => {
        setEditingBot(bot);
        setFormName(bot.name);
        setFormDescription(bot.description || "");
        setFormPrompt(bot.system_prompt || "");
        setFormWebEnabled(bot.is_web_enabled);
        const nextAudienceMode: AudienceMode = bot.visibility === "all"
            ? "all"
            : (bot.visible_to || []).length > 0 || (bot.access_group_ids || []).length > 0
                ? "members"
                : "admins";
        setAudienceMode(nextAudienceMode);
        setFormVisibleTo(bot.visible_to || []);
        setFormAccessGroupIds(bot.access_group_ids || []);
        setMemberSearch("");
        setNameTouched(false);
        setSaveAttempted(false);
        setViewMode("edit");
        loadDocuments(bot.id);
        if (nextAudienceMode === "members") {
            loadMembers();
            if (!groupsLoaded && !groupsLoading) loadAccessGroups();
        }
    };

    const goBack = () => {
        resetForm();
        setViewMode("list");
    };

    // ── Save handler ────────────────────────────────────────────
    const handleSave = async () => {
        setSaveAttempted(true);
        setNameTouched(true);
        const eligibleIds = new Set(
            orgMembers
                .filter((member) => member.org_role !== "admin")
                .map((member) => member.user_id),
        );
        const sanitizedVisibleTo = Array.from(new Set(
            membersLoaded
                ? formVisibleTo.filter((id) => eligibleIds.has(id))
                : formVisibleTo,
        ));
        const validGroupIds = new Set(accessGroups.map((group) => group.id));
        const sanitizedGroupIds = Array.from(new Set(
            groupsLoaded
                ? formAccessGroupIds.filter((id) => validGroupIds.has(id))
                : formAccessGroupIds,
        ));
        const hasAudience = audienceMode !== "members"
            || sanitizedVisibleTo.length > 0
            || sanitizedGroupIds.length > 0;
        if (!orgId || !formName.trim() || !hasAudience) return;

        const apiVisibility = audienceMode === "all" ? "all" : "restricted";
        const apiVisibleTo = audienceMode === "members" ? sanitizedVisibleTo : [];
        const apiAccessGroupIds = audienceMode === "members" ? sanitizedGroupIds : [];
        setSaving(true);

        try {
            if (viewMode === "create") {
                await botsApi.create({
                    name: formName.trim(),
                    organization_id: orgId,
                    description: formDescription.trim() || undefined,
                    system_prompt: formPrompt.trim() || undefined,
                    is_web_enabled: formWebEnabled,
                    visibility: apiVisibility,
                    visible_to: apiVisibleTo,
                    visibility_label: null,
                    access_group_ids: apiAccessGroupIds,
                });
            } else if (viewMode === "edit" && editingBot) {
                await botsApi.update(editingBot.id, orgId, {
                    name: formName.trim(),
                    description: formDescription.trim(),
                    system_prompt: formPrompt.trim(),
                    is_web_enabled: formWebEnabled,
                    visibility: apiVisibility,
                    visible_to: apiVisibleTo,
                    visibility_label: null,
                    access_group_ids: apiAccessGroupIds,
                } as Partial<Bot>);
            }
            await Promise.all([loadBots(), loadAccessGroups()]);
            goBack();
        } catch (err: unknown) {
            console.error("[Bots] Save failed:", err);
            const axErr = err as { response?: { status?: number } };
            if (axErr?.response?.status === 409) {
                toast("error", t("bots.duplicateName"));
            } else {
                toast("error", t("bots.saveFailed"));
            }
        } finally {
            setSaving(false);
        }
    };

    // ── Delete handler ──────────────────────────────────────────
    const handleDelete = async (botId: string) => {
        if (!orgId) return;
        try {
            await botsApi.delete(botId, orgId);
            setDeleteConfirm(null);
            await Promise.all([loadBots(), loadAccessGroups()]);
        } catch (err) {
            console.error("[Bots] Delete failed:", err);
            toast("error", t("bots.deleteFailed"));
        }
    };

    // ── Visibility filter ───────────────────────────────────────
    const [visibilityFilter, setVisibilityFilter] = useState<string | null>(null);
    const groupNameById = new Map(accessGroups.map((group) => [group.id, group.name]));

    // ── Filtered list ───────────────────────────────────────────
    const filtered = bots.filter((b) => {
        const normalizedQuery = searchQuery.trim().toLowerCase();
        const botGroupNames = (b.access_group_ids || []).map((groupId) => groupNameById.get(groupId) || "");
        const matchesSearch = !normalizedQuery || [b.name, b.description, b.system_prompt, b.visibility_label, ...botGroupNames]
            .some((value) => (value ?? "").toLowerCase().includes(normalizedQuery));
        if (!visibilityFilter) return matchesSearch;
        if (visibilityFilter === "__all__") return matchesSearch && b.visibility === "all";
        if (visibilityFilter === "__members__") {
            return matchesSearch && b.visibility === "restricted"
                && ((b.visible_to || []).length > 0 || (b.access_group_ids || []).length > 0);
        }
        if (visibilityFilter === "__admins__") {
            return matchesSearch && b.visibility === "restricted"
                && (b.visible_to || []).length === 0
                && (b.access_group_ids || []).length === 0;
        }
        return matchesSearch && b.visibility === "restricted"
            && (b.access_group_ids || []).includes(visibilityFilter);
    });

    const activeBotCount = bots.filter((bot) => bot.is_active).length;
    const webBotCount = bots.filter((bot) => bot.is_web_enabled).length;
    const restrictedBotCount = bots.filter((bot) => bot.visibility === "restricted").length;
    const hasActiveFilters = Boolean(searchQuery.trim() || visibilityFilter);

    const handleAudienceModeChange = (nextMode: AudienceMode) => {
        setAudienceMode(nextMode);
        if (nextMode === "members" && !membersLoaded && !membersLoading) {
            loadMembers();
        }
        if (nextMode === "members" && !groupsLoaded && !groupsLoading) {
            loadAccessGroups();
        }
    };

    const openGroupManager = () => {
        setShowGroupManager(true);
        if (!membersLoaded && !membersLoading) loadMembers();
        if (!groupsLoaded && !groupsLoading) loadAccessGroups();
    };

    const handleGroupsChange = (nextGroups: AccessGroup[]) => {
        setAccessGroups(nextGroups);
        setGroupsLoaded(true);
        const validIds = new Set(nextGroups.map((group) => group.id));
        setFormAccessGroupIds((current) => current.filter((id) => validIds.has(id)));
        if (visibilityFilter && !visibilityFilter.startsWith("__") && !validIds.has(visibilityFilter)) {
            setVisibilityFilter(null);
        }
        void loadBots();
    };

    const nameError = (nameTouched || saveAttempted) && !formName.trim()
        ? t("bots.botNameRequired")
        : "";
    const eligibleMemberIds = new Set(
        orgMembers
            .filter((member) => member.org_role !== "admin")
            .map((member) => member.user_id),
    );
    const eligibleVisibleMemberCount = membersLoaded
        ? formVisibleTo.filter((id) => eligibleMemberIds.has(id)).length
        : formVisibleTo.length;
    const selectedAccessGroupCount = groupsLoaded
        ? formAccessGroupIds.filter((id) => groupNameById.has(id)).length
        : formAccessGroupIds.length;
    const memberError = saveAttempted && audienceMode === "members"
        && eligibleVisibleMemberCount === 0
        && selectedAccessGroupCount === 0
        ? t("bots.accessSelectionRequired")
        : "";
    const formNeedsAttention = Boolean(nameError || memberError);
    const accessSummary = audienceMode === "all"
        ? t("bots.accessAllSummary")
        : audienceMode === "admins"
            ? t("bots.accessAdminsSummary")
            : t("bots.accessGroupsAndMembersSummary")
                .replace("{groups}", String(selectedAccessGroupCount))
                .replace("{members}", String(eligibleVisibleMemberCount));
    const widgetSummary = !formWebEnabled
        ? t("bots.widgetWebDisabled")
        : audienceMode === "all"
            ? t("bots.widgetReady")
            : t("bots.widgetRestricted");

    // ── Linked documents for display ────────────────────────────
    const linkedDocs = allDocuments.filter((d) => linkedDocIds.has(d.id));

    const groupManager = (
        <AccessGroupManager
            open={showGroupManager}
            organizationId={orgId}
            groups={accessGroups}
            members={orgMembers}
            membersLoaded={membersLoaded}
            membersLoading={membersLoading}
            membersError={membersError || undefined}
            onRetryMembers={loadMembers}
            onClose={() => setShowGroupManager(false)}
            onGroupsChange={handleGroupsChange}
        />
    );

    // ── Knowledge Selection Modal ───────────────────────────────
    const knowledgeModal = showKnowledgeModal && createPortal(
        <div className="fixed inset-0 z-50 flex items-center justify-center animate-fade-in" onClick={() => setShowKnowledgeModal(false)}>
            <div className="bg-white rounded-2xl shadow-2xl w-full max-w-lg mx-4 max-h-[80vh] flex flex-col" onClick={(e) => e.stopPropagation()}>
                {/* Header */}
                <div className="px-6 py-4 border-b border-steel-100 flex items-center justify-between">
                    <h3 className="text-sm font-bold text-steel-900">{t("bots.selectDocs")}</h3>
                    <button
                        onClick={() => setShowKnowledgeModal(false)}
                        aria-label={t("common.close")}
                        className="text-steel-400 hover:text-steel-800 transition-colors cursor-pointer text-lg"
                    >
                        ✕
                    </button>
                </div>

                {/* Body */}
                <div className="flex-1 overflow-y-auto p-4">
                    {docsLoading ? (
                        <div className="flex items-center justify-center py-12 text-steel-400">
                            <svg className="w-5 h-5 animate-spin" viewBox="0 0 24 24" fill="none">
                                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                            </svg>
                        </div>
                    ) : allDocuments.length === 0 ? (
                        <div className="text-center py-12">
                            <div className="mx-auto mb-3 w-12 h-12 rounded-xl bg-steel-100 text-steel-500 flex items-center justify-center">
                                <DocumentIcon />
                            </div>
                            <p className="text-sm text-steel-500">{t("bots.noDocs")}</p>
                            <p className="text-xs text-steel-400 mt-1">{t("bots.uploadFirst")}</p>
                        </div>
                    ) : (
                        <div className="space-y-2">
                            {allDocuments.map((doc) => {
                                const isLinked = linkedDocIds.has(doc.id);
                                const isLinking = linkingDocId === doc.id;
                                const isNotReady = doc.status !== "ready";
                                const isDisabled = isLinking || isNotReady;
                                return (
                                    <button
                                        key={doc.id}
                                        onClick={() => {
                                            if (!isDisabled) toggleDocLink(doc.id);
                                        }}
                                        disabled={isDisabled}
                                        className={`w-full text-left px-4 py-3 rounded-xl border transition-colors cursor-pointer disabled:cursor-not-allowed ${isLinked
                                            ? "border-brand-400 bg-brand-50"
                                            : isDisabled
                                                ? "border-steel-100 bg-steel-50 opacity-50"
                                                : "border-steel-200 hover:border-brand-300 hover:bg-brand-50/30"
                                            }`}
                                    >
                                        <div className="flex items-center gap-3">
                                            {/* Checkbox */}
                                            <div
                                                className={`w-5 h-5 rounded-md border-2 flex items-center justify-center shrink-0 transition-colors ${isLinked
                                                    ? "border-brand-400 bg-brand-400"
                                                    : "border-steel-300"
                                                    }`}
                                            >
                                                {isLinked && (
                                                    <svg className="w-3 h-3 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={3}>
                                                        <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                                                    </svg>
                                                )}
                                            </div>
                                            {/* Doc info */}
                                            <div className="flex-1 min-w-0">
                                                <p className="text-sm font-medium text-steel-800 truncate">{doc.name}</p>
                                                <div className="flex items-center gap-2 mt-0.5">
                                                    <span className={`text-[10px] font-medium px-1.5 py-0.5 rounded-full ${doc.status === "ready" ? "bg-emerald-50 text-emerald-600"
                                                        : doc.status === "processing" ? "bg-amber-50 text-amber-600"
                                                            : doc.status === "error" ? "bg-red-50 text-red-600"
                                                                : "bg-steel-100 text-steel-500"
                                                        }`}>
                                                        {doc.status === "ready" ? t("kb.statusReady") : doc.status === "processing" ? t("kb.statusProcessing") : doc.status === "error" ? t("kb.statusError") : doc.status}
                                                    </span>
                                                    {doc.file_size_bytes && (
                                                        <span className="text-[10px] text-steel-400">
                                                            {(doc.file_size_bytes / 1024).toFixed(0)} KB
                                                        </span>
                                                    )}
                                                    {isNotReady && (
                                                        <span className="text-[10px] text-red-400">{t("bots.notAvailable")}</span>
                                                    )}
                                                </div>
                                            </div>
                                            {isLinking && (
                                                <svg className="w-4 h-4 animate-spin text-brand-400 shrink-0" viewBox="0 0 24 24" fill="none">
                                                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                                                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                                                </svg>
                                            )}
                                        </div>
                                    </button>
                                );
                            })}
                        </div>
                    )}
                </div>

                {/* Footer */}
                <div className="px-6 py-3 border-t border-steel-100 flex justify-between items-center">
                    <p className="text-xs text-steel-400">
                        {t("bots.selectedCount").replace("{n}", String(linkedDocIds.size))}
                    </p>
                    <button
                        onClick={() => setShowKnowledgeModal(false)}
                        className="bg-brand-400 text-steel-900 px-5 py-2 rounded-full text-sm font-bold hover:bg-brand-500 transition-colors cursor-pointer"
                    >
                        {t("bots.done")}
                    </button>
                </div>
            </div>
        </div>,
        document.body
    );

    // ── Create / Edit View ──────────────────────────────────────
    if (viewMode === "create" || viewMode === "edit") {
        return (
            <div className="bot-editor">
                {knowledgeModal}
                {groupManager}
                <header className="bot-editor__top">
                    <button type="button" onClick={goBack} className="bot-editor__back">
                        <BackIcon />
                        <span>{t("bots.back")}</span>
                    </button>
                    <div className="bot-editor__intro">
                        <h1>{viewMode === "create" ? t("bots.editorCreateTitle") : t("bots.editorEditTitle")}</h1>
                        <p>{t("bots.editorLead")}</p>
                        {editingBot && (
                            <span>{t("bots.botIdPrefix")} {editingBot.id.slice(0, 8)}…</span>
                        )}
                    </div>
                </header>

                <form
                    className="bot-editor__layout"
                    onSubmit={(event) => {
                        event.preventDefault();
                        void handleSave();
                    }}
                    noValidate
                >
                    <div className="bot-editor__flow">
                        <section className="bot-editor__stage" aria-labelledby="bot-identity-title">
                            <header className="bot-editor__stage-head">
                                <p>{t("bots.stepProgress").replace("{current}", "1").replace("{total}", "3")}</p>
                                <h2 id="bot-identity-title">{t("bots.stepIdentityTitle")}</h2>
                                <span>{t("bots.stepIdentityDesc")}</span>
                            </header>

                            <div className="bot-editor__identity">
                                <BotAvatar />
                                <div className="bot-editor__identity-fields">
                                    <div className="bot-editor__field">
                                        <label htmlFor="bot-name">{t("bots.botName")} <span aria-hidden="true">*</span></label>
                                        <input
                                            id="bot-name"
                                            type="text"
                                            value={formName}
                                            onChange={(event) => setFormName(event.target.value)}
                                            onBlur={() => setNameTouched(true)}
                                            placeholder={t("bots.botNamePlaceholder")}
                                            aria-required="true"
                                            aria-invalid={Boolean(nameError)}
                                            aria-describedby="bot-name-helper"
                                            autoComplete="off"
                                        />
                                        <p
                                            id="bot-name-helper"
                                            className={`bot-editor__helper ${nameError ? "bot-editor__helper--error" : ""}`}
                                            role={nameError ? "alert" : undefined}
                                        >
                                            {nameError || t("bots.botNameHelp")}
                                        </p>
                                    </div>

                                    <div className="bot-editor__field">
                                        <label htmlFor="bot-description">{t("bots.description")}</label>
                                        <textarea
                                            id="bot-description"
                                            value={formDescription}
                                            onChange={(event) => setFormDescription(event.target.value)}
                                            placeholder={t("bots.descriptionPlaceholder")}
                                            rows={3}
                                            aria-describedby="bot-description-helper"
                                        />
                                        <p id="bot-description-helper" className="bot-editor__helper">{t("bots.descriptionHelp")}</p>
                                    </div>
                                </div>
                            </div>
                        </section>

                        <section className="bot-editor__stage" aria-labelledby="bot-behavior-title">
                            <header className="bot-editor__stage-head">
                                <p>{t("bots.stepProgress").replace("{current}", "2").replace("{total}", "3")}</p>
                                <h2 id="bot-behavior-title">{t("bots.stepBehaviorTitle")}</h2>
                                <span>{t("bots.stepBehaviorDesc")}</span>
                            </header>

                            <div className="bot-editor__field">
                                <label htmlFor="bot-system-prompt">{t("bots.parameters")}</label>
                                <textarea
                                    id="bot-system-prompt"
                                    value={formPrompt}
                                    onChange={(event) => setFormPrompt(event.target.value)}
                                    placeholder={t("bots.systemPromptPlaceholderHint")}
                                    rows={8}
                                    aria-describedby="bot-prompt-helper"
                                />
                                <p id="bot-prompt-helper" className="bot-editor__helper">{t("bots.promptHelp")}</p>
                            </div>
                        </section>

                        <section className="bot-editor__stage bot-editor__stage--access" aria-labelledby="bot-access-title">
                            <header className="bot-editor__stage-head">
                                <p>{t("bots.stepProgress").replace("{current}", "3").replace("{total}", "3")}</p>
                                <h2 id="bot-access-title">{t("bots.stepAccessTitle")}</h2>
                                <span>{t("bots.stepAccessDesc")}</span>
                            </header>

                            <BotAccessSection
                                mode={audienceMode}
                                onModeChange={handleAudienceModeChange}
                                members={orgMembers}
                                membersLoaded={membersLoaded}
                                membersLoading={membersLoading}
                                membersError={membersError || undefined}
                                onRetryMembers={loadMembers}
                                accessGroups={accessGroups}
                                groupsLoading={groupsLoading}
                                groupsError={groupsError || undefined}
                                onRetryGroups={loadAccessGroups}
                                selectedGroupIds={formAccessGroupIds}
                                onSelectedGroupIdsChange={(ids) => {
                                    const uniqueIds = Array.from(new Set(ids));
                                    setFormAccessGroupIds(
                                        groupsLoaded
                                            ? uniqueIds.filter((id) => groupNameById.has(id))
                                            : uniqueIds,
                                    );
                                }}
                                onManageGroups={openGroupManager}
                                canManageGroups={isOrgAdmin}
                                selectedIds={formVisibleTo}
                                onSelectedIdsChange={(ids) => {
                                    const uniqueIds = Array.from(new Set(ids));
                                    setFormVisibleTo(
                                        membersLoaded
                                            ? uniqueIds.filter((id) => eligibleMemberIds.has(id))
                                            : uniqueIds,
                                    );
                                }}
                                searchQuery={memberSearch}
                                onSearchQueryChange={setMemberSearch}
                                error={memberError || undefined}
                            />

                            <div className="bot-editor__channel-block">
                                <div className="bot-editor__channel">
                                    <span className="bot-editor__channel-icon"><GlobeIcon /></span>
                                    <div className="bot-editor__channel-copy">
                                        <label htmlFor="bot-web-enabled">{t("bots.webChatEnabled")}</label>
                                        <p id="bot-web-enabled-help">{t("bots.webChatEnabledDesc")}</p>
                                    </div>
                                    <label className="bot-switch">
                                        <input
                                            id="bot-web-enabled"
                                            type="checkbox"
                                            role="switch"
                                            checked={formWebEnabled}
                                            onChange={(event) => setFormWebEnabled(event.target.checked)}
                                            aria-describedby="bot-web-enabled-help"
                                        />
                                        <span aria-hidden="true"><i /></span>
                                    </label>
                                </div>
                                {formWebEnabled && audienceMode !== "all" && (
                                    <p className="bot-editor__channel-note">{t("bots.restrictedWidgetNote")}</p>
                                )}
                            </div>

                            <div className="bot-editor__knowledge">
                                <span className="bot-editor__knowledge-icon"><DocumentIcon /></span>
                                <div className="bot-editor__knowledge-copy">
                                    <h3>{t("bots.knowledgeBase")}</h3>
                                    <p>{viewMode === "create" ? t("bots.knowledgeCreateNote") : t("bots.knowledgeBaseDesc")}</p>
                                    {viewMode === "edit" && (
                                        <button
                                            type="button"
                                            onClick={() => {
                                                if (editingBot) {
                                                    loadDocuments(editingBot.id);
                                                    setShowKnowledgeModal(true);
                                                }
                                            }}
                                            className="bot-editor__secondary-action"
                                        >
                                            {t("bots.selectKnowledge")}
                                        </button>
                                    )}
                                </div>
                                {viewMode === "create" && (
                                    <span className="bot-editor__knowledge-status">{t("bots.afterFirstSave")}</span>
                                )}
                            </div>

                            {linkedDocs.length > 0 && (
                                <div className="bot-editor__document-list">
                                    {linkedDocs.map((doc) => (
                                        <span key={doc.id}>
                                            <DocumentIcon />
                                            <strong>{doc.name.length > 38 ? `${doc.name.slice(0, 38)}…` : doc.name}</strong>
                                            <button
                                                type="button"
                                                onClick={() => toggleDocLink(doc.id)}
                                                aria-label={t("bots.removeDocument").replace("{name}", doc.name)}
                                            >
                                                <svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="2">
                                                    <path strokeLinecap="round" d="m6 6 8 8M14 6l-8 8" />
                                                </svg>
                                            </button>
                                        </span>
                                    ))}
                                </div>
                            )}
                        </section>
                    </div>

                    <aside className="bot-editor__summary" aria-labelledby="bot-review-title">
                        <div className="bot-editor__summary-head">
                            <BotAvatar />
                            <div>
                                <p>{t("bots.reviewTitle")}</p>
                                <h2 id="bot-review-title">{formName.trim() || t("bots.reviewDraft")}</h2>
                            </div>
                        </div>
                        <p className="bot-editor__summary-lead">{t("bots.reviewDesc")}</p>

                        <dl className="bot-editor__review-list">
                            <div>
                                <dt>{t("bots.reviewOrganizationAccess")}</dt>
                                <dd>{accessSummary}</dd>
                            </div>
                            <div>
                                <dt>{t("bots.reviewWebChat")}</dt>
                                <dd data-tone={formWebEnabled ? "positive" : "muted"}>
                                    {formWebEnabled ? t("bots.statusEnabled") : t("bots.statusDisabled")}
                                </dd>
                            </div>
                            <div>
                                <dt>{t("bots.reviewPublicWidget")}</dt>
                                <dd data-tone={formWebEnabled && audienceMode === "all" ? "positive" : "warning"}>
                                    {widgetSummary}
                                </dd>
                            </div>
                            <div>
                                <dt>{t("bots.reviewKnowledge")}</dt>
                                <dd>
                                    {viewMode === "create"
                                        ? t("bots.afterFirstSave")
                                        : t("bots.knowledgeLinkedCount").replace("{n}", String(linkedDocs.length))}
                                </dd>
                            </div>
                        </dl>

                        {formNeedsAttention && (
                            <div className="bot-editor__summary-error" role="alert">
                                <strong>{t("bots.formNeedsAttention")}</strong>
                                <span>{nameError || memberError}</span>
                            </div>
                        )}

                        <div className="bot-editor__summary-actions">
                            <button type="submit" className="bot-editor__primary-action" disabled={saving}>
                                {saving ? t("bots.saving") : viewMode === "create" ? t("bots.create") : t("common.save")}
                            </button>
                            <button type="button" className="bot-editor__cancel-action" onClick={goBack} disabled={saving}>
                                {t("common.cancel")}
                            </button>
                        </div>
                    </aside>
                </form>
            </div>
        );
    }

    // ── List View ───────────────────────────────────────────────
    return (
        <main className="bot-directory">
            {groupManager}
            <header className="bot-directory__header">
                <div className="bot-directory__intro">
                    <h1>{t("bots.title")}</h1>
                    <p>{t("bots.directoryLead")}</p>
                </div>
                <div className="bot-directory__header-actions">
                    {isOrgAdmin && (
                        <button type="button" onClick={openGroupManager} className="bot-directory__manage-groups">
                            {t("bots.manageGroups")}
                        </button>
                    )}
                    <button type="button" onClick={openCreate} className="bot-directory__create">
                        {t("bots.createBot")}
                        <PlusIcon />
                    </button>
                </div>
            </header>

            {!loading && !loadError && bots.length > 0 && (
                <dl className="bot-directory__metrics" aria-label={t("bots.summaryLabel")}>
                    <div>
                        <dt>{t("bots.metricTotal")}</dt>
                        <dd>{bots.length}</dd>
                    </div>
                    <div>
                        <dt>{t("bots.metricActive")}</dt>
                        <dd>{activeBotCount}</dd>
                    </div>
                    <div>
                        <dt>{t("bots.metricWeb")}</dt>
                        <dd>{webBotCount}</dd>
                    </div>
                    <div>
                        <dt>{t("bots.metricRestricted")}</dt>
                        <dd>{restrictedBotCount}</dd>
                    </div>
                </dl>
            )}

            <section className="bot-directory__controls" aria-label={t("bots.directoryControlsLabel")}>
                <div className="bot-directory__search-field">
                    <label htmlFor="bot-directory-search">{t("bots.searchLabel")}</label>
                    <div className="bot-directory__search-input">
                        <span aria-hidden="true"><SearchIcon /></span>
                        <input
                            id="bot-directory-search"
                            type="search"
                            placeholder={t("bots.searchPlaceholder")}
                            value={searchQuery}
                            onChange={(event) => setSearchQuery(event.target.value)}
                            aria-controls="bot-directory-results"
                        />
                        {searchQuery && (
                            <button type="button" onClick={() => setSearchQuery("")} aria-label={t("bots.clearSearch")}>
                                <CloseIcon />
                            </button>
                        )}
                    </div>
                </div>

                <div className="bot-directory__filter-field">
                    <span>{t("bots.filterLabel")}</span>
                    <div className="bot-directory__filter-options" role="group" aria-label={t("bots.filterLabel")}>
                        {[
                            { value: null, label: t("bots.filterAll") },
                            { value: "__all__", label: t("bots.badgeAll") },
                            { value: "__members__", label: t("bots.audienceMembersShort") },
                            { value: "__admins__", label: t("bots.badgeAdminsOnly") },
                        ].map((option) => (
                            <button
                                type="button"
                                key={option.value ?? "all"}
                                onClick={() => setVisibilityFilter(option.value)}
                                aria-pressed={visibilityFilter === option.value}
                                data-active={visibilityFilter === option.value ? "true" : "false"}
                            >
                                {option.label}
                            </button>
                        ))}
                    </div>
                </div>
            </section>

            {accessGroups.length > 0 && (
                <div className="bot-directory__group-bar">
                    <span>{t("bots.accessGroupsTitle")}</span>
                    <div className="bot-directory__group-list">
                        {accessGroups.map((group) => (
                            <button
                                type="button"
                                key={group.id}
                                className="bot-directory__access-group-filter"
                                onClick={() => setVisibilityFilter(visibilityFilter === group.id ? null : group.id)}
                                aria-pressed={visibilityFilter === group.id}
                                data-active={visibilityFilter === group.id ? "true" : "false"}
                            >
                                <span>{group.name}</span>
                                <small>{t("bots.groupBotCountShort").replace("{n}", String(group.bot_count))}</small>
                            </button>
                        ))}
                    </div>
                </div>
            )}

            {!loading && !loadError && (
                <div className="bot-directory__result-meta">
                    <p>{t("bots.resultsCount").replace("{shown}", String(filtered.length)).replace("{total}", String(bots.length))}</p>
                    {hasActiveFilters && (
                        <button type="button" onClick={() => { setSearchQuery(""); setVisibilityFilter(null); }}>
                            {t("bots.clearFilters")}
                        </button>
                    )}
                </div>
            )}

            {/* Loading */}
            {loading && (
                <div className="bot-directory__grid" role="status" aria-label={t("common.loading")}>
                    {[0, 1, 2, 3, 4, 5].map((index) => (
                        <div key={index} className="bot-directory__skeleton">
                            <span />
                            <span />
                            <span />
                        </div>
                    ))}
                </div>
            )}

            {!loading && loadError && (
                <section className="bot-directory__state" role="alert">
                    <BotAvatar />
                    <h2>{t("bots.loadFailed")}</h2>
                    <p>{t("bots.loadFailedDesc")}</p>
                    <button type="button" onClick={() => void loadBots()}>{t("bots.retryLoad")}</button>
                </section>
            )}

            {/* Empty State */}
            {!loading && !loadError && filtered.length === 0 && (
                <section className="bot-directory__state">
                    <BotAvatar />
                    <h2>{hasActiveFilters ? t("bots.noResults") : t("bots.empty")}</h2>
                    <p>{hasActiveFilters ? t("bots.noResultsDesc") : t("bots.createFirst")}</p>
                    <button
                        type="button"
                        onClick={hasActiveFilters
                            ? () => { setSearchQuery(""); setVisibilityFilter(null); }
                            : openCreate}
                    >
                        {hasActiveFilters ? t("bots.clearFilters") : t("bots.createNew")}
                    </button>
                </section>
            )}

            {/* Bot Cards */}
            {!loading && !loadError && filtered.length > 0 && (
                <section id="bot-directory-results" className="bot-directory__grid" aria-label={t("bots.resultsLabel")}>
                    {filtered.map((bot) => {
                        const selectedMemberCount = (bot.visible_to || []).length;
                        const selectedGroupIds = bot.access_group_ids || [];
                        const selectedGroupNames = selectedGroupIds
                            .map((groupId) => groupNameById.get(groupId))
                            .filter(Boolean) as string[];
                        const accessLabel = bot.visibility === "all"
                            ? t("bots.badgeAll")
                            : selectedMemberCount === 0 && selectedGroupIds.length === 0
                                ? t("bots.badgeAdminsOnly")
                                : selectedGroupIds.length === 1 && selectedMemberCount === 0
                                    ? selectedGroupNames[0] || t("bots.accessGroupsTitle")
                                    : selectedGroupIds.length > 0
                                        ? t("bots.badgeGroupCount").replace("{n}", String(selectedGroupIds.length))
                                        : bot.visibility_label || t("bots.audienceMembersShort");

                        return (
                            <article key={bot.id} className="bot-directory__card" aria-labelledby={`bot-title-${bot.id}`}>
                                <header className="bot-directory__card-head">
                                    <BotAvatar />
                                    <div>
                                        <h2 id={`bot-title-${bot.id}`}>{bot.name}</h2>
                                        <p data-active={bot.is_active ? "true" : "false"}>
                                            <span aria-hidden="true" />
                                            {bot.is_active ? t("bots.active") : t("bots.inactive")}
                                        </p>
                                    </div>
                                    <span className="bot-directory__access-badge">{accessLabel}</span>
                                </header>

                                <p className="bot-directory__card-description">
                                    {bot.description || bot.system_prompt || t("bots.noDescription")}
                                </p>

                                <dl className="bot-directory__card-facts">
                                    <div>
                                        <dt>{t("bots.channelLabel")}</dt>
                                        <dd data-enabled={bot.is_web_enabled ? "true" : "false"}>
                                            <span aria-hidden="true" />
                                            {bot.is_web_enabled ? t("bots.webOn") : t("bots.webOff")}
                                        </dd>
                                    </div>
                                    <div>
                                        <dt>{t("bots.accessLabel")}</dt>
                                        <dd>
                                            {bot.visibility === "all"
                                                ? t("bots.accessEveryone")
                                                : selectedMemberCount === 0 && selectedGroupIds.length === 0
                                                    ? t("bots.accessAdminsOnly")
                                                    : t("bots.accessGroupsMembersCount")
                                                        .replace("{groups}", String(selectedGroupIds.length))
                                                        .replace("{members}", String(selectedMemberCount))}
                                        </dd>
                                    </div>
                                </dl>

                                <footer className="bot-directory__card-actions">
                                    {deleteConfirm === bot.id ? (
                                        <div className="bot-directory__delete-confirm" role="group" aria-label={t("bots.deleteBot")}>
                                            <button type="button" onClick={() => void handleDelete(bot.id)}>
                                                {t("common.confirmDelete")}
                                            </button>
                                            <button type="button" onClick={() => setDeleteConfirm(null)}>
                                                {t("common.cancel")}
                                            </button>
                                        </div>
                                    ) : (
                                        <>
                                            <button type="button" className="bot-directory__edit" onClick={() => openEdit(bot)}>
                                                {t("bots.openSettings")}
                                                <ArrowRightIcon />
                                            </button>
                                            <button
                                                type="button"
                                                className="bot-directory__delete"
                                                onClick={() => setDeleteConfirm(bot.id)}
                                                aria-label={`${t("bots.deleteBot")}: ${bot.name}`}
                                                title={t("bots.deleteBot")}
                                            >
                                                <TrashIcon />
                                            </button>
                                        </>
                                    )}
                                </footer>
                            </article>
                        );
                    })}
                </section>
            )}
        </main>
    );
}
