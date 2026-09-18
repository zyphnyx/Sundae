/**
 * OrganizationPage — Org settings + member management
 *
 * Shows:
 * 1. Org settings (name edit) — Org Admin only
 * 2. Member list + invite + promote/demote/remove
 *
 * Danger Zone moved to DangerZonePage.
 */

import { useState, useEffect, useCallback, useRef, type FormEvent } from "react";
import { createPortal } from "react-dom";
import Cropper from "react-easy-crop";
import type { Area } from "react-easy-crop";
import { useToastStore } from "../store/toastStore";
import { useOrgStore, selectIsOrgAdmin } from "../store/orgStore";
import { useAuthStore } from "../store/authStore";
import { orgApi, accessGroupsApi, adminApi } from "../api/endpoints";
import { getApiError } from "../utils/apiError";
import type { OrgMember, OrgInvitation, PendingUser } from "../types";
import Spinner from "../components/Spinner";
import ConfirmModal from "../components/ConfirmModal";
import { useLocaleStore, useT } from "../i18n";
import "./OrganizationPage.css";

async function getCroppedBlob(src: string, area: Area): Promise<Blob> {
    const img = new Image();
    img.crossOrigin = "anonymous";
    await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = reject;
        img.src = src;
    });
    const canvas = document.createElement("canvas");
    canvas.width = area.width;
    canvas.height = area.height;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(img, area.x, area.y, area.width, area.height, 0, 0, area.width, area.height);
    return new Promise((resolve, reject) =>
        canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Canvas toBlob failed"))), "image/png")
    );
}

const LOGO_ALLOWED = ["jpg", "jpeg", "png", "webp"];
const LOGO_MAGIC: Record<string, { bytes: number[]; length: number }> = {
    jpg:  { bytes: [0xff, 0xd8, 0xff], length: 3 },
    jpeg: { bytes: [0xff, 0xd8, 0xff], length: 3 },
    png:  { bytes: [0x89, 0x50, 0x4e, 0x47], length: 4 },
    webp: { bytes: [0x52, 0x49, 0x46, 0x46], length: 4 },
};

// ── Member Management Section ──────────────────────────────────

function MemberManagement({ orgId, isProtectedOrg }: { orgId: string; isProtectedOrg: boolean }) {
    const t = useT();
    const toast = useToastStore((s) => s.addToast);
    const fetchOrgs = useOrgStore((s) => s.fetchOrgs);
    const isOrgAdmin = useOrgStore(selectIsOrgAdmin);
    const currentUserId = useAuthStore((s) => s.user?.id);
    const canManage = isOrgAdmin && !isProtectedOrg;
    const canRemove = isOrgAdmin;
    const [members, setMembers] = useState<OrgMember[]>([]);
    const [loading, setLoading] = useState(true);
    const [inviteEmail, setInviteEmail] = useState("");
    const [inviting, setInviting] = useState(false);
    const [removingId, setRemovingId] = useState<string | null>(null);
    const [promotingId, setPromotingId] = useState<string | null>(null);
    const [demotingId, setDemotingId] = useState<string | null>(null);
    const [invitations, setInvitations] = useState<OrgInvitation[]>([]);
    const [invLoading, setInvLoading] = useState(true);
    const [revokingId, setRevokingId] = useState<string | null>(null);
    const [pendingMembers, setPendingMembers] = useState<PendingUser[]>([]);
    const [pendingLoading, setPendingLoading] = useState(true);
    const [pendingApprovingId, setPendingApprovingId] = useState<string | null>(null);
    const [pendingRejectingId, setPendingRejectingId] = useState<string | null>(null);
    const [inviteConfirm, setInviteConfirm] = useState<{ type: "not_registered" | "pending_approval"; email: string } | null>(null);

    const loadMembers = useCallback(async () => {
        try {
            const { data } = await orgApi.listMembers(orgId);
            setMembers(data || []);
        } catch (err) {
            console.error("[Org] Failed to load members:", err);
        } finally {
            setLoading(false);
        }
    }, [orgId]);

    const loadInvitations = useCallback(async () => {
        try {
            const { data } = await orgApi.listOrgInvitations(orgId);
            setInvitations(data || []);
        } catch (err) {
            console.error("[Org] Failed to load invitations:", err);
        } finally {
            setInvLoading(false);
        }
    }, [orgId]);

    const loadPendingMembers = useCallback(async () => {
        if (!isOrgAdmin) { setPendingLoading(false); return; }
        try {
            const { data } = await adminApi.listOrgPending(orgId);
            setPendingMembers(data || []);
        } catch (err) {
            console.error("[Org] Failed to load pending members:", err);
        } finally {
            setPendingLoading(false);
        }
    }, [orgId, isOrgAdmin]);

    useEffect(() => { loadMembers(); loadInvitations(); loadPendingMembers(); }, [loadMembers, loadInvitations, loadPendingMembers]);

    useEffect(() => {
        const onFocus = () => { loadMembers(); loadInvitations(); loadPendingMembers(); };
        window.addEventListener("focus", onFocus);
        return () => window.removeEventListener("focus", onFocus);
    }, [loadMembers, loadInvitations, loadPendingMembers]);

    const handleInvite = async (e: FormEvent) => {
        e.preventDefault();
        if (!inviteEmail.trim()) return;
        setInviting(true);
        try {
            await orgApi.invite(orgId, inviteEmail.trim());
            toast("success", t("org.inviteSuccess").replace("{email}", inviteEmail.trim()));
            setInviteEmail("");
            loadPendingMembers().catch(() => {});
        } catch (err: unknown) {
            const axiosErr = err as { response?: { status?: number; data?: { detail?: string } } };
            const detail = axiosErr.response?.data?.detail;

            if (axiosErr.response?.status === 409 && detail === "USER_NOT_REGISTERED") {
                setInviteConfirm({ type: "not_registered", email: inviteEmail.trim() });
            } else if (axiosErr.response?.status === 409 && detail === "USER_PENDING_APPROVAL") {
                setInviteConfirm({ type: "pending_approval", email: inviteEmail.trim() });
            } else {
                toast("error", getApiError(err, t("org.inviteFailed")));
            }
        } finally {
            setInviting(false);
        }
        loadMembers().catch(() => {});
        loadInvitations().catch(() => {});
    };

    const handleInviteConfirm = async () => {
        if (!inviteConfirm) return;
        const { type, email } = inviteConfirm;
        setInviteConfirm(null);
        setInviting(true);
        try {
            await orgApi.invite(orgId, email, true);
            const successMsg = type === "not_registered"
                ? t("org.invitePreSuccess").replace("{email}", email)
                : t("org.inviteApprovedSuccess").replace("{email}", email);
            toast("success", successMsg);
            setInviteEmail("");
            loadPendingMembers().catch(() => {});
            loadMembers().catch(() => {});
            loadInvitations().catch(() => {});
        } catch (retryErr: unknown) {
            toast("error", getApiError(retryErr, t("org.inviteFailed")));
        } finally {
            setInviting(false);
        }
    };

    const handlePromote = async (userId: string, name: string) => {
        if (!confirm(t("org.promoteConfirm").replace("{name}", name))) return;
        setPromotingId(userId);
        try {
            await orgApi.promoteMember(orgId, userId);
            toast("success", t("org.promoteSuccess").replace("{name}", name));
            await fetchOrgs();
            await loadMembers();
        } catch (err: unknown) {
            const msg = getApiError(err, t("org.promoteFailed"));
            toast("error", msg);
        } finally {
            setPromotingId(null);
        }
    };

    const handleDemote = async (userId: string, name: string) => {
        if (!confirm(t("org.demoteConfirm").replace("{name}", name))) return;
        setDemotingId(userId);
        try {
            await orgApi.demoteMember(orgId, userId);
            toast("success", t("org.demoteSuccess").replace("{name}", name));
            await fetchOrgs();
            await loadMembers();
        } catch (err: unknown) {
            const msg = getApiError(err, t("org.demoteFailed"));
            toast("error", msg);
        } finally {
            setDemotingId(null);
        }
    };

    const handleRemove = async (userId: string, name: string) => {
        if (!confirm(t("org.removeConfirm").replace("{name}", name))) return;
        setRemovingId(userId);
        try {
            await orgApi.removeMember(orgId, userId);
            toast("success", t("org.removeSuccess"));
            await loadMembers();
        } catch (err: unknown) {
            const msg = getApiError(err, t("org.removeFailed"));
            toast("error", msg);
        } finally {
            setRemovingId(null);
        }
    };

    const handlePendingApprove = async (userId: string) => {
        setPendingApprovingId(userId);
        try {
            await adminApi.orgApprove(orgId, userId);
            toast("success", t("approvals.approveSuccess"));
            await loadPendingMembers();
            await loadMembers();
        } catch (err: unknown) {
            toast("error", getApiError(err, t("approvals.approveFailed")));
        } finally {
            setPendingApprovingId(null);
        }
    };

    const handlePendingReject = async (userId: string) => {
        if (!confirm(t("approvals.rejectConfirm"))) return;
        setPendingRejectingId(userId);
        try {
            await adminApi.orgReject(orgId, userId);
            toast("success", t("approvals.rejectSuccess"));
            await loadPendingMembers();
            await loadInvitations();
        } catch (err: unknown) {
            toast("error", getApiError(err, t("approvals.rejectFailed")));
        } finally {
            setPendingRejectingId(null);
        }
    };

    const handleRevoke = async (invId: string, email: string) => {
        if (!confirm(t("org.revokeConfirm").replace("{email}", email))) return;
        setRevokingId(invId);
        try {
            await orgApi.revokeInvitation(orgId, invId);
            toast("success", t("org.revokeSuccess"));
            await loadInvitations();
        } catch (err: unknown) {
            toast("error", getApiError(err, t("org.revokeFailed")));
        } finally {
            setRevokingId(null);
        }
    };

    return (
        <section className="org-directory">
            <header className="org-directory__head">
                <div className="org-directory__title">
                    <h2>{t("org.members")}</h2>
                    <span className="org-directory__count">{loading ? "..." : members.length}</span>
                </div>
            </header>

            <div className="org-directory__body">
                <div className="org-directory__people">
                    {loading ? (
                        <div className="org-directory__loading"><Spinner /> <span>{t("common.loading")}</span></div>
                    ) : (
                        <div className="org-member-list">
                            {members.map((m) => (
                                <div key={m.user_id} className="org-member-row">
                                    {m.avatar_url ? (
                                        <img src={m.avatar_url} alt="" className="org-member-avatar" onError={(e) => { (e.currentTarget as HTMLImageElement).style.display = "none"; }} />
                                    ) : (
                                        <div className="org-member-avatar org-member-avatar--fallback" aria-hidden="true">
                                            {([m.first_name, m.last_name].filter(Boolean).join(" ") || m.email)?.[0]?.toUpperCase() || "?"}
                                        </div>
                                    )}
                                    <div className="org-member-copy">
                                        <p>{[m.first_name, m.last_name].filter(Boolean).join(" ") || t("common.noName")}</p>
                                        <p>{m.email}</p>
                                    </div>
                                    <span className="org-role-pill">
                                        {m.role === "admin" ? "admin" : m.role === "support" ? "support" : m.org_role === "admin" ? t("role.adminOrg") : m.org_role}
                                    </span>
                                    {m.role !== "admin" && m.role !== "support" && (canManage || canRemove) && (
                                        <div className="org-member-actions">
                                            {canManage && m.org_role === "member" && (
                                                <button onClick={() => handlePromote(m.user_id, [m.first_name, m.last_name].filter(Boolean).join(" ") || m.email)} disabled={promotingId === m.user_id} className="org-member-action org-member-action--promote" title={t("org.promoteTitle")}>
                                                    {promotingId === m.user_id ? "..." : t("org.promote")}
                                                </button>
                                            )}
                                            {canManage && m.org_role === "admin" && members.filter(x => x.org_role === "admin").length > 1 && m.user_id !== currentUserId && (
                                                <button onClick={() => handleDemote(m.user_id, [m.first_name, m.last_name].filter(Boolean).join(" ") || m.email)} disabled={demotingId === m.user_id} className="org-member-action" title={t("org.demoteTitle")}>
                                                    {demotingId === m.user_id ? "..." : t("org.demote")}
                                                </button>
                                            )}
                                            {canRemove && m.org_role === "member" && (
                                                <button onClick={() => handleRemove(m.user_id, [m.first_name, m.last_name].filter(Boolean).join(" ") || m.email)} disabled={removingId === m.user_id} className="org-member-action org-member-action--remove">
                                                    {removingId === m.user_id ? "..." : t("common.delete")}
                                                </button>
                                            )}
                                        </div>
                                    )}
                                </div>
                            ))}
                        </div>
                    )}

                    {canManage && !pendingLoading && pendingMembers.length > 0 && (
                        <section className="org-pending-members">
                            <header className="org-pending-members__head">
                                <h3>{t("org.pendingMembers")}</h3>
                                <span>{pendingMembers.length}</span>
                            </header>
                            {pendingMembers.map((pu) => (
                                <div key={pu.id} className="org-pending-member">
                                    <div className="org-member-avatar org-member-avatar--fallback" aria-hidden="true">
                                        {([pu.first_name, pu.last_name].filter(Boolean).join(" ") || pu.email)?.[0]?.toUpperCase() || "?"}
                                    </div>
                                    <div className="org-member-copy">
                                        <p>{[pu.first_name, pu.last_name].filter(Boolean).join(" ") || t("common.noName")}</p>
                                        <p>{pu.email}</p>
                                    </div>
                                    <time>{isNaN(new Date(pu.created_at).getTime()) ? "—" : new Date(pu.created_at).toLocaleDateString("th-TH")}</time>
                                    <div className="org-member-actions">
                                        <button onClick={() => handlePendingApprove(pu.id)} disabled={pendingApprovingId === pu.id || pendingRejectingId === pu.id} className="org-member-action org-member-action--approve">
                                            {pendingApprovingId === pu.id ? "..." : t("approvals.approve")}
                                        </button>
                                        <button onClick={() => handlePendingReject(pu.id)} disabled={pendingApprovingId === pu.id || pendingRejectingId === pu.id} className="org-member-action org-member-action--remove">
                                            {pendingRejectingId === pu.id ? "..." : t("approvals.reject")}
                                        </button>
                                    </div>
                                </div>
                            ))}
                        </section>
                    )}
                </div>

                <aside className="org-directory__tools">
                    <section className="org-invite">
                        <h3>{t("org.invite")}</h3>
                        <form onSubmit={handleInvite} className="org-invite__form">
                            <label className="org-visually-hidden" htmlFor="org-invite-email">email</label>
                            <input id="org-invite-email" type="email" value={inviteEmail} onChange={(e) => setInviteEmail(e.target.value)} placeholder="email@example.com" required disabled={inviting} className="org-input" />
                            <button type="submit" disabled={inviting || !inviteEmail.trim()} className="org-button org-button--primary">
                                {inviting ? <><Spinner /> {t("org.inviteSending")}</> : t("org.sendInvite")}
                            </button>
                        </form>
                    </section>

                    <section className="org-invitations">
                        <h3>{t("org.invitationHistory")}</h3>
                        {invLoading ? (
                            <div className="org-directory__loading"><Spinner /> <span>{t("common.loading")}</span></div>
                        ) : invitations.length === 0 ? (
                            <p className="org-empty-state">{t("org.noInvitations")}</p>
                        ) : (
                            <div className="org-invitation-list">
                                {invitations.map((inv) => {
                                    const statusKey = `org.invStatus.${inv.status}` as const;
                                    return (
                                        <div key={inv.id} className="org-invitation-row">
                                            <div>
                                                <p>{inv.invited_email}</p>
                                                <p>{inv.invited_by_email && <>{t("org.invitedBy")} {inv.invited_by_email} · </>}{new Date(inv.created_at).toLocaleDateString()}</p>
                                            </div>
                                            <span className="org-role-pill">{t(statusKey)}</span>
                                            {canManage && inv.status === "pending" && (
                                                <button onClick={() => handleRevoke(inv.id, inv.invited_email)} disabled={revokingId === inv.id} className="org-member-action org-member-action--remove">
                                                    {revokingId === inv.id ? "..." : t("org.revoke")}
                                                </button>
                                            )}
                                        </div>
                                    );
                                })}
                            </div>
                        )}
                    </section>
                </aside>
            </div>

            {/* Invite Confirm Modal */}
            <ConfirmModal
                open={!!inviteConfirm}
                title={inviteConfirm?.type === "not_registered"
                    ? t("org.inviteNotRegisteredTitle")
                    : t("org.invitePendingTitle")}
                message={inviteConfirm?.type === "not_registered"
                    ? t("org.inviteNotRegisteredConfirm").replace("{email}", inviteConfirm?.email ?? "")
                    : t("org.invitePendingConfirm").replace("{email}", inviteConfirm?.email ?? "")}
                note={inviteConfirm?.type === "not_registered"
                    ? t("org.inviteNotRegisteredNote").replace("{email}", inviteConfirm?.email ?? "")
                    : undefined}
                confirmLabel={t("org.inviteConfirmBtn")}
                cancelLabel={t("common.cancel")}
                onConfirm={handleInviteConfirm}
                onCancel={() => setInviteConfirm(null)}
                variant={inviteConfirm?.type === "not_registered" ? "info" : "warning"}
            />
        </section>
    );
}

// ── Page ────────────────────────────────────────────────────────

export default function OrganizationPage() {
    const t = useT();
    const locale = useLocaleStore((s) => s.locale);
    const toast = useToastStore((s) => s.addToast);
    const activeOrgId = useOrgStore((s) => s.activeOrgId);
    const isOrgAdmin = useOrgStore(selectIsOrgAdmin);
    const userRole = useAuthStore((s) => s.user?.role);
    const fetchOrgs = useOrgStore((s) => s.fetchOrgs);

    const canManage = isOrgAdmin;

    // Org details
    const [orgName, setOrgName] = useState("");
    const [orgNameDraft, setOrgNameDraft] = useState("");
    const [editingName, setEditingName] = useState(false);
    const [orgLogoUrl, setOrgLogoUrl] = useState<string | null>(null);
    const [orgStatus, setOrgStatus] = useState("active");
    const [orgCreatedAt, setOrgCreatedAt] = useState<string | null>(null);
    const [memberCount, setMemberCount] = useState<number>(0);
    const [orgAdminCount, setOrgAdminCount] = useState<number>(0);
    const [accessGroupCount, setAccessGroupCount] = useState<number>(0);
    const [pendingInvitationCount, setPendingInvitationCount] = useState<number>(0);
    const [loading, setLoading] = useState(true);
    const [saving, setSaving] = useState(false);
    const [uploadingLogo, setUploadingLogo] = useState(false);
    const logoInputRef = useRef<HTMLInputElement>(null);
    const nameInputRef = useRef<HTMLInputElement>(null);

    // Crop modal state
    const [cropSrc, setCropSrc] = useState<string | null>(null);
    const [crop, setCrop] = useState({ x: 0, y: 0 });
    const [zoom, setZoom] = useState(1);
    const [croppedArea, setCroppedArea] = useState<Area | null>(null);

    const isProtectedOrg = activeOrgId === "ef9d44af-d9ad-4a24-8336-7f99d5737d33";

    const loadData = useCallback(async () => {
        if (!activeOrgId) return;
        setLoading(true);
        setMemberCount(0);
        setOrgAdminCount(0);
        setAccessGroupCount(0);
        setPendingInvitationCount(0);
        try {
            const { data } = await orgApi.get(activeOrgId);
            setOrgName(data.name);
            setOrgNameDraft(data.name);
            setOrgLogoUrl(data.logo_url ?? null);
            setOrgStatus(data.status ?? "active");
            setOrgCreatedAt(data.created_at ?? null);
            const [membersResult, groupsResult, invitationsResult] = await Promise.allSettled([
                orgApi.listMembers(activeOrgId),
                accessGroupsApi.list(activeOrgId),
                orgApi.listOrgInvitations(activeOrgId),
            ]);

            if (membersResult.status === "fulfilled") {
                const members = membersResult.value.data ?? [];
                setMemberCount(members.length);
                setOrgAdminCount(members.filter((member) => member.org_role === "admin").length);
            }
            if (groupsResult.status === "fulfilled") {
                setAccessGroupCount(groupsResult.value.data?.length ?? 0);
            }
            if (invitationsResult.status === "fulfilled") {
                setPendingInvitationCount(
                    invitationsResult.value.data?.filter((invitation) => invitation.status === "pending").length ?? 0,
                );
            }
        } catch (err) {
            console.error("[Org] Load failed:", err);
            toast("error", t("org.loadFailed"));
        } finally {
            setLoading(false);
        }
    }, [activeOrgId, toast, t]);

    useEffect(() => {
        loadData();
    }, [loadData]);

    const handleLogoUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0];
        if (logoInputRef.current) logoInputRef.current.value = "";
        if (!file || !activeOrgId) return;

        const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
        if (!LOGO_ALLOWED.includes(ext)) {
            toast("error", "ไฟล์ต้องเป็น JPG, PNG หรือ WebP เท่านั้น");
            return;
        }
        if (file.size > 2 * 1024 * 1024) {
            toast("error", "ไฟล์ใหญ่เกิน 2MB");
            return;
        }

        // Magic bytes validation
        const magic = LOGO_MAGIC[ext];
        if (magic) {
            const valid = await new Promise<boolean>((resolve) => {
                const reader = new FileReader();
                reader.onloadend = () => {
                    const buf = new Uint8Array(reader.result as ArrayBuffer);
                    resolve(magic.bytes.every((b, i) => buf[i] === b));
                };
                reader.readAsArrayBuffer(file.slice(0, magic.length));
            });
            if (!valid) { toast("error", "ไฟล์ไม่ถูกต้อง"); return; }
        }

        // Open crop modal instead of uploading immediately
        const url = URL.createObjectURL(file);
        setCropSrc(url);
        setCrop({ x: 0, y: 0 });
        setZoom(1);
        setCroppedArea(null);
    };

    const handleCropCancel = () => {
        if (cropSrc) URL.revokeObjectURL(cropSrc);
        setCropSrc(null);
    };

    const handleCropSave = async () => {
        if (!cropSrc || !croppedArea || !activeOrgId) return;
        setUploadingLogo(true);
        try {
            const blob = await getCroppedBlob(cropSrc, croppedArea);
            const croppedFile = new File([blob], "logo.png", { type: "image/png" });
            await orgApi.uploadLogo(activeOrgId, croppedFile);
            toast("success", "อัพโหลดโลโก้สำเร็จ");
            handleCropCancel();
            await loadData();
            await fetchOrgs();
        } catch (err: unknown) {
            toast("error", getApiError(err, "อัพโหลดโลโก้ล้มเหลว"));
        } finally {
            setUploadingLogo(false);
        }
    };

    const handleStartEdit = () => {
        setOrgNameDraft(orgName);
        setEditingName(true);
        setTimeout(() => nameInputRef.current?.focus(), 50);
    };

    const handleCancelEdit = () => {
        setOrgNameDraft(orgName);
        setEditingName(false);
    };

    const handleSaveName = async () => {
        if (!activeOrgId || !orgNameDraft.trim()) return;
        setSaving(true);
        try {
            await orgApi.update(activeOrgId, orgNameDraft.trim());
            setOrgName(orgNameDraft.trim());
            setEditingName(false);
            toast("success", t("org.updateSuccess"));
            await fetchOrgs();
        } catch (err: unknown) {
            const msg = getApiError(err, t("org.updateFailed"));
            toast("error", msg);
        } finally {
            setSaving(false);
        }
    };

    const dateLocale = locale === "th" ? "th-TH" : "en-US";
    const formattedCreatedAt = orgCreatedAt
        ? new Intl.DateTimeFormat(dateLocale, { day: "numeric", month: "short", year: "numeric" }).format(new Date(orgCreatedAt))
        : "—";
    if (!activeOrgId) {
        return (
            <div className="animate-fade-in text-center py-12">
                <p className="text-steel-400">{t("common.selectOrgFirst")}</p>
            </div>
        );
    }

    return (
        <main className="org-page">
            <header className="org-page__header">
                <div>
                <h1>
                    {t("org.title")}
                </h1>
                <p>
                    {t("org.desc")}
                </p>
                </div>
                <span className="org-page__signal" aria-hidden="true" />
            </header>

            {/* Loading */}
            {loading && (
                <div className="org-page__loading">
                    <Spinner />
                </div>
            )}

            {/* 1. Org Info */}
            {!loading && canManage && (
                <section className="org-identity">
                    <div className="org-identity__primary">
                        <div className="org-identity__mark">
                            <div
                                className="org-profile__logo"
                                onClick={() => logoInputRef.current?.click()}
                                role="button"
                                tabIndex={0}
                                aria-label="Change organisation logo"
                                onKeyDown={(event) => {
                                    if (event.key === "Enter" || event.key === " ") {
                                        event.preventDefault();
                                        logoInputRef.current?.click();
                                    }
                                }}
                            >
                                {orgLogoUrl ? (
                                    <img
                                        src={orgLogoUrl}
                                        alt="org logo"
                                        className="org-profile__logo-image"
                                        onError={() => setOrgLogoUrl(null)}
                                    />
                                ) : (
                                    <span className="org-profile__logo-fallback">
                                        {orgName?.[0]?.toUpperCase() || "O"}
                                    </span>
                                )}
                                <div className="org-profile__logo-overlay">
                                    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor">
                                        <path fillRule="evenodd" d="M1 8a2 2 0 0 1 2-2h.93a2 2 0 0 0 1.664-.89l.812-1.22A2 2 0 0 1 8.07 3h3.86a2 2 0 0 1 1.664.89l.812 1.22A2 2 0 0 0 16.07 6H17a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8Zm13.5 3a4.5 4.5 0 1 1-9 0 4.5 4.5 0 0 1 9 0ZM10 14a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z" clipRule="evenodd" />
                                    </svg>
                                </div>
                                {uploadingLogo && (
                                    <div className="org-profile__logo-loading">
                                        <Spinner />
                                    </div>
                                )}
                            </div>
                            <input ref={logoInputRef} type="file" accept=".jpg,.jpeg,.png,.webp" className="org-visually-hidden" onChange={handleLogoUpload} />

                            <div className="org-identity__name">
                                {editingName ? (
                                    <div className="org-name-editor">
                                        <input
                                            ref={nameInputRef}
                                            type="text"
                                            value={orgNameDraft}
                                            onChange={(e) => setOrgNameDraft(e.target.value)}
                                            onKeyDown={(e) => { if (e.key === "Enter") handleSaveName(); if (e.key === "Escape") handleCancelEdit(); }}
                                            className="org-name-editor__input"
                                            disabled={saving}
                                            maxLength={100}
                                        />
                                        <button
                                            onClick={handleSaveName}
                                            disabled={saving || !orgNameDraft.trim()}
                                            className="org-icon-button org-icon-button--save"
                                            title={t("common.save")}
                                        >
                                            {saving ? <Spinner /> : (
                                                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
                                                    <path fillRule="evenodd" d="M16.704 4.153a.75.75 0 0 1 .143 1.052l-8 10.5a.75.75 0 0 1-1.127.075l-4.5-4.5a.75.75 0 0 1 1.06-1.06l3.894 3.893 7.48-9.817a.75.75 0 0 1 1.05-.143Z" clipRule="evenodd" />
                                                </svg>
                                            )}
                                        </button>
                                        <button
                                            onClick={handleCancelEdit}
                                            className="org-icon-button"
                                            title={t("common.cancel")}
                                        >
                                            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
                                                <path d="M6.28 5.22a.75.75 0 0 0-1.06 1.06L8.94 10l-3.72 3.72a.75.75 0 1 0 1.06 1.06L10 11.06l3.72 3.72a.75.75 0 1 0 1.06-1.06L11.06 10l3.72-3.72a.75.75 0 0 0-1.06-1.06L10 8.94 6.28 5.22Z" />
                                            </svg>
                                        </button>
                                    </div>
                                ) : (
                                    <div className="org-name-display">
                                        <h2>{orgName}</h2>
                                        <button
                                            onClick={handleStartEdit}
                                            className="org-icon-button"
                                            title={t("common.edit")}
                                        >
                                            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-4 h-4">
                                                <path d="m5.433 13.917 1.262-3.155A4 4 0 0 1 7.58 9.42l6.92-6.918a2.121 2.121 0 0 1 3 3l-6.92 6.918c-.383.383-.84.685-1.343.886l-3.154 1.262a.5.5 0 0 1-.65-.65Z" />
                                                <path d="M3.5 5.75c0-.69.56-1.25 1.25-1.25H10A.75.75 0 0 0 10 3H4.75A2.75 2.75 0 0 0 2 5.75v9.5A2.75 2.75 0 0 0 4.75 18h9.5A2.75 2.75 0 0 0 17 15.25V10a.75.75 0 0 0-1.5 0v5.25c0 .69-.56 1.25-1.25 1.25h-9.5c-.69 0-1.25-.56-1.25-1.25v-9.5Z" />
                                            </svg>
                                        </button>
                                    </div>
                                )}
                                <div className="org-identity__meta">
                                    <span className={`org-identity__status ${orgStatus === "active" ? "is-active" : "is-warning"}`}>
                                        {orgStatus === "active" ? t("org.status.active") : t("org.status.pending_deletion")}
                                    </span>
                                    <span aria-hidden="true">·</span>
                                    <span>{t("common.created")}</span>
                                    <time dateTime={orgCreatedAt ?? undefined}>{formattedCreatedAt}</time>
                                </div>
                                <p className="org-identity__role">
                                    <span>{t("org.yourRole")}</span>
                                    <strong>{t("role.adminOrg")}</strong>
                                </p>
                            </div>
                        </div>

                        <div className="org-identity__facts">
                            <div>
                                <p>{memberCount}</p>
                                <p>{t("org.metricMembers")}</p>
                            </div>
                            <div>
                                <p>{orgAdminCount}</p>
                                <p>{t("org.metricAdmins")}</p>
                            </div>
                            <div>
                                <p>{accessGroupCount}</p>
                                <p>{t("org.metricAccessGroups")}</p>
                            </div>
                            <div>
                                <p>{pendingInvitationCount}</p>
                                <p>{t("org.metricPendingInvitations")}</p>
                            </div>
                        </div>
                    </div>
                </section>
            )}

            {/* 2. Member Management — Org Admin OR platform staff (can invite, cannot promote/demote/remove) */}
            {!loading && (isOrgAdmin || userRole === "admin" || userRole === "support") && (
                <MemberManagement orgId={activeOrgId} isProtectedOrg={isProtectedOrg} />
            )}

            {/* Image Crop Modal */}
            {cropSrc && createPortal(
                <div className="org-crop-modal">
                    <div className="org-crop-modal__dialog bg-white rounded-2xl shadow-2xl w-full max-w-lg flex flex-col overflow-hidden">
                        <div className="px-6 py-4 border-b border-steel-100">
                            <h3 className="text-base font-bold text-steel-900">{t("org.cropTitle")}</h3>
                            <p className="text-xs text-steel-400 mt-0.5">{t("org.cropDesc")}</p>
                        </div>
                        <div className="relative w-full" style={{ height: 350 }}>
                            <Cropper
                                image={cropSrc}
                                crop={crop}
                                zoom={zoom}
                                aspect={1}
                                cropShape="round"
                                showGrid={false}
                                onCropChange={setCrop}
                                onZoomChange={setZoom}
                                onCropComplete={(_: Area, pixels: Area) => setCroppedArea(pixels)}
                            />
                        </div>
                        <div className="px-6 py-3 flex items-center gap-3">
                            <span className="text-xs text-steel-500 shrink-0">{t("org.cropZoom")}</span>
                            <input
                                type="range"
                                min={1}
                                max={3}
                                step={0.05}
                                value={zoom}
                                onChange={(e) => setZoom(Number(e.target.value))}
                                className="flex-1 accent-brand-500"
                            />
                        </div>
                        <div className="px-6 py-3 border-t border-steel-100 flex items-center justify-end gap-2">
                            <button
                                onClick={handleCropCancel}
                                disabled={uploadingLogo}
                                className="px-4 py-2 text-sm text-steel-600 hover:text-steel-900 cursor-pointer disabled:opacity-50"
                            >
                                {t("common.cancel")}
                            </button>
                            <button
                                onClick={handleCropSave}
                                disabled={uploadingLogo}
                                className="px-4 py-2 bg-brand-400 text-steel-900 rounded-full text-sm font-bold hover:bg-brand-500 transition-colors cursor-pointer disabled:opacity-50"
                            >
                                {uploadingLogo ? t("common.saving") : t("common.save")}
                            </button>
                        </div>
                    </div>
                </div>,
                document.body
            )}

        </main>
    );
}
