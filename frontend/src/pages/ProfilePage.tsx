/**
 * ProfilePage — User profile, org memberships, and pending invitations
 *
 * Sections:
 * A. Profile info (name, email, role badge, avatar upload) — user role can edit
 * B. My organizations (with "leave" button for members)
 * C. Pending invitations (accept/decline)
 */

import { useState, useEffect, useRef, useCallback } from "react";
import { createPortal } from "react-dom";
import { useNavigate } from "react-router-dom";
import Cropper from "react-easy-crop";
import type { Area } from "react-easy-crop";
import { useAuthStore } from "../store/authStore";
import { useOrgStore } from "../store/orgStore";
import { useToastStore } from "../store/toastStore";
import { orgApi } from "../api/endpoints";
import { getApiError } from "../utils/apiError";
import { supabase } from "../api/supabaseClient";
import type { MyInvitation } from "../types";
import Spinner from "../components/Spinner";
import { useT } from "../i18n";
import "./ProfilePage.css";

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

function LineBindingSection({ orgId, t }: { orgId: string; t: (key: string) => string }) {
    const toast = useToastStore((s) => s.addToast);
    const [status, setStatus] = useState<{ is_linked: boolean; line_user_id: string | null } | null>(null);
    const [loading, setLoading] = useState(true);
    const [code, setCode] = useState<string | null>(null);
    const [expiresAt, setExpiresAt] = useState<number | null>(null);
    const [countdown, setCountdown] = useState(0);
    const [generating, setGenerating] = useState(false);
    const [unbinding, setUnbinding] = useState(false);
    const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

    const fetchStatus = useCallback(async () => {
        try {
            const { data } = await orgApi.getLineBindingStatus(orgId);
            setStatus(data);
            if (data.is_linked && code) {
                setCode(null);
                setExpiresAt(null);
                if (pollRef.current) clearInterval(pollRef.current);
            }
        } catch {
            setStatus({ is_linked: false, line_user_id: null });
        } finally {
            setLoading(false);
        }
    }, [code, orgId]);

    useEffect(() => {
        fetchStatus();
        return () => { if (pollRef.current) clearInterval(pollRef.current); };
    }, [fetchStatus]);

    useEffect(() => {
        if (!expiresAt) return;
        const tick = () => {
            const left = Math.max(0, Math.floor((expiresAt - Date.now()) / 1000));
            setCountdown(left);
            if (left <= 0) {
                setCode(null);
                setExpiresAt(null);
                if (pollRef.current) clearInterval(pollRef.current);
            }
        };
        tick();
        const timer = setInterval(tick, 1000);
        return () => clearInterval(timer);
    }, [expiresAt]);

    const handleGenerate = async () => {
        setGenerating(true);
        try {
            const { data } = await orgApi.createLineBindingCode(orgId);
            setCode(data.code);
            setExpiresAt(Date.now() + data.expires_in * 1000);
            if (pollRef.current) clearInterval(pollRef.current);
            pollRef.current = setInterval(fetchStatus, 3000);
        } catch (err) {
            toast("error", getApiError(err, "Failed to generate code"));
        } finally {
            setGenerating(false);
        }
    };

    const handleUnbind = async () => {
        setUnbinding(true);
        try {
            await orgApi.unbindLine(orgId);
            setStatus({ is_linked: false, line_user_id: null });
            toast("success", t("profile.lineUnbindSuccess"));
        } catch (err) {
            toast("error", getApiError(err, "Failed to unbind"));
        } finally {
            setUnbinding(false);
        }
    };

    if (loading) return null;

    const minutes = Math.floor(countdown / 60);
    const seconds = countdown % 60;

    return (
        <div className="profile-card profile-card--line mb-6 overflow-hidden">
            <div className="profile-card__header flex items-center gap-2">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" className="w-5 h-5 text-green-500">
                    <path d="M12 2C6.48 2 2 5.93 2 10.73c0 2.86 1.5 5.39 3.83 7.04l-.96 3.53L8.8 19.3c1.01.3 2.08.46 3.2.46 5.52 0 10-3.93 10-8.77S17.52 2 12 2z" />
                </svg>
                <div>
                    <h2 className="text-sm font-semibold text-steel-800">{t("profile.lineBinding")}</h2>
                    <p className="text-xs text-steel-400 mt-0.5">{t("profile.lineBindingDesc")}</p>
                </div>
            </div>
            <div className="profile-card__body">
                {status?.is_linked ? (
                    <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                            <span className="w-2 h-2 rounded-full bg-green-500"></span>
                            <span className="text-sm font-medium text-green-700">{t("profile.lineLinked")}</span>
                        </div>
                        <button
                            onClick={handleUnbind}
                            disabled={unbinding}
                            className="text-xs font-medium text-red-600 bg-red-50 border border-red-200 px-3 py-1.5 rounded-full hover:bg-red-100 transition-colors cursor-pointer disabled:opacity-50"
                        >
                            {unbinding ? <Spinner /> : t("profile.lineUnbind")}
                        </button>
                    </div>
                ) : code ? (
                    <div className="space-y-3">
                        <div className="text-center">
                            <p className="text-xs text-steel-500 mb-2">{t("profile.lineCodeLabel")}</p>
                            <div className="flex justify-center gap-2">
                                {code.split("").map((d, i) => (
                                    <span key={i} className="w-10 h-12 flex items-center justify-center text-xl font-bold text-steel-800 bg-steel-50 border border-steel-200 rounded-lg">
                                        {d}
                                    </span>
                                ))}
                            </div>
                            <p className="text-xs text-steel-400 mt-2">
                                {t("profile.lineCodeExpiry")} {minutes}:{seconds.toString().padStart(2, "0")}
                            </p>
                        </div>
                        <div className="bg-amber-50 border border-amber-200 rounded-lg p-3">
                            <p className="text-xs font-medium text-amber-700 mb-1">{t("profile.lineHowTo")}</p>
                            <ol className="text-xs text-amber-600 space-y-0.5 list-decimal list-inside">
                                <li>{t("profile.lineStep1")}</li>
                                <li>{t("profile.lineStep2")}</li>
                                <li>{t("profile.lineStep3")}</li>
                            </ol>
                        </div>
                    </div>
                ) : (
                    <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                            <span className="w-2 h-2 rounded-full bg-steel-300"></span>
                            <span className="text-sm text-steel-500">{t("profile.lineNotLinked")}</span>
                        </div>
                        <button
                            onClick={handleGenerate}
                            disabled={generating}
                            className="text-xs font-medium text-white bg-green-500 px-4 py-1.5 rounded-full hover:bg-green-600 transition-colors cursor-pointer disabled:opacity-50"
                        >
                            {generating ? <Spinner /> : t("profile.lineGenerateCode")}
                        </button>
                    </div>
                )}
            </div>
        </div>
    );
}

export default function ProfilePage() {
    const t = useT();
    const navigate = useNavigate();
    const user = useAuthStore((s) => s.user);
    const fetchProfile = useAuthStore((s) => s.fetchProfile);
    const orgs = useOrgStore((s) => s.orgs);
    const fetchOrgs = useOrgStore((s) => s.fetchOrgs);
    const orgsLoading = useOrgStore((s) => s.isLoading);
    const orgsHaveFetched = useOrgStore((s) => s.hasFetched);
    const orgsFetchFailed = useOrgStore((s) => s.fetchFailed);
    const setActiveOrg = useOrgStore((s) => s.setActiveOrg);
    const toast = useToastStore((s) => s.addToast);

    const [invitations, setInvitations] = useState<MyInvitation[]>([]);
    const [loadingInvites, setLoadingInvites] = useState(true);
    const [acceptingId, setAcceptingId] = useState<string | null>(null);
    const [decliningId, setDecliningId] = useState<string | null>(null);
    const [leavingOrgId, setLeavingOrgId] = useState<string | null>(null);
    const [lastAdminOrgId, setLastAdminOrgId] = useState<string | null>(null);

    // Edit name state
    const [editing, setEditing] = useState(false);
    const [editFirstName, setEditFirstName] = useState("");
    const [editLastName, setEditLastName] = useState("");
    const [saving, setSaving] = useState(false);

    // Avatar upload state — staged (preview only, uploaded on Save)
    const [uploadingAvatar, setUploadingAvatar] = useState(false);
    const [pendingAvatarFile, setPendingAvatarFile] = useState<File | null>(null);
    const [pendingAvatarPreview, setPendingAvatarPreview] = useState<string | null>(null);
    const fileInputRef = useRef<HTMLInputElement>(null);

    // Crop modal state
    const [cropSrc, setCropSrc] = useState<string | null>(null);
    const [crop, setCrop] = useState({ x: 0, y: 0 });
    const [zoom, setZoom] = useState(1);
    const [croppedArea, setCroppedArea] = useState<Area | null>(null);

    const clearPendingAvatar = () => {
        if (pendingAvatarPreview) URL.revokeObjectURL(pendingAvatarPreview);
        setPendingAvatarFile(null);
        setPendingAvatarPreview(null);
    };

    useEffect(() => {
        return () => {
            if (pendingAvatarPreview) URL.revokeObjectURL(pendingAvatarPreview);
        };
    }, [pendingAvatarPreview]);

    const isUser = user?.role === "user";

    // Load pending invitations
    useEffect(() => {
        (async () => {
            try {
                const { data } = await orgApi.myInvitations();
                setInvitations((data || []).filter((inv: MyInvitation) => inv.status === "pending"));
            } catch (err) {
                console.error("[Profile] Failed to load invitations:", err);
            } finally {
                setLoadingInvites(false);
            }
        })();
    }, []);

    const handleStartEdit = () => {
        setEditFirstName(user?.first_name || "");
        setEditLastName(user?.last_name || "");
        setEditing(true);
    };

    const handleCancelEdit = () => {
        clearPendingAvatar();
        setEditing(false);
    };

    const handleSaveProfile = async () => {
        if (!editFirstName.trim()) {
            toast("error", t("profile.firstNameRequired"));
            return;
        }
        setSaving(true);
        try {
            // Upload staged avatar first if present
            let newAvatarUrl: string | undefined;
            if (pendingAvatarFile && user?.id) {
                setUploadingAvatar(true);
                const filePath = `${user.id}.png`;
                const { error: uploadError } = await supabase.storage
                    .from("avatars")
                    .upload(filePath, pendingAvatarFile, { cacheControl: "3600", upsert: true });
                if (uploadError) throw uploadError;
                const { data: urlData } = supabase.storage.from("avatars").getPublicUrl(filePath);
                newAvatarUrl = urlData.publicUrl + `?t=${Date.now()}`;
                setUploadingAvatar(false);
            }
            await orgApi.updateProfile(
                editFirstName.trim(),
                editLastName.trim(),
                newAvatarUrl,
            );
            toast("success", t("profile.saveSuccess"));
            clearPendingAvatar();
            setEditing(false);
            if (user?.id) await fetchProfile(user.id);
        } catch (err: unknown) {
            const msg = getApiError(err, t("profile.saveFailed"));
            toast("error", msg);
        } finally {
            setSaving(false);
            setUploadingAvatar(false);
        }
    };

    // ── Avatar Upload ───────────────────────────────────────────
    const handleAvatarClick = () => {
        fileInputRef.current?.click();
    };

    const handleAvatarUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0];
        if (fileInputRef.current) fileInputRef.current.value = "";
        if (!file || !user?.id) return;

        const MAX_SIZE = 2 * 1024 * 1024;
        if (file.size > MAX_SIZE) {
            toast("error", t("profile.avatarTooBig"));
            return;
        }

        const ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "webp"];
        const ext = (file.name.split(".").pop() || "").toLowerCase();
        if (!ALLOWED_EXTENSIONS.includes(ext)) {
            toast("error", t("profile.avatarInvalid"));
            return;
        }

        const magicValid = await new Promise<boolean>((resolve) => {
            const reader = new FileReader();
            reader.onloadend = () => {
                const buf = new Uint8Array(reader.result as ArrayBuffer);
                const isJpeg = buf[0] === 0xFF && buf[1] === 0xD8 && buf[2] === 0xFF;
                const isPng = buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4E && buf[3] === 0x47;
                const isWebp = buf[0] === 0x52 && buf[1] === 0x49 && buf[2] === 0x46 && buf[3] === 0x46;
                resolve(isJpeg || isPng || isWebp);
            };
            reader.onerror = () => resolve(false);
            reader.readAsArrayBuffer(file.slice(0, 4));
        });
        if (!magicValid) {
            toast("error", t("profile.avatarInvalid"));
            return;
        }

        // Open crop modal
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
        if (!cropSrc || !croppedArea) return;
        try {
            const blob = await getCroppedBlob(cropSrc, croppedArea);
            const croppedFile = new File([blob], "avatar.png", { type: "image/png" });
            if (pendingAvatarPreview) URL.revokeObjectURL(pendingAvatarPreview);
            setPendingAvatarFile(croppedFile);
            setPendingAvatarPreview(URL.createObjectURL(croppedFile));
        } catch {
            toast("error", t("profile.avatarInvalid"));
        } finally {
            handleCropCancel();
        }
    };

    const handleAccept = async (invitationId: string) => {
        setAcceptingId(invitationId);
        try {
            await orgApi.acceptInvitation(invitationId);
            toast("success", t("profile.acceptSuccess"));
            setInvitations((prev) => prev.filter((inv) => inv.id !== invitationId));
            await fetchOrgs();
        } catch (err: unknown) {
            const msg = getApiError(err, t("profile.acceptFailed"));
            toast("error", msg);
        } finally {
            setAcceptingId(null);
        }
    };

    const handleDecline = async (invitationId: string) => {
        if (!confirm(t("profile.declineConfirm"))) return;
        setDecliningId(invitationId);
        try {
            await orgApi.declineInvitation(invitationId);
            toast("success", t("profile.declineSuccess"));
            setInvitations((prev) => prev.filter((inv) => inv.id !== invitationId));
        } catch (err: unknown) {
            const msg = getApiError(err, t("profile.declineFailed"));
            toast("error", msg);
        } finally {
            setDecliningId(null);
        }
    };

    const handleLeave = async (orgId: string, orgName: string) => {
        if (!confirm(t("profile.leaveConfirm").replace("{name}", orgName))) return;
        setLeavingOrgId(orgId);
        try {
            await orgApi.leave(orgId);
            toast("success", t("profile.leaveSuccess").replace("{name}", orgName));
            await fetchOrgs();
        } catch (err: unknown) {
            const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
            if (detail === "LAST_ORG_ADMIN") {
                setLastAdminOrgId(orgId);
            } else {
                toast("error", getApiError(err, t("profile.leaveFailed")));
            }
        } finally {
            setLeavingOrgId(null);
        }
    };

    const handleGoToDangerZone = (orgId: string) => {
        setLastAdminOrgId(null);
        setActiveOrg(orgId);
        navigate("/danger-zone");
    };

    const roleBadge = (role: string) => {
        const styles: Record<string, string> = {
            admin: "bg-red-100 text-red-700",
            support: "bg-violet-100 text-violet-700",
            user: "bg-steel-100 text-steel-600",
        };
        return (
            <span className={`text-[10px] font-semibold px-2 py-0.5 rounded-full ${styles[role] || styles.user}`}>
                {role}
            </span>
        );
    };

    return (
        <div className="profile-page animate-fade-in">
            <div className="profile-page__header">
                <h1 className="text-2xl font-bold text-steel-900 tracking-tight">{t("profile.title")}</h1>
                <p className="text-sm text-steel-500 mt-1">{t("profile.desc")}</p>
            </div>

            {/* Section A: Profile Info */}
            <div className="profile-card profile-card--personal mb-6">
                <div className="profile-card__header flex items-center justify-between">
                    <h2 className="text-sm font-semibold text-steel-800">{t("profile.personalInfo")}</h2>
                    {isUser && !editing && (
                        <button
                            onClick={handleStartEdit}
                            className="text-xs font-medium text-brand-600 hover:text-brand-700 cursor-pointer"
                        >
                            {t("profile.edit")}
                        </button>
                    )}
                </div>

                <div className="profile-card__body">
                {editing ? (
                    /* Edit Mode */
                    <div className="space-y-3">
                        {/* Avatar in edit mode */}
                        <div className="flex justify-center mb-2">
                            <button
                                type="button"
                                onClick={handleAvatarClick}
                                disabled={uploadingAvatar || saving}
                                className="relative group cursor-pointer"
                            >
                                {(pendingAvatarPreview || user?.avatar_url) ? (
                                    <img
                                        src={pendingAvatarPreview || user?.avatar_url || ""}
                                        alt="avatar"
                                        className={`w-20 h-20 rounded-full object-cover border-2 transition-colors ${pendingAvatarPreview ? "border-brand-400 ring-2 ring-brand-100" : "border-steel-200 group-hover:border-brand-400"}`}
                                        onError={(e) => { (e.currentTarget as HTMLImageElement).style.display = "none"; }}
                                    />
                                ) : (
                                    <div className="w-20 h-20 rounded-full bg-brand-100 flex items-center justify-center text-brand-700 font-bold text-2xl border-2 border-steel-200 group-hover:border-brand-400 transition-colors">
                                        {(user?.first_name || user?.email)?.[0]?.toUpperCase() || "?"}
                                    </div>
                                )}
                                <div className="absolute inset-0 rounded-full bg-black/40 flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity">
                                    {uploadingAvatar ? (
                                        <Spinner />
                                    ) : (
                                        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="white" className="w-5 h-5">
                                            <path d="M1 8a7 7 0 1 1 14 0A7 7 0 0 1 1 8Zm15.657-3.343a.75.75 0 0 0-1.061-1.061l-.707.707a.75.75 0 0 0 1.06 1.06l.708-.706ZM18 8a.75.75 0 0 0-.75-.75h-1a.75.75 0 0 0 0 1.5h1A.75.75 0 0 0 18 8ZM8 1a.75.75 0 0 0-.75.75v1a.75.75 0 0 0 1.5 0v-1A.75.75 0 0 0 8 1Z" />
                                        </svg>
                                    )}
                                </div>
                            </button>
                            <input
                                ref={fileInputRef}
                                type="file"
                                accept="image/*"
                                onChange={handleAvatarUpload}
                                className="hidden"
                            />
                        </div>
                        <p className="text-center text-[10px] text-steel-400 -mt-1">{t("profile.avatarHint")}</p>

                        <div className="grid grid-cols-2 gap-3">
                            <div>
                                <label className="block text-xs font-medium text-steel-600 mb-1">{t("profile.firstName")}</label>
                                <input
                                    type="text"
                                    value={editFirstName}
                                    onChange={(e) => setEditFirstName(e.target.value)}
                                    className="w-full px-3 py-2 bg-steel-50 border border-steel-200 rounded-xl text-sm focus:ring-2 focus:ring-brand-200 focus:border-brand-400 outline-none transition-all"
                                    placeholder={t("profile.firstName")}
                                    disabled={saving}
                                />
                            </div>
                            <div>
                                <label className="block text-xs font-medium text-steel-600 mb-1">{t("profile.lastName")}</label>
                                <input
                                    type="text"
                                    value={editLastName}
                                    onChange={(e) => setEditLastName(e.target.value)}
                                    className="w-full px-3 py-2 bg-steel-50 border border-steel-200 rounded-xl text-sm focus:ring-2 focus:ring-brand-200 focus:border-brand-400 outline-none transition-all"
                                    placeholder={t("profile.lastName")}
                                    disabled={saving}
                                />
                            </div>
                        </div>
                        <div className="flex items-center gap-2 text-sm text-steel-500">
                            <span>{t("profile.email")}</span>
                            <span>{user?.email}</span>
                        </div>
                        <div className="flex gap-2 pt-1">
                            <button
                                onClick={handleSaveProfile}
                                disabled={saving}
                                className="px-4 py-2 bg-brand-400 text-steel-900 text-xs font-bold rounded-xl hover:bg-brand-500 transition-colors cursor-pointer disabled:opacity-50"
                            >
                                {saving ? <><Spinner /> {t("profile.saving")}</> : t("common.save")}
                            </button>
                            <button
                                onClick={handleCancelEdit}
                                disabled={saving}
                                className="px-4 py-2 bg-steel-100 text-steel-600 text-xs font-bold rounded-xl hover:bg-steel-200 transition-colors cursor-pointer disabled:opacity-50"
                            >
                                {t("common.cancel")}
                            </button>
                        </div>
                    </div>
                ) : (
                    /* View Mode */
                    <div className="flex items-center gap-4">
                        <div className="relative group">
                            {user?.avatar_url ? (
                                <img
                                    src={user.avatar_url}
                                    alt="avatar"
                                    className="w-14 h-14 rounded-full object-cover border-2 border-steel-100"
                                    onError={(e) => { (e.currentTarget as HTMLImageElement).style.display = "none"; }}
                                />
                            ) : (
                                <div className="w-14 h-14 rounded-full bg-brand-100 flex items-center justify-center text-brand-700 font-bold text-xl shrink-0">
                                    {(user?.first_name || user?.email)?.[0]?.toUpperCase() || "?"}
                                </div>
                            )}
                        </div>
                        <div className="flex-1 min-w-0">
                            <div className="flex items-center gap-2 mb-1">
                                <p className="text-base font-semibold text-steel-900 truncate">
                                    {[user?.first_name, user?.last_name].filter(Boolean).join(" ") || t("common.noName")}
                                </p>
                                {user?.role && roleBadge(user.role)}
                            </div>
                            <p className="text-sm text-steel-500">{user?.email}</p>
                        </div>
                    </div>
                )}
                </div>
            </div>

            {/* Section LINE Binding */}
            {(() => {
                const activeOrgId = useOrgStore.getState().activeOrgId;
                if (!activeOrgId) return null;

                return <LineBindingSection orgId={activeOrgId} t={t} />;
            })()}

            {/* Section B: Platform (admin/support only) */}
            {(user?.role === "admin" || user?.role === "support") && (() => {
                const platformOrg = orgs.find((o) => o.id === "ef9d44af-d9ad-4a24-8336-7f99d5737d33");
                if (!platformOrg) return null;
                return (
                    <div className="profile-card profile-card--platform mb-6 overflow-hidden">
                        <div className="profile-card__header">
                            <h2 className="text-sm font-semibold text-steel-800">{t("profile.platform")}</h2>
                            <p className="text-xs text-steel-400 mt-0.5">{t("profile.platformDesc")}</p>
                        </div>
                        <div className="profile-card__body flex items-center gap-3">
                            <div className="w-8 h-8 rounded-md bg-brand-400/20 flex items-center justify-center text-brand-700 text-xs font-bold shrink-0 overflow-hidden">
                                {platformOrg.logo_url
                                    ? <img src={platformOrg.logo_url} alt={platformOrg.name} className="w-full h-full object-cover" onError={(e) => { (e.currentTarget as HTMLImageElement).style.display = "none"; }} />
                                    : (platformOrg.name?.[0]?.toUpperCase() || "S")}
                            </div>
                            <div className="flex-1 min-w-0">
                                <p className="text-sm font-medium text-steel-800 truncate">{platformOrg.name}</p>
                            </div>
                            {roleBadge(user.role)}
                        </div>
                    </div>
                );
            })()}

            {/* Section C: My Organizations */}
            {(() => {
                const myOrgs = orgs.filter((o) => o.id !== "ef9d44af-d9ad-4a24-8336-7f99d5737d33" && o.is_member !== false);
                const orgIds = new Set(orgs.map((o) => o.id));
                const filteredInvitations = invitations.filter((inv) => !orgIds.has(inv.organization_id));
                const orgDataReady = orgsHaveFetched && !orgsLoading && !orgsFetchFailed;
                return (
                    <div className="profile-card profile-card--orgs mb-6 overflow-hidden">
                        <div className="profile-card__header">
                            <h2 className="text-sm font-semibold text-steel-800">
                                {t("profile.myOrgs")}{orgDataReady ? ` (${myOrgs.length})` : ""}
                            </h2>
                        </div>
                        {orgsFetchFailed ? (
                            <div role="alert" className="px-6 py-8 text-center">
                                <p className="text-sm font-medium text-red-700">{t("org.loadFailed")}</p>
                                <button
                                    type="button"
                                    onClick={() => void fetchOrgs()}
                                    disabled={orgsLoading}
                                    className="mt-3 px-4 py-2 bg-brand-400 text-steel-900 text-xs font-bold rounded-xl hover:bg-brand-500 transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                                >
                                    {orgsLoading ? t("common.loading") : t("common.retry")}
                                </button>
                            </div>
                        ) : !orgsHaveFetched || orgsLoading ? (
                            <div className="flex items-center justify-center gap-2 text-steel-400 px-6 py-8">
                                <Spinner /> <span className="text-sm">{t("common.loading")}</span>
                            </div>
                        ) : myOrgs.length === 0 && filteredInvitations.length === 0 && !loadingInvites ? (
                            <div className="px-6 py-8 text-center">
                                <p className="text-sm text-steel-400">{t("profile.noOrgs")}</p>
                            </div>
                        ) : (
                            <>
                                {myOrgs.length > 0 && (
                                    <div className="divide-y divide-steel-100">
                                        {myOrgs.map((org) => (
                                            <div key={org.id} className="profile-org-row px-6 py-4 flex items-center gap-3">
                                                <div className="w-8 h-8 rounded-md bg-brand-400/20 flex items-center justify-center text-brand-700 text-xs font-bold shrink-0 overflow-hidden">
                                                    {org.logo_url
                                                        ? <img src={org.logo_url} alt={org.name} className="w-full h-full object-cover" onError={(e) => { (e.currentTarget as HTMLImageElement).style.display = "none"; }} />
                                                        : (org.name?.[0]?.toUpperCase() || "O")}
                                                </div>
                                                <div className="flex-1 min-w-0">
                                                    <p className="text-sm font-medium text-steel-800 truncate">{org.name}</p>
                                                </div>
                                                <span className={`text-[10px] font-semibold px-2 py-0.5 rounded-full ${
                                                    org.org_role === "admin"
                                                        ? "bg-brand-100 text-brand-700"
                                                        : "bg-steel-100 text-steel-500"
                                                }`}>
                                                    {org.org_role === "admin" ? t("role.adminOrg") : org.org_role}
                                                </span>
                                                <button
                                                    onClick={() => handleLeave(org.id, org.name)}
                                                    disabled={leavingOrgId === org.id}
                                                    className="px-3 py-1.5 bg-red-100 text-red-700 text-xs font-bold rounded-xl hover:bg-red-200 transition-colors cursor-pointer disabled:opacity-50"
                                                >
                                                    {leavingOrgId === org.id ? "..." : t("profile.leaveOrg")}
                                                </button>
                                            </div>
                                        ))}
                                    </div>
                                )}
                                {/* Invitations within My Organizations */}
                                {(loadingInvites || filteredInvitations.length > 0) && (
                                    <>
                                         <div className="profile-invite-header px-6 py-3 border-t border-steel-100 bg-steel-50/50">
                                            <h3 className="text-xs font-semibold text-steel-500">
                                                {t("profile.invitations")} {!loadingInvites && filteredInvitations.length > 0 && `(${filteredInvitations.length})`}
                                            </h3>
                                        </div>
                                        {loadingInvites ? (
                                            <div className="flex items-center gap-2 text-steel-400 px-6 py-6">
                                                <Spinner /> <span className="text-sm">{t("common.loading")}</span>
                                            </div>
                                        ) : (
                                            <div className="divide-y divide-steel-100">
                                                {filteredInvitations.map((inv) => (
                                                     <div key={inv.id} className="profile-invite-row px-6 py-4 flex items-center gap-4">
                                                        <div className="w-8 h-8 rounded-full bg-brand-100 flex items-center justify-center text-brand-700 font-bold text-xs shrink-0 overflow-hidden">
                                                            {inv.org_logo_url
                                                                ? <img src={inv.org_logo_url} alt={inv.org_name} className="w-full h-full object-cover" onError={(e) => { (e.currentTarget as HTMLImageElement).style.display = "none"; e.currentTarget.parentElement!.textContent = inv.org_name?.[0]?.toUpperCase() || "O"; }} />
                                                                : (inv.org_name?.[0]?.toUpperCase() || "O")}
                                                        </div>
                                                        <div className="flex-1 min-w-0">
                                                            <p className="text-sm font-medium text-steel-800">{inv.org_name}</p>
                                                            <p className="text-xs text-steel-400">
                                                                {isNaN(new Date(inv.created_at).getTime()) ? "" : new Date(inv.created_at).toLocaleDateString()}
                                                            </p>
                                                        </div>
                                                        <div className="flex gap-2">
                                                            <button
                                                                onClick={() => handleAccept(inv.id)}
                                                                disabled={acceptingId === inv.id || decliningId === inv.id}
                                                                className="px-4 py-2 bg-brand-400 text-steel-900 text-xs font-bold rounded-xl hover:bg-brand-500 transition-colors cursor-pointer shadow-sm disabled:opacity-50"
                                                            >
                                                                {acceptingId === inv.id ? t("common.processing") : t("profile.accept")}
                                                            </button>
                                                            <button
                                                                onClick={() => handleDecline(inv.id)}
                                                                disabled={acceptingId === inv.id || decliningId === inv.id}
                                                                className="px-4 py-2 bg-red-100 text-red-700 text-xs font-bold rounded-xl hover:bg-red-200 transition-colors cursor-pointer disabled:opacity-50"
                                                            >
                                                                {decliningId === inv.id ? t("common.processing") : t("profile.decline")}
                                                            </button>
                                                        </div>
                                                    </div>
                                                ))}
                                            </div>
                                        )}
                                    </>
                                )}
                            </>
                        )}
                    </div>
                );
            })()}

            {/* Last Admin Modal */}
            {lastAdminOrgId && (
                <div className="fixed inset-0 z-50 flex items-center justify-center">
                    <div className="bg-white rounded-2xl shadow-xl p-6 max-w-sm w-full mx-4">
                        <h3 className="text-base font-bold text-steel-900 mb-2">{t("profile.lastAdminTitle")}</h3>
                        <p className="text-sm text-steel-500 mb-5">{t("profile.lastAdminDesc")}</p>
                        <div className="flex gap-2 justify-end">
                            <button
                                onClick={() => setLastAdminOrgId(null)}
                                className="px-4 py-2 bg-steel-100 text-steel-600 text-xs font-bold rounded-xl hover:bg-steel-200 transition-colors cursor-pointer"
                            >
                                {t("common.cancel")}
                            </button>
                            <button
                                onClick={() => handleGoToDangerZone(lastAdminOrgId)}
                                className="px-4 py-2 bg-red-600 text-white text-xs font-bold rounded-xl hover:bg-red-700 transition-colors cursor-pointer"
                            >
                                {t("profile.goToDangerZone")}
                            </button>
                        </div>
                    </div>
                </div>
            )}

            {/* Avatar Crop Modal */}
            {cropSrc && createPortal(
                <div className="fixed inset-0 flex items-center justify-center z-50 p-4">
                    <div className="bg-white rounded-2xl shadow-2xl w-full max-w-lg flex flex-col overflow-hidden">
                        <div className="px-6 py-4 border-b border-steel-100">
                            <h3 className="text-base font-bold text-steel-900">{t("profile.cropTitle")}</h3>
                            <p className="text-xs text-steel-400 mt-0.5">{t("profile.cropDesc")}</p>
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
                            <span className="text-xs text-steel-500 shrink-0">{t("profile.cropZoom")}</span>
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
                                className="px-4 py-2 text-sm text-steel-600 hover:text-steel-900 cursor-pointer"
                            >
                                {t("common.cancel")}
                            </button>
                            <button
                                onClick={handleCropSave}
                                className="px-4 py-2 bg-brand-400 text-steel-900 rounded-full text-sm font-bold hover:bg-brand-500 transition-colors cursor-pointer"
                            >
                                {t("profile.cropConfirm")}
                            </button>
                        </div>
                    </div>
                </div>,
                document.body
            )}
        </div>
    );
}
