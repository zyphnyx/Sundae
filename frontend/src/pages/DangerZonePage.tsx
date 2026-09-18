/**
 * DangerZonePage — Organization deletion management
 *
 * - Org Admin can request deletion
 * - Support/Admin can confirm or cancel deletion
 * - Org Admin can cancel their own request
 */

import { useState, useEffect, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import { useToastStore } from "../store/toastStore";
import { useOrgStore, selectIsOrgAdmin } from "../store/orgStore";
import { useAuthStore } from "../store/authStore";
import { orgApi } from "../api/endpoints";
import { getApiError } from "../utils/apiError";
import Spinner from "../components/Spinner";
import { useT } from "../i18n";
import "./DangerZonePage.css";

export default function DangerZonePage() {
    const t = useT();
    const navigate = useNavigate();
    const toast = useToastStore((s) => s.addToast);
    const activeOrgId = useOrgStore((s) => s.activeOrgId);
    const isOrgAdmin = useOrgStore(selectIsOrgAdmin);
    const user = useAuthStore((s) => s.user);
    const userRole = user?.role;
    const fetchOrgs = useOrgStore((s) => s.fetchOrgs);

    const canRequestDeletion = isOrgAdmin;
    const canConfirmDeletion = userRole === "support" || userRole === "admin";

    const [orgName, setOrgName] = useState("");
    const [orgSlug, setOrgSlug] = useState<string | null>(null);
    const [orgStatus, setOrgStatus] = useState("active");
    const [loading, setLoading] = useState(true);

    const [requestingDeletion, setRequestingDeletion] = useState(false);
    const [confirmingDeletion, setConfirmingDeletion] = useState(false);
    const [cancellingDeletion, setCancellingDeletion] = useState(false);

    const loadData = useCallback(async () => {
        if (!activeOrgId) return;
        setLoading(true);
        try {
            const { data } = await orgApi.get(activeOrgId);
            setOrgName(data.name);
            setOrgSlug(data.slug ?? null);
            setOrgStatus(data.status);
        } catch (err) {
            console.error("[DangerZone] Load failed:", err);
            toast("error", t("org.loadFailed"));
        } finally {
            setLoading(false);
        }
    }, [activeOrgId, toast, t]);

    useEffect(() => {
        loadData();
    }, [loadData]);

    const handleRequestDeletion = async () => {
        if (!activeOrgId) return;
        if (!confirm(t("dangerZone.requestConfirm"))) return;
        setRequestingDeletion(true);
        try {
            await orgApi.requestDeletion(activeOrgId);
            toast("success", t("dangerZone.requestSuccess"));
            await loadData();
        } catch (err: unknown) {
            const msg = getApiError(err, t("dangerZone.requestFailed"));
            toast("error", msg);
        } finally {
            setRequestingDeletion(false);
        }
    };

    const handleCancelDeletion = async () => {
        if (!activeOrgId) return;
        if (!confirm(t("dangerZone.cancelConfirm"))) return;
        setCancellingDeletion(true);
        try {
            await orgApi.cancelDeletion(activeOrgId);
            toast("success", t("dangerZone.cancelSuccess"));
            await loadData();
        } catch (err: unknown) {
            const msg = getApiError(err, t("dangerZone.cancelFailed"));
            toast("error", msg);
        } finally {
            setCancellingDeletion(false);
        }
    };

    const handleConfirmDeletion = async () => {
        if (!activeOrgId) return;
        if (!confirm(t("dangerZone.confirmPrompt"))) return;
        setConfirmingDeletion(true);
        try {
            await orgApi.confirmDeletion(activeOrgId);
            toast("success", t("dangerZone.confirmSuccess"));
            await fetchOrgs();
            navigate("/create-org", { replace: true });
        } catch (err: unknown) {
            const msg = getApiError(err, t("dangerZone.confirmFailed"));
            toast("error", msg);
        } finally {
            setConfirmingDeletion(false);
        }
    };

    if (!activeOrgId) {
        return (
            <div className="danger-page danger-page--empty animate-fade-in">
                <p className="text-steel-400">{t("common.selectOrgFirst")}</p>
            </div>
        );
    }

    return (
        <div className="danger-page animate-fade-in">
            <div className="danger-page__header">
                <div>
                    <h1>{t("dangerZone.title")}</h1>
                    <p>{t("dangerZone.desc")}</p>
                </div>
                <span className="danger-page__rule" aria-hidden="true" />
            </div>

            {loading && (
                <div className="danger-page__loading flex items-center justify-center py-12">
                    <Spinner />
                </div>
            )}

            {!loading && activeOrgId === "ef9d44af-d9ad-4a24-8336-7f99d5737d33" && (
                <div className="danger-card danger-card--notice">
                    <div className="danger-card__header">
                        <span className="danger-card__icon danger-card__icon--quiet" aria-hidden="true">
                            <svg viewBox="0 0 24 24" fill="none">
                                <path d="M12 3.5 20 7v5.7c0 4.5-3.1 7.2-8 8.8-4.9-1.6-8-4.3-8-8.8V7l8-3.5Z" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" />
                                <path d="m8.7 12 2.1 2.1 4.5-4.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                            </svg>
                        </span>
                        <div>
                            <h2>{t("dangerZone.deleteOrg")} "{orgName}"</h2>
                            <p>{t("dangerZone.mainOrgNotice")}</p>
                        </div>
                    </div>
                </div>
            )}

            {!loading && (canRequestDeletion || canConfirmDeletion) && orgSlug !== "sundae" && (
                <div className="danger-card danger-card--destructive">
                    <div className="danger-card__header">
                        <span className="danger-card__icon" aria-hidden="true">
                            <svg viewBox="0 0 24 24" fill="none">
                                <path d="m10.4 4.2-7 12.2a1.4 1.4 0 0 0 1.2 2.1h14.8a1.4 1.4 0 0 0 1.2-2.1l-7-12.2a1.8 1.8 0 0 0-3.2 0Z" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" />
                                <path d="M12 9v4.2M12 16.4v.1" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
                            </svg>
                        </span>
                        <div>
                            <h2>
                                {t("dangerZone.deleteOrg")} {orgName && `"${orgName}"`}
                            </h2>
                            <p>{t("dangerZone.deleteNotice")}</p>
                        </div>
                    </div>
                    <div className="danger-card__body">
                    {orgStatus === "pending_deletion" ? (
                        <div className="danger-actions flex items-center gap-3">
                            {canConfirmDeletion && (
                                <button
                                    onClick={handleConfirmDeletion}
                                    disabled={confirmingDeletion}
                                    className="danger-button danger-button--confirm px-5 py-2.5 bg-red-600 text-white text-sm font-bold rounded-xl hover:bg-red-700 transition-colors cursor-pointer disabled:opacity-50"
                                >
                                    {confirmingDeletion ? <Spinner /> : t("dangerZone.confirmDeletion")}
                                </button>
                            )}
                            {(canRequestDeletion || canConfirmDeletion) && (
                                <button
                                    onClick={handleCancelDeletion}
                                    disabled={cancellingDeletion}
                                    className="danger-button danger-button--cancel px-5 py-2.5 bg-steel-100 text-steel-700 text-sm font-bold rounded-xl hover:bg-steel-200 transition-colors cursor-pointer disabled:opacity-50"
                                >
                                    {cancellingDeletion ? <Spinner /> : t("dangerZone.cancelDeletion")}
                                </button>
                            )}
                            {!canConfirmDeletion && !canRequestDeletion && (
                                <div className="danger-helper text-xs text-steel-500">
                                    {t("dangerZone.pendingInfo")}
                                </div>
                            )}
                        </div>
                    ) : (
                        canRequestDeletion ? (
                            <button
                                onClick={handleRequestDeletion}
                                disabled={requestingDeletion}
                                className="danger-button danger-button--request px-5 py-2.5 bg-red-100 text-red-700 text-sm font-bold rounded-xl hover:bg-red-200 transition-colors cursor-pointer disabled:opacity-50"
                            >
                                {requestingDeletion ? <Spinner /> : t("dangerZone.requestDeletion")}
                            </button>
                        ) : (
                            <div className="danger-helper text-xs text-steel-500">
                                {t("dangerZone.adminOnly")}
                            </div>
                        )
                    )}
                    </div>
                </div>
            )}

        </div>
    );
}
