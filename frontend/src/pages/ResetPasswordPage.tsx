/**
 * ResetPasswordPage — Set new password after clicking email reset link
 *
 * Flow:
 * 1. Supabase redirects here with recovery token in URL hash
 * 2. detectSessionInUrl (supabaseClient) processes the hash → establishes session
 * 3. onAuthStateChange fires PASSWORD_RECOVERY → we know session is ready
 * 4. User enters new password → supabase.auth.updateUser({ password })
 *
 * If the link is expired/invalid, Supabase puts error info in the URL hash.
 * We detect this and show a friendly message.
 */

import { useState, useEffect, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { supabase } from "../api/supabaseClient";
import Spinner from "../components/Spinner";
import { useT } from "../i18n";

type PageState = "loading" | "ready" | "expired" | "success";

export default function ResetPasswordPage() {
    const t = useT();
    const [password, setPassword] = useState("");
    const [confirmPassword, setConfirmPassword] = useState("");
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");
    const [pageState, setPageState] = useState<PageState>("loading");

    useEffect(() => {
        const hash = window.location.hash.substring(1);
        const params = new URLSearchParams(hash);
        const errorCode = params.get("error_code");
        const errorDesc = params.get("error_description");

        // ── Case 1: URL hash has explicit error from Supabase ──
        if (errorCode || params.get("error")) {
            // But still check if there's somehow a valid session (edge case)
            supabase.auth.getSession().then(({ data }) => {
                if (data.session) {
                    setPageState("ready");
                } else {
                    const msg = errorCode === "otp_expired" || errorDesc?.includes("expired")
                        ? t("resetPassword.linkExpired")
                        : t("resetPassword.linkInvalid");
                    setError(msg);
                    setPageState("expired");
                }
            });
            return;
        }

        // ── Case 2: No error in URL — wait for recovery session ──
        // detectSessionInUrl processes the hash asynchronously. The
        // PASSWORD_RECOVERY event may have already fired (before this component
        // mounts), so we also accept INITIAL_SESSION and SIGNED_IN with a session.
        let resolved = false;

        const markReady = () => {
            if (resolved) return;
            resolved = true;
            setPageState("ready");
        };

        const { data: { subscription } } = supabase.auth.onAuthStateChange((event, session) => {
            if (resolved) return;
            // Accept any event that provides a valid session — PASSWORD_RECOVERY
            // may have already fired before this listener was set up, in which case
            // we receive INITIAL_SESSION or SIGNED_IN instead.
            if (session && (event === "PASSWORD_RECOVERY" || event === "INITIAL_SESSION" || event === "SIGNED_IN")) {
                markReady();
            }
        });

        // Check existing session (in case events already fired before listener).
        // Retry after 1.5s if first check fails — detectSessionInUrl may still
        // be processing the hash asynchronously.
        const checkSession = (attempt: number) => {
            supabase.auth.getSession().then(({ data }) => {
                if (resolved) return;
                if (data.session) {
                    markReady();
                } else if (attempt < 3) {
                    setTimeout(() => checkSession(attempt + 1), 1500);
                }
            });
        };
        checkSession(1);

        // Timeout: if no session after 10 seconds, assume expired
        const timeout = setTimeout(() => {
            if (resolved) return;
            resolved = true;
            setError(t("resetPassword.sessionExpired"));
            setPageState("expired");
        }, 10000);

        return () => {
            subscription.unsubscribe();
            clearTimeout(timeout);
        };
    }, [t]);

    const handleSubmit = async (e: FormEvent) => {
        e.preventDefault();
        if (!password.trim() || !confirmPassword.trim()) return;

        if (password !== confirmPassword) {
            setError(t("resetPassword.mismatch"));
            return;
        }
        if (password.length < 8) {
            setError(t("resetPassword.tooShort"));
            return;
        }

        setLoading(true);
        setError("");

        // Timeout guard — 30s for slow Supabase free-tier
        const timeout = new Promise<{ error: { message: string } }>((resolve) =>
            setTimeout(() => resolve({ error: { message: "session_timeout" } }), 30000),
        );

        const result = await Promise.race([
            supabase.auth.updateUser({ password }),
            timeout,
        ]);

        const err = result.error;
        if (err) {
            const msg = err.message;
            if (msg === "session_timeout" || msg.includes("session")) {
                setError(t("resetPassword.sessionExpired"));
                setPageState("expired");
            } else if (msg.includes("same password")) {
                setError(t("resetPassword.samePassword"));
            } else {
                console.error("[ResetPassword] updateUser error:", msg);
                setError(t("resetPassword.updateFailed"));
            }
            setLoading(false);
            return;
        }

        // Password changed — show success state, then sign out in background
        setPageState("success");
        setLoading(false);
        supabase.auth.signOut().catch(() => {});
    };

    return (
        <div className="animate-fade-in">
            {/* Brand Header */}
            <div className="flex items-center gap-3 mb-6">
                <div className="w-10 h-10 rounded-xl bg-brand-400 flex items-center justify-center text-steel-900 text-sm font-bold shadow-sm">
                    S
                </div>
                <div>
                    <h2 className="text-lg font-bold text-steel-900">{t("resetPassword.title")}</h2>
                    <p className="text-xs text-steel-400">SUNDAE Admin Dashboard</p>
                </div>
            </div>

            {pageState === "loading" ? (
                /* ── Loading State — waiting for recovery session ── */
                <div className="flex items-center justify-center gap-2 py-12 text-steel-400">
                    <Spinner /> <span className="text-sm">{t("resetPassword.verifying")}</span>
                </div>
            ) : pageState === "success" ? (
                /* ── Success State ─────────────────────────────── */
                <div className="space-y-4">
                    <div className="p-4 bg-emerald-50 border border-emerald-200 rounded-xl">
                        <p className="text-sm text-emerald-700 font-medium mb-1">
                            {t("resetPassword.success")}
                        </p>
                        <p className="text-xs text-emerald-600">
                            {t("resetPassword.successDesc")}
                        </p>
                    </div>
                    <Link
                        to="/login"
                        className="block w-full text-center bg-brand-400 text-steel-900 py-3 rounded-xl font-bold text-sm hover:bg-brand-500 transition-colors shadow-md shadow-brand-200"
                    >
                        {t("resetPassword.goToLogin")}
                    </Link>
                </div>
            ) : pageState === "expired" ? (
                /* ── Expired/Invalid Link State ────────────────── */
                <div className="space-y-4">
                    <div className="p-4 bg-red-50 border border-red-200 rounded-xl">
                        <p className="text-sm text-red-700 font-medium mb-1">
                            {error || t("resetPassword.expired")}
                        </p>
                        <p className="text-xs text-red-600">
                            {t("resetPassword.expiredNote")}
                        </p>
                    </div>
                    <Link
                        to="/forgot-password"
                        className="block w-full text-center bg-brand-400 text-steel-900 py-3 rounded-xl font-bold text-sm hover:bg-brand-500 transition-colors shadow-md shadow-brand-200"
                    >
                        {t("resetPassword.requestNew")}
                    </Link>
                    <Link
                        to="/login"
                        className="block text-center text-sm text-steel-400 hover:text-brand-500 transition-colors"
                    >
                        {t("forgotPassword.backToLogin")}
                    </Link>
                </div>
            ) : (
                /* ── Form State ─────────────────────────────────── */
                <>
                    <p className="text-sm text-steel-500 mb-5">
                        {t("resetPassword.desc")}
                    </p>

                    {error && (
                        <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-xl flex items-start gap-2">
                            <span className="text-red-500 text-sm mt-0.5">!</span>
                            <p className="text-sm text-red-700 flex-1">{error}</p>
                            <button onClick={() => setError("")} className="text-red-400 hover:text-red-600 text-sm cursor-pointer">x</button>
                        </div>
                    )}

                    <form onSubmit={handleSubmit} className="space-y-4">
                        <div>
                            <label htmlFor="new-password" className="block text-xs font-medium text-steel-600 mb-1.5">
                                {t("resetPassword.newPassword")}
                            </label>
                            <input
                                id="new-password"
                                type="password"
                                value={password}
                                onChange={(e) => setPassword(e.target.value)}
                                placeholder={t("resetPassword.min6")}
                                required
                                minLength={6}
                                autoComplete="new-password"
                                autoFocus
                                disabled={loading}
                                className="w-full px-4 py-2.5 bg-steel-50 border border-steel-200 rounded-xl text-sm focus:ring-2 focus:ring-brand-200 focus:border-brand-400 outline-none transition-all disabled:opacity-50"
                            />
                        </div>
                        <div>
                            <label htmlFor="confirm-password" className="block text-xs font-medium text-steel-600 mb-1.5">
                                {t("resetPassword.confirmPassword")}
                            </label>
                            <input
                                id="confirm-password"
                                type="password"
                                value={confirmPassword}
                                onChange={(e) => setConfirmPassword(e.target.value)}
                                placeholder={t("resetPassword.confirmPlaceholder")}
                                required
                                minLength={6}
                                autoComplete="new-password"
                                disabled={loading}
                                className="w-full px-4 py-2.5 bg-steel-50 border border-steel-200 rounded-xl text-sm focus:ring-2 focus:ring-brand-200 focus:border-brand-400 outline-none transition-all disabled:opacity-50"
                            />
                        </div>
                        <button
                            type="submit"
                            disabled={loading || !password.trim() || !confirmPassword.trim()}
                            className="w-full bg-brand-400 text-steel-900 py-3 rounded-xl font-bold text-sm hover:bg-brand-500 transition-colors cursor-pointer shadow-md shadow-brand-200 disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
                        >
                            {loading ? (
                                <><Spinner /> {t("resetPassword.changing")}</>
                            ) : (
                                t("resetPassword.submit")
                            )}
                        </button>
                    </form>
                </>
            )}

            <p className="text-[10px] text-steel-400 text-center mt-6">
                &copy; 2026 SUNDAE &middot; Powered by Supabase Auth
            </p>
        </div>
    );
}
