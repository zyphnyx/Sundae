/**
 * SUNDAE Frontend — App.tsx (Role-Based Routing + Auth Lifecycle)
 *
 * AuthProvider wraps the app and listens to Supabase onAuthStateChange.
 * On mount, restores the session from localStorage if present.
 */

import { useEffect } from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { supabase } from "./api/supabaseClient";
import { useAuthStore } from "./store/authStore";
import { useOrgStore } from "./store/orgStore";
import { useT } from "./i18n";

// Layouts
import DashboardLayout from "./layouts/DashboardLayout";
import AuthLayout from "./layouts/AuthLayout";

// Route Guard
import ProtectedRoute from "./components/ProtectedRoute";

// Global UI
import ToastContainer from "./components/ToastContainer";
import ErrorBoundary from "./components/ErrorBoundary";

// Pages
import LoginPage from "./pages/LoginPage";
import DashboardPage from "./pages/DashboardPageRedesign";
import KnowledgeBasePage from "./pages/KnowledgeBasePage";
import BotsPage from "./pages/BotsPage";
import InboxPage from "./pages/InboxPage";
import ApprovalsPage from "./pages/ApprovalsPage";
import WebChatPage from "./pages/WebChatPage";
import IntegrationPage from "./pages/IntegrationPage";
import ForgotPasswordPage from "./pages/ForgotPasswordPage";
import ResetPasswordPage from "./pages/ResetPasswordPage";
import CreateOrgPage from "./pages/CreateOrgPage";
import OrganizationPage from "./pages/OrganizationPage";
import ProfilePage from "./pages/ProfilePage";
import DangerZonePage from "./pages/DangerZonePage";

// ── Auth Lifecycle Provider ─────────────────────────────────────

function AuthProvider({ children }: { children: React.ReactNode }) {
    const setSession = useAuthStore((s) => s.setSession);
    const fetchProfile = useAuthStore((s) => s.fetchProfile);
    const setLoading = useAuthStore((s) => s.setLoading);
    const signOut = useAuthStore((s) => s.signOut);

    // Handle session-expired event from axios interceptor.
    // Calls signOut() which clears auth state → ProtectedRoute redirects to /login naturally.
    useEffect(() => {
        const handler = () => signOut();
        window.addEventListener("session-expired", handler);
        return () => window.removeEventListener("session-expired", handler);
    }, [signOut]);

    useEffect(() => {
        // Safety timeout — never block longer than 5 seconds (accounts for slow networks)
        const timeout = setTimeout(() => {
            console.warn("[Auth] Session check timed out — proceeding without auth");
            setLoading(false);
        }, 5000);

        // Use onAuthStateChange exclusively (Supabase v2 recommended pattern).
        // INITIAL_SESSION fires immediately on registration with the stored session,
        // avoiding the race condition between getSession() and onAuthStateChange.
        let initialized = false;
        let sawPasswordRecovery = false;
        const isResetPage = window.location.pathname === "/reset-password";

        const { data: { subscription } } = supabase.auth.onAuthStateChange(
            async (_event, session) => {
                // On /reset-password, skip ALL session-setting events so
                // ResetPasswordPage can handle the recovery flow independently.
                // Without this, SIGNED_IN/INITIAL_SESSION after PASSWORD_RECOVERY
                // sets isAuthenticated=true and interferes with the reset form.
                if (_event === "PASSWORD_RECOVERY") {
                    sawPasswordRecovery = true;
                    if (!initialized) {
                        initialized = true;
                        clearTimeout(timeout);
                        setLoading(false);
                    }
                    return;
                }

                // On reset page, also skip the SIGNED_IN/INITIAL_SESSION that
                // fires right after PASSWORD_RECOVERY (same recovery flow).
                if (isResetPage && sawPasswordRecovery) {
                    if (!initialized) {
                        initialized = true;
                        clearTimeout(timeout);
                        setLoading(false);
                    }
                    return;
                }

                setSession(session);
                if (session?.user) {
                    await fetchProfile(session.user.id);
                }
                // Finalize loading only once (after initial session is known)
                if (!initialized) {
                    initialized = true;
                    clearTimeout(timeout);
                    setLoading(false);
                }
            }
        );

        return () => {
            clearTimeout(timeout);
            subscription.unsubscribe();
        };
    }, []); // eslint-disable-line react-hooks/exhaustive-deps

    return <>{children}</>;
}

// ── Loading Screen ──────────────────────────────────────────────

function LoadingScreen() {
    const t = useT();
    return (
        <div className="min-h-screen bg-steel-50 flex flex-col items-center justify-center gap-4">
            <div className="w-12 h-12 rounded-2xl bg-brand-400 flex items-center justify-center text-steel-900 text-lg font-bold shadow-md animate-pulse">
                S
            </div>
            <p className="text-sm text-steel-400">{t("common.checkingSession")}</p>
        </div>
    );
}

// ── Role-based Home Redirect ─────────────────────────────────────

function HomeRedirect() {
    const t = useT();
    const role = useAuthStore((s) => s.user?.role);
    const orgRole = useOrgStore((s) => s.activeOrgRole);
    const hasFetched = useOrgStore((s) => s.hasFetched);

    // Wait for org data before deciding (prevent premature redirect)
    if (role === "user" && !hasFetched) {
        return (
            <div className="min-h-[60vh] flex items-center justify-center text-sm text-steel-400">
                {t("common.loadingOrg")}
            </div>
        );
    }

    // Org Admins see dashboard (stats overview); regular members go to chatbot
    if (role === "user" && orgRole !== "admin") {
        return <Navigate to="/chat" replace />;
    }
    return <DashboardPage />;
}

// ── B2B Privacy Guard ───────────────────────────────────────────
// Redirects admin/support to /danger-zone when viewing an external org
// (prevents direct URL access to KB, Bots, Inbox, etc.)

function ExternalOrgGuard({ children }: { children: React.ReactElement }) {
    const user = useAuthStore((s) => s.user);
    const activeOrgId = useOrgStore((s) => s.activeOrgId);
    const orgs = useOrgStore((s) => s.orgs);
    const role = user?.role;

    // Determine the user's "home" org:
    //   1. user.organization_id (legacy single-org field) if set
    //   2. First org in the list where user holds "admin" role (invitation-joined staff)
    //   3. null → treat all orgs as home (fail open — don't block)
    const homeOrgId =
        user?.organization_id ||
        orgs.find((o) => o.org_role === "admin")?.id ||
        null;

    const isExternal = !!homeOrgId && !!activeOrgId && activeOrgId !== homeOrgId;

    if ((role === "admin" || role === "support") && isExternal) {
        return <Navigate to="/danger-zone" replace />;
    }
    return children;
}

// ── App ─────────────────────────────────────────────────────────

export default function App() {
    const isLoading = useAuthStore((s) => s.isLoading);

    // BrowserRouter is ALWAYS mounted so React Router context is never lost.
    // Only the Routes (and LoadingScreen) are conditionally rendered.
    return (
        <ErrorBoundary>
            <BrowserRouter>
                <AuthProvider>
                    {isLoading ? (
                        <LoadingScreen />
                    ) : (
                        <Routes>
                            {/* ── Public Routes ──────────────────────────── */}
                            <Route element={<AuthLayout />}>
                                <Route path="/login" element={<LoginPage />} />
                                <Route path="/forgot-password" element={<ForgotPasswordPage />} />
                                <Route path="/reset-password" element={<ResetPasswordPage />} />
                            </Route>

                            {/* ── Protected Routes (all roles) ───────────── */}
                            <Route element={<ProtectedRoute />}>
                                <Route element={<DashboardLayout />}>
                                    <Route path="/" element={<ExternalOrgGuard><HomeRedirect /></ExternalOrgGuard>} />

                                    {/* Web Chat — all roles */}
                                    <Route path="/chat" element={<ExternalOrgGuard><WebChatPage /></ExternalOrgGuard>} />

                                    {/* Create org — for approved users with no orgs */}
                                    <Route path="/create-org" element={<CreateOrgPage />} />

                                    {/* Profile — all roles */}
                                    <Route path="/profile" element={<ExternalOrgGuard><ProfilePage /></ExternalOrgGuard>} />

                                    {/* Admin + User — content management pages */}
                                    <Route element={<ProtectedRoute allowedRoles={["user", "admin"]} />}>
                                        <Route path="/knowledge-base" element={<ExternalOrgGuard><KnowledgeBasePage /></ExternalOrgGuard>} />
                                        <Route path="/bots" element={<ExternalOrgGuard><BotsPage /></ExternalOrgGuard>} />
                                        <Route path="/inbox" element={<ExternalOrgGuard><InboxPage /></ExternalOrgGuard>} />
                                        <Route path="/integration" element={<ExternalOrgGuard><IntegrationPage /></ExternalOrgGuard>} />
                                    </Route>

                                    {/* Organization settings — all roles */}
                                    <Route element={<ProtectedRoute allowedRoles={["user", "support", "admin"]} />}>
                                        <Route path="/organization" element={<OrganizationPage />} />
                                        <Route path="/danger-zone" element={<DangerZonePage />} />
                                    </Route>

                                    {/* Support + Admin only */}
                                    <Route element={<ProtectedRoute allowedRoles={["support", "admin"]} />}>
                                        <Route path="/approvals" element={<ExternalOrgGuard><ApprovalsPage /></ExternalOrgGuard>} />
                                    </Route>
                                </Route>
                            </Route>

                            {/* Catch-all: redirect unknown URLs to home */}
                            <Route path="*" element={<Navigate to="/" replace />} />
                        </Routes>
                    )}
                    <ToastContainer />
                </AuthProvider>
            </BrowserRouter>
        </ErrorBoundary>
    );
}
