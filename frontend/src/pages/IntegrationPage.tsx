/**
 * IntegrationPage — Channel Integration Management
 *
 * LINE section: loads real config from API, allows setting credentials,
 * shows Webhook URL to copy into LINE Developers Console, and toggles
 * is_line_enabled per org.
 *
 * Website section: UI-only toggle (web chat is always available via /chat).
 */

import { useState, useEffect, useCallback } from "react";
import { useOrgStore } from "../store/orgStore";
import { useToastStore } from "../store/toastStore";
import { orgApi, botsApi, documentsApi } from "../api/endpoints";
import { getApiError } from "../utils/apiError";
import Spinner from "../components/Spinner";
import { useT } from "../i18n";
import type { Bot } from "../types";
import "./IntegrationPage.css";

// ── Icons ───────────────────────────────────────────────────────

function LineIcon() {
    return (
        <div className="integration-channel-icon integration-channel-icon--line">
            L
        </div>
    );
}

function WebIcon() {
    return (
        <div className="integration-channel-icon integration-channel-icon--web">
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="w-5 h-5">
                <path fillRule="evenodd" d="M4.25 5.5a.75.75 0 0 0-.75.75v8.5c0 .414.336.75.75.75h8.5a.75.75 0 0 0 .75-.75v-4a.75.75 0 0 1 1.5 0v4A2.25 2.25 0 0 1 12.75 17h-8.5A2.25 2.25 0 0 1 2 14.75v-8.5A2.25 2.25 0 0 1 4.25 4h5a.75.75 0 0 1 0 1.5h-5Zm8.72-2.72a.75.75 0 0 1 1.06 0l3.44 3.44a.75.75 0 1 1-1.06 1.06L14 4.94v4.31a.75.75 0 0 1-1.5 0V4.94l-2.41 2.34a.75.75 0 1 1-1.06-1.06l3.44-3.44Z" clipRule="evenodd" />
            </svg>
        </div>
    );
}

// ── Toggle Switch ───────────────────────────────────────────────

function ToggleSwitch({ enabled, onChange, disabled, label }: { enabled: boolean; onChange: () => void; disabled?: boolean; label: string }) {
    return (
        <button
            onClick={onChange}
            disabled={disabled}
            type="button"
            aria-label={label}
            aria-pressed={enabled}
            className="integration-toggle"
        >
            <span />
        </button>
    );
}

// ── Component ───────────────────────────────────────────────────

export default function IntegrationPage() {
    const t = useT();
    const toast = useToastStore((s) => s.addToast);
    const activeOrgId = useOrgStore((s) => s.activeOrgId);

    // LINE config state
    const [lineEnabled, setLineEnabled] = useState(false);
    const [hasCredentials, setHasCredentials] = useState(false);
    const [webhookUrl, setWebhookUrl] = useState("");
    const [loadingConfig, setLoadingConfig] = useState(true);
    const [toggling, setToggling] = useState(false);

    // Credential form state
    const [showCredForm, setShowCredForm] = useState(false);
    const [channelSecret, setChannelSecret] = useState("");
    const [accessToken, setAccessToken] = useState("");
    const [savingCreds, setSavingCreds] = useState(false);

    // Website / Widget state
    const [allBots, setAllBots] = useState<Bot[]>([]);
    const [togglingBotId, setTogglingBotId] = useState<string | null>(null);
    const [embedTheme, setEmbedTheme] = useState("#ffd100");
    const [embedTitle, setEmbedTitle] = useState("Chat");
    const [embedCopied, setEmbedCopied] = useState(false);

    // Load LINE config on mount
    const loadLineConfig = useCallback(async () => {
        if (!activeOrgId) return;
        setLoadingConfig(true);
        try {
            const { data } = await orgApi.getLineConfig(activeOrgId);
            setLineEnabled(data.is_line_enabled);
            setHasCredentials(data.has_credentials);
            setWebhookUrl(data.webhook_url);
        } catch (err) {
            console.error("[Integration] Failed to load LINE config:", err);
        } finally {
            setLoadingConfig(false);
        }
    }, [activeOrgId]);

    useEffect(() => { loadLineConfig(); }, [loadLineConfig]);

    // Load all bots (for widget toggle list) — exclude bots with no documents
    const loadBots = useCallback(async () => {
        if (!activeOrgId) return;
        try {
            const [botsRes, docsRes] = await Promise.all([
                botsApi.list(activeOrgId),
                documentsApi.list(activeOrgId),
            ]);
            const botsWithDocs = new Set<string>();
            for (const doc of docsRes.data) {
                for (const bid of (doc as { bot_ids?: string[] }).bot_ids || []) {
                    botsWithDocs.add(bid);
                }
            }
            setAllBots(botsRes.data.filter((b: Bot) => b.visibility === "all" && botsWithDocs.has(b.id)));
        } catch { /* ignore */ }
    }, [activeOrgId]);

    useEffect(() => { loadBots(); }, [loadBots]);

    const handleToggleLine = async () => {
        if (!activeOrgId) return;
        setToggling(true);
        try {
            const { data } = await orgApi.updateLineConfig(activeOrgId, {
                is_line_enabled: !lineEnabled,
            });
            setLineEnabled(data.is_line_enabled);
            toast("success", data.is_line_enabled ? t("integration.lineEnabled") : t("integration.lineDisabled"));
        } catch (err: unknown) {
            const msg = getApiError(err, t("integration.toggleFailed"));
            toast("error", msg);
        } finally {
            setToggling(false);
        }
    };

    const handleSaveCredentials = async () => {
        if (!activeOrgId || !channelSecret.trim() || !accessToken.trim()) return;
        setSavingCreds(true);
        try {
            const { data } = await orgApi.updateLineConfig(activeOrgId, {
                line_channel_secret: channelSecret.trim(),
                line_access_token: accessToken.trim(),
            });
            setHasCredentials(data.has_credentials);
            setChannelSecret("");
            setAccessToken("");
            setShowCredForm(false);
            toast("success", t("integration.credsSaved"));
        } catch (err: unknown) {
            const msg = getApiError(err, t("integration.credsFailed"));
            toast("error", msg);
        } finally {
            setSavingCreds(false);
        }
    };

    const handleCopyWebhook = () => {
        navigator.clipboard.writeText(webhookUrl);
        toast("success", t("integration.webhookCopied"));
    };

    const serverUrl = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8001").replace(/\/$/, "");
    const embedCode = activeOrgId
        ? `<script src="${serverUrl}/static/widget.js"\n        data-org-id="${activeOrgId}"\n        data-server="${serverUrl}"\n        data-theme="${embedTheme}"\n        data-title="${embedTitle || "Chat"}">\n</script>`
        : "";

    const handleCopyEmbed = () => {
        if (!embedCode) return;
        navigator.clipboard.writeText(embedCode).then(() => {
            setEmbedCopied(true);
            setTimeout(() => setEmbedCopied(false), 2000);
        });
    };

    const handleToggleWebEnabled = async (bot: Bot) => {
        if (!activeOrgId || togglingBotId) return;
        setTogglingBotId(bot.id);
        try {
            await botsApi.update(bot.id, activeOrgId, { is_web_enabled: !bot.is_web_enabled });
            await loadBots();
            toast("success", bot.is_web_enabled ? t("integration.botWidgetOff") : t("integration.botWidgetOn"));
        } catch (err: unknown) {
            const msg = getApiError(err, t("integration.toggleFailed"));
            toast("error", msg);
        } finally {
            setTogglingBotId(null);
        }
    };

    return (
        <main className="integration-page">
            <header className="integration-page__header">
                <div>
                    <h1>{t("integration.title")}</h1>
                    <p>{t("integration.desc")}</p>
                </div>
                <div className="integration-page__signal" aria-live="polite">
                    <span aria-hidden="true" />
                    {loadingConfig ? t("common.loading") : hasCredentials && lineEnabled ? t("integration.statusConnected") : t("integration.statusNotConfigured")}
                </div>
            </header>

            <div className="integration-grid">

                {/* ── LINE Card ────────────────────────────────── */}
                <section className="integration-panel integration-panel--line">
                    <div className="integration-panel__head">
                        <div className="integration-panel__identity">
                            <LineIcon />
                            <div>
                                <div className="integration-panel__title-row">
                                    <h2>LINE Messaging API</h2>
                                    {!loadingConfig && (
                                        <span className="integration-status" data-state={hasCredentials && lineEnabled ? "connected" : hasCredentials ? "disabled" : "missing"}>
                                            {hasCredentials && lineEnabled ? t("integration.statusConnected") : hasCredentials ? t("integration.statusDisabled") : t("integration.statusNotConfigured")}
                                        </span>
                                    )}
                                </div>
                                <p>{t("integration.lineDesc")}</p>
                            </div>
                        </div>
                        {loadingConfig ? (
                            <Spinner />
                        ) : (
                            <ToggleSwitch enabled={lineEnabled} onChange={handleToggleLine} disabled={toggling || !hasCredentials} label="LINE Messaging API" />
                        )}
                    </div>

                    {!loadingConfig && (
                        <div className="integration-panel__body">

                            {/* Webhook URL */}
                            <div className="integration-field">
                                <label>{t("integration.webhookUrl")}</label>
                                <div className="integration-copy-row">
                                    <code>
                                        {webhookUrl}
                                    </code>
                                    <button
                                        onClick={handleCopyWebhook}
                                        className="integration-button integration-button--secondary"
                                    >
                                        {t("common.copy")}
                                    </button>
                                </div>
                                <p>{t("integration.webhookHint")}</p>
                            </div>

                            {/* Credentials */}
                            <div className="integration-credential-row">
                                <div>
                                    <span data-ready={hasCredentials} aria-hidden="true" />
                                    <p>
                                        {hasCredentials ? t("integration.credsConfigured") : t("integration.credsNotConfigured")}
                                    </p>
                                </div>
                                <button
                                    onClick={() => setShowCredForm((v) => !v)}
                                    className="integration-text-button"
                                >
                                    {showCredForm ? t("common.cancel") : hasCredentials ? t("integration.updateCreds") : t("integration.setCreds")}
                                </button>
                            </div>

                            {/* Credential Form */}
                            {showCredForm && (
                                <div className="integration-credentials-form">
                                    <div className="integration-field">
                                        <label>{t("integration.channelSecret")}</label>
                                        <input
                                            type="password"
                                            value={channelSecret}
                                            onChange={(e) => setChannelSecret(e.target.value)}
                                            placeholder="Channel Secret"
                                            disabled={savingCreds}
                                            className="integration-input"
                                        />
                                    </div>
                                    <div className="integration-field">
                                        <label>{t("integration.accessToken")}</label>
                                        <input
                                            type="password"
                                            value={accessToken}
                                            onChange={(e) => setAccessToken(e.target.value)}
                                            placeholder="Channel Access Token"
                                            disabled={savingCreds}
                                            className="integration-input"
                                        />
                                    </div>
                                    <button
                                        onClick={handleSaveCredentials}
                                        disabled={savingCreds || !channelSecret.trim() || !accessToken.trim()}
                                        className="integration-button integration-button--primary"
                                    >
                                        {savingCreds ? <><Spinner /> {t("common.saving")}</> : t("common.save")}
                                    </button>
                                </div>
                            )}
                        </div>
                    )}
                </section>

                {/* ── Website / Widget Card ────────────────────── */}
                <section className="integration-panel integration-panel--website">
                    <div className="integration-panel__head">
                        <div className="integration-panel__identity">
                            <WebIcon />
                            <div>
                                <div className="integration-panel__title-row">
                                    <h2>Website</h2>
                                {allBots.some((b) => b.is_web_enabled) && (
                                    <span className="integration-status" data-state="connected">
                                        {t("integration.statusConnected")}
                                    </span>
                                )}
                                </div>
                                <p>{t("integration.webDesc")}</p>
                            </div>
                        </div>
                    </div>

                    <div className="integration-panel__body">
                        {/* Bot list with toggles */}
                        <div className="integration-field">
                            <label>{t("integration.widgetBotList")}</label>
                            <p>{t("integration.widgetVisibilityHint")}</p>
                            {allBots.length === 0 ? (
                                <p className="integration-empty">{t("integration.noBotForWidget")}</p>
                            ) : (
                                <div className="integration-bot-list">
                                    {allBots.map((bot) => (
                                        <div key={bot.id} className="integration-bot-row">
                                            <div>
                                                <span>{bot.name}</span>
                                                {!bot.is_active && (
                                                    <span>{t("integration.botInactive")}</span>
                                                )}
                                            </div>
                                            <ToggleSwitch
                                                enabled={bot.is_web_enabled}
                                                onChange={() => handleToggleWebEnabled(bot)}
                                                disabled={togglingBotId === bot.id || !bot.is_active}
                                                label={bot.name}
                                            />
                                        </div>
                                    ))}
                                </div>
                            )}
                        </div>

                        {/* Customization */}
                        <div className="integration-widget-controls">
                            <div className="integration-field">
                                <label>{t("integration.widgetTitle")}</label>
                                <input
                                    type="text"
                                    value={embedTitle}
                                    onChange={(e) => setEmbedTitle(e.target.value)}
                                    className="integration-input"
                                />
                            </div>
                            <div className="integration-field">
                                <label>{t("integration.widgetTheme")}</label>
                                <div className="integration-color-control">
                                    <input
                                        type="color"
                                        value={embedTheme}
                                        onChange={(e) => setEmbedTheme(e.target.value)}
                                        className="integration-color-input"
                                    />
                                    <span>{embedTheme}</span>
                                </div>
                            </div>
                        </div>

                        {/* Embed code */}
                        <div className="integration-field">
                            <label>
                                {t("integration.embedLabel")} <code>&lt;body&gt;</code>
                            </label>
                            <div className="integration-code-block">
                                <pre>
{embedCode}
                                </pre>
                                <button
                                    onClick={handleCopyEmbed}
                                    className="integration-button integration-button--code"
                                    data-copied={embedCopied}
                                >
                                    {embedCopied ? "✓ Copied!" : t("common.copy")}
                                </button>
                            </div>
                        </div>
                    </div>
                </section>

            </div>
        </main>
    );
}
