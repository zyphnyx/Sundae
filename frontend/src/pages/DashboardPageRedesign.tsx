/**
 * DashboardPageRedesign — additive dashboard redesign.
 *
 * The original DashboardPage.tsx remains untouched so the redesign can be
 * rolled back without disturbing the existing API or route implementation.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import {
    Area,
    AreaChart,
    ResponsiveContainer,
    Tooltip,
    XAxis,
    YAxis,
} from "recharts";
import { documentsApi, botsApi, inboxApi, orgApi } from "../api/endpoints";
import apiClient from "../api/axios";
import { useT, useLocaleStore } from "../i18n";
import { useAuthStore } from "../store/authStore";
import { useOrgStore } from "../store/orgStore";
import "./DashboardPage.css";
import DashboardBusinessOverview from "./DashboardBusinessOverview";
import type { DashboardSummary, LineState } from "./DashboardBusinessOverview";

interface HealthServices {
    backend: boolean;
    ollama: boolean;
    supabase: boolean;
}

interface MetricsSnapshot {
    cpu_percent: number;
    ram_percent: number;
    ram_used_gb: number;
    ram_total_gb: number;
    disk_percent: number;
    disk_used_gb: number;
    disk_total_gb: number;
    gpu: {
        id: number;
        name: string;
        load_percent: number;
        memory_used_mb: number;
        memory_total_mb: number;
        temperature: number;
    }[];
    net_sent_mb: number;
    net_recv_mb: number;
}

interface MetricsPoint {
    time: string;
    cpu: number;
    ram: number;
    disk: number;
    gpu: number;
    net_in: number;
    net_out: number;
}

type RefreshState = "idle" | "loading" | "success" | "error";
type ResourceKey = "cpu" | "ram" | "disk" | "gpu" | "network";
type Tone = "neutral" | "healthy" | "warning" | "danger";

const MAX_POINTS = 20;

/**
 * Slug of the platform's primary organization (see backend/sql/seed_accounts.sql).
 * The server resource overview is only rendered for platform staff viewing this
 * org — tenant organizations have no need to see host-level stats.
 */
const MAIN_ORG_SLUG = "sundae";

const DASHBOARD_COPY = {
    th: {
        pageDescription: "ตรวจสอบสุขภาพระบบ งานที่ต้องดูแล และทรัพยากรแบบเรียลไทม์",
        live: "ข้อมูลสด",
        refresh: "รีเฟรช",
        refreshing: "กำลังรีเฟรช",
        refreshed: "อัปเดตแล้ว",
        refreshFailed: "อัปเดตไม่สำเร็จ",
        servicesReady: "บริการพร้อมใช้งาน",
        servicesChecking: "กำลังตรวจสอบบริการ",
        allOperational: "ระบบพร้อมให้บริการ",
        needsAttention: "มีรายการที่ต้องตรวจสอบ",
        healthyDescription: "ทุกบริการตอบสนองตามปกติ คุณสามารถทำงานต่อได้",
        lineIssueTitle: "LINE Webhook ต้องตั้งค่า",
        lineIssueDescription: "เปิดการเชื่อมต่อและตรวจสอบ credentials ก่อนรับข้อความจาก LINE",
        serviceIssueDescription: "บริการนี้ไม่ตอบสนองในรอบตรวจล่าสุด ลองรีเฟรชเพื่อตรวจสอบอีกครั้ง",
        checkingDescription: "ระบบกำลังรวบรวมสถานะจากบริการที่เชื่อมต่อ",
        openIntegration: "เปิดการเชื่อมต่อ",
        checkAgain: "ตรวจสอบอีกครั้ง",
        operational: "พร้อมใช้งาน",
        unavailable: "ไม่พร้อมใช้งาน",
        checking: "กำลังตรวจสอบ",
        metricContextDocs: "พร้อมใช้ในคลังความรู้",
        metricContextBots: "เปิดใช้งานอยู่",
        metricContextChats: "เริ่มตั้งแต่เที่ยงคืน",
        metricContextWaiting: "รอเจ้าหน้าที่รับช่วง",
        serverOverview: "ภาพรวมทรัพยากร",
        serverDescription: "ข้อมูลจากเซิร์ฟเวอร์ อัปเดตอัตโนมัติทุก 3 วินาที",
        lastSixtySeconds: "60 วินาทีล่าสุด",
        average: "เฉลี่ย",
        peak: "สูงสุด",
        current: "ปัจจุบัน",
        download: "ดาวน์โหลด",
        upload: "อัปโหลด",
        metricsUnavailable: "ไม่สามารถโหลดข้อมูลทรัพยากรได้",
        metricsUnavailableDescription: "ตรวจสอบ backend แล้วลองโหลดข้อมูลอีกครั้ง",
        retry: "ลองอีกครั้ง",
        stale: "แสดงข้อมูลล่าสุดที่มี",
        quickActions: "ทางลัด",
        quickActionsDescription: "ไปยังงานที่ใช้บ่อยโดยไม่ต้องไล่หาในเมนู",
        knowledgeAction: "จัดการเอกสารและสถานะการประมวลผล",
        botsAction: "แก้ไขบอทและช่องทางที่เปิดใช้งาน",
        inboxAction: "เปิดบทสนทนาและรับช่วงจากบอท",
        items: "รายการ",
        active: "ใช้งาน",
        waiting: "รอดูแล",
        pendingTitle: "บัญชีกำลังรอการอนุมัติ",
        pendingDescription: "เมื่อเจ้าหน้าที่อนุมัติแล้ว คุณจะเข้าถึงข้อมูลระบบและเครื่องมือทั้งหมดได้",
    },
    en: {
        pageDescription: "Monitor system health, work requiring attention, and live resources",
        live: "Live data",
        refresh: "Refresh",
        refreshing: "Refreshing",
        refreshed: "Updated",
        refreshFailed: "Update failed",
        servicesReady: "services ready",
        servicesChecking: "Checking services",
        allOperational: "System ready",
        needsAttention: "Attention required",
        healthyDescription: "Every service is responding normally. You can continue working.",
        lineIssueTitle: "LINE Webhook needs setup",
        lineIssueDescription: "Enable the integration and verify its credentials before receiving LINE messages.",
        serviceIssueDescription: "This service did not respond to the latest check. Refresh to verify it again.",
        checkingDescription: "Collecting status from connected services.",
        openIntegration: "Open integration",
        checkAgain: "Check again",
        operational: "Operational",
        unavailable: "Unavailable",
        checking: "Checking",
        metricContextDocs: "available to the knowledge base",
        metricContextBots: "currently enabled",
        metricContextChats: "started since midnight",
        metricContextWaiting: "waiting for an agent",
        serverOverview: "Resource overview",
        serverDescription: "Live server data, refreshed automatically every 3 seconds",
        lastSixtySeconds: "Last 60 seconds",
        average: "Average",
        peak: "Peak",
        current: "Current",
        download: "Download",
        upload: "Upload",
        metricsUnavailable: "Resource data is unavailable",
        metricsUnavailableDescription: "Check the backend service, then try loading the data again.",
        retry: "Try again",
        stale: "Showing the latest available data",
        quickActions: "Quick actions",
        quickActionsDescription: "Open frequent tasks without searching through navigation.",
        knowledgeAction: "Manage documents and processing status",
        botsAction: "Edit bots and enabled channels",
        inboxAction: "Open conversations and take over from a bot",
        items: "items",
        active: "active",
        waiting: "waiting",
        pendingTitle: "Account pending approval",
        pendingDescription: "Once approved, you will be able to access system data and all workspace tools.",
    },
} as const;

type DashboardCopy = (typeof DASHBOARD_COPY)[keyof typeof DASHBOARD_COPY];

interface IconProps {
    className?: string;
}

function IconFrame({ children, className }: { children: ReactNode; className?: string }) {
    return (
        <svg
            className={className}
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
        >
            {children}
        </svg>
    );
}

function RefreshIcon({ className }: IconProps) {
    return (
        <IconFrame className={className}>
            <path d="M20 6v5h-5" />
            <path d="M4 18v-5h5" />
            <path d="M6.1 9a7 7 0 0 1 11.6-2.6L20 11" />
            <path d="m4 13 2.3 4.6A7 7 0 0 0 17.9 15" />
        </IconFrame>
    );
}

function CheckIcon({ className }: IconProps) {
    return (
        <IconFrame className={className}>
            <path d="m5 12 4 4L19 6" />
        </IconFrame>
    );
}

function AlertIcon({ className }: IconProps) {
    return (
        <IconFrame className={className}>
            <path d="M10.3 3.7 2.4 17.5A2 2 0 0 0 4.1 20h15.8a2 2 0 0 0 1.7-2.5L13.7 3.7a2 2 0 0 0-3.4 0Z" />
            <path d="M12 9v4" />
            <path d="M12 17h.01" />
        </IconFrame>
    );
}

function DocumentIcon({ className }: IconProps) {
    return (
        <IconFrame className={className}>
            <path d="M6 2h8l4 4v16H6z" />
            <path d="M14 2v5h5" />
            <path d="M9 13h6M9 17h6" />
        </IconFrame>
    );
}

function BotIcon({ className }: IconProps) {
    return (
        <IconFrame className={className}>
            <rect x="4" y="7" width="16" height="12" rx="3" />
            <path d="M12 3v4M8 12h.01M16 12h.01M8 16h8" />
        </IconFrame>
    );
}

function InboxIcon({ className }: IconProps) {
    return (
        <IconFrame className={className}>
            <path d="M4 4h16v13H4z" />
            <path d="M4 14h4l2 3h4l2-3h4" />
        </IconFrame>
    );
}

function ArrowIcon({ className }: IconProps) {
    return (
        <IconFrame className={className}>
            <path d="M5 12h14M14 7l5 5-5 5" />
        </IconFrame>
    );
}

function LockIcon({ className }: IconProps) {
    return (
        <IconFrame className={className}>
            <rect x="5" y="10" width="14" height="11" rx="2" />
            <path d="M8 10V7a4 4 0 0 1 8 0v3" />
        </IconFrame>
    );
}

function SpinnerIcon({ className }: IconProps) {
    return (
        <IconFrame className={className}>
            <path d="M21 12a9 9 0 1 1-6.2-8.6" />
        </IconFrame>
    );
}

function usageTone(value: number): Tone {
    if (value >= 90) return "danger";
    if (value >= 75) return "warning";
    return "healthy";
}

function PendingApprovalState({ copy }: { copy: DashboardCopy }) {
    return (
        <section className="dashboard-pending" aria-labelledby="pending-title">
            <span className="dashboard-pending__icon">
                <LockIcon />
            </span>
            <h1 id="pending-title">{copy.pendingTitle}</h1>
            <p>{copy.pendingDescription}</p>
        </section>
    );
}

interface ResourceMetric {
    key: ResourceKey;
    label: string;
    value: string;
    detail: string;
    percent: number | null;
    tone: Tone;
    dataKey: keyof MetricsPoint;
    color: string;
}

function ServerMetrics({ copy, locale }: { copy: DashboardCopy; locale: "th" | "en" }) {
    const [history, setHistory] = useState<MetricsPoint[]>([]);
    const [latest, setLatest] = useState<MetricsSnapshot | null>(null);
    const [activeMetric, setActiveMetric] = useState<ResourceKey>("cpu");
    const [hasError, setHasError] = useState(false);
    const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
    const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
    const prevNetRef = useRef<{ sent: number; recv: number } | null>(null);

    const fetchMetrics = useCallback(async () => {
        try {
            const { data } = await apiClient.get<MetricsSnapshot>("/health/metrics");
            setLatest(data);
            setHasError(false);
            setLastUpdated(new Date());

            const now = new Date();
            const timeLabel = now.toLocaleTimeString(locale === "th" ? "th-TH" : "en-US", {
                minute: "2-digit",
                second: "2-digit",
            });

            let netIn = 0;
            let netOut = 0;
            if (prevNetRef.current) {
                const pollSeconds = 3;
                netIn = Math.max(0, (data.net_recv_mb - prevNetRef.current.recv) / pollSeconds);
                netOut = Math.max(0, (data.net_sent_mb - prevNetRef.current.sent) / pollSeconds);
            }
            prevNetRef.current = { sent: data.net_sent_mb, recv: data.net_recv_mb };

            const point: MetricsPoint = {
                time: timeLabel,
                cpu: data.cpu_percent,
                ram: data.ram_percent,
                disk: data.disk_percent,
                gpu: data.gpu.length > 0 ? data.gpu[0].load_percent : 0,
                net_in: Math.round(netIn * 100) / 100,
                net_out: Math.round(netOut * 100) / 100,
            };
            setHistory((previous) => [...previous.slice(-(MAX_POINTS - 1)), point]);
        } catch {
            setHasError(true);
        }
    }, [locale]);

    useEffect(() => {
        const initialFetch = setTimeout(() => void fetchMetrics(), 0);
        intervalRef.current = setInterval(() => void fetchMetrics(), 3000);
        return () => {
            clearTimeout(initialFetch);
            if (intervalRef.current) clearInterval(intervalRef.current);
        };
    }, [fetchMetrics]);

    const latestNetwork = history.at(-1) ?? null;

    const resources: ResourceMetric[] = latest
        ? [
            {
                key: "cpu",
                label: "CPU",
                value: `${latest.cpu_percent.toFixed(1)}%`,
                detail: copy.current,
                percent: latest.cpu_percent,
                tone: usageTone(latest.cpu_percent),
                dataKey: "cpu",
                color: "var(--color-chart-cpu)",
            },
            {
                key: "ram",
                label: "RAM",
                value: `${latest.ram_percent.toFixed(1)}%`,
                detail: `${latest.ram_used_gb} / ${latest.ram_total_gb} GB`,
                percent: latest.ram_percent,
                tone: usageTone(latest.ram_percent),
                dataKey: "ram",
                color: "var(--color-chart-ram)",
            },
            {
                key: "disk",
                label: "Disk",
                value: `${latest.disk_percent.toFixed(1)}%`,
                detail: `${latest.disk_used_gb} / ${latest.disk_total_gb} GB`,
                percent: latest.disk_percent,
                tone: usageTone(latest.disk_percent),
                dataKey: "disk",
                color: "var(--color-chart-disk)",
            },
        ]
        : [];

    if (latest && latest.gpu.length > 0) {
            const gpu = latest.gpu[0];
            resources.push({
                key: "gpu",
                label: "GPU",
                value: `${gpu.load_percent.toFixed(1)}%`,
                detail: `${gpu.temperature}°C · ${gpu.name}`,
                percent: gpu.load_percent,
                tone: usageTone(gpu.load_percent),
                dataKey: "gpu",
                color: "var(--color-chart-gpu)",
            });
    }

    if (latest) {
        resources.push({
            key: "network",
            label: "Network I/O",
            value: latestNetwork
                ? `↓ ${latestNetwork.net_in.toFixed(2)} · ↑ ${latestNetwork.net_out.toFixed(2)}`
                : "—",
            detail: "MB/s",
            percent: null,
            tone: "neutral",
            dataKey: "net_in",
            color: "var(--color-chart-network)",
        });
    }

    if (!latest) {
        if (hasError) {
            return (
                <section className="dashboard-panel dashboard-metrics-error" aria-live="polite">
                    <span className="dashboard-metrics-error__icon"><AlertIcon /></span>
                    <div>
                        <h2>{copy.metricsUnavailable}</h2>
                        <p>{copy.metricsUnavailableDescription}</p>
                    </div>
                    <button className="dashboard-button dashboard-button--secondary" onClick={() => void fetchMetrics()}>
                        <RefreshIcon />
                        <span>{copy.retry}</span>
                    </button>
                </section>
            );
        }

        return (
            <section className="dashboard-panel dashboard-resource-panel" aria-busy="true">
                <div className="dashboard-panel__header">
                    <div>
                        <h2>{copy.serverOverview}</h2>
                        <p>{copy.serverDescription}</p>
                    </div>
                </div>
                <div className="dashboard-resource-skeleton" aria-label="Loading server metrics">
                    <span />
                    <span />
                    <span />
                    <span />
                </div>
            </section>
        );
    }

    const effectiveActiveMetric = activeMetric === "gpu" && latest.gpu.length === 0
        ? "cpu"
        : activeMetric;
    const activeResource = resources.find((resource) => resource.key === effectiveActiveMetric) ?? resources[0];
    const activeValues = history.map((point) => Number(point[activeResource.dataKey]));
    const average = activeValues.length > 0
        ? activeValues.reduce((sum, value) => sum + value, 0) / activeValues.length
        : 0;
    const peak = activeValues.length > 0 ? Math.max(...activeValues) : 0;
    const isNetwork = activeResource.key === "network";
    const unit = isNetwork ? "MB/s" : "%";
    const updatedTime = lastUpdated?.toLocaleTimeString(locale === "th" ? "th-TH" : "en-US", {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
    });

    return (
        <section className="dashboard-panel dashboard-resource-panel" aria-labelledby="resources-title">
            <div className="dashboard-panel__header">
                <div>
                    <h2 id="resources-title">{copy.serverOverview}</h2>
                    <p>{copy.serverDescription}</p>
                </div>
                <span className="dashboard-live-note" data-state={hasError ? "stale" : "live"}>
                    <span aria-hidden="true" />
                    {hasError ? copy.stale : `${copy.live}${updatedTime ? ` · ${updatedTime}` : ""}`}
                </span>
            </div>

            <div className="dashboard-resource-selectors" aria-label={copy.serverOverview}>
                {resources.map((resource) => (
                    <button
                        key={resource.key}
                        className="dashboard-resource-selector"
                        data-tone={resource.tone}
                        data-state={activeResource.key === resource.key ? "selected" : "default"}
                        aria-pressed={activeResource.key === resource.key}
                        onClick={() => setActiveMetric(resource.key)}
                    >
                        <span className="dashboard-resource-selector__topline">
                            <span>{resource.label}</span>
                            <strong>{resource.value}</strong>
                        </span>
                        <span className="dashboard-resource-selector__detail">{resource.detail}</span>
                        {resource.percent !== null && (
                            <span className="dashboard-meter" aria-hidden="true">
                                <span style={{ transform: `scaleX(${Math.min(resource.percent, 100) / 100})` }} />
                            </span>
                        )}
                    </button>
                ))}
            </div>

            <div className="dashboard-chart-heading">
                <div>
                    <span>{activeResource.label}</span>
                    <strong>{activeResource.value}</strong>
                </div>
                <dl className="dashboard-chart-stats">
                    <div>
                        <dt>{copy.average}</dt>
                        <dd>{average.toFixed(isNetwork ? 2 : 1)} {unit}</dd>
                    </div>
                    <div>
                        <dt>{copy.peak}</dt>
                        <dd>{peak.toFixed(isNetwork ? 2 : 1)} {unit}</dd>
                    </div>
                </dl>
            </div>

            <div
                className="dashboard-chart"
                role="img"
                aria-label={`${activeResource.label}, ${copy.lastSixtySeconds}`}
            >
                <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={history} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                        <defs>
                            <linearGradient id="dashboard-primary-area" x1="0" y1="0" x2="0" y2="1">
                                <stop offset="0%" stopColor={activeResource.color} stopOpacity={0.22} />
                                <stop offset="100%" stopColor={activeResource.color} stopOpacity={0.01} />
                            </linearGradient>
                            <linearGradient id="dashboard-network-out-area" x1="0" y1="0" x2="0" y2="1">
                                <stop offset="0%" stopColor="var(--color-chart-network-out)" stopOpacity={0.16} />
                                <stop offset="100%" stopColor="var(--color-chart-network-out)" stopOpacity={0.01} />
                            </linearGradient>
                        </defs>
                        <XAxis
                            dataKey="time"
                            minTickGap={48}
                            tick={{ fill: "var(--color-muted)", fontSize: 11 }}
                            tickLine={false}
                            axisLine={{ stroke: "var(--color-chart-grid)" }}
                        />
                        <YAxis
                            domain={isNetwork ? [0, "auto"] : [0, 100]}
                            width={44}
                            tickFormatter={(value: number) => isNetwork ? value.toFixed(1) : `${value}%`}
                            tick={{ fill: "var(--color-muted)", fontSize: 11 }}
                            tickLine={false}
                            axisLine={false}
                        />
                        <Tooltip
                            wrapperClassName="dashboard-chart-tooltip"
                            contentStyle={{
                                backgroundColor: "var(--color-surface-elevated)",
                                borderColor: "var(--color-rule)",
                                borderRadius: "var(--radius-control)",
                                color: "var(--color-ink)",
                                fontSize: "var(--text-sm)",
                            }}
                            labelStyle={{ color: "var(--color-muted)" }}
                            formatter={(value: unknown, name: unknown) => {
                                const numericValue = Number(value ?? 0);
                                const seriesName = String(name ?? "");
                                const label = seriesName === "net_out"
                                    ? copy.upload
                                    : seriesName === "net_in"
                                        ? copy.download
                                        : activeResource.label;
                                return [`${numericValue.toFixed(isNetwork ? 2 : 1)} ${unit}`, label];
                            }}
                        />
                        <Area
                            type="monotone"
                            dataKey={activeResource.dataKey}
                            name={activeResource.dataKey}
                            stroke={activeResource.color}
                            fill="url(#dashboard-primary-area)"
                            strokeWidth={2}
                            dot={false}
                            isAnimationActive={false}
                        />
                        {isNetwork && (
                            <Area
                                type="monotone"
                                dataKey="net_out"
                                name="net_out"
                                stroke="var(--color-chart-network-out)"
                                fill="url(#dashboard-network-out-area)"
                                strokeWidth={2}
                                dot={false}
                                isAnimationActive={false}
                            />
                        )}
                    </AreaChart>
                </ResponsiveContainer>
            </div>
            <p className="dashboard-chart-caption">{copy.lastSixtySeconds}</p>
        </section>
    );
}

export default function DashboardPageRedesign() {
    const orgId = useOrgStore(state => state.activeOrgId);
    const role = useOrgStore(state => state.activeOrgRole);
    const user = useAuthStore(state => state.user);
    return <DashboardContent key={`${user?.id}:${user?.role}:${orgId}:${role}`} />;
}

function DashboardContent() {
    const t = useT();
    const locale = useLocaleStore((state) => state.locale);
    const copy = DASHBOARD_COPY[locale];
    const user = useAuthStore((state) => state.user);
    const navigate = useNavigate();
    const activeOrgId = useOrgStore((state) => state.activeOrgId);
    const canManageOrg = useOrgStore(state => state.activeOrgRole === "admin");
    const activeOrg = useOrgStore((state) => {
        const id = state.activeOrgId;
        return state.orgs.find((organization) => organization.id === id);
    });

    // All operational diagnostics belong to platform staff in the primary org.
    const showTechnicalHealth =
        (user?.role === "admin" || user?.role === "support") &&
        activeOrg?.slug === MAIN_ORG_SLUG;

    const [docCount, setDocCount] = useState<number | null>(null);
    const [botCount, setBotCount] = useState<number | null>(null);
    const [sessionTodayCount, setSessionTodayCount] = useState<number | null>(null);
    const [takeoverCount, setTakeoverCount] = useState<number | null>(null);
    const [services, setServices] = useState<HealthServices | null>(null);
    const [lineEnabled, setLineEnabled] = useState<boolean | null>(null);
    const [lineState, setLineState] = useState<LineState>("loading");
    const [summary, setSummary] = useState<DashboardSummary | null>(null);
    const [summaryFailed, setSummaryFailed] = useState(false);
    const [refreshState, setRefreshState] = useState<RefreshState>("idle");
    const [lastDashboardUpdate, setLastDashboardUpdate] = useState<Date | null>(null);
    const refreshFeedbackRef = useRef<ReturnType<typeof setTimeout> | null>(null);

    const organizationId = (
        activeOrgId
        ?? user?.organization_id
        ?? import.meta.env.VITE_DEFAULT_ORG_ID
    ) as string | undefined;

    const loadDashboardData = useCallback(async (showFeedback = false) => {
        if (refreshFeedbackRef.current) clearTimeout(refreshFeedbackRef.current);
        if (showFeedback) setRefreshState("loading");

        const tasks: Promise<boolean>[] = [];
        if (showTechnicalHealth) {
            tasks.push(apiClient
                .get<{ services: HealthServices }>("/health")
                .then((response) => {
                    setServices(response.data.services);
                    return true;
                })
                .catch(() => {
                    setServices({ backend: false, ollama: false, supabase: false });
                    return false;
                }));
        }

        if (canManageOrg && organizationId) {
            tasks.push(
                orgApi.getLineConfig(organizationId)
                    .then((response) => {
                        setLineEnabled(response.data.is_line_enabled && response.data.has_credentials);
                        setLineState(!response.data.has_credentials ? "setup" : response.data.is_line_enabled ? "enabled" : "disabled");
                        return true;
                    })
                    .catch(() => {
                        setLineEnabled(null);
                        setLineState("error");
                        return false;
                    }),
            );
        }

        if (organizationId) {
            tasks.push(
                documentsApi.list(organizationId)
                    .then((response) => {
                        setDocCount(response.data.length);
                        return true;
                    })
                    .catch(() => false),
                botsApi.list(organizationId)
                    .then((response) => {
                        setBotCount(response.data.filter((bot) => bot.is_active).length);
                        return true;
                    })
                    .catch(() => false),
            );
        }
        if (canManageOrg && organizationId) {
            tasks.push(
                inboxApi.dashboard(organizationId)
                    .then((response) => {
                        setSummary(response.data);
                        setSummaryFailed(false);
                        setSessionTodayCount(response.data.today_count);
                        setTakeoverCount(response.data.waiting_count);
                        return true;
                    })
                    .catch(() => {
                        setSummaryFailed(true);
                        setSessionTodayCount(null);
                        setTakeoverCount(null);
                        return false;
                    }),
            );
        }

        const outcomes = await Promise.all(tasks);
        setLastDashboardUpdate(new Date());

        if (showFeedback) {
            setRefreshState(outcomes.every(Boolean) ? "success" : "error");
            refreshFeedbackRef.current = setTimeout(() => setRefreshState("idle"), 1800);
        }
    }, [organizationId, showTechnicalHealth, canManageOrg]);

    useEffect(() => {
        const initialLoad = setTimeout(() => void loadDashboardData(false), 0);
        const refreshInterval = setInterval(() => void loadDashboardData(false), 60000);
        return () => {
            clearTimeout(initialLoad);
            clearInterval(refreshInterval);
            if (refreshFeedbackRef.current) clearTimeout(refreshFeedbackRef.current);
        };
    }, [loadDashboardData]);

    const formatCount = (value: number | null) => value === null
        ? "—"
        : value.toLocaleString(locale === "th" ? "th-TH" : "en-US");

    if (user?.role === "user" && !user.is_approved) {
        return <PendingApprovalState copy={copy} />;
    }

    const serviceItems = [
        { name: "RAG Pipeline", ok: services?.backend ?? null },
        { name: "Ollama", ok: services?.ollama ?? null },
        { name: "Embedding", ok: services?.backend ?? null },
        { name: "Supabase DB", ok: services?.supabase ?? null },
        { name: "LINE Webhook", ok: lineEnabled },
    ];
    const resolvedServices = serviceItems.filter((service) => service.ok !== null);
    const onlineServices = serviceItems.filter((service) => service.ok === true).length;
    const unavailableServices = serviceItems.filter((service) => service.ok === false);
    const allResolved = resolvedServices.length === serviceItems.length;
    const systemState = !allResolved ? "checking" : unavailableServices.length > 0 ? "issue" : "healthy";
    const primaryIssue = unavailableServices[0] ?? null;
    const serviceSummary = allResolved
        ? `${onlineServices} / ${serviceItems.length} ${copy.servicesReady}`
        : copy.servicesChecking;

    const refreshLabel = refreshState === "loading"
        ? copy.refreshing
        : refreshState === "success"
            ? copy.refreshed
            : refreshState === "error"
                ? copy.refreshFailed
                : copy.refresh;
    const headerUpdateTime = lastDashboardUpdate?.toLocaleTimeString(locale === "th" ? "th-TH" : "en-US", {
        hour: "2-digit",
        minute: "2-digit",
    });

    const summaryMetrics = [
        {
            label: t("dashboard.totalDocs"),
            value: formatCount(docCount),
            context: copy.metricContextDocs,
            tone: "neutral" as Tone,
        },
        {
            label: t("dashboard.activeBots"),
            value: formatCount(botCount),
            context: copy.metricContextBots,
            tone: "neutral" as Tone,
        },
        {
            label: t("dashboard.chatsToday"),
            value: formatCount(sessionTodayCount),
            context: copy.metricContextChats,
            tone: "neutral" as Tone,
        },
        {
            label: t("dashboard.chatsWaiting"),
            value: formatCount(takeoverCount),
            context: copy.metricContextWaiting,
            tone: takeoverCount && takeoverCount > 0 ? "warning" as Tone : "neutral" as Tone,
        },
    ];

    const quickActions = [
        {
            label: t("dashboard.manageKnowledge"),
            description: copy.knowledgeAction,
            value: formatCount(docCount),
            unit: copy.items,
            route: "/knowledge-base",
            icon: <DocumentIcon />,
        },
        {
            label: t("dashboard.manageBots"),
            description: copy.botsAction,
            value: formatCount(botCount),
            unit: copy.active,
            route: "/bots",
            icon: <BotIcon />,
        },
        {
            label: t("dashboard.viewInbox"),
            description: copy.inboxAction,
            value: formatCount(takeoverCount),
            unit: copy.waiting,
            route: "/inbox",
            icon: <InboxIcon />,
        },
    ];

    return (
        <div className="sundae-dashboard dashboard-enter">
            <header className="dashboard-page-header">
                <div className="dashboard-page-header__copy">
                    <h1>{activeOrg?.name ?? "Dashboard"}</h1>
                    <p>{showTechnicalHealth ? copy.pageDescription : locale === "th" ? "ภาพรวมบทสนทนา งานรอตอบ และการเชื่อมต่อขององค์กร" : "Your organization’s conversations, waiting queue, and connections"}</p>
                </div>
                <div className="dashboard-page-header__controls">
                    <span className="dashboard-live-note" data-state="live">
                        <span aria-hidden="true" />
                        {copy.live}{headerUpdateTime ? ` · ${headerUpdateTime}` : ""}
                    </span>
                    <button
                        className="dashboard-button dashboard-refresh"
                        data-state={refreshState}
                        disabled={refreshState === "loading"}
                        aria-busy={refreshState === "loading"}
                        onClick={() => void loadDashboardData(true)}
                    >
                        {refreshState === "loading"
                            ? <SpinnerIcon className="dashboard-spin" />
                            : refreshState === "success"
                                ? <CheckIcon />
                                : refreshState === "error"
                                    ? <AlertIcon />
                                    : <RefreshIcon />}
                        <span aria-live="polite">{refreshLabel}</span>
                    </button>
                </div>
            </header>

            {showTechnicalHealth && <section className="dashboard-health-layout" aria-labelledby="system-health-title">
                <div className="dashboard-health-summary" data-state={systemState}>
                    <div className="dashboard-health-summary__headline">
                        <div>
                            <h2 id="system-health-title">{t("dashboard.systemStatus")}</h2>
                            <p>{serviceSummary}</p>
                        </div>
                        <strong aria-label={serviceSummary}>
                            {allResolved ? onlineServices : "—"}<span>/{serviceItems.length}</span>
                        </strong>
                    </div>
                    <div className="dashboard-service-list">
                        {serviceItems.map((service) => {
                            const state = service.ok === null ? "checking" : service.ok ? "healthy" : "danger";
                            const stateLabel = service.ok === null
                                ? copy.checking
                                : service.ok
                                    ? copy.operational
                                    : copy.unavailable;
                            return (
                                <div className="dashboard-service" data-state={state} key={service.name}>
                                    <span className="dashboard-service__status" aria-hidden="true">
                                        {service.ok === null
                                            ? <SpinnerIcon />
                                            : service.ok
                                                ? <CheckIcon />
                                                : <AlertIcon />}
                                    </span>
                                    <span>
                                        <strong>{service.name}</strong>
                                        <small>{stateLabel}</small>
                                    </span>
                                </div>
                            );
                        })}
                    </div>
                </div>

                <aside className="dashboard-attention" data-state={systemState} aria-live="polite">
                    <span className="dashboard-attention__icon">
                        {systemState === "healthy"
                            ? <CheckIcon />
                            : systemState === "issue"
                                ? <AlertIcon />
                                : <SpinnerIcon className="dashboard-spin" />}
                    </span>
                    <div className="dashboard-attention__copy">
                        <h2>
                            {systemState === "healthy"
                                ? copy.allOperational
                                : systemState === "issue"
                                    ? primaryIssue?.name === "LINE Webhook"
                                        ? copy.lineIssueTitle
                                        : `${primaryIssue?.name ?? "Service"} · ${copy.needsAttention}`
                                    : copy.servicesChecking}
                        </h2>
                        <p>
                            {systemState === "healthy"
                                ? copy.healthyDescription
                                : systemState === "issue"
                                    ? primaryIssue?.name === "LINE Webhook"
                                        ? copy.lineIssueDescription
                                        : copy.serviceIssueDescription
                                    : copy.checkingDescription}
                        </p>
                    </div>
                    {systemState === "issue" && (
                        <button
                            className="dashboard-button dashboard-button--attention"
                            onClick={() => primaryIssue?.name === "LINE Webhook"
                                ? navigate("/integration")
                                : void loadDashboardData(true)}
                        >
                            <span>{primaryIssue?.name === "LINE Webhook" ? copy.openIntegration : copy.checkAgain}</span>
                            <ArrowIcon />
                        </button>
                    )}
                </aside>
            </section>}

            <section className="dashboard-kpi-strip" aria-label={t("dashboard.overview")}>
                {summaryMetrics.map((metric) => (
                    <article className="dashboard-kpi" data-tone={metric.tone} key={metric.label}>
                        <p>{metric.label}</p>
                        <strong>{metric.value}</strong>
                        <span>{metric.context}</span>
                    </article>
                ))}
            </section>

            {canManageOrg && <DashboardBusinessOverview data={summary} failed={summaryFailed} line={lineState} locale={locale} />}

            <div className={`dashboard-main-grid${showTechnicalHealth ? "" : " dashboard-main-grid--solo"}`}>
                {showTechnicalHealth && <ServerMetrics copy={copy} locale={locale} />}

                <aside className="dashboard-panel dashboard-quick-actions" aria-labelledby="quick-actions-title">
                    <div className="dashboard-panel__header">
                        <div>
                            <h2 id="quick-actions-title">{copy.quickActions}</h2>
                            <p>{copy.quickActionsDescription}</p>
                        </div>
                    </div>
                    <div className="dashboard-action-list">
                        {quickActions.map((action) => (
                            <button
                                key={action.route}
                                className="dashboard-quick-action"
                                data-state="default"
                                onClick={() => navigate(action.route)}
                            >
                                <span className="dashboard-quick-action__icon">{action.icon}</span>
                                <span className="dashboard-quick-action__copy">
                                    <strong>{action.label}</strong>
                                    <small>{action.description}</small>
                                </span>
                                <span className="dashboard-quick-action__meta">
                                    <strong>{action.value}</strong>
                                    <small>{action.unit}</small>
                                </span>
                                <ArrowIcon className="dashboard-quick-action__arrow" />
                            </button>
                        ))}
                    </div>
                </aside>
            </div>
        </div>
    );
}
