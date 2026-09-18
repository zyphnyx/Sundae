import { useState } from "react";
import { Area, AreaChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useNavigate } from "react-router-dom";
import type { inboxApi } from "../api/endpoints";

export type DashboardSummary = Awaited<ReturnType<typeof inboxApi.dashboard>>["data"];
export type LineState = "loading" | "enabled" | "disabled" | "setup" | "error";

export default function DashboardBusinessOverview({ data, failed, line, locale }: {
    data: DashboardSummary | null; failed: boolean; line: LineState; locale: "th" | "en";
}) {
    const [days, setDays] = useState<7 | 30>(7);
    const navigate = useNavigate();
    const th = locale === "th";
    const trend = data?.days.slice(-days) ?? [];
    const waitMinutes = data?.oldest_waiting_since
        ? Math.max(0, Math.floor((Date.parse(data.updated_at) - Date.parse(data.oldest_waiting_since)) / 60000)) : null;
    const wait = waitMinutes === null ? "—" : waitMinutes < 1 ? (th ? "น้อยกว่า 1 นาที" : "Less than 1 min")
        : `${Math.floor(waitMinutes / 60)} ${th ? "ชม." : "h"} ${waitMinutes % 60} ${th ? "นาที" : "min"}`;
    const lineLabels = {
        loading: th ? "กำลังตรวจสอบ" : "Checking",
        enabled: th ? "เปิดใช้งานแล้ว" : "Enabled",
        disabled: th ? "ปิดใช้งาน" : "Disabled",
        setup: th ? "ต้องตั้งค่าการเชื่อมต่อ" : "Setup required",
        error: th ? "ตรวจสอบสถานะไม่ได้" : "Unable to check",
    };
    return <section className="dashboard-business-grid" aria-label={th ? "ภาพรวมการใช้งาน" : "Organization activity"}>
        <article className="dashboard-panel dashboard-trend">
            <div className="dashboard-panel__header">
                <div><h2>{th ? "แนวโน้มแชท" : "Chat trend"}</h2><p>{th ? "จำนวนบทสนทนาใหม่ต่อวัน · เวลาไทย" : "New conversations per day · Bangkok time"}</p></div>
                <div className="dashboard-period" role="group" aria-label={th ? "ช่วงเวลา" : "Date range"}>
                    {([7, 30] as const).map(value => <button key={value} className="dashboard-button" aria-pressed={days === value} onClick={() => setDays(value)}>{value} {th ? "วัน" : "days"}</button>)}
                </div>
            </div>
            {failed ? <p role="status">{th ? "โหลดสถิติไม่ได้ กรุณารีเฟรชอีกครั้ง" : "Statistics unavailable. Please refresh."}</p>
                : !data ? <p role="status">{th ? "กำลังโหลดสถิติ" : "Loading statistics"}</p> : <>
                    <p className="dashboard-trend-total">{trend.reduce((total, day) => total + day.count, 0).toLocaleString()} <span>{th ? "บทสนทนา" : "conversations"}</span></p>
                    <div className="dashboard-trend-chart">
                        <ResponsiveContainer width="100%" height="100%"><AreaChart data={trend} margin={{ top: 12, right: 12, bottom: 0, left: 0 }}>
                            <XAxis dataKey="date" tickFormatter={value => String(value).slice(5)} minTickGap={28} />
                            <YAxis allowDecimals={false} width={35} />
                            <Tooltip labelFormatter={value => String(value)} />
                            <Area type="linear" dataKey="count" name={th ? "บทสนทนา" : "Conversations"} stroke="var(--color-chart-cpu)" fill="var(--color-chart-cpu)" fillOpacity={0.15} isAnimationActive={false} />
                        </AreaChart></ResponsiveContainer>
                    </div>
                    <details><summary>{th ? "ดูข้อมูลรายวัน" : "View daily counts"}</summary><table className="dashboard-trend-table"><thead><tr><th>{th ? "วันที่" : "Date"}</th><th>{th ? "บทสนทนา" : "Conversations"}</th></tr></thead><tbody>{trend.map(day => <tr key={day.date}><td>{day.date}</td><td>{day.count}</td></tr>)}</tbody></table></details>
                </>}
        </article>
        <div className="dashboard-business-side">
            <article className="dashboard-panel dashboard-business-card">
                <h2>{th ? "แชทรอเจ้าหน้าที่ตอบ" : "Chats awaiting staff"}</h2>
                <strong className="dashboard-business-count">{failed || !data ? "—" : data.waiting_count.toLocaleString()}</strong>
                <p>{th ? "เวลารอนานที่สุด" : "Oldest wait"}: {failed || data?.unknown_wait_count ? "—" : wait}</p>
                {!!data?.unknown_wait_count && !failed && <p>{th ? "บางแชทเก่าไม่มีเวลาขอเจ้าหน้าที่ จึงยังระบุเวลารอนานที่สุดไม่ได้" : "Some older chats lack a handoff timestamp, so the oldest wait is unavailable."}</p>}
                <p>{th ? "นับจากข้อความลูกค้าหรือคำขอเจ้าหน้าที่ที่ยังไม่ได้รับคำตอบ" : "Since the first customer message or handoff request without a staff reply."}</p>
                {data?.waiting_count === 0 && !failed && <p>{th ? "ไม่มีแชทรอตอบ" : "No chats waiting for a reply."}</p>}
                <button className="dashboard-button" onClick={() => navigate("/inbox")}>{th ? "เปิดกล่องข้อความ" : "Open inbox"}</button>
            </article>
            <article className="dashboard-panel dashboard-business-card" aria-live="polite">
                <h2>{th ? "การเชื่อมต่อ LINE" : "LINE connection"}</h2>
                <p className="dashboard-line-status" data-state={line}>{lineLabels[line]}</p>
                <p>{line === "enabled" ? (th ? "บันทึกข้อมูลและเปิดใช้งานแล้ว กรุณา Verify Webhook ใน LINE Developers เพื่อยืนยันการรับข้อความ" : "Settings saved and enabled. Verify the webhook in LINE Developers to confirm message delivery.")
                    : line === "disabled" ? (th ? "การรับข้อความผ่าน LINE ถูกปิดไว้" : "LINE message handling is switched off.")
                    : line === "error" ? (th ? "ไม่สามารถโหลดสถานะได้ ลองรีเฟรชอีกครั้ง" : "Could not load the status. Try refreshing.")
                    : line === "setup" ? (th ? "ผู้ดูแลองค์กรสามารถเชื่อมต่อ LINE ขององค์กรได้ที่หน้าการเชื่อมต่อ" : "Connect your organization’s LINE account on the integration page.") : ""}</p>
                <button className="dashboard-button" onClick={() => navigate("/integration")}>{th ? "จัดการการเชื่อมต่อ" : "Manage connection"}</button>
            </article>
        </div>
    </section>;
}
