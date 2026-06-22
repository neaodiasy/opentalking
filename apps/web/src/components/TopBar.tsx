import { useState } from "react";
import type { ConnectionStatus } from "../types";

const DOT_COLORS: Record<ConnectionStatus, string> = {
  idle: "bg-slate-500",
  connecting: "bg-yellow-500 animate-pulse-dot",
  queued: "bg-amber-500 animate-pulse-dot",
  live: "bg-green-500",
  expiring: "bg-amber-500",
  error: "bg-red-500",
};

const PILL_COLORS: Record<ConnectionStatus, string> = {
  idle: "border-slate-200 bg-slate-50 text-slate-600",
  connecting: "border-yellow-200 bg-yellow-50 text-yellow-700",
  queued: "border-amber-200 bg-amber-50 text-amber-700",
  live: "border-emerald-200 bg-emerald-50 text-emerald-700",
  expiring: "border-amber-200 bg-amber-50 text-amber-700",
  error: "border-red-200 bg-red-50 text-red-700",
};

const DOT_LABELS: Record<ConnectionStatus, string> = {
  idle: "未接続",
  connecting: "接続中",
  queued: "順番待ち",
  live: "接続済み",
  expiring: "まもなく終了",
  error: "接続エラー",
};

/*
 * When the WebRTC session is live, the connection pill carries the consultant's
 * persistent identity ("aria · オンライン") instead of a generic "接続済み" —
 * adapted from Open-LLM-VTuber-Web's pattern of keeping the character's name
 * always-visible during a session. Model is locked to aria (aria) at product
 * level so we hard-code the name here.
 */
const LIVE_PILL_RING = "ring-2 ring-emerald-400/40 shadow-[0_0_14px_rgba(52,211,153,0.45)]";
const EXPIRING_PILL_RING = "ring-2 ring-amber-400/40 shadow-[0_0_14px_rgba(251,191,36,0.4)]";

export type FlashtalkRecordPhase = "idle" | "recording" | "stopped";

interface TopBarProps {
  connection: ConnectionStatus;
  flashtalkRecording?: boolean;
  flashtalkRecordPhase?: FlashtalkRecordPhase;
  flashtalkRecordBusy?: boolean;
  recordingSaving?: boolean;
  onInactiveModuleClick?: (label: string) => void;
  onFlashtalkRecordStart?: () => void;
  onFlashtalkRecordStop?: () => void;
  onFlashtalkRecordSave?: () => void;
  /** 上传整段音频，推理结束后下载对齐音视频（不经 WebRTC 实时预览） */
  flashtalkOfflineBundleBusy?: boolean;
  onFlashtalkOfflineBundleClick?: () => void;
}

export function TopBar({
  connection,
  flashtalkRecording = false,
  flashtalkRecordPhase = "idle",
  flashtalkRecordBusy = false,
  recordingSaving = false,
  onFlashtalkRecordStart,
  onFlashtalkRecordStop,
  onFlashtalkRecordSave,
  flashtalkOfflineBundleBusy = false,
  onFlashtalkOfflineBundleClick,
}: TopBarProps) {
  const busy = flashtalkRecordBusy || recordingSaving || flashtalkOfflineBundleBusy;
  const [logoOk, setLogoOk] = useState(true);

  return (
    <header className="flex h-16 shrink-0 items-center justify-between border-b border-white/10 bg-gradient-to-r from-slate-950 via-[#0b1e3a] to-slate-950 px-5 shadow-lg shadow-black/30">
      <div className="flex min-w-0 items-center gap-3">
        {logoOk ? (
          <img
            src="/brand-logo.svg"
            alt="OpenTalking"
            className="h-7 w-auto shrink-0 sm:h-8"
            onError={() => setLogoOk(false)}
          />
        ) : (
          <p className="truncate text-lg font-bold tracking-tight text-white">
            Info<span className="text-[#3889f6]">Deliver</span>
          </p>
        )}
        <span className="hidden h-5 w-px bg-white/15 sm:block" />
        <p className="hidden truncate text-xs font-medium text-slate-400 sm:block">
          AI Voice Assistant
        </p>
      </div>

      <div className="flex min-w-0 flex-wrap items-center justify-end gap-1.5 sm:gap-2">
        {flashtalkRecording ? (
          <div className="flex flex-wrap items-center justify-end gap-1.5">
            {onFlashtalkOfflineBundleClick ? (
              <button
                type="button"
                disabled={busy}
                onClick={onFlashtalkOfflineBundleClick}
                className="rounded-lg border border-sky-200 bg-sky-50 px-2.5 py-1.5 text-[11px] font-semibold text-sky-700 transition hover:bg-sky-100 disabled:cursor-not-allowed disabled:opacity-45 sm:px-3 sm:text-xs"
                title="上传整段音频：服务端跑完全部推理后再保存，下载已对齐的音视频 MP4（可不录屏）"
              >
                {flashtalkOfflineBundleBusy ? "离线导出中…" : "离线整段导出"}
              </button>
            ) : null}
            {flashtalkRecordPhase === "idle" ? (
              <button
                type="button"
                disabled={busy}
                onClick={onFlashtalkRecordStart}
                className="rounded-lg bg-cyan-600 px-2.5 py-1.5 text-[11px] font-semibold text-white transition hover:bg-cyan-500 disabled:cursor-not-allowed disabled:opacity-45 sm:px-3 sm:text-xs"
                title="从此时起把 FlashTalk 输出帧写入服务端，可随时结束并导出 MP4"
              >
                {busy ? "请稍候..." : "开始录制"}
              </button>
            ) : null}
            {flashtalkRecordPhase === "recording" ? (
              <>
                <span className="hidden rounded-full border border-red-200 bg-red-50 px-2 py-0.5 text-[10px] font-medium text-red-700 sm:inline">
                  录制中
                </span>
                <button
                  type="button"
                  disabled={busy}
                  onClick={onFlashtalkRecordStop}
                  className="rounded-lg bg-red-600 px-2.5 py-1.5 text-[11px] font-semibold text-white transition hover:bg-red-500 disabled:cursor-not-allowed disabled:opacity-45 sm:px-3 sm:text-xs"
                  title="停止写入帧；之后可保存本次片段"
                >
                  {busy ? "请稍候..." : "结束录制"}
                </button>
              </>
            ) : null}
            {flashtalkRecordPhase === "stopped" ? (
              <>
                <button
                  type="button"
                  disabled={busy}
                  onClick={onFlashtalkRecordSave}
                  className="rounded-lg bg-slate-950 px-2.5 py-1.5 text-[11px] font-semibold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-45 sm:px-3 sm:text-xs"
                  title="从服务端生成并下载本次结束录制前的 MP4"
                >
                  {recordingSaving ? "导出中..." : "保存视频"}
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={onFlashtalkRecordStart}
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] font-semibold text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-45 sm:px-3 sm:text-xs"
                  title="丢弃当前未保存片段并开始新一轮录制"
                >
                  重新录制
                </button>
              </>
            ) : null}
          </div>
        ) : null}
        <div
          className={`flex items-center gap-1.5 rounded-full border px-2 py-1 text-xs font-medium transition-shadow sm:px-2.5 ${PILL_COLORS[connection]} ${
            connection === "live" ? LIVE_PILL_RING :
            connection === "expiring" ? EXPIRING_PILL_RING : ""
          }`}
          title={DOT_LABELS[connection]}
        >
          {/* When live, swap the dot for a ring-with-ping so the consultant
              feels present rather than just "connected". */}
          {connection === "live" || connection === "expiring" ? (
            <span className="relative inline-flex h-2 w-2 shrink-0">
              <span className={`absolute inset-0 animate-ping rounded-full opacity-75 ${DOT_COLORS[connection]}`} />
              <span className={`relative inline-flex h-2 w-2 rounded-full ${DOT_COLORS[connection]}`} />
            </span>
          ) : (
            <span className={`inline-block h-2 w-2 shrink-0 rounded-full ${DOT_COLORS[connection]}`} />
          )}
          <span>
            {connection === "live" ? "aria · オンライン" :
             connection === "expiring" ? "aria · まもなく終了" :
             DOT_LABELS[connection]}
          </span>
        </div>
      </div>
    </header>
  );
}
