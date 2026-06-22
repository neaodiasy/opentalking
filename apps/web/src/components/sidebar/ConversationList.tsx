/**
 * ConversationList — the history sidebar tab showing past meetings.
 *
 * Each row carries the OpenTalking consultant's emoji + name in the
 * subtitle line; the empty-state copy reinforces the OpenTalking coaching
 * voice ("相談を始めると、ここに記録されます") and must stay in Japanese.
 *
 * Extracted from App.tsx in F4. Parent owns the activeConvId so this
 * component stays a presentational "list of clickable rows".
 */
import type { ConvSummary } from "../../context/ConversationContext";

type Role = {
  name: string;
  emoji: string;
};

type Props = {
  convList: ConvSummary[];
  activeConvId: string | null;
  consultRoles: Record<string, Role>;
  defaultConsultRole: string;
  formatConvTime: (ts: number) => string;
  onOpen: (conv: ConvSummary) => void;
};

export function ConversationList({
  convList,
  activeConvId,
  consultRoles,
  defaultConsultRole,
  formatConvTime,
  onOpen,
}: Props) {
  if (convList.length === 0) {
    return (
      <p className="px-1 py-6 text-center text-xs text-slate-500">
        まだ会話履歴がありません。<br />相談を始めると、ここに記録されます。
      </p>
    );
  }
  return (
    <div className="flex flex-col gap-1.5">
      {convList.map((conv) => {
        const c = consultRoles[conv.role] ?? consultRoles[defaultConsultRole];
        const isActive = conv.conv_id === activeConvId;
        return (
          <button
            key={conv.conv_id}
            type="button"
            onClick={() => onOpen(conv)}
            className={`group flex items-start gap-2 rounded-lg border px-3 py-2.5 text-left transition ${
              isActive
                ? "border-cyan-400/40 bg-cyan-400/10 shadow-[0_0_12px_rgba(56,189,248,0.18)]"
                : "border-white/10 bg-white/[0.03] hover:border-cyan-400/25 hover:bg-white/[0.06]"
            }`}
          >
            <span className="mt-0.5 text-sm leading-none">{c?.emoji ?? "💬"}</span>
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-medium text-slate-100">
                {conv.title?.trim() || "無題の会話"}
              </span>
              <span className="mt-0.5 block text-[11px] text-slate-400">
                {c?.name ?? conv.role}
                {conv.updated ? ` · ${formatConvTime(conv.updated)}` : ""}
              </span>
            </span>
          </button>
        );
      })}
    </div>
  );
}
