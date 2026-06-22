import type { Message } from "../types";

interface ChatBubbleProps {
  message: Message;
}

export function ChatBubble({ message }: ChatBubbleProps) {
  const isUser = message.role === "user";
  // 会议模式：用户发话带阵营标签时，气泡上方显示「我方 / 客户方」小标记。
  const sideLabel =
    isUser && message.side === "customer"
      ? "お客様"
      : isUser && message.side === "ours"
        ? "自社"
        : null;

  return (
    <div className={`flex animate-slide-up flex-col ${isUser ? "items-end" : "items-start"}`}>
      {sideLabel ? (
        <span
          className={`mb-0.5 rounded px-1.5 py-0.5 text-[10px] font-medium ${
            message.side === "customer"
              ? "bg-amber-400/15 text-amber-200"
              : "bg-cyan-400/15 text-cyan-200"
          }`}
        >
          {sideLabel}
        </span>
      ) : null}
      {/*
       * Dark-mode bubbles to match the cinema panel.
       *   user      → branded cyan, white text (untouched, OpenTalking accent)
       *   assistant → whiteAlpha glass on dark — adapted from Open-LLM-VTuber-
       *               Web's gray.700 message bubble pattern.
       */}
      <div
        className={`max-w-[86%] rounded-lg px-3 py-2 text-sm leading-relaxed ${
          isUser
            ? "bg-cyan-600 text-white shadow-sm shadow-cyan-900/40"
            : "border border-white/10 bg-white/5 text-slate-100"
        }`}
      >
        {message.text}
      </div>
    </div>
  );
}
