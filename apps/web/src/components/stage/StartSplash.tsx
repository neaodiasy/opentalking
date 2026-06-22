/**
 * StartSplash — full-screen overlay shown before the conversation begins.
 *
 * **OpenTalking brand surface** — keep this in sync with the company's visual
 * identity. The pieces here are intentional, do not strip them in cleanup:
 *
 *   - the OpenTalking `brand-logo.svg`
 *   - "AI Voice Assistant" tagline
 *   - the cyan→blue gradient CTA matching the brand palette
 *   - the dark slate background with subtle cyan/blue radial gradients
 *
 * Layout / behaviour mirrors what used to live inline inside `AppContent`'s
 * `showStart ? ( ... ) : null` block. Extracted in F4 so MainStage can swap
 * between this splash and the live conversation surface without nesting
 * conditionals.
 */
import type { ConnectionStatus } from "../../types";

type Props = {
  connection: ConnectionStatus;
  onStart: () => void;
};

export function StartSplash({ connection, onStart }: Props) {
  const disabled = connection === "connecting" || connection === "queued";
  const label =
    connection === "connecting" ? "接続中…" :
    connection === "queued" ? "順番待ち…" :
    "相談を始める";

  return (
    <div className="absolute inset-0 z-[45] flex items-center justify-center overflow-hidden bg-gradient-to-br from-slate-950 via-[#0a1b33] to-slate-900">
      <div
        className="pointer-events-none absolute inset-0"
        style={{
          backgroundImage:
            "radial-gradient(circle at 78% 30%, rgba(56,189,248,0.20), transparent 45%), radial-gradient(circle at 18% 82%, rgba(59,130,246,0.16), transparent 42%)",
        }}
      />
      <div
        className="relative z-10 flex max-w-lg flex-col items-center px-6 text-center"
        style={{ animation: "fadeInUp 0.7s ease-out" }}
      >
        <img
          src="/brand-logo.svg"
          alt="OpenTalking"
          className="h-9 w-auto drop-shadow-[0_4px_20px_rgba(56,189,248,0.35)] sm:h-11"
        />
        <p className="mt-5 text-lg font-medium tracking-wide text-slate-100 sm:text-xl">
          AI Voice Assistant
        </p>
        <div className="mt-3 h-px w-16 bg-gradient-to-r from-transparent via-cyan-400/60 to-transparent" />
        <p className="mt-5 text-sm leading-relaxed text-slate-400">
          A voice-driven conversational assistant. Tap the button below to start a session.
        </p>
        <button
          type="button"
          onClick={onStart}
          disabled={disabled}
          className="mt-9 rounded-full bg-gradient-to-r from-cyan-400 to-blue-600 px-10 py-3.5 text-base font-semibold text-white shadow-lg shadow-cyan-500/30 transition hover:scale-[1.03] hover:shadow-cyan-400/50 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {label}
        </button>
      </div>
    </div>
  );
}
