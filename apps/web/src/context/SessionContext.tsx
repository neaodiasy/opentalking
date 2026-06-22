/**
 * Session lifecycle state — everything we track per "live" worker session:
 * the session id, the connection state machine (idle / connecting / queued /
 * live / expiring / error), the queue position when the worker is busy, and
 * whether the avatar is currently speaking.
 *
 * Modelled on Open-LLM-VTuber's `ai-state-context.tsx`. They model AI state
 * as a single enum; we keep the existing `ConnectionStatus` union from
 * `types.ts` so call sites stay typed.
 */
import { createContext, useContext, useState, ReactNode } from "react";
import type { ConnectionStatus, QueueInfo } from "../types";

type SessionContextValue = {
  connection: ConnectionStatus;
  setConnection: (v: ConnectionStatus | ((prev: ConnectionStatus) => ConnectionStatus)) => void;

  sessionId: string | null;
  setSessionId: (v: string | null | ((prev: string | null) => string | null)) => void;

  queueInfo: QueueInfo | null;
  setQueueInfo: (v: QueueInfo | null | ((prev: QueueInfo | null) => QueueInfo | null)) => void;

  expiringCountdown: number | null;
  setExpiringCountdown: (v: number | null | ((prev: number | null) => number | null)) => void;

  isSpeaking: boolean;
  setIsSpeaking: (v: boolean | ((prev: boolean) => boolean)) => void;
};

const SessionContext = createContext<SessionContextValue | null>(null);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [connection, setConnection] = useState<ConnectionStatus>("idle");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [queueInfo, setQueueInfo] = useState<QueueInfo | null>(null);
  const [expiringCountdown, setExpiringCountdown] = useState<number | null>(null);
  const [isSpeaking, setIsSpeaking] = useState(false);
  return (
    <SessionContext.Provider
      value={{
        connection, setConnection,
        sessionId, setSessionId,
        queueInfo, setQueueInfo,
        expiringCountdown, setExpiringCountdown,
        isSpeaking, setIsSpeaking,
      }}
    >
      {children}
    </SessionContext.Provider>
  );
}

export function useSession(): SessionContextValue {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error("useSession must be used within <SessionProvider>");
  return ctx;
}
