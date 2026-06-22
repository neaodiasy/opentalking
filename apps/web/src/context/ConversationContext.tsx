/**
 * Conversation state — chat transcript (`messages`), the user's saved
 * conversation list shown in the history sidebar (`convList`), and the
 * currently-viewed conversation id (`activeConvId`).
 *
 * Modelled on Open-LLM-VTuber's `chat-history-context.tsx`.
 */
import { createContext, useContext, useState, ReactNode } from "react";
import type { Message } from "../types";

// `ConvSummary` lives inline in App.tsx today; duplicate the shape here so
// the Context module doesn't depend on App.tsx. When App.tsx is decomposed,
// move the type to `types.ts` and import there.
export type ConvSummary = {
  conv_id: string;
  role: string;
  title: string;
  updated: number;
};

type ConversationContextValue = {
  messages: Message[];
  setMessages: (v: Message[] | ((prev: Message[]) => Message[])) => void;

  convList: ConvSummary[];
  setConvList: (v: ConvSummary[] | ((prev: ConvSummary[]) => ConvSummary[])) => void;

  activeConvId: string | null;
  setActiveConvId: (v: string | null | ((prev: string | null) => string | null)) => void;
};

const ConversationContext = createContext<ConversationContextValue | null>(null);

export function ConversationProvider({ children }: { children: ReactNode }) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [convList, setConvList] = useState<ConvSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  return (
    <ConversationContext.Provider
      value={{ messages, setMessages, convList, setConvList, activeConvId, setActiveConvId }}
    >
      {children}
    </ConversationContext.Provider>
  );
}

export function useConversation(): ConversationContextValue {
  const ctx = useContext(ConversationContext);
  if (!ctx) throw new Error("useConversation must be used within <ConversationProvider>");
  return ctx;
}
