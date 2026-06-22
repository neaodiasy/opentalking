/**
 * User-tunable runtime settings — TTS provider/voice/rate, STT provider/model,
 * LLM system prompt overrides. Each is persisted to localStorage on change so
 * the next page load restores the user's choice.
 *
 * Modelled on Open-LLM-VTuber's `character-config-context.tsx` (provider /
 * model selectors live in its analog there). Persistence is per-key
 * localStorage instead of a single blob so individual settings can be
 * migrated/cleared independently.
 */
import { createContext, useContext, useEffect, useState, ReactNode } from "react";
import {
  TTS_PROVIDER_STORAGE_KEY,
  QWEN_MODEL_STORAGE_KEY,
  QWEN_VOICE_STORAGE_KEY,
  DEFAULT_QWEN_MODEL_ID,
  DEFAULT_QWEN_VOICE_ID,
} from "../constants/ttsQwen";
import type { TtsProviderExtended } from "../constants/ttsBailian";
import { EDGE_VOICE_STORAGE_KEY, EDGE_ZH_VOICES } from "../constants/edgeZhVoices";

// Module-level keys that aren't yet in `constants/`. Hoisted here so the
// Provider initialiser can read them without depending on App.tsx.
const LLM_SYSTEM_PROMPT_STORAGE_KEY = "opentalking-llm-system-prompt";
const ASR_PROVIDER_STORAGE_KEY = "opentalking-asr-provider-v1";
const EDGE_RATE_STORAGE_KEY = "opentalking-edge-rate-v1";

const DEFAULT_EDGE_VOICE = "zh-CN-XiaoxiaoNeural";

function readInitialTtsProvider(): TtsProviderExtended {
  try {
    const s = window.localStorage.getItem(TTS_PROVIDER_STORAGE_KEY)?.trim();
    if (s === "edge" || s === "dashscope" || s === "cosyvoice" || s === "sambert" || s === "local_cosyvoice") {
      return s;
    }
  } catch {
    /* ignore */
  }
  return "edge";
}

function readInitialQwenModel(): string {
  try {
    const s = window.localStorage.getItem(QWEN_MODEL_STORAGE_KEY)?.trim();
    if (s && /^[\w.-]+$/.test(s)) return s;
  } catch {
    /* ignore */
  }
  return DEFAULT_QWEN_MODEL_ID;
}

function readInitialQwenVoice(): string {
  try {
    const s = window.localStorage.getItem(QWEN_VOICE_STORAGE_KEY)?.trim();
    if (s && s.length > 0 && s.length <= 256) return s;
  } catch {
    /* ignore */
  }
  return DEFAULT_QWEN_VOICE_ID;
}

function readInitialEdgeVoice(): string {
  try {
    const s = window.localStorage.getItem(EDGE_VOICE_STORAGE_KEY);
    if (s && EDGE_ZH_VOICES.some((v) => v.id === s)) return s;
  } catch {
    /* ignore */
  }
  return DEFAULT_EDGE_VOICE;
}

function readInitialEdgeRate(): string {
  try {
    return window.localStorage.getItem(EDGE_RATE_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

function readInitialAsrProvider(): string {
  try {
    const saved = window.localStorage.getItem(ASR_PROVIDER_STORAGE_KEY);
    if (saved === "dashscope" || saved === "sensevoice" || saved === "openrouter") {
      return saved;
    }
    if (saved !== null) {
      window.localStorage.removeItem(ASR_PROVIDER_STORAGE_KEY);
    }
  } catch {
    /* ignore */
  }
  return "openrouter";
}

function readInitialLlmSystemPrompt(): string {
  try {
    return window.localStorage.getItem(LLM_SYSTEM_PROMPT_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

type SettingsContextValue = {
  ttsProvider: TtsProviderExtended;
  setTtsProvider: (v: TtsProviderExtended | ((prev: TtsProviderExtended) => TtsProviderExtended)) => void;
  qwenModel: string;
  setQwenModel: (v: string | ((prev: string) => string)) => void;
  qwenVoice: string;
  setQwenVoice: (v: string | ((prev: string) => string)) => void;
  edgeVoice: string;
  setEdgeVoice: (v: string | ((prev: string) => string)) => void;
  edgeRate: string;
  setEdgeRate: (v: string | ((prev: string) => string)) => void;
  asrProvider: string;
  setAsrProvider: (v: string | ((prev: string) => string)) => void;
  llmSystemPrompt: string;
  setLlmSystemPrompt: (v: string | ((prev: string) => string)) => void;
};

const SettingsContext = createContext<SettingsContextValue | null>(null);

export function SettingsProvider({ children }: { children: ReactNode }) {
  const [ttsProvider, setTtsProvider] = useState<TtsProviderExtended>(readInitialTtsProvider);
  const [qwenModel, setQwenModel] = useState<string>(readInitialQwenModel);
  const [qwenVoice, setQwenVoice] = useState<string>(readInitialQwenVoice);
  const [edgeVoice, setEdgeVoice] = useState<string>(readInitialEdgeVoice);
  const [edgeRate, setEdgeRate] = useState<string>(readInitialEdgeRate);
  const [asrProvider, setAsrProvider] = useState<string>(readInitialAsrProvider);
  const [llmSystemPrompt, setLlmSystemPrompt] = useState<string>(readInitialLlmSystemPrompt);

  // Persist on change. Effects are intentionally split so a write to one
  // setting doesn't touch localStorage entries for the others.
  useEffect(() => {
    try { window.localStorage.setItem(TTS_PROVIDER_STORAGE_KEY, ttsProvider); } catch { /* ignore */ }
  }, [ttsProvider]);
  useEffect(() => {
    try { window.localStorage.setItem(QWEN_MODEL_STORAGE_KEY, qwenModel); } catch { /* ignore */ }
  }, [qwenModel]);
  useEffect(() => {
    try { window.localStorage.setItem(QWEN_VOICE_STORAGE_KEY, qwenVoice); } catch { /* ignore */ }
  }, [qwenVoice]);
  useEffect(() => {
    try { window.localStorage.setItem(EDGE_VOICE_STORAGE_KEY, edgeVoice); } catch { /* ignore */ }
  }, [edgeVoice]);
  useEffect(() => {
    try { window.localStorage.setItem(EDGE_RATE_STORAGE_KEY, edgeRate); } catch { /* ignore */ }
  }, [edgeRate]);
  useEffect(() => {
    try { window.localStorage.setItem(ASR_PROVIDER_STORAGE_KEY, asrProvider); } catch { /* ignore */ }
  }, [asrProvider]);
  useEffect(() => {
    try { window.localStorage.setItem(LLM_SYSTEM_PROMPT_STORAGE_KEY, llmSystemPrompt); } catch { /* ignore */ }
  }, [llmSystemPrompt]);

  return (
    <SettingsContext.Provider
      value={{
        ttsProvider, setTtsProvider,
        qwenModel, setQwenModel,
        qwenVoice, setQwenVoice,
        edgeVoice, setEdgeVoice,
        edgeRate, setEdgeRate,
        asrProvider, setAsrProvider,
        llmSystemPrompt, setLlmSystemPrompt,
      }}
    >
      {children}
    </SettingsContext.Provider>
  );
}

export function useSettings(): SettingsContextValue {
  const ctx = useContext(SettingsContext);
  if (!ctx) throw new Error("useSettings must be used within <SettingsProvider>");
  return ctx;
}
