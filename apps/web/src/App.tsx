import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";
import { BailianVoiceClone } from "./components/BailianVoiceClone";
import { ChatInput } from "./components/ChatInput";
import { ChatMessages } from "./components/ChatMessages";
import {
  DEFAULT_FASTLIVEPORTRAIT_CONFIG,
  SETTINGS_DOCK_EXPANDED_KEY,
  SettingsPanel,
  type FasterLivePortraitConfig,
  type Wav2LipPostprocessMode,
} from "./components/SettingsPanel";
import { TopBar } from "./components/TopBar";
import { ToastStack } from "./components/ToastStack";
import {
  SubtitleProvider,
  ToastProvider,
  SessionProvider,
  ConversationProvider,
  SettingsProvider,
  useSubtitle,
  useToast,
  useSession,
  useConversation,
  useSettings,
} from "./context";
import { VideoBackground } from "./components/VideoBackground";
import { StartSplash } from "./components/stage/StartSplash";
import { ConversationList } from "./components/sidebar/ConversationList";
import { usePersistedState } from "./hooks/usePersistedState";
import {
  ApiError,
  apiDelete,
  apiGet,
  apiPost,
  apiPostForm,
  buildApiUrl,
  type AvatarSummary,
  type CreateSessionResponse,
  type VoiceCatalogItem,
} from "./services/api";
import { modelConnectionBadge, type ModelStatus } from "./services/modelStatus";
import { connectSse } from "./services/sse";
import {
  DEFAULT_TTS_PREVIEW_TEXT,
  buildTTSPreviewPayload,
  requestTTSPreview,
} from "./services/ttsPreview";
import type { VoiceCloneApplication } from "./services/voiceCloneApply";
import { startPlayback } from "./services/webrtc";
import { EDGE_ZH_VOICES } from "./constants/edgeZhVoices";
import {
  COSYVOICE_MODEL_OPTIONS,
  COSYVOICE_VOICE_OPTIONS,
  LOCAL_COSYVOICE_MODEL_OPTIONS,
  LOCAL_TTS_VOICE_OPTIONS,
  SAMBERT_MODEL_OPTIONS,
  type TtsProviderExtended,
  isEdgeTts,
} from "./constants/ttsBailian";
import {
  QWEN_TTS_MODEL_OPTIONS,
  QWEN_TTS_VOICE_OPTIONS,
  QWEN_VOICE_CLONE_TARGET_OPTIONS,
} from "./constants/ttsQwen";
// `Message` is still consumed locally (chat append helpers); ConnectionStatus
// and QueueInfo flow through useSession() now.
import type { Message } from "./types";

function bailianModelOptions(provider: TtsProviderExtended): { id: string; label: string }[] {
  switch (provider) {
    case "dashscope":
      return QWEN_TTS_MODEL_OPTIONS;
    case "cosyvoice":
      return COSYVOICE_MODEL_OPTIONS;
    case "sambert":
      return SAMBERT_MODEL_OPTIONS;
    case "local_cosyvoice":
      return LOCAL_COSYVOICE_MODEL_OPTIONS;
    default:
      return [];
  }
}

function bailianVoiceOptions(provider: TtsProviderExtended): { id: string; label: string }[] {
  switch (provider) {
    case "dashscope":
      return QWEN_TTS_VOICE_OPTIONS;
    case "cosyvoice":
      return COSYVOICE_VOICE_OPTIONS;
    case "sambert":
      return [];
    case "local_cosyvoice":
      return LOCAL_TTS_VOICE_OPTIONS;
    default:
      return [];
  }
}

function catalogProviderKey(p: TtsProviderExtended): string | null {
  if (p === "dashscope") return "dashscope";
  if (p === "cosyvoice") return "cosyvoice";
  if (p === "local_cosyvoice") return "local_cosyvoice";
  return null;
}

type VoiceOpt = { id: string; label: string; targetModel?: string | null };
type PanelTab = "chat" | "history" | "status" | "exports";

const PANEL_TABS: { id: PanelTab; label: string }[] = [
  { id: "chat", label: "会話" },
  { id: "history", label: "履歴" },
];

type ConvSummary = { conv_id: string; role: string; title: string; updated: number };

// Compact timestamp for the history sidebar: "たった今" / "5分前" / "3時間前" / a date.
function formatConvTime(updatedSec: number): string {
  if (!updatedSec) return "";
  const diffMs = Date.now() - updatedSec * 1000;
  if (diffMs < 0) return "たった今";
  const min = Math.floor(diffMs / 60000);
  if (min < 1) return "たった今";
  if (min < 60) return `${min}分前`;
  const hr = Math.floor(min / 60);
  if (hr < 24) return `${hr}時間前`;
  const d = new Date(updatedSec * 1000);
  return `${d.getMonth() + 1}/${d.getDate()}`;
}

function mergeVoiceCatalogIntoOptions(
  staticList: { id: string; label: string }[],
  catalog: VoiceCatalogItem[],
  ttsProvider: TtsProviderExtended,
  activeModel?: string,
): VoiceOpt[] {
  const cp = catalogProviderKey(ttsProvider);
  if (!cp) {
    return staticList.map((s) => ({ id: s.id, label: s.label }));
  }
  const cloneModelIds = new Set(QWEN_VOICE_CLONE_TARGET_OPTIONS.map((o) => o.id));
  const cloneOnly = ttsProvider === "dashscope" && cloneModelIds.has(activeModel ?? "");
  const baseList = cloneOnly ? [] : staticList;
  const staticIds = new Set(baseList.map((s) => s.id));
  const extras: VoiceOpt[] = [];
  for (const r of catalog) {
    if (r.provider !== cp) continue;
    if (activeModel && r.target_model && r.target_model !== activeModel) continue;
    if (cloneOnly && r.source !== "clone") continue;
    if (staticIds.has(r.voice_id)) continue;
    extras.push({
      id: r.voice_id,
      label: r.source === "clone" ? `复刻 · ${r.display_label}` : r.display_label,
      targetModel: r.target_model,
    });
    staticIds.add(r.voice_id);
  }
  return [...baseList.map((s) => ({ id: s.id, label: s.label })), ...extras];
}

const MESSAGE_STORAGE_KEY = "opentalking-chat-history";
const SESSION_PANEL_COLLAPSED_KEY = "opentalking-session-panel-collapsed";
const FASTLIVEPORTRAIT_CONFIG_STORAGE_KEY = "opentalking-fasterliveportrait-config-v2";
// LLM_SYSTEM_PROMPT_STORAGE_KEY / ASR_PROVIDER_STORAGE_KEY / EDGE_RATE_STORAGE_KEY
// were moved into SettingsContext (it owns the persistence side effects now).
// OpenTalking consultant "brain" — frontend reads conversation history from here.
const BRAIN_BASE = (import.meta.env.VITE_BRAIN_BASE as string | undefined) || "http://127.0.0.1:8200";
// Each consultant role has a distinct identity: name, title, voice, accent color,
// and portrait emoji. Switching roles changes the on-screen identity AND the voice
// (the voice is sent per utterance, so no session re-create is needed).
type ConsultRole = { name: string; title: string; voice: string; rate: string; pitch: string; emoji: string; color: string; avatarId: string };
// One persona: aria (Aria). A single warm male consultant who handles everything himself
// — company/products, technical questions, strategy, scheduling, email. One face, one voice.
const CONSULT_ROLES: Record<string, ConsultRole> = {
  aria: { name: "aria", title: "OpenTalking コンサルタント", voice: "ja-JP-KeitaNeural", rate: "", pitch: "+0Hz", emoji: "🧑‍💼", color: "#0ea5e9", avatarId: "aria" },
};
const DEFAULT_CONSULT_ROLE = "aria";

// Fixed presenter for the consultant product (background matted onto the dark stage).
const CONSULT_AVATAR_ID = "aria";

// Brain anon-auth helpers used to live here inline (singleton cache + ensureAuth +
// brainAuthHeaders). Moved to services/brainAuth.ts in F2 to keep App.tsx focused
// on rendering.
import { ensureAuth as _ensureAuth, getToken, brainAuthHeaders } from "./services/brainAuth";
const ensureAuth = () => _ensureAuth(BRAIN_BASE);
// Sent to the brain right after an avatar swap so the new specialist self-introduces.
const HANDOFF_INTRO = "__SWITCH_INTRO__";

// STT models (e.g. OpenRouter audio) emit refusals / "no speech" sentences when fed
// silence or ambient noise. These must never appear as a user message or chat error.
const ASR_NOISE_RE =
  /(intelligible speech|no speech|does not contain|couldn'?t (?:understand|transcribe|hear)|cannot (?:transcribe|understand)|unable to (?:transcribe|understand)|speech recognition|language model|as an ai|i'?m an ai|chat assistant|thank you for watching|please subscribe|未能识别|没有.*?语音|无法识别|请重试|聞き取れ|認識できま|天気が(?:良|い|よ)|いい天気|天気は晴|晴れですね|天気ですね|ご視聴ありがとう|チャンネル登録|おやすみなさい|また明日|明瞭な発話|空文字|文字起こし|音声を文字|翻訳して出力|前置きは禁止|日本語のみ|日本語を話すことができ|字幕)/i;
// Require kana — real Japanese utterances almost always contain hiragana/katakana,
// while Chinese / English ASR hallucinations do not.
const JP_CHAR_RE = /[぀-ヿ]/;
function isAsrNoise(text: string | null | undefined): boolean {
  const t = (text || "").trim();
  if (!t) return true;
  if (ASR_NOISE_RE.test(t)) return true;
  // Japanese-only product: a transcript with zero Japanese characters is an ASR
  // hallucination (silence/echo transcribed as English), not a real user utterance.
  if (!JP_CHAR_RE.test(t)) return true;
  return false;
}
// Acoustic echo / self-hearing: aria's own TTS, played on speakers, gets picked up by the
// mic and transcribed as a fake "customer" turn. A real human never echoes his exact words,
// so a transcript that is largely contained in what aria just said (or vice-versa), or that
// overlaps it heavily, is echo — not a real utterance. The caller only applies this while
// his audio could still be playing, so genuine barge-in with DIFFERENT words is unaffected.
const ECHO_WINDOW_MS = 12000;
// speech.ended fires at SYNTHESIS completion, which on the edge path lands well AHEAD of the
// audio actually finishing in the WebRTC pipeline (synthesis is much faster than speaking).
// Keeping aria flagged "speaking" only until speech.ended re-opened the mic mid-playback, so
// his own tail audio got re-captured. Hold the flag for the estimated remaining PLAYBACK,
// sized from the utterance's character count.
const SPEECH_MS_PER_CHAR = 130;
const SPEECH_TAIL_FLOOR_MS = 500;
const SPEECH_TAIL_CAP_MS = 15000;
function normForEcho(s: string): string {
  return (s || "").toLowerCase().replace(/[^0-9a-z぀-ヿ一-鿿]/g, "");
}
function isEchoOf(text: string, spoken: string): boolean {
  const a = normForEcho(text);
  const b = normForEcho(spoken);
  if (a.length < 4 || b.length < 4) return false;
  if (b.includes(a) || a.includes(b)) return true; // a clean fragment of his own line
  // Fuzzy: ASR may render his TTS slightly differently. Compare character bigram overlap.
  const grams = (s: string) => {
    const out = new Set<string>();
    for (let i = 0; i < s.length - 1; i++) out.add(s.slice(i, i + 2));
    return out;
  };
  const ga = grams(a);
  const gb = grams(b);
  let inter = 0;
  for (const g of ga) if (gb.has(g)) inter++;
  const dice = (2 * inter) / (ga.size + gb.size || 1);
  return dice >= 0.6;
}
const LEGACY_FASTLIVEPORTRAIT_DEFAULT_CONFIG: FasterLivePortraitConfig = {
  head_motion_multiplier: 1.0,
  pose_motion_multiplier: 0.35,
  yaw_multiplier: 0.85,
  pitch_multiplier: 1.0,
  roll_multiplier: 0.85,
  animation_region: "lip",
  expression_multiplier: 1.0,
  mouth_open_multiplier: 1.0,
  mouth_corner_multiplier: 1.0,
  cheek_jaw_multiplier: 1.0,
  driving_multiplier: 1.0,
  cfg_scale: 4.0,
};
const CONSERVATIVE_FASTLIVEPORTRAIT_DEFAULT_CONFIG: FasterLivePortraitConfig = {
  head_motion_multiplier: 0.3,
  pose_motion_multiplier: 0.35,
  yaw_multiplier: 0.85,
  pitch_multiplier: 1.0,
  roll_multiplier: 0.85,
  animation_region: "lip",
  expression_multiplier: 0.9,
  mouth_open_multiplier: 1.0,
  mouth_corner_multiplier: 1.0,
  cheek_jaw_multiplier: 0.75,
  driving_multiplier: 1.0,
  cfg_scale: 3.0,
};
const INTERMEDIATE_FASTLIVEPORTRAIT_DEFAULT_CONFIG: FasterLivePortraitConfig = {
  head_motion_multiplier: 0.3,
  pose_motion_multiplier: 0.35,
  yaw_multiplier: 0.85,
  pitch_multiplier: 1.0,
  roll_multiplier: 0.85,
  animation_region: "lip",
  expression_multiplier: 1.0,
  mouth_open_multiplier: 1.3,
  mouth_corner_multiplier: 1.0,
  cheek_jaw_multiplier: 1.0,
  driving_multiplier: 1.0,
  cfg_scale: 4.0,
};
const OVERDRIVEN_FASTLIVEPORTRAIT_DEFAULT_CONFIG: FasterLivePortraitConfig = {
  head_motion_multiplier: 0.3,
  pose_motion_multiplier: 0.35,
  yaw_multiplier: 0.85,
  pitch_multiplier: 1.0,
  roll_multiplier: 0.85,
  animation_region: "lip",
  expression_multiplier: 1.05,
  mouth_open_multiplier: 1.5,
  mouth_corner_multiplier: 1.0,
  cheek_jaw_multiplier: 1.0,
  driving_multiplier: 1.0,
  cfg_scale: 5.0,
};

const STT_MODEL_BY_PROVIDER: Record<string, string> = {
  dashscope: "paraformer-realtime-v2",
  sensevoice: "iic/SenseVoiceSmall",
  openrouter: "openai/gpt-audio-mini",
};

const STT_API_KEY_ENV_BY_PROVIDER: Record<string, string> = {
  dashscope: "OPENTALKING_STT_DASHSCOPE_API_KEY",
  openrouter: "OPENTALKING_STT_OPENROUTER_API_KEY",
};

function normalizeAsrProvider(value: string | null | undefined, fallback = "dashscope"): string {
  const provider = (value ?? "").trim();
  return ["dashscope", "sensevoice", "openrouter"].includes(provider) ? provider : fallback;
}

function sttModelForProvider(provider: string): string {
  return STT_MODEL_BY_PROVIDER[normalizeAsrProvider(provider)] ?? "OPENTALKING_STT_MODEL";
}

function sttProviderNeedsApiKey(provider: string): boolean {
  return Boolean(STT_API_KEY_ENV_BY_PROVIDER[normalizeAsrProvider(provider, "dashscope")]);
}

// Pick the ASR provider to use, healing a stale saved choice: if the saved
// provider needs an API key that the backend doesn't have, fall back to the
// backend's configured default provider.
function resolveAsrProvider(saved: string | null | undefined, health: HealthResponse | null): string {
  const backendDefault = normalizeAsrProvider(health?.stt_provider, "dashscope");
  const candidate = normalizeAsrProvider(saved || health?.stt_provider, backendDefault);
  if (sttProviderNeedsApiKey(candidate) && candidate !== backendDefault) {
    const keySet = health?.stt_providers?.[candidate]?.key_set;
    if (keySet !== true) return backendDefault;
  }
  return candidate;
}

function ttsProviderNeedsApiKey(provider: TtsProviderExtended): boolean {
  return provider === "dashscope" || provider === "cosyvoice" || provider === "sambert";
}

// (readStoredAvatarSelection / writeStoredAvatarId removed — avatar is locked.)

function apiErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof ApiError && error.detail) return error.detail;
  if (error instanceof Error && error.message) return error.message;
  return fallback;
}

function validateAudioProviderConfigBeforeStart({
  sttProvider,
  ttsProvider,
  runtimeStatus,
}: {
  sttProvider: string;
  ttsProvider: TtsProviderExtended;
  runtimeStatus: HealthResponse | null;
}): string | null {
  const missing: string[] = [];
  const sttStatus = runtimeStatus?.stt_providers?.[normalizeAsrProvider(sttProvider, "dashscope")];
  const ttsStatus = runtimeStatus?.tts_providers?.[ttsProvider];
  const sttKeySet = sttStatus?.key_set ?? runtimeStatus?.stt_key_set;
  const ttsKeySet = ttsStatus?.key_set ?? runtimeStatus?.tts_key_set;
  if (sttProviderNeedsApiKey(sttProvider) && sttKeySet !== true) {
    const envName = STT_API_KEY_ENV_BY_PROVIDER[normalizeAsrProvider(sttProvider, "dashscope")];
    missing.push(`API 语音识别缺少 ${envName}`);
  }
  if (ttsProviderNeedsApiKey(ttsProvider) && ttsKeySet !== true) {
    missing.push("当前 TTS API 缺少 OPENTALKING_TTS_DASHSCOPE_API_KEY");
  }
  if (missing.length === 0) return null;
  return `${missing.join("；")}。请在后端 .env 配置后重启服务。`;
}

type SpeakAudioResponse = { session_id: string; status: string; text: string };
type SessionRecord = { session_id: string; state?: string };
type PrewarmState = "idle" | "preparing" | "ready" | "failed";
type AvatarPrewarmResponse = {
  avatar_id: string;
  model: string;
  status: "ready" | "failed" | string;
  cache?: { status?: string; frames?: number | null };
  runtime?: { type?: string; cache_hit?: boolean; elapsed_ms?: number };
};
type HealthResponse = {
  status: string;
  tts_provider?: string;
  tts_key_set?: boolean;
  tts_service_url_set?: boolean;
  tts_default_provider?: string;
  tts_enabled_providers?: string[];
  tts_providers?: Record<string, { key_set?: boolean; model?: string; model_dir?: string; service_url_set?: boolean }>;
  stt_provider?: string;
  stt_key_set?: boolean;
  stt_model?: string;
  stt_device?: string;
  stt_default_provider?: string;
  stt_enabled_providers?: string[];
  stt_providers?: Record<string, { key_set?: boolean; model?: string; model_dir?: string; device?: string }>;
};

function sanitizeFasterLivePortraitConfig(raw: unknown): FasterLivePortraitConfig {
  const source = raw && typeof raw === "object" ? raw as Partial<Record<keyof FasterLivePortraitConfig, unknown>> : {};
  const clamp = (key: Exclude<keyof FasterLivePortraitConfig, "animation_region">, min: number, max: number) => {
    const value = Number(source[key] ?? DEFAULT_FASTLIVEPORTRAIT_CONFIG[key]);
    if (!Number.isFinite(value)) return DEFAULT_FASTLIVEPORTRAIT_CONFIG[key];
    return Math.min(max, Math.max(min, value));
  };
  return {
    head_motion_multiplier: clamp("head_motion_multiplier", 0, 4),
    pose_motion_multiplier: clamp("pose_motion_multiplier", 0, 4),
    yaw_multiplier: clamp("yaw_multiplier", 0, 4),
    pitch_multiplier: clamp("pitch_multiplier", 0, 4),
    roll_multiplier: clamp("roll_multiplier", 0, 4),
    animation_region:
      source.animation_region === "all" ||
      source.animation_region === "exp" ||
      source.animation_region === "pose" ||
      source.animation_region === "eyes"
        ? source.animation_region
        : DEFAULT_FASTLIVEPORTRAIT_CONFIG.animation_region,
    expression_multiplier: clamp("expression_multiplier", 0, 4),
    mouth_open_multiplier: clamp("mouth_open_multiplier", 0, 4),
    mouth_corner_multiplier: clamp("mouth_corner_multiplier", 0, 4),
    cheek_jaw_multiplier: clamp("cheek_jaw_multiplier", 0, 4),
    driving_multiplier: clamp("driving_multiplier", 0, 4),
    cfg_scale: clamp("cfg_scale", 0, 10),
  };
}

function sameFasterLivePortraitConfig(a: FasterLivePortraitConfig, b: FasterLivePortraitConfig): boolean {
  return (Object.keys(DEFAULT_FASTLIVEPORTRAIT_CONFIG) as (keyof FasterLivePortraitConfig)[]).every(
    (key) => a[key] === b[key],
  );
}

function readStoredFasterLivePortraitConfig(): FasterLivePortraitConfig {
  try {
    const raw = window.localStorage.getItem(FASTLIVEPORTRAIT_CONFIG_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_FASTLIVEPORTRAIT_CONFIG };
    const parsed = JSON.parse(raw);
    const missingAnimationRegion = !parsed || typeof parsed !== "object" || !("animation_region" in parsed);
    const stored = sanitizeFasterLivePortraitConfig(parsed);
    if (
      missingAnimationRegion ||
      sameFasterLivePortraitConfig(stored, LEGACY_FASTLIVEPORTRAIT_DEFAULT_CONFIG) ||
      sameFasterLivePortraitConfig(stored, CONSERVATIVE_FASTLIVEPORTRAIT_DEFAULT_CONFIG) ||
      sameFasterLivePortraitConfig(stored, INTERMEDIATE_FASTLIVEPORTRAIT_DEFAULT_CONFIG) ||
      sameFasterLivePortraitConfig(stored, OVERDRIVEN_FASTLIVEPORTRAIT_DEFAULT_CONFIG)
    ) {
      window.localStorage.removeItem(FASTLIVEPORTRAIT_CONFIG_STORAGE_KEY);
      return { ...DEFAULT_FASTLIVEPORTRAIT_CONFIG };
    }
    return stored;
  } catch {
    return { ...DEFAULT_FASTLIVEPORTRAIT_CONFIG };
  }
}

/** From Vite env: max bubbles to show (most recent). 0 = show full history. */
function readChatMaxVisible(): number {
  const raw = import.meta.env.VITE_CHAT_MAX_VISIBLE;
  if (raw === undefined || raw === "") return 0;
  const n = Number(raw);
  if (!Number.isFinite(n) || n <= 0) return 0;
  return Math.min(500, Math.floor(n));
}

let msgCounter = 0;
function makeId() {
  return `msg-${++msgCounter}-${Date.now()}`;
}

// (makeToastId moved into ToastContext along with the toast state itself.)

// (pickInitialAvatar / pickInitialModel removed — avatar and model are locked by product policy.)

function isFlashRenderer(model: string): boolean {
  return model === "flashtalk" || model === "flashhead" || model === "fasterliveportrait";
}

function usesCompactSquareStage(model: string): boolean {
  return model === "flashhead";
}

const MODEL_LABELS_FOR_STAGE: Record<string, string> = {
  flashhead: "FlashHead",
  fasterliveportrait: "FasterLivePortrait",
  flashtalk: "FlashTalk",
  mock: "无驱动模式",
  musetalk: "MuseTalk",
  quicktalk: "QuickTalk",
  wav2lip: "Wav2Lip",
};

const PREWARMABLE_MODELS = new Set(["quicktalk", "wav2lip"]);

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function AppContent() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const pcRef = useRef<RTCPeerConnection | null>(null);
  const sessionIdRef = useRef<string | null>(null);
  // Stable conversation id (brain keys role + memory on it); reused across avatar swaps.
  const convIdRef = useRef<string>("");
  // When the user has prior history, resume that conversation (same id + role) on start.
  const resumeConvIdRef = useRef<string | null>(null);
  const resumeRoleRef = useRef<string | null>(null);
  // Role whose avatar we still need to swap to once current speech finishes.
  const pendingSwapRoleRef = useRef<string | null>(null);
  const swapInFlightRef = useRef(false);
  // Late-bound ref to swapToRole (defined below) so the speech.ended handler can
  // trigger the swap only after the bridge line has actually finished speaking.
  const swapToRoleRef = useRef<((role: string) => void) | null>(null);
  const [swappingToRole, setSwappingToRole] = useState<string | null>(null);
  const speakAudioAbortRef = useRef<AbortController | null>(null);
  const ttsPreviewAudioRef = useRef<HTMLAudioElement | null>(null);
  const ttsPreviewUrlRef = useRef<string | null>(null);
  /** Cumulative assistant text for the current speech turn (subtitle.chunk segments). */
  const subtitleAccRef = useRef("");
  /** `messages` id of the in-progress assistant bubble for this turn; cleared on speech.ended. */
  const streamingAssistantMsgIdRef = useRef<string | null>(null);
  /** Local placeholder shown immediately after the user sends text, before worker SSE arrives. */
  const pendingAssistantMsgIdRef = useRef<string | null>(null);
  /** 首帧已进入 WebRTC 后再叠字幕（与口型对齐）；旧版 Worker 无 speech.media_started 时用定时回退 */
  const subtitleMediaReadyRef = useRef(false);
  const subtitleFallbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  /** Consecutive "couldn't hear you" reprompts from the brain; after a couple in a row we
   *  nudge the user to type instead of fighting the mic. Reset on any normal reply. */
  const repromptStreakRef = useRef(0);

  // Data
  const [avatars, setAvatars] = useState<AvatarSummary[]>([]);
  const [models, setModels] = useState<string[]>([]);
  const [modelStatuses, setModelStatuses] = useState<ModelStatus[]>([]);
  // Product policy: single fixed avatar (aria/aria) and single fixed driver model (mock,
  // static image + audio). Users cannot pick either. State vars remain for compatibility
  // with the surrounding code, but the setters are unused.
  const [avatarId, _setAvatarId] = useState(CONSULT_AVATAR_ID);
  const [model, _setModel] = useState("mock");
  const [prewarmByKey, setPrewarmByKey] = useState<Record<string, PrewarmState>>({});
  const prewarmInFlightRef = useRef<Map<string, Promise<boolean>>>(new Map());
  const prewarmSeqRef = useRef(0);
  const [wav2lipPostprocessMode, setWav2lipPostprocessMode] = useState<Wav2LipPostprocessMode>("auto");
  const [fasterliveportraitConfig, setFasterliveportraitConfig] = useState<FasterLivePortraitConfig>(
    readStoredFasterLivePortraitConfig,
  );
  const [fasterliveportraitAppliedConfig, setFasterliveportraitAppliedConfig] = useState<FasterLivePortraitConfig>(
    readStoredFasterLivePortraitConfig,
  );
  const [fasterliveportraitApplying, setFasterliveportraitApplying] = useState(false);

  // Connection
  // Session lifecycle state — owned by <SessionProvider>.
  const {
    connection, setConnection,
    sessionId, setSessionId,
    queueInfo, setQueueInfo,
    expiringCountdown, setExpiringCountdown,
    isSpeaking, setIsSpeaking,
  } = useSession();

  // Chat — `messages` owned by <ConversationProvider>; `isSpeaking` is part of
  // session lifecycle, owned by <SessionProvider> (destructured above).
  const { messages, setMessages } = useConversation();
  // Meeting mode: aria continuously overhears the whole meeting (no click-to-talk),
  // judges who's speaking (我方/客户方) + whether he's addressed, and only fills in when
  // appropriate. Separate toggle so the classic click-to-talk demo is preserved.
  // 会議モード専用。クリック発話モードは廃止し、二モード併存による競合をなくす。
  const meetingMode = true;
  const isSpeakingRef = useRef(false);
  isSpeakingRef.current = isSpeaking;
  /** Guards against overlapping aria replies (a reply is streaming/speaking). */
  const meetingReplyInFlightRef = useRef(false);
  /** Echo guard: the text aria most recently voiced + when, so the mic re-capturing his own
   *  TTS (acoustic self-hearing) can be recognized and dropped instead of re-ingested. */
  const lastSpokenRef = useRef<string>("");
  const lastSpokenAtRef = useRef<number>(0);
  /** When the current avatar utterance's PLAYBACK began (speech.started), used to estimate how
   *  much audio is still playing after speech.ended (synthesis end) so the mic stays gated. */
  const speakStartedAtRef = useRef<number>(0);
  /** Deferred setIsSpeaking(false): holds the flag through the post-synthesis playback tail. */
  const speakEndTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  /** Flag aria as speaking and cancel any pending end-of-playback flip from the previous turn,
   *  so a stale timer can't drop the flag (and re-open the mic) mid-utterance. */
  const beginSpeaking = useCallback(() => {
    if (speakEndTimerRef.current) {
      clearTimeout(speakEndTimerRef.current);
      speakEndTimerRef.current = null;
    }
    setIsSpeaking(true);
  }, []);
  /** speak_if_silence「补位」: pending timer that fires a reply if the pause holds. */
  const silenceReplyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Voice-turn UX: tells the user whose turn it is to speak.
  const [userHearing, setUserHearing] = useState(false); // mic is picking up the user
  // Ref mirror so the「补位」timer can check (without a stale closure) whether a human is
  // mid-utterance right now — guards the race where voice-onset fired during the observe
  // round-trip, before the timer was armed, so the onset-cancel was a no-op.
  const userHearingRef = useRef(false);
  userHearingRef.current = userHearing;
  const [micThinking, setMicThinking] = useState(false);  // utterance sent, awaiting reply
  const thinkingTimerRef = useRef<number | null>(null);
  const armThinking = useCallback((on: boolean) => {
    if (thinkingTimerRef.current !== null) {
      window.clearTimeout(thinkingTimerRef.current);
      thinkingTimerRef.current = null;
    }
    setMicThinking(on);
    if (on) {
      // Safety net: if no speech comes back (e.g. gated/empty reply), don't hang on "考え中".
      thinkingTimerRef.current = window.setTimeout(() => setMicThinking(false), 8000);
    }
  }, []);
  const { currentSubtitle, setCurrentSubtitle } = useSubtitle();
  const [, setRuntimeStatus] = useState<HealthResponse | null>(null);

  const clearSubtitleFallbackTimer = useCallback(() => {
    if (subtitleFallbackTimerRef.current !== null) {
      clearTimeout(subtitleFallbackTimerRef.current);
      subtitleFallbackTimerRef.current = null;
    }
  }, []);

  const flushSubtitleDisplay = useCallback(() => {
    const t = subtitleAccRef.current;
    if (t) setCurrentSubtitle(t);
  }, []);

  const flushSubtitleMessage = useCallback(() => {
    const msgId = streamingAssistantMsgIdRef.current;
    const t = subtitleAccRef.current;
    if (!msgId || !t) return;
    setMessages((prev) =>
      prev.map((m) => (m.id === msgId ? { ...m, text: t } : m)),
    );
  }, []);

  const appendAssistantError = useCallback((message: string) => {
    const normalized = message.startsWith("出错了：") ? message : `出错了：${message}`;
    const msgId = streamingAssistantMsgIdRef.current ?? pendingAssistantMsgIdRef.current;
    streamingAssistantMsgIdRef.current = null;
    pendingAssistantMsgIdRef.current = null;
    subtitleAccRef.current = "";
    subtitleMediaReadyRef.current = false;
    clearSubtitleFallbackTimer();
    setIsSpeaking(false);
    if (msgId) {
      setMessages((prev) =>
        prev.map((m) => (m.id === msgId ? { ...m, text: normalized } : m)),
      );
      return;
    }
    setMessages((prev) => [
      ...prev,
      { id: makeId(), role: "assistant", text: normalized, timestamp: Date.now() },
    ]);
  }, [clearSubtitleFallbackTimer]);

  // UI — booleans persisted as "1"/"0" for back-compat with the old per-setting
  // useEffect blocks. usePersistedState handles read/write/serde behind the scenes.
  const [settingsExpanded, setSettingsExpanded] = usePersistedState<boolean>(
    SETTINGS_DOCK_EXPANDED_KEY,
    false,
    { serialize: (v) => (v ? "1" : "0"), deserialize: (raw) => raw === "1" },
  );
  const [voiceCloneOpen, setVoiceCloneOpen] = useState(false);
  const [promptSaving, setPromptSaving] = useState(false);
  const [panelTab, setPanelTab] = useState<PanelTab>("chat");
  // Conversation history sidebar — owned by <ConversationProvider>.
  const { convList, setConvList, activeConvId, setActiveConvId } = useConversation();
  const [sessionPanelCollapsed, setSessionPanelCollapsed] = usePersistedState<boolean>(
    SESSION_PANEL_COLLAPSED_KEY,
    false,
    { serialize: (v) => (v ? "1" : "0"), deserialize: (raw) => raw === "1" },
  );
  const { toasts, notify, dismissToast } = useToast();
  const [recordingSaving, setRecordingSaving] = useState(false);
  const [ftRecordPhase, setFtRecordPhase] = useState<"idle" | "recording" | "stopped">("idle");
  const [ftRecordBusy, setFtRecordBusy] = useState(false);
  const [offlineBundleBusy, setOfflineBundleBusy] = useState(false);
  const offlineBundleInputRef = useRef<HTMLInputElement>(null);
  const [voiceCatalog, setVoiceCatalog] = useState<VoiceCatalogItem[]>([]);
  const [voiceApplyNotice, setVoiceApplyNotice] = useState<string | null>(null);
  const [ttsPreviewText, setTtsPreviewText] = useState(DEFAULT_TTS_PREVIEW_TEXT);
  const [ttsPreviewing, setTtsPreviewing] = useState(false);
  const selectedModelStatus = modelStatuses.find((item) => item.id === model);
  const selectedModelBadge = modelConnectionBadge(selectedModelStatus, models.includes(model));
  const selectedModelConnected = selectedModelBadge.connected;
  // Persistent user settings — TTS/STT/edge/qwen/LLM-prompt — owned by
  // <SettingsProvider>. The provider also wires localStorage persistence so
  // App.tsx no longer needs per-setting useEffect blocks.
  const {
    ttsProvider, setTtsProvider,
    qwenModel, setQwenModel,
    qwenVoice, setQwenVoice,
    edgeVoice, setEdgeVoice,
    edgeRate, setEdgeRate,
    asrProvider, setAsrProvider,
    llmSystemPrompt, setLlmSystemPrompt,
  } = useSettings();
  const [asrModel, setAsrModel] = useState(STT_MODEL_BY_PROVIDER.dashscope);
  const [activeAsrProvider, setActiveAsrProvider] = useState("");
  // Global TTS speed (edge rate, e.g. "+15%"); read by speak/session callbacks.
  const edgeRateRef = useRef(edgeRate);
  edgeRateRef.current = edgeRate;

  // Which consultant is currently active (drives the voice + on-screen identity).
  const [consultRole, setConsultRole] = useState<string>(DEFAULT_CONSULT_ROLE);
  const consultRoleRef = useRef(consultRole);
  consultRoleRef.current = consultRole;
  const consultVoice = (CONSULT_ROLES[consultRole] ?? CONSULT_ROLES[DEFAULT_CONSULT_ROLE]).voice;
  const consultPitch = (CONSULT_ROLES[consultRole] ?? CONSULT_ROLES[DEFAULT_CONSULT_ROLE]).pitch;

  // (ttsProvider / qwenModel / qwenVoice now destructured above from useSettings().)

  const compactSquareStage = usesCompactSquareStage(model);

  // `notify` / `dismissToast` are now provided by <ToastProvider> via useToast()
  // (see top-of-component destructure). Local copies removed in F1.

  // (docgen / email / book_meeting skills were removed from the brain;
  // the corresponding poll callbacks and download helpers used to live here.)

  useEffect(() => {
    try {
      window.localStorage.setItem(
        FASTLIVEPORTRAIT_CONFIG_STORAGE_KEY,
        JSON.stringify(fasterliveportraitConfig),
      );
    } catch {
      /* ignore */
    }
  }, [fasterliveportraitConfig]);


  // (llmSystemPrompt destructured above from useSettings().)

  const loadVoices = useCallback(async (): Promise<VoiceCatalogItem[]> => {
    try {
      const res = await apiGet<{ items: VoiceCatalogItem[] }>("/voices");
      const items = res.items ?? [];
      setVoiceCatalog(items);
      return items;
    } catch (e) {
      console.warn("Failed to load /voices", e);
      return [];
    }
  }, []);

  const applyClonedVoice = useCallback(async (application: VoiceCloneApplication) => {
    await loadVoices();
    setVoiceCatalog((prev) => {
      if (prev.some((item) => item.provider === application.provider && item.voice_id === application.voice)) {
        return prev;
      }
      return [
        ...prev,
        {
          id: Date.now(),
          user_id: 1,
          provider: application.provider,
          voice_id: application.voice,
          display_label: application.displayLabel,
          target_model: application.model,
          source: "clone",
        },
      ];
    });
    setTtsProvider(application.provider);
    setQwenModel(application.model);
    setQwenVoice(application.voice);
    setVoiceApplyNotice(application.message);
    setVoiceCloneOpen(false);
    notify(application.message, "success");
  }, [loadVoices, notify]);

  const bailianModels = useMemo(() => {
    const base = bailianModelOptions(ttsProvider);
    if (ttsProvider === "dashscope") {
      const ids = new Set(base.map((b) => b.id));
      const extra = QWEN_VOICE_CLONE_TARGET_OPTIONS.filter((o) => !ids.has(o.id));
      return [...base, ...extra];
    }
    return base;
  }, [ttsProvider]);

  const bailianVoices = useMemo(
    () => mergeVoiceCatalogIntoOptions(bailianVoiceOptions(ttsProvider), voiceCatalog, ttsProvider, qwenModel),
    [qwenModel, ttsProvider, voiceCatalog],
  );

  useEffect(() => {
    const mids = bailianModels.map((o) => o.id);
    const vids = bailianVoices.map((o) => o.id);
    setQwenModel((prev) => (mids.includes(prev) ? prev : mids[0] ?? ""));
    if (vids.length === 0) {
      setQwenVoice("");
      return;
    }
    setQwenVoice((prev) => (vids.includes(prev) ? prev : vids[0] ?? ""));
  }, [ttsProvider, bailianModels, bailianVoices]);

  useEffect(() => {
    const opt = bailianVoices.find((o) => o.id === qwenVoice);
    if (opt?.targetModel) {
      setQwenModel(opt.targetModel);
    }
  }, [qwenVoice, bailianVoices]);

  useEffect(() => {
    sessionIdRef.current = sessionId;
  }, [sessionId]);

  useEffect(() => {
    return () => {
      if (ttsPreviewUrlRef.current) {
        URL.revokeObjectURL(ttsPreviewUrlRef.current);
        ttsPreviewUrlRef.current = null;
      }
    };
  }, []);

  // (Persistence useEffects for edge/qwen/tts/asr/llm prompt — 56 lines of
  // boilerplate per-setting — moved into SettingsContext. Each setter now
  // writes through to localStorage automatically.)

  // Note: the transcript is no longer restored from localStorage on load. Each fresh load
  // starts a new conversation; past threads live in the brain and are reachable from the
  // history sidebar. We still mirror the current transcript to localStorage so an
  // accidental mid-session refresh doesn't blank the panel before the user reopens it.
  useEffect(() => {
    try {
      window.localStorage.setItem(MESSAGE_STORAGE_KEY, JSON.stringify(messages));
    } catch (error) {
      console.warn("Failed to persist chat history", error);
    }
  }, [messages]);

  const closePeerConnection = useCallback(() => {
    if (pcRef.current) {
      pcRef.current.close();
      pcRef.current = null;
    }
  }, []);

  const releaseSession = useCallback(async (sid: string, keepalive = false) => {
    try {
      await apiDelete(`/sessions/${sid}`, { keepalive });
    } catch (error) {
      console.warn("Failed to release session", sid, error);
    }
  }, []);

  const resetLiveState = useCallback(
    (clearMessages = false) => {
      closePeerConnection();
      setSessionId(null);
      setActiveAsrProvider("");
      setIsSpeaking(false);
      setQueueInfo(null);
      setExpiringCountdown(null);
      slotAcquiredRef.current = null;
      subtitleAccRef.current = "";
      subtitleMediaReadyRef.current = false;
      clearSubtitleFallbackTimer();
      streamingAssistantMsgIdRef.current = null;
      pendingAssistantMsgIdRef.current = null;
      if (clearMessages) {
        setMessages([]);
      }
    },
    [clearSubtitleFallbackTimer, closePeerConnection],
  );

  const prewarmKey = useCallback((targetAvatarId: string, targetModel: string) => {
    return `${targetModel}:${targetAvatarId}`;
  }, []);

  const requestAvatarPrewarm = useCallback(async (
    targetAvatarId: string,
    targetModel: string,
    options?: { force?: boolean; modelConnected?: boolean },
  ): Promise<boolean> => {
    if (!targetAvatarId || !PREWARMABLE_MODELS.has(targetModel)) return true;
    if (!options?.modelConnected) return false;
    const key = prewarmKey(targetAvatarId, targetModel);
    const current = prewarmByKey[key];
    const inFlight = prewarmInFlightRef.current.get(key);
    if (inFlight) return inFlight;
    if (current === "ready") return true;
    if (current === "failed" && !options?.force) return false;
    const task = (async () => {
      const seq = ++prewarmSeqRef.current;
      setPrewarmByKey((prev) => ({ ...prev, [key]: "preparing" }));
      try {
        const response = await apiPost<AvatarPrewarmResponse>(
          `/avatars/${encodeURIComponent(targetAvatarId)}/prewarm`,
          { model: targetModel },
        );
        const ready = response.status === "ready";
        setPrewarmByKey((prev) => ({
          ...prev,
          [key]: ready ? "ready" : "failed",
        }));
        if (ready && seq === prewarmSeqRef.current) {
          const cacheStatus = response.cache?.status;
          const label = MODEL_LABELS_FOR_STAGE[targetModel] ?? targetModel;
          notify(cacheStatus ? `${label} 已准备：${cacheStatus}` : `${label} 已准备`, "success");
        }
        return ready;
      } catch (error) {
        console.warn("Avatar prewarm failed", error);
        setPrewarmByKey((prev) => ({ ...prev, [key]: "failed" }));
        if (seq === prewarmSeqRef.current) {
          const detail = error instanceof ApiError ? error.detail : null;
          const label = MODEL_LABELS_FOR_STAGE[targetModel] ?? targetModel;
          notify(detail ? `${label} 准备失败：${detail}` : `${label} 准备失败，首次生成会走冷启动。`, "error");
        }
        return false;
      } finally {
        prewarmInFlightRef.current.delete(key);
      }
    })();
    prewarmInFlightRef.current.set(key, task);
    return task;
  }, [notify, prewarmByKey, prewarmKey]);

  const selectedPrewarmState = prewarmByKey[prewarmKey(avatarId, model)] ?? "idle";

  useEffect(() => {
    if (!PREWARMABLE_MODELS.has(model) || !avatarId) return;
    void requestAvatarPrewarm(avatarId, model, { modelConnected: selectedModelConnected });
  }, [avatarId, model, requestAvatarPrewarm, selectedModelConnected]);

  // ---------- Init: fetch avatars & models ----------
  useEffect(() => {
    void (async () => {
      try {
        const [av, mo, health] = await Promise.all([
          apiGet<AvatarSummary[]>("/avatars"),
          apiGet<{ models: string[]; statuses?: ModelStatus[]; default_model?: string | null }>("/models"),
          apiGet<HealthResponse>("/health"),
          loadVoices(),
        ]);
        setRuntimeStatus(health);
        setAvatars(av);
        setModels(mo.models);
        setAsrProvider((prev) => {
          const next = resolveAsrProvider(prev, health);
          setAsrModel(sttModelForProvider(next));
          return next;
        });
        const statuses = mo.statuses ?? mo.models.map((id) => ({ id, connected: true }));
        setModelStatuses(statuses);
        // Consultant product: avatar locked to CONSULT_AVATAR_ID, model locked to "mock".
        // No initial-pick logic — both are fixed at component mount.
      } catch {
        setConnection("error");
      }
    })();
  }, [loadVoices]);

  // Model is locked to "mock" by product policy; no auto-switch.

  // ---------- SSE ----------
  useEffect(() => {
    if (!sessionId) return;
    const stop = connectSse(buildApiUrl(`/sessions/${sessionId}/events`), (ev, data) => {
      if (ev === "session.queued" && data && typeof data === "object") {
        const d = data as { position?: number; message?: string };
        const position = d.position ?? 1;
        const message = d.message ?? "waiting";
        if (position > 0) {
          setConnection("queued");
          setQueueInfo({ position, message });
        } else if (position === 0) {
          // Slot acquired: unblock handleStart to proceed with WebRTC
          slotAcquiredRef.current?.();
          slotAcquiredRef.current = null;
          setConnection("connecting");
          setQueueInfo(null);
        } else {
          // -1: rejected (queue_full or timeout)
          slotAcquiredRef.current = null;
          setConnection("error");
          setQueueInfo({ position, message });
        }
      }
      if (ev === "session.expiring" && data && typeof data === "object") {
        const d = data as { remaining_sec?: number };
        const remaining = d.remaining_sec ?? 60;
        setConnection("expiring");
        setExpiringCountdown(remaining);
        // Start local countdown
        const interval = setInterval(() => {
          setExpiringCountdown((prev) => {
            if (prev === null || prev <= 1) {
              clearInterval(interval);
              return null;
            }
            return prev - 1;
          });
        }, 1000);
      }
      if (ev === "session.expired") {
        // Ignore the old session's close event while swapping the avatar/role.
        if (swapInFlightRef.current) return;
        // Server force-closed the session, reset to idle
        setConnection("idle");
        setExpiringCountdown(null);
        setSessionId(null);
        setActiveAsrProvider("");
        setIsSpeaking(false);
        subtitleAccRef.current = "";
        const orphanId = streamingAssistantMsgIdRef.current;
        const pendingId = pendingAssistantMsgIdRef.current;
        streamingAssistantMsgIdRef.current = null;
        pendingAssistantMsgIdRef.current = null;
        if (orphanId || pendingId) {
          const removeIds = new Set([orphanId, pendingId].filter(Boolean));
          setMessages((prev) => prev.filter((m) => !removeIds.has(m.id)));
        }
      }
      if (ev === "error") {
        const d = data && typeof data === "object" ? (data as { message?: string; code?: string }) : {};
        const detail = d.message || d.code || "语音合成失败，请切换可用音色后重试。";
        appendAssistantError(detail);
        notify(`对话失败：${detail}`, "error");
      }
      if (ev === "speech.started") {
        speakStartedAtRef.current = Date.now();
        beginSpeaking();
        armThinking(false);
        setUserHearing(false);
        subtitleAccRef.current = "";
        subtitleMediaReadyRef.current = false;
        clearSubtitleFallbackTimer();
        setCurrentSubtitle("");
        const staleId = streamingAssistantMsgIdRef.current;
        if (staleId) {
          setMessages((prev) => prev.filter((m) => m.id !== staleId));
          streamingAssistantMsgIdRef.current = null;
        }
        const id = pendingAssistantMsgIdRef.current ?? makeId();
        pendingAssistantMsgIdRef.current = null;
        streamingAssistantMsgIdRef.current = id;
        setMessages((prev) => {
          if (prev.some((m) => m.id === id)) {
            return prev.map((m) => (m.id === id ? { ...m, text: "" } : m));
          }
          return [
            ...prev,
            { id, role: "assistant", text: "", timestamp: Date.now() },
          ];
        });
      }
      if (ev === "speech.media_started") {
        subtitleMediaReadyRef.current = true;
        clearSubtitleFallbackTimer();
        flushSubtitleDisplay();
        flushSubtitleMessage();
      }
      if (ev === "subtitle.chunk" && data && typeof data === "object") {
        const t = (data as { text?: string }).text;
        if (!t) return;
        subtitleAccRef.current += t;
        if (subtitleMediaReadyRef.current) {
          flushSubtitleDisplay();
          flushSubtitleMessage();
        }
      }
      if (ev === "speech.ended") {
        armThinking(false);
        clearSubtitleFallbackTimer();
        const d = data && typeof data === "object" ? (data as { text?: string }) : {};
        const fromEvent = typeof d.text === "string" ? d.text.trim() : "";
        const streamed = subtitleAccRef.current.trim();
        const finalText = fromEvent || streamed;
        // Feed the acoustic-echo guard. The main avatar pipeline (speech.started/ended) never
        // populated lastSpokenRef/lastSpokenAtRef — only the meeting-reply path did — so the
        // mic re-capturing aria's own voice (e.g. his opening self-intro) was transcribed back
        // as a "user" turn and polluted history. Record what he just said and anchor the echo
        // window to NOW (he just finished); the buffered WebRTC tail plays for a beat after
        // this event, so isEchoOf + the 12s window drop that tail instead of trusting it.
        // speech.ended = synthesis done, NOT playback done. Estimate the remaining audio tail
        // from the utterance length and hold the speaking flag (mic stays gated) until it ends,
        // so aria's own tail can't be re-captured. Anchor the echo window to the REAL playback
        // end too. A new speech.started or a manual stop cancels this via beginSpeaking/the
        // interrupt path.
        const estTotalMs = Math.min(
          SPEECH_TAIL_CAP_MS,
          SPEECH_TAIL_FLOOR_MS + finalText.length * SPEECH_MS_PER_CHAR,
        );
        const elapsedMs = speakStartedAtRef.current ? Date.now() - speakStartedAtRef.current : 0;
        const remainingMs = Math.max(0, estTotalMs - elapsedMs);
        if (finalText) {
          lastSpokenRef.current = finalText;
          lastSpokenAtRef.current = Date.now() + remainingMs;
        }
        if (speakEndTimerRef.current) {
          clearTimeout(speakEndTimerRef.current);
          speakEndTimerRef.current = null;
        }
        if (remainingMs > 0) {
          speakEndTimerRef.current = setTimeout(() => {
            speakEndTimerRef.current = null;
            setIsSpeaking(false);
          }, remainingMs);
        } else {
          setIsSpeaking(false);
        }
        const msgId = streamingAssistantMsgIdRef.current;
        streamingAssistantMsgIdRef.current = null;
        subtitleAccRef.current = "";
        if (msgId) {
          if (finalText) {
            setMessages((prev) =>
              prev.map((m) => (m.id === msgId ? { ...m, text: finalText } : m)),
            );
          } else {
            setMessages((prev) => prev.filter((m) => m.id !== msgId));
          }
        } else if (finalText) {
          setMessages((prev) => [
            ...prev,
            { id: makeId(), role: "assistant", text: finalText, timestamp: Date.now() },
          ]);
        }
        // If the brain keeps replying "couldn't catch that" the mic/ASR is fighting the
        // user; after a couple in a row, suggest the text box instead of looping forever.
        if (finalText.includes("うまく聞き取れませんでした")) {
          repromptStreakRef.current += 1;
          if (repromptStreakRef.current >= 2) {
            repromptStreakRef.current = 0;
            notify("うまく聞き取れないようです。下のテキスト入力からも送信できます。", "info");
          }
        } else if (finalText) {
          repromptStreakRef.current = 0;
        }
        subtitleMediaReadyRef.current = false;
        // A role swap was requested mid-turn (bridge line). Now that the bridge has
        // truly finished speaking, schedule the avatar swap. Anchoring to speech.ended
        // (which only fires after speech.started) guarantees the previous person isn't
        // cut off — earlier this was a reactive effect that could fire during the gap
        // before the bridge audio had even started playing. The extra delay covers the
        // buffered WebRTC tail that keeps playing for a beat after speech.ended.
        if (pendingSwapRoleRef.current && !swapInFlightRef.current) {
          const role = pendingSwapRoleRef.current;
          pendingSwapRoleRef.current = null;
          window.setTimeout(() => {
            if (role && !swapInFlightRef.current) swapToRoleRef.current?.(role);
          }, 1200);
        }
      }
      if (ev === "consultant.directive" && data && typeof data === "object") {
        const raw = String((data as { raw?: string }).raw || "").trim();
        if (raw.startsWith("SWITCH_ROLE:")) {
          const role = raw.slice("SWITCH_ROLE:".length).trim();
          if (CONSULT_ROLES[role]) {
            const prevRole = consultRoleRef.current;
            const prevAvatar = CONSULT_ROLES[prevRole]?.avatarId;
            if (CONSULT_ROLES[role].avatarId !== prevAvatar) {
              // Different person: defer the identity change (name + face + voice) until
              // the bridge line finishes, so the receptionist isn't visibly replaced
              // while still speaking. swapToRole flips the nameplate when it runs.
              pendingSwapRoleRef.current = role;
            } else {
              // Same avatar, role context only — safe to update identity immediately.
              setConsultRole(role);
              notify(`${CONSULT_ROLES[role].name}におつなぎしました`, "info");
            }
          }
        }
        // (GENERATE_DOC / DRAFT_EMAIL / TOOL directives are no longer produced by the brain.)
      }
    });
    return stop;
  }, [appendAssistantError, clearSubtitleFallbackTimer, flushSubtitleDisplay, flushSubtitleMessage, notify, sessionId]);

  // Fetch this account's conversation list for the history sidebar (most recent first).
  const refreshConvList = useCallback(async () => {
    try {
      const auth = await ensureAuth();
      const r = await fetch(`${BRAIN_BASE}/users/${auth.uid}/conversations`, {
        headers: brainAuthHeaders(),
      });
      const d = (await r.json()) as { conversations?: ConvSummary[] };
      setConvList(d.conversations ?? []);
    } catch {
      /* brain unavailable — leave the list as-is */
    }
  }, []);

  // On load, populate the history list but DON'T auto-resume: each fresh load starts a
  // new conversation (the previous thread stays available in the sidebar). This keeps
  // threads independent, like a chat app's new-tab behavior.
  useEffect(() => {
    void refreshConvList();
  }, [refreshConvList]);

  // Keep the sidebar current as the conversation grows. A new thread's row + generated
  // title land on the brain a moment after the first turn, so debounce a refresh after
  // the transcript changes rather than fetching on every chunk.
  const msgCount = messages.length;
  useEffect(() => {
    if (msgCount === 0) return;
    const t = window.setTimeout(() => void refreshConvList(), 2000);
    return () => window.clearTimeout(t);
  }, [msgCount, refreshConvList]);

  // Load a past conversation's transcript and arm it as the resume target. Ending any
  // live session first, then dropping to the start screen so the user presses 相談を始める
  // to continue that thread (handleStart consumes resumeConvIdRef).
  const openConversation = useCallback(
    async (conv: ConvSummary) => {
      if (conv.conv_id === activeConvId) return;
      const sid = sessionIdRef.current;
      if (sid) {
        if (!window.confirm("現在のセッションを終了して、この会話を開きます。よろしいですか？")) return;
        await releaseSession(sid);
        resetLiveState(true);
        setConnection("idle");
      }
      try {
        const cr = await fetch(`${BRAIN_BASE}/conversations/${conv.conv_id}`, {
          headers: brainAuthHeaders(),
        });
        const cd = (await cr.json()) as {
          role?: string;
          messages?: { role: string; content: string; ts: number }[];
        };
        const msgs: Message[] = (cd.messages ?? []).map((m) => ({
          id: makeId(),
          role: m.role === "assistant" ? "assistant" : "user",
          text: m.content,
          timestamp: (m.ts ?? 0) * 1000,
        }));
        setMessages(msgs);
        resumeConvIdRef.current = conv.conv_id;
        resumeRoleRef.current = (cd.role || conv.role) ?? null;
        setActiveConvId(conv.conv_id);
        setPanelTab("chat");
      } catch {
        notify("会話の読み込みに失敗しました。", "error");
      }
    },
    [activeConvId, notify, releaseSession, resetLiveState],
  );

  // Start a brand-new conversation: end any live session, clear the transcript and the
  // resume target so the next start mints a fresh conv id.
  const startNewConversation = useCallback(() => {
    const begin = () => {
      resetLiveState(true);
      setConnection("idle");
      setMessages([]);
      resumeConvIdRef.current = null;
      resumeRoleRef.current = null;
      setActiveConvId(null);
      setPanelTab("chat");
      void refreshConvList();
    };
    const sid = sessionIdRef.current;
    if (sid) {
      if (!window.confirm("現在のセッションを終了して、新しい会話を始めます。よろしいですか？")) return;
      void (async () => {
        await releaseSession(sid);
        begin();
      })();
    } else {
      begin();
    }
  }, [refreshConvList, releaseSession, resetLiveState]);

  // Resolves when FlashTalk slot is acquired (session.queued position=0)
  const slotAcquiredRef = useRef<(() => void) | null>(null);

  const waitForSessionReady = useCallback(async (sid: string, timeoutMs = 180_000) => {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const rec = await apiGet<SessionRecord>(`/sessions/${sid}`);
      if (rec.state === "worker_ready" || rec.state === "ready" || rec.state === "speaking") {
        return;
      }
      if (rec.state === "error" || rec.state === "closed") {
        throw new Error(`Session ${rec.state}`);
      }
      await wait(750);
    }
    throw new Error("Session init wait timeout");
  }, []);

  // ---------- Actions ----------
  const handleStart = useCallback(async () => {
    if (!videoRef.current) return;
    const lockedAsrProvider = normalizeAsrProvider(asrProvider, "dashscope");
    let latestRuntimeStatus: HealthResponse | null = null;
    try {
      latestRuntimeStatus = await apiGet<HealthResponse>("/health");
      setRuntimeStatus(latestRuntimeStatus);
    } catch (error) {
      console.warn("Failed to refresh runtime status before start", error);
    }

    const startBlockReason = validateAudioProviderConfigBeforeStart({
      sttProvider: lockedAsrProvider,
      ttsProvider,
      runtimeStatus: latestRuntimeStatus,
    });
    if (startBlockReason) {
      notify(startBlockReason, "error");
      setSettingsExpanded(true);
      return;
    }

    if (PREWARMABLE_MODELS.has(model) && selectedModelConnected && selectedPrewarmState !== "ready") {
      const ready = await requestAvatarPrewarm(avatarId, model, { force: true, modelConnected: selectedModelConnected });
      if (!ready) return;
    }

    const previousSessionId = sessionIdRef.current;
    if (previousSessionId) {
      await releaseSession(previousSessionId);
      resetLiveState();
    }

    // Ensure we hold a capability token before the marker (and later brain calls) need it.
    try {
      await ensureAuth();
    } catch {
      notify("接続の準備に失敗しました。ネットワークをご確認のうえ、もう一度お試しください。", "error");
      setConnection("idle");
      return;
    }

    setAsrProvider(lockedAsrProvider);
    setActiveAsrProvider(lockedAsrProvider);
    setAsrModel(sttModelForProvider(lockedAsrProvider));
    setConnection("connecting");
    setQueueInfo(null);
    let createdSessionId: string | null = null;
    // Stable conversation id for this consult; the OpenTalking brain keys role +
    // memory on it. Role starts at reception and is tracked server-side by the brain.
    // Resume the account's prior conversation (same id, role, face) if there is one,
    // so the brain continues with full memory; otherwise start a fresh conversation.
    const resumeConv = resumeConvIdRef.current;
    const startRole =
      resumeConv && resumeRoleRef.current && CONSULT_ROLES[resumeRoleRef.current]
        ? resumeRoleRef.current
        : DEFAULT_CONSULT_ROLE;
    resumeConvIdRef.current = null; // only resume once per load
    const convId =
      resumeConv ||
      (typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : `c_${Date.now()}_${Math.random().toString(36).slice(2)}`);
    convIdRef.current = convId;
    setActiveConvId(convId);
    pendingSwapRoleRef.current = null;
    setSwappingToRole(null);
    setConsultRole(startRole);
    consultRoleRef.current = startRole;
    try {
      const created = await apiPost<CreateSessionResponse>("/sessions", {
        avatar_id: CONSULT_ROLES[startRole]?.avatarId || avatarId,
        model,
        llm_system_prompt: `[[ROLE:${startRole}|CONV:${convId}|UID:${getToken()}]]`,
        tts_provider: "edge",
        stt_provider: lockedAsrProvider,
        // Consultant starts at the receptionist (or the resumed role); voice is per-role.
        tts_voice: CONSULT_ROLES[startRole].voice,
        tts_rate: edgeRate || undefined,
        wav2lip_postprocess_mode:
          model === "wav2lip" && wav2lipPostprocessMode !== "auto" ? wav2lipPostprocessMode : undefined,
        fasterliveportrait_config:
          model === "fasterliveportrait" ? fasterliveportraitConfig : undefined,
      });
      createdSessionId = created.session_id;
      setSessionId(created.session_id);
      if (model === "fasterliveportrait") {
        setFasterliveportraitAppliedConfig(fasterliveportraitConfig);
      }

      // Some backends return before the heavy model/avatar prepare is complete.
      if (created.status === "queued" || created.status === "initializing") {
        setConnection(created.status === "queued" ? "queued" : "connecting");
        try {
          const qs = await apiGet<{ slot_occupied: boolean; queue_size: number }>("/queue/status");
          if (created.status === "queued" && qs.slot_occupied) {
            setConnection("queued");
            setQueueInfo({ position: qs.queue_size, message: "waiting" });
          }
        } catch { /* ignore, SSE/polling will update */ }

        await Promise.race([
          waitForSessionReady(created.session_id),
          new Promise<void>((resolve, reject) => {
            slotAcquiredRef.current = resolve;
            const timer = setTimeout(() => {
              slotAcquiredRef.current = null;
              reject(new Error("Session init wait timeout"));
            }, 360_000);
            const origResolve = resolve;
            slotAcquiredRef.current = () => { clearTimeout(timer); origResolve(); };
          }),
        ]);
        slotAcquiredRef.current = null;
        setConnection("connecting");
        setQueueInfo(null);
      }

      closePeerConnection();
      const pc = await startPlayback(created.session_id, videoRef.current!);
      pcRef.current = pc;
      setActiveAsrProvider(lockedAsrProvider);
      // Playback starts after async SDP negotiation, i.e. outside the original
      // click gesture, so the browser may keep WebRTC audio muted. Unmute now
      // (best effort) and again on the next user interaction, which always works.
      const liveVideoEl = videoRef.current!;
      const unmuteOnGesture = () => {
        liveVideoEl.muted = false;
        void liveVideoEl.play().catch(() => {});
        window.removeEventListener("pointerdown", unmuteOnGesture);
        window.removeEventListener("keydown", unmuteOnGesture);
      };
      liveVideoEl.muted = false;
      void liveVideoEl.play().catch(() => {});
      window.addEventListener("pointerdown", unmuteOnGesture);
      window.addEventListener("keydown", unmuteOnGesture);
      setConnection("live");
      await apiPost(`/sessions/${created.session_id}/start`, {});
      notify("接続しました。テキストまたは音声でご相談ください。", "success");
    } catch (error) {
      if (createdSessionId) {
        await releaseSession(createdSessionId);
      }
      resetLiveState();
      console.warn("Failed to start session", error);
      setConnection("error");
      const detail = error instanceof ApiError ? error.detail : null;
      const msg = detail
        ? `启动会话失败：${detail}`
        : "启动会话失败，请稍后重试或查看后端日志。";
      notify(msg, "error");
    }
  }, [
    asrProvider,
    avatarId,
    closePeerConnection,
    edgeVoice,
    edgeRate,
    llmSystemPrompt,
    model,
    notify,
    qwenVoice,
    releaseSession,
    requestAvatarPrewarm,
    resetLiveState,
    selectedModelConnected,
    selectedPrewarmState,
    ttsProvider,
    waitForSessionReady,
    fasterliveportraitConfig,
    wav2lipPostprocessMode,
  ]);

  // Real "person change": recreate the session with the role's avatar + voice, reusing
  // the same conversation id so the brain keeps role + memory. The backend has no live
  // avatar-swap, so we tear down and rebuild WebRTC behind a transition overlay.
  const swapToRole = useCallback(async (role: string) => {
    const cfg = CONSULT_ROLES[role];
    const vid = videoRef.current;
    if (!cfg || !vid || !convIdRef.current || swapInFlightRef.current) return;
    swapInFlightRef.current = true;
    // The bridge line has finished; now flip the on-screen identity together with the
    // face/voice swap so name, face and voice all change at the same moment.
    setConsultRole(role);
    notify(`${cfg.name}におつなぎしました`, "info");
    setSwappingToRole(role);
    const asr = activeAsrProvider || normalizeAsrProvider(asrProvider, "dashscope");
    const oldSid = sessionIdRef.current;
    let newSid: string | null = null;
    try {
      // Free the worker slot before creating the replacement (single-slot backends).
      closePeerConnection();
      if (oldSid) await releaseSession(oldSid);
      if (PREWARMABLE_MODELS.has(model) && selectedModelConnected) {
        await requestAvatarPrewarm(cfg.avatarId, model, { force: true, modelConnected: selectedModelConnected });
      }
      const created = await apiPost<CreateSessionResponse>("/sessions", {
        avatar_id: cfg.avatarId,
        model,
        llm_system_prompt: `[[ROLE:${role}|CONV:${convIdRef.current}|UID:${getToken()}]]`,
        tts_provider: "edge",
        stt_provider: asr,
        tts_voice: cfg.voice,
        tts_rate: edgeRateRef.current || undefined,
        wav2lip_postprocess_mode:
          model === "wav2lip" && wav2lipPostprocessMode !== "auto" ? wav2lipPostprocessMode : undefined,
        fasterliveportrait_config: model === "fasterliveportrait" ? fasterliveportraitConfig : undefined,
      });
      newSid = created.session_id;
      sessionIdRef.current = created.session_id; // point all refs at the new session immediately
      if (created.status === "queued" || created.status === "initializing") {
        await waitForSessionReady(created.session_id);
      }
      const pc = await startPlayback(created.session_id, vid);
      pcRef.current = pc;
      vid.muted = false;
      void vid.play().catch(() => {});
      setSessionId(created.session_id);
      await apiPost(`/sessions/${created.session_id}/start`, {});
      setConnection("live");
      // The new specialist introduces themselves + answers the pending question,
      // now on the new face and voice, so the user clearly sees the handoff.
      const introId = makeId();
      pendingAssistantMsgIdRef.current = introId;
      beginSpeaking();
      setMessages((prev) => [
        ...prev,
        { id: introId, role: "assistant", text: "…", timestamp: Date.now() },
      ]);
      void apiPost(`/sessions/${created.session_id}/speak`, {
        text: HANDOFF_INTRO,
        voice: cfg.voice,
        tts_provider: "edge",
        tts_rate: edgeRateRef.current || undefined,
        tts_pitch: cfg.pitch || undefined,
      }).catch((err) => console.warn("handoff intro speak failed", err));
    } catch (error) {
      console.warn("avatar swap failed", error);
      if (newSid) void releaseSession(newSid);
      // The old session was already torn down to free the worker slot, so there is nothing
      // to fall back to. Clear the half-built session instead of leaving a frozen "live"
      // avatar, and surface a reconnectable error state.
      sessionIdRef.current = null;
      resetLiveState();
      setConnection("error");
      notify("担当者の切り替えに失敗しました。もう一度接続してください。", "error");
    } finally {
      setSwappingToRole(null);
      swapInFlightRef.current = false;
    }
  }, [
    activeAsrProvider,
    asrProvider,
    closePeerConnection,
    fasterliveportraitConfig,
    model,
    notify,
    releaseSession,
    requestAvatarPrewarm,
    resetLiveState,
    selectedModelConnected,
    waitForSessionReady,
    wav2lipPostprocessMode,
  ]);

  // The avatar swap is triggered from the speech.ended handler (after the bridge line
  // has actually finished), so the previous person is never cut off. Bind the ref here.
  swapToRoleRef.current = swapToRole;

  const handleFasterLivePortraitConfigChange = useCallback((config: FasterLivePortraitConfig) => {
    setFasterliveportraitConfig(sanitizeFasterLivePortraitConfig(config));
  }, []);

  const handleResetFasterLivePortraitConfig = useCallback(() => {
    setFasterliveportraitConfig({ ...DEFAULT_FASTLIVEPORTRAIT_CONFIG });
  }, []);

  const handleApplyFasterLivePortraitConfig = useCallback(async () => {
    const next = sanitizeFasterLivePortraitConfig(fasterliveportraitConfig);
    setFasterliveportraitConfig(next);
    const sid = sessionIdRef.current;
    if (model !== "fasterliveportrait" || !sid || connection === "idle" || connection === "error") {
      setFasterliveportraitAppliedConfig(next);
      notify("FasterLivePortrait 配置已保存，下次启动生效。", "success");
      return;
    }
    setFasterliveportraitApplying(true);
    try {
      await apiPost(`/sessions/${sid}/fasterliveportrait-config`, next);
      setFasterliveportraitAppliedConfig(next);
      notify("FasterLivePortrait 参数已应用，下一段音频块生效。", "success");
    } catch (error) {
      console.warn("Failed to update FasterLivePortrait config", error);
      const detail = error instanceof ApiError ? error.detail : null;
      notify(detail ? `应用参数失败：${detail}` : "应用参数失败，请查看后端日志。", "error");
    } finally {
      setFasterliveportraitApplying(false);
    }
  }, [connection, fasterliveportraitConfig, model, notify]);

  const handleSavePrompt = useCallback(async () => {
    setPromptSaving(true);
    try {
      await apiPost("/sessions/customize/prompt", {
        avatar_id: avatarId,
        llm_system_prompt: llmSystemPrompt,
      });
      const sid = sessionIdRef.current;
      if (sid) await releaseSession(sid);
      resetLiveState(true);
      setConnection("idle");
      notify("System Prompt 已保存，页面即将刷新并在新会话生效。", "success");
      window.setTimeout(() => window.location.reload(), 900);
    } catch (e) {
      console.warn("save prompt failed", e);
      notify("保存 Prompt 失败，请查看后端日志。", "error");
    } finally {
      setPromptSaving(false);
    }
  }, [avatarId, llmSystemPrompt, notify, releaseSession, resetLiveState]);

  // (handleCreateCustomAvatar / handleDeleteAvatar were removed along with the avatar
  // selection stage — product policy is single fixed avatar.)

  const handleReturnToAvatarSelection = useCallback(() => {
    if (!window.confirm("現在のセッションを終了します。よろしいですか？")) return;
    void (async () => {
      const sid = sessionIdRef.current;
      if (sid) {
        await releaseSession(sid);
      }
      resetLiveState(true);
      setConnection("idle");
      void refreshConvList();
    })();
  }, [avatars, refreshConvList, releaseSession, resetLiveState]);

  const handlePreviewTts = useCallback(async () => {
    const text = ttsPreviewText.trim();
    if (!text) {
      notify("先输入一句试听文本。", "info");
      return;
    }
    setTtsPreviewing(true);
    try {
      const voice = isEdgeTts(ttsProvider) ? edgeVoice : ttsProvider === "sambert" ? "" : qwenVoice;
      if (!isEdgeTts(ttsProvider) && ttsProvider !== "sambert" && !voice.trim()) {
        notify("当前模型没有可用音色，请先复刻音色或切换模型。", "info");
        return;
      }
      const blob = await requestTTSPreview(
        buildTTSPreviewPayload({
          text,
          voice,
          provider: ttsProvider,
          model: qwenModel,
        }),
      );
      if (ttsPreviewUrlRef.current) {
        URL.revokeObjectURL(ttsPreviewUrlRef.current);
      }
      const url = URL.createObjectURL(blob);
      ttsPreviewUrlRef.current = url;
      const audio = ttsPreviewAudioRef.current ?? new Audio();
      ttsPreviewAudioRef.current = audio;
      audio.src = url;
      await audio.play();
      notify("正在播放试听音频。", "success");
    } catch (e) {
      console.warn("tts preview failed", e);
      notify("试听失败，请确认音色、模型和后端密钥配置。", "error");
    } finally {
      setTtsPreviewing(false);
    }
  }, [edgeVoice, notify, qwenModel, qwenVoice, ttsPreviewText, ttsProvider]);

  const handleSend = useCallback(
    (text: string) => {
      if (!sessionId || !text) return;
      const pendingId = makeId();
      const activeAssistantId = streamingAssistantMsgIdRef.current;
      const previousPendingId = pendingAssistantMsgIdRef.current;
      pendingAssistantMsgIdRef.current = pendingId;
      beginSpeaking();
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== previousPendingId && m.id !== activeAssistantId),
        { id: makeId(), role: "user", text, timestamp: Date.now() },
        { id: pendingId, role: "assistant", text: "音声を合成しています…", timestamp: Date.now() },
      ]);
      if (isSpeaking) {
        void apiPost(`/sessions/${sessionId}/interrupt`, {}).catch(() => {});
      }
      const role = CONSULT_ROLES[consultRoleRef.current] ?? CONSULT_ROLES[DEFAULT_CONSULT_ROLE];
      const payload = {
        text,
        voice: role.voice,
        tts_provider: "edge",
        tts_rate: edgeRateRef.current || undefined,
        tts_pitch: role.pitch || undefined,
      };
      void apiPost(`/sessions/${sessionId}/speak`, payload).catch((err) => {
        console.warn("speak failed", err);
        const detail = apiErrorMessage(err, "セッションが接続中かご確認ください。");
        appendAssistantError(`送信に失敗しました：${detail}`);
        notify(`送信に失敗しました：${detail}`, "error");
      });
    },
    [appendAssistantError, isSpeaking, notify, sessionId],
  );

  /** 流式 STT（WebSocket PCM）成功后仅追加本地消息（speak 已由后端入队） */
  const handleSpeakAudioStreamResult = useCallback(({ text }: { text: string }) => {
    if (isAsrNoise(text)) return; // drop silence/refusal hallucinations
    setUserHearing(false);
    armThinking(true); // real utterance recognized → waiting for the reply
    setMessages((prev) => [
      ...prev,
      { id: makeId(), role: "user", text, timestamp: Date.now() },
    ]);
  }, [armThinking]);

  const handleSpeakAudioStreamError = useCallback((message: string) => {
    setUserHearing(false);
    armThinking(false);
    // Benign "no speech / couldn't hear" outcomes are silent — never a chat bubble.
    if (isAsrNoise(message)) return;
    notify("音声認識に失敗しました。もう一度お試しください。", "error");
  }, [notify, armThinking]);

  const handleSpeakAudio = useCallback(
    async (blob: Blob) => {
      if (!sessionId) return;
      speakAudioAbortRef.current?.abort();
      const ac = new AbortController();
      speakAudioAbortRef.current = ac;
      const role = CONSULT_ROLES[consultRoleRef.current] ?? CONSULT_ROLES[DEFAULT_CONSULT_ROLE];
      const fd = new FormData();
      fd.append("file", blob, "speech.webm");
      fd.append("voice", role.voice);
      fd.append("tts_provider", "edge");
      if (edgeRateRef.current) fd.append("tts_rate", edgeRateRef.current);
      if (role.pitch) fd.append("tts_pitch", role.pitch);
      fd.append("stt_provider", activeAsrProvider || normalizeAsrProvider(asrProvider, "dashscope"));
      try {
        const res = await apiPostForm<SpeakAudioResponse>(
          `/sessions/${sessionId}/speak_audio`,
          fd,
          { signal: ac.signal },
        );
        if (isAsrNoise(res.text)) return; // drop silence/refusal hallucinations
        setUserHearing(false);
        armThinking(true); // real utterance recognized → waiting for the reply
        setMessages((prev) => [
          ...prev,
          { id: makeId(), role: "user", text: res.text, timestamp: Date.now() },
        ]);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") return;
        // 勿将 connection 置为 error，否则会重新出现「开始 Demo」全屏遮罩
        console.warn("speak_audio failed", error);
        armThinking(false);
        setUserHearing(false);
        const detail = apiErrorMessage(error, "");
        if (isAsrNoise(detail)) return; // benign "no speech" — stay silent
        notify("音声認識に失敗しました。もう一度お試しください。", "error");
      } finally {
        if (speakAudioAbortRef.current === ac) {
          speakAudioAbortRef.current = null;
        }
      }
    },
    [activeAsrProvider, appendAssistantError, asrProvider, notify, sessionId, armThinking],
  );

  const handleInterrupt = useCallback(() => {
    speakAudioAbortRef.current?.abort();
    armThinking(false);
    setUserHearing(false);
    if (!sessionId) return;
    void apiPost(`/sessions/${sessionId}/interrupt`, {}).catch(() => {});
  }, [sessionId, armThinking]);

  // ── Meeting mode: continuous-overhear turn controller ─────────────────────────
  /** Cancel a pending「补位」reply (someone took the turn, or we're tearing down). */
  const cancelSilenceReply = useCallback(() => {
    if (silenceReplyTimerRef.current !== null) {
      clearTimeout(silenceReplyTimerRef.current);
      silenceReplyTimerRef.current = null;
    }
  }, []);

  /** Stream aria's reply to the latest recorded utterance (brain decides content), then
   *  hand the full text to the worker so the avatar voices it. Guarded against overlap. */
  const meetingReply = useCallback(async () => {
    const sid = sessionIdRef.current;
    if (!sid || meetingReplyInFlightRef.current) return;
    meetingReplyInFlightRef.current = true;
    armThinking(true);
    try {
      const resp = await fetch(`${BRAIN_BASE}/meeting/reply`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...brainAuthHeaders() },
        body: JSON.stringify({ conv: convIdRef.current, token: getToken() }),
      });
      if (!resp.ok || !resp.body) return;
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let acc = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() ?? "";
        for (const ln of lines) {
          const s = ln.trim();
          if (!s.startsWith("data:")) continue;
          const payload = s.slice(5).trim();
          if (!payload || payload === "[DONE]") continue;
          try {
            const j = JSON.parse(payload) as {
              choices?: { delta?: { content?: string } }[];
            };
            const piece = j.choices?.[0]?.delta?.content ?? "";
            if (piece) acc += piece;
          } catch {
            /* ignore non-JSON keepalive */
          }
        }
      }
      const spoken = acc.trim();
      if (!spoken) return;
      // Don't render the bubble here — the worker's speak pipeline (speech.started /
      // subtitle.chunk / speech.ended) renders + fills the assistant bubble itself, exactly
      // like the click-to-talk path. Adding it manually here produced a duplicate.
      const role = CONSULT_ROLES[consultRoleRef.current] ?? CONSULT_ROLES[DEFAULT_CONSULT_ROLE];
      lastSpokenRef.current = spoken;
      lastSpokenAtRef.current = Date.now();
      beginSpeaking();
      await apiPost(`/sessions/${sid}/speak`, {
        text: spoken,
        voice: role.voice,
        tts_provider: "edge",
        tts_rate: edgeRateRef.current || undefined,
        tts_pitch: role.pitch || undefined,
        raw: true,
      });
    } catch (err) {
      console.warn("meeting reply failed", err);
    } finally {
      meetingReplyInFlightRef.current = false;
      armThinking(false);
    }
  }, [armThinking]);

  /** One overheard utterance: STT-only → brain judges (side/topic/addressed/action) →
   *  record + display; act per the turn-taking action. Resolves after the judgment so the
   *  mic resumes quickly — any reply runs detached (and pauses the mic via isSpeaking). */
  const handleMeetingSegment = useCallback(
    async (blob: Blob) => {
      const sid = sessionIdRef.current;
      if (!sid) return;
      // Timestamp the moment the segment closed (≈ when the speaker stopped), used below as
      // the reference point for the acoustic-echo window.
      const segClosedAt = Date.now();
      // Was aria's audio (possibly) still playing when this segment closed? If so, a transcript
      // matching his own words is acoustic echo, not a real speaker. Captured BEFORE the STT
      // round-trip so the flag reflects the moment of capture, not after isSpeaking has flipped.
      const echoSuspect =
        isSpeakingRef.current || segClosedAt - lastSpokenAtRef.current < ECHO_WINDOW_MS;
      // A new utterance began → defer any pending「补位」reply (someone's taking the turn).
      cancelSilenceReply();
      setUserHearing(false);

      // 1) STT only — never triggers the avatar.
      let text = "";
      try {
        const fd = new FormData();
        fd.append("file", blob, "speech.webm");
        fd.append("stt_provider", activeAsrProvider || normalizeAsrProvider(asrProvider, "dashscope"));
        const res = await apiPostForm<{ text: string }>(`/sessions/${sid}/transcribe`, fd);
        text = (res.text ?? "").trim();
        console.info(`[meeting] transcribe → ${text ? JSON.stringify(text) : "(空)"}`);
      } catch (err) {
        console.warn("[meeting] DROPPED at transcribe: request failed", err);
        return;
      }
      if (!text) {
        console.warn("[meeting] DROPPED: transcribe returned empty (STT 听成空)");
        return;
      }
      if (isAsrNoise(text)) {
        console.warn(`[meeting] DROPPED at isAsrNoise: 被前端噪声/幻觉过滤 → ${JSON.stringify(text)}`);
        return;
      }
      if (echoSuspect && isEchoOf(text, lastSpokenRef.current)) {
        console.warn(`[meeting] DROPPED at echo-guard: aria自听回声 → ${JSON.stringify(text)}`);
        return;
      }

      // 2) Show the raw transcript IMMEDIATELY (perceived latency: don't make the user wait
      // for the labeling round trip before seeing their own words). We reconcile this same
      // bubble once observe returns — patching the corrected text + camp tag, or removing it
      // if it turns out to be filler/noise.
      const msgId = makeId();
      setMessages((prev) => [
        ...prev,
        {
          id: msgId,
          role: "user",
          text,
          timestamp: Date.now(),
          side: "unknown",
        },
      ]);

      // 3) Brain judges + records the turn (with ASR correction baked in). We use the folded
      //    `with_reply` stream: the brain returns the label first and — only on speak_now —
      //    continues straight into aria's reply in the SAME response. That removes the second
      //    /meeting/reply round-trip (and a duplicate hydrate) from the most latency-sensitive
      //    path. The deferred action (speak_if_silence) just gets the label and arms a timer.
      type MeetingLabel = {
        text?: string;
        side?: "ours" | "customer" | "unknown";
        topic_kind?: string;
        action?: string;
      };
      let label: MeetingLabel | null = null;
      let replyAcc = "";
      let speakingNow = false; // saw speak_now → we own the in-flight + thinking flags
      try {
        const r = await fetch(`${BRAIN_BASE}/meeting/observe`, {
          method: "POST",
          headers: { "Content-Type": "application/json", ...brainAuthHeaders() },
          body: JSON.stringify({ conv: convIdRef.current, text, token: getToken(), with_reply: true }),
        });
        if (!r.ok || !r.body) {
          console.warn("[meeting] observe failed (保留原始气泡)");
          return; // keep the provisional bubble rather than dropping it
        }
        const reader = r.body.getReader();
        const dec = new TextDecoder();
        let buf = "";
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() ?? "";
          for (const ln of lines) {
            const s = ln.trim();
            if (!s.startsWith("data:")) continue;
            const payload = s.slice(5).trim();
            if (!payload || payload === "[DONE]") continue;
            let j: {
              meeting_label?: MeetingLabel;
              choices?: { delta?: { content?: string } }[];
            };
            try {
              j = JSON.parse(payload);
            } catch {
              continue; // ignore non-JSON keepalive
            }
            if (j.meeting_label) {
              label = j.meeting_label;
              console.info(
                `[meeting] observe → side=${label?.side} topic=${label?.topic_kind} action=${label?.action} text=${JSON.stringify(label?.text)}`,
              );
              if (label?.topic_kind === "noise") {
                // filler / not worth recording → remove the provisional bubble
                console.warn(`[meeting] REMOVED at observe-noise: brain 判定为噪声 → ${JSON.stringify(text)}`);
                setMessages((prev) => prev.filter((m) => m.id !== msgId));
                continue; // server will close after the label; no reply follows
              }
              // 3b) Reconcile the provisional bubble with corrected text + camp tag.
              const shown = (label?.text || text).trim();
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === msgId ? { ...m, text: shown, side: label?.side ?? "unknown" } : m,
                ),
              );
              if (label?.action === "speak_now" && !meetingReplyInFlightRef.current) {
                // Claim the turn so a deferred reply can't also fire while we stream this one.
                speakingNow = true;
                meetingReplyInFlightRef.current = true;
                armThinking(true);
              }
              continue;
            }
            // Reply token — only arrives on the speak_now path of the folded stream.
            const piece = j.choices?.[0]?.delta?.content ?? "";
            if (piece && speakingNow) replyAcc += piece;
          }
        }
      } catch (err) {
        console.warn("[meeting] observe/reply failed (保留原始气泡)", err);
        if (speakingNow) {
          meetingReplyInFlightRef.current = false;
          armThinking(false);
        }
        return;
      }
      if (!label) return; // stream ended without a label → keep provisional bubble

      // 4a) speak_now: the reply already streamed in above — voice it now.
      if (speakingNow) {
        const spoken = replyAcc.trim();
        try {
          if (spoken) {
            const role = CONSULT_ROLES[consultRoleRef.current] ?? CONSULT_ROLES[DEFAULT_CONSULT_ROLE];
            lastSpokenRef.current = spoken;
            lastSpokenAtRef.current = Date.now();
            beginSpeaking();
            await apiPost(`/sessions/${sid}/speak`, {
              text: spoken,
              voice: role.voice,
              tts_provider: "edge",
              tts_rate: edgeRateRef.current || undefined,
              tts_pitch: role.pitch || undefined,
              raw: true,
            });
          }
        } catch (err) {
          console.warn("meeting reply failed", err);
        } finally {
          meetingReplyInFlightRef.current = false;
          armThinking(false);
        }
        return;
      }
      if (label.topic_kind === "noise") return; // bubble already removed above

      // 4b) Turn-taking for deferred actions: WHEN (if ever) aria speaks.
      if (label.action === "speak_if_silence") {
        // Customer question not yet answered → wait out a SHORT pause to confirm the speaker
        // actually finished (not just a thinking gap). Any new segment cancels this, so a
        // rambling, fragment-by-fragment turn coalesces into one reply instead of aria cutting
        // in on each piece. This is the "don't answer before they've finished" guard.
        cancelSilenceReply();
        silenceReplyTimerRef.current = setTimeout(() => {
          silenceReplyTimerRef.current = null;
          // Stand down if someone is talking right now (onset fired during the observe
          // round-trip, before this timer existed → its onset-cancel was a no-op). Don't
          // talk over a human mid-sentence; their segment will drive the next decision.
          if (userHearingRef.current) return;
          if (!isSpeakingRef.current && !meetingReplyInFlightRef.current) {
            void meetingReply();
          }
        }, 600);
      }
      // chime「冷场搭话」removed — aria never fills a smalltalk lull with social chatter.
      // stay_silent → just recorded, nothing to do.
    },
    [activeAsrProvider, asrProvider, cancelSilenceReply, meetingReply, armThinking],
  );

  // Leaving meeting mode (or unmount) must not leave a「补位」timer armed.
  useEffect(() => {
    if (!meetingMode) cancelSilenceReply();
    return () => cancelSilenceReply();
  }, [meetingMode, cancelSilenceReply]);

  const handleSpeakFlashtalkAudioFile = useCallback(
    async (file: File) => {
      if (!sessionId || !isFlashRenderer(model)) return;
      const fd = new FormData();
      fd.append("file", file);
      try {
        await apiPostForm<{ session_id: string; status: string }>(
          `/sessions/${sessionId}/speak_flashtalk_audio`,
          fd,
        );
        setMessages((prev) => [
          ...prev,
          {
            id: makeId(),
            role: "user",
            text: `[上传音频] ${file.name}`,
            timestamp: Date.now(),
          },
        ]);
      } catch (error) {
        console.warn("speak_flashtalk_audio failed", error);
        notify("上传音频驱动口型失败，请确认文件格式和当前会话状态。", "error");
      }
    },
    [model, notify, sessionId],
  );

  useEffect(() => {
    setFtRecordPhase("idle");
  }, [sessionId, model]);

  useEffect(() => {
    if (connection !== "live" && connection !== "expiring") {
      setFtRecordPhase("idle");
    }
  }, [connection]);

  const handleFtRecordStart = useCallback(async () => {
    if (!sessionId || !isFlashRenderer(model)) return;
    setFtRecordBusy(true);
    try {
      await apiPost(`/sessions/${sessionId}/flashtalk-recording/start`, {});
      setFtRecordPhase("recording");
    } catch (error) {
      console.warn("flashtalk recording start failed", error);
      notify("开始录制失败：请确认当前会话为 FlashTalk / FlashHead 且已连接。", "error");
    } finally {
      setFtRecordBusy(false);
    }
  }, [model, notify, sessionId]);

  const handleFtRecordStop = useCallback(async () => {
    if (!sessionId || !isFlashRenderer(model)) return;
    setFtRecordBusy(true);
    try {
      await apiPost(`/sessions/${sessionId}/flashtalk-recording/stop`, {});
      setFtRecordPhase("stopped");
    } catch (error) {
      console.warn("flashtalk recording stop failed", error);
      notify("结束录制失败，请稍后重试或查看网络请求详情。", "error");
    } finally {
      setFtRecordBusy(false);
    }
  }, [model, notify, sessionId]);

  const handleFtRecordSave = useCallback(async () => {
    if (!sessionId || !isFlashRenderer(model)) return;
    setRecordingSaving(true);
    try {
      const url = buildApiUrl(`/sessions/${sessionId}/flashtalk-recording`);
      const response = await fetch(url);
      if (!response.ok) {
        const detail = await response.text();
        throw new Error(`${response.status} ${detail}`);
      }
      const blob = await response.blob();
      const objectUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = objectUrl;
      a.download = `${sessionId}_flashtalk_capture.mp4`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(objectUrl);
      setFtRecordPhase("idle");
    } catch (error) {
      console.warn("save FlashTalk recording failed", error);
      notify("暂无可保存的视频或导出失败。请先开始录制、结束录制，再保存视频。", "error");
    } finally {
      setRecordingSaving(false);
    }
  }, [model, notify, sessionId]);

  const handleOfflineBundleFile = useCallback(
    async (e: ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file || !sessionId || !isFlashRenderer(model)) return;
      setOfflineBundleBusy(true);
      try {
        const fd = new FormData();
        fd.append("file", file);
        const enq = await apiPostForm<{ session_id: string; job_id: string; status: string }>(
          `/sessions/${sessionId}/flashtalk-offline-bundle`,
          fd,
        );
        const jobId = enq.job_id;
        const deadline = Date.now() + 45 * 60 * 1000;
        type St = {
          session_id: string;
          job_id: string;
          status: string;
          message?: string;
        };
        let last: St = { session_id: sessionId, job_id: jobId, status: "queued" };
        while (Date.now() < deadline) {
          await new Promise((r) => setTimeout(r, 2000));
          last = await apiGet<St>(`/sessions/${sessionId}/flashtalk-offline-bundle/${jobId}`);
          if (last.status === "done" || last.status === "error") break;
        }
        if (last.status !== "done" && last.status !== "error") {
          throw new Error("离线导出超时（超过 45 分钟），请稍后重试。");
        }
        if (last.status === "error") {
          throw new Error(last.message || "Worker 处理失败");
        }
        const url = buildApiUrl(
          `/sessions/${sessionId}/flashtalk-offline-bundle/${jobId}/download?artifact=bundle`,
        );
        const response = await fetch(url);
        if (!response.ok) {
          const detail = await response.text();
          throw new Error(`${response.status} ${detail}`);
        }
        const blob = await response.blob();
        const objectUrl = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = objectUrl;
        a.download = `${sessionId}_offline_${jobId}_bundle.mp4`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(objectUrl);
        setMessages((prev) => [
          ...prev,
          {
            id: makeId(),
            role: "user",
            text: `[离线导出完成] ${file.name} → bundle.mp4`,
            timestamp: Date.now(),
          },
        ]);
      } catch (error) {
        console.warn("flashtalk offline bundle failed", error);
        const msg = error instanceof Error ? error.message : String(error);
        notify(`离线整段导出失败：${msg}`, "error");
      } finally {
        setOfflineBundleBusy(false);
      }
    },
    [model, notify, sessionId],
  );

  // Product policy: avatar is locked to CONSULT_AVATAR_ID. No-op setter for compat.
  const handleAvatarChange = useCallback((_newId: string) => {
    /* locked */
  }, []);

  // Product policy: model is locked to "mock". The setter remains for compatibility
  // with the (now hidden) settings UI, but is a no-op.
  const handleModelChange = useCallback((_newModel: string) => {
    /* locked */
  }, []);

  useEffect(() => {
    const handlePageHide = () => {
      const sid = sessionIdRef.current;
      if (sid && isFlashRenderer(model)) {
        void apiPost(`/sessions/${sid}/flashtalk-recording/stop`, {}).catch(() => {});
      }
      if (sid) {
        void releaseSession(sid, true);
      }
      closePeerConnection();
    };

    window.addEventListener("pagehide", handlePageHide);
    return () => window.removeEventListener("pagehide", handlePageHide);
  }, [closePeerConnection, releaseSession, model]);

  useEffect(() => {
    return () => {
      const sid = sessionIdRef.current;
      if (sid) {
        void releaseSession(sid, true);
      }
      closePeerConnection();
    };
  }, [closePeerConnection, releaseSession]);

  const currentAvatar = avatars.find((a) => a.id === avatarId) ?? null;
  const sessionConfigLocked = connection === "connecting" || connection === "queued" || connection === "live" || connection === "expiring";
  const effectiveAsrProvider = activeAsrProvider || normalizeAsrProvider(asrProvider, "dashscope");
  const showStart = connection === "idle" || connection === "error" || connection === "connecting" || connection === "queued";
  const chatMaxVisible = readChatMaxVisible();
  const wav2lipPostprocessModeLocked = sessionId !== null && connection !== "idle" && connection !== "error";
  const fasterliveportraitDirty = JSON.stringify(fasterliveportraitConfig) !== JSON.stringify(fasterliveportraitAppliedConfig);
  const fasterliveportraitLive = model === "fasterliveportrait" && sessionId !== null && connection !== "idle" && connection !== "error";

  return (
    /*
     * "Cinema immersion" body — flat near-black slate, matching the
     * Open-LLM-VTuber-Web universal gray.900 background. The blue-tinted
     * gradient was removed because it competed with the cyan brand accents on
     * the chat bubbles / connection pill / subtitle ring. OpenTalking brand
     * surfaces (logo / cyan-blue CTA / aria / Japanese copy) are untouched.
     */
    <div className="min-h-screen bg-[#08090c] text-slate-100 lg:h-screen lg:overflow-hidden">
      <TopBar
        connection={connection}
        flashtalkRecording={
          isFlashRenderer(model) &&
          !!sessionId &&
          (connection === "live" || connection === "expiring")
        }
        flashtalkRecordPhase={ftRecordPhase}
        flashtalkRecordBusy={ftRecordBusy}
        recordingSaving={recordingSaving}
        onInactiveModuleClick={(label) => notify(`${label}模块规划中。当前可用的是实时对话、数字人配置、语音驱动和导出能力。`, "info")}
        onFlashtalkRecordStart={() => void handleFtRecordStart()}
        onFlashtalkRecordStop={() => void handleFtRecordStop()}
        onFlashtalkRecordSave={() => void handleFtRecordSave()}
        flashtalkOfflineBundleBusy={offlineBundleBusy}
        onFlashtalkOfflineBundleClick={() => offlineBundleInputRef.current?.click()}
      />

      <input
        ref={offlineBundleInputRef}
        type="file"
        accept="audio/*,.webm,.mp3,.wav,.m4a,.aac,.flac,.ogg"
        className="hidden"
        tabIndex={-1}
        aria-hidden
        onChange={(ev) => void handleOfflineBundleFile(ev)}
      />

      {voiceCloneOpen ? (
        <>
          <button
            type="button"
            className="fixed inset-0 z-[55] cursor-default bg-slate-900/20 backdrop-blur-[2px]"
            aria-label="关闭音色复刻"
            onClick={() => setVoiceCloneOpen(false)}
          />
          <aside className="pointer-events-none fixed inset-y-0 right-0 z-[56] flex w-[min(100vw,28rem)] shadow-2xl shadow-slate-300/70">
            <div className="pointer-events-auto flex h-full max-h-[100dvh] flex-col overflow-hidden border-l border-slate-200 bg-slate-50">
              <div className="min-h-0 flex-1 overflow-y-auto p-4 sm:p-5">
                <BailianVoiceClone
                  onSuccess={applyClonedVoice}
                  onClose={() => setVoiceCloneOpen(false)}
                />
              </div>
            </div>
          </aside>
        </>
      ) : null}

      {expiringCountdown !== null && (
        <div className="fixed right-4 top-16 z-30 flex items-center gap-2 rounded-lg bg-amber-500/95 px-4 py-2.5 text-sm font-medium text-white shadow-lg backdrop-blur-sm">
          <svg className="h-4 w-4 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 6v6l4 2m6-2a10 10 0 1 1-20 0 10 10 0 0 1 20 0z" />
          </svg>
          体验即将到期，剩余 <span className="tabular-nums font-bold">{expiringCountdown}</span> 秒
        </div>
      )}

      <div className="flex min-h-0 flex-col lg:h-[calc(100vh-3.5rem)] lg:flex-row">
        <div className="hidden">
          <SettingsPanel
            expanded={settingsExpanded}
            onExpandedChange={setSettingsExpanded}
            avatars={avatars}
            models={models}
            modelStatuses={modelStatuses}
            avatarId={avatarId}
            model={model}
            modelConnected={selectedModelConnected}
            wav2lipPostprocessMode={wav2lipPostprocessMode}
            wav2lipPostprocessModeLocked={wav2lipPostprocessModeLocked}
            fasterliveportraitConfig={fasterliveportraitConfig}
            fasterliveportraitApplying={fasterliveportraitApplying}
            fasterliveportraitDirty={fasterliveportraitDirty}
            fasterliveportraitLive={fasterliveportraitLive}
            onAvatarChange={handleAvatarChange}
            onModelChange={handleModelChange}
            onWav2LipPostprocessModeChange={setWav2lipPostprocessMode}
            onFasterLivePortraitConfigChange={handleFasterLivePortraitConfigChange}
            onApplyFasterLivePortraitConfig={() => void handleApplyFasterLivePortraitConfig()}
            onResetFasterLivePortraitConfig={handleResetFasterLivePortraitConfig}
            edgeVoice={edgeVoice}
            onEdgeVoiceChange={setEdgeVoice}
            ttsRate={edgeRate}
            onTtsRateChange={setEdgeRate}
            edgeVoiceOptions={EDGE_ZH_VOICES}
            ttsProvider={ttsProvider}
            onTtsProviderChange={setTtsProvider}
            qwenModel={qwenModel}
            onQwenModelChange={setQwenModel}
            qwenModelOptions={bailianModels}
            qwenVoice={qwenVoice}
            onQwenVoiceChange={setQwenVoice}
            qwenVoiceOptions={bailianVoices}
            voiceApplyNotice={voiceApplyNotice}
            ttsPreviewText={ttsPreviewText}
            onTtsPreviewTextChange={setTtsPreviewText}
            onPreviewTts={() => void handlePreviewTts()}
            ttsPreviewing={ttsPreviewing}
            asrProvider={sessionConfigLocked ? effectiveAsrProvider : asrProvider}
            asrModel={asrModel}
            onAsrProviderChange={(provider) => {
              const normalized = normalizeAsrProvider(provider, "dashscope");
              setAsrProvider(normalized);
              setAsrModel(sttModelForProvider(normalized));
            }}
            configLocked={sessionConfigLocked}
            llmSystemPrompt={llmSystemPrompt}
            onLlmSystemPromptChange={setLlmSystemPrompt}
            onSavePrompt={() => void handleSavePrompt()}
            promptSaving={promptSaving}
            onOpenVoiceClone={() => setVoiceCloneOpen(true)}
          />
        </div>

        <main className="order-1 flex min-h-0 flex-1 flex-col lg:order-none">
          {/*
           * Full-bleed stage — Open-LLM-VTuber-Web lets the Live2D canvas fill
           * 100% of the main column (no padding, no card frame). We do the
           * same: the aria video and its dark gradient backdrop go edge-to-edge
           * against the body bg / aside / topbar. The grid/glow overlays stay
           * because they ARE the stage atmosphere, not a frame.
           *   - removed: outer p-4 / rounded-2xl / border / shadow card frame
           *   - removed: inner p-4..lg:p-8 video inset (video already
           *              object-contain so it self-letterboxes inside whatever
           *              area it gets — no extra padding needed)
           */}
          <div className="flex min-h-0 flex-1 flex-col">
            <div className="relative min-h-[360px] flex-1 overflow-hidden bg-slate-950 lg:min-h-[420px]">
              <div className="absolute inset-0 bg-gradient-to-br from-slate-950 via-[#0a1b33] to-slate-900" />
              <div
                className="pointer-events-none absolute inset-0"
                style={{
                  backgroundImage:
                    "radial-gradient(circle at 78% 22%, rgba(56,189,248,0.18), transparent 46%), radial-gradient(circle at 16% 84%, rgba(59,130,246,0.16), transparent 44%)",
                }}
              />
              <div
                className="pointer-events-none absolute inset-0 opacity-[0.07]"
                style={{
                  backgroundImage:
                    "linear-gradient(rgba(148,163,184,0.6) 1px, transparent 1px), linear-gradient(90deg, rgba(148,163,184,0.6) 1px, transparent 1px)",
                  backgroundSize: "40px 40px",
                }}
              />
              <div className="absolute inset-0 flex items-center justify-center">
                <div
                  className={
                    compactSquareStage
                      ? "relative aspect-square w-full max-w-[42rem] max-h-full"
                      : "relative h-full w-full"
                  }
                >
                  {/*
                   * object-cover (was object-contain): crop sides instead of
                   * letterboxing so aria truly fills the stage like
                   * Open-LLM-VTuber-Web's Live2D canvas. Crops are tolerable
                   * because our portrait composition has dead space on both
                   * sides of his torso.
                   */}
                  <VideoBackground
                    ref={videoRef}
                    className="absolute inset-0 h-full w-full object-cover"
                    posterUrl={avatarId ? `/avatars/${avatarId}/preview` : undefined}
                  />
                </div>
              </div>

              <div className="absolute left-4 right-4 top-4 z-30 flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
                <div className="flex min-w-0 flex-wrap gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/10 px-2.5 py-1 text-xs font-medium text-slate-100 shadow-sm backdrop-blur">
                    <span className={`h-1.5 w-1.5 rounded-full ${
                      connection === "live" || connection === "expiring" ? "bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.9)]" : "bg-slate-400"
                    }`} />
                    {connection === "live" || connection === "expiring" ? "接続済み" : "待機中"}
                  </span>
                  {(() => {
                    const c = CONSULT_ROLES[consultRole] ?? CONSULT_ROLES[DEFAULT_CONSULT_ROLE];
                    return (
                      <span
                        className="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold shadow-sm backdrop-blur transition-colors"
                        style={{ borderColor: `${c.color}66`, color: "#fff", backgroundColor: `${c.color}22` }}
                      >
                        <span className="text-sm leading-none">{c.emoji}</span>
                        <span>{c.name}</span>
                        <span className="font-normal text-white/40">·</span>
                        <span className="hidden font-normal text-white/70 sm:inline">{c.title}</span>
                      </span>
                    );
                  })()}
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  <div className="flex items-center overflow-hidden rounded-lg border border-white/10 bg-white/10 text-[11px] font-semibold text-slate-200 shadow-sm backdrop-blur">
                    <span className="px-2 py-2 text-white/50">速度</span>
                    {([
                      { label: "遅", value: "-20%" },
                      { label: "標準", value: "" },
                      { label: "速", value: "+20%" },
                    ] as const).map((opt) => (
                      <button
                        key={opt.label}
                        type="button"
                        onClick={() => setEdgeRate(opt.value)}
                        className={`px-2.5 py-2 transition ${
                          edgeRate === opt.value
                            ? "bg-cyan-500/30 text-white"
                            : "text-slate-300 hover:bg-white/10"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={handleReturnToAvatarSelection}
                    className="rounded-lg border border-white/10 bg-white/10 px-3 py-2 text-xs font-semibold text-slate-200 shadow-sm backdrop-blur transition hover:border-rose-300/50 hover:bg-rose-500/20 hover:text-rose-200"
                  >
                    終了
                  </button>
                </div>
              </div>

              {currentSubtitle && !showStart && !swappingToRole ? (
                /*
                 * Floating subtitle capsule — borrows the cinematic centered-pill
                 * treatment from Open-LLM-VTuber-Web's <Subtitle> (their
                 * canvas/subtitle component sits hovering above the footer with
                 * heavy backdrop blur). We keep our slate base for OpenTalking
                 * coherence and add a soft cyan halo so aria speaking reads as
                 * "active" without flashing.
                 *
                 *   key={currentSubtitle}  →  re-trigger the slide-up animation
                 *                              every time a new line lands so
                 *                              it feels like spoken cadence.
                 */
                <div
                  key={currentSubtitle}
                  className="pointer-events-none absolute inset-x-6 bottom-8 z-10 mx-auto flex max-w-4xl animate-slide-up justify-center"
                >
                  <div className="min-w-[60%] rounded-2xl border border-cyan-400/20 bg-slate-950/70 px-8 py-4 text-center text-2xl font-medium leading-snug text-white shadow-[0_10px_40px_rgba(8,15,30,0.55),0_0_28px_rgba(56,189,248,0.14)] ring-1 ring-cyan-400/10 backdrop-blur-xl">
                    {currentSubtitle}
                  </div>
                </div>
              ) : null}

              {swappingToRole ? (
                <div className="absolute inset-0 z-[42] flex flex-col items-center justify-center gap-4 bg-gradient-to-br from-slate-950/95 via-[#0a1b33]/95 to-slate-900/95 backdrop-blur-sm">
                  <div className="h-10 w-10 animate-spin rounded-full border-2 border-white/20 border-t-cyan-400" />
                  <p className="text-sm font-medium text-slate-200">
                    {CONSULT_ROLES[swappingToRole]?.name ?? ""}におつなぎしています…
                  </p>
                </div>
              ) : null}

              {isSpeaking && !showStart && !swappingToRole ? (
                <button
                  type="button"
                  onClick={() => { handleInterrupt(); setIsSpeaking(false); }}
                  className="absolute left-1/2 top-4 z-30 flex -translate-x-1/2 items-center gap-1.5 rounded-full border border-rose-300/40 bg-rose-500/90 px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-rose-900/40 backdrop-blur transition hover:bg-rose-500"
                  title="話を止める"
                >
                  <span className="inline-block h-2.5 w-2.5 rounded-[2px] bg-white" />
                  停止
                </button>
              ) : null}

              {!isSpeaking && !showStart && !swappingToRole ? (
                (() => {
                  const phase = micThinking
                    ? { dot: "bg-amber-400", text: "考えています…", ring: "border-amber-300/40 bg-amber-500/15 text-amber-100", pulse: false }
                    : userHearing
                      ? { dot: "bg-sky-400", text: "聞いています…", ring: "border-sky-300/40 bg-sky-500/15 text-sky-100", pulse: true }
                      : { dot: "bg-emerald-400", text: "どうぞお話しください", ring: "border-emerald-300/40 bg-emerald-500/15 text-emerald-100", pulse: true };
                  return (
                    <div className={`absolute left-1/2 top-4 z-30 flex -translate-x-1/2 items-center gap-2 rounded-full border px-4 py-2 text-xs font-semibold shadow-lg shadow-black/30 backdrop-blur ${phase.ring}`}>
                      <span className={`relative inline-flex h-2.5 w-2.5 items-center justify-center`}>
                        {phase.pulse ? <span className={`absolute inline-flex h-full w-full animate-ping rounded-full ${phase.dot} opacity-60`} /> : null}
                        <span className={`relative inline-flex h-2.5 w-2.5 rounded-full ${phase.dot}`} />
                      </span>
                      {phase.text}
                    </div>
                  );
                })()
              ) : null}

              {showStart ? <StartSplash connection={connection} onStart={() => void handleStart()} /> : null}
            </div>

            {connection === "live" || connection === "expiring" ? (
            /*
             * One-glass footer — Open-LLM-VTuber-Web style: 会議モード banner +
             * ChatInput share one surface. The banner is just a label row above
             * the input, no longer its own card. ChatInput's outer wrapper was
             * made transparent so this <footer> is the only glass layer.
             */
            <footer className="border-t border-white/10 bg-black/55 backdrop-blur-xl">
              <div className="space-y-2 px-4 pb-4 pt-3">
                <div className="flex min-w-0 flex-col">
                  <span className="text-xs font-medium text-slate-200">会議モード</span>
                  <span className="text-[10px] leading-tight text-slate-400">
                    会議全体を傾聴し、自社／お客様を自動判別。指名された時や、お客様の質問が未回答の時だけ補足します。
                  </span>
                </div>
              <ChatInput
                onSend={handleSend}
                onSpeakAudio={meetingMode ? undefined : handleSpeakAudio}
                onSpeakFlashtalkAudioFile={
                  isFlashRenderer(model) ? handleSpeakFlashtalkAudioFile : undefined
                }
                streamingAsrSessionId={sessionId}
                onSpeakAudioStreamResult={meetingMode ? undefined : handleSpeakAudioStreamResult}
                onSpeakAudioStreamError={handleSpeakAudioStreamError}
                meetingMode={meetingMode}
                onMeetingSegment={meetingMode ? handleMeetingSegment : undefined}
                onInterrupt={handleInterrupt}
                isSpeaking={isSpeaking}
                onUserSpeaking={(active) => {
                  setUserHearing(active);
                  // New utterance began mid-meeting → cancel a pending「补位」reply.
                  if (active && meetingMode) cancelSilenceReply();
                }}
                disabled={connection !== "live" && connection !== "expiring"}
                onNotify={notify}
                onOpenSettings={() => setSettingsExpanded(true)}
                ttsProvider="edge"
                sttProvider={activeAsrProvider}
                edgeVoice={consultVoice}
                edgeRate={edgeRate}
                edgePitch={consultPitch}
                qwenModel={qwenModel}
                qwenVoice={qwenVoice}
              />
              </div>
            </footer>
            ) : null}
          </div>
        </main>

        {/*
         * Edge-tab sidebar — Open-LLM-VTuber-Web style. The collapse chevron is
         * a tab that floats on the LEFT edge of the aside (sticking onto the
         * stage), so when the panel collapses to a 6px sliver the chevron is
         * the only chrome left. Removed: the old 48px inner rail with the
         * vertical "会話パネル" label.
         */}
        <aside
          className={`group/aside relative order-3 min-h-0 overflow-visible border-l border-white/10 bg-black/55 backdrop-blur-xl transition-[width] duration-300 ease-out lg:shrink-0 ${
            sessionPanelCollapsed ? "lg:w-1.5" : "lg:w-[360px]"
          }`}
        >
          <button
            type="button"
            onClick={() => setSessionPanelCollapsed((prev) => !prev)}
            aria-label={sessionPanelCollapsed ? "会話パネルを開く" : "会話パネルを閉じる"}
            className="absolute left-0 top-1/2 z-30 hidden h-16 w-6 -translate-x-full -translate-y-1/2 items-center justify-center rounded-l-lg border-y border-l border-white/10 bg-black/60 text-slate-300 shadow-[-4px_0_18px_rgba(0,0,0,0.4)] backdrop-blur-md transition hover:border-cyan-400/40 hover:text-cyan-200 lg:flex"
          >
            <svg
              className={`h-3.5 w-3.5 transition-transform ${sessionPanelCollapsed ? "rotate-180" : ""}`}
              viewBox="0 0 20 20"
              fill="currentColor"
              aria-hidden
            >
              <path d="M12.7 4.3a1 1 0 0 1 0 1.4L8.41 10l4.3 4.3a1 1 0 0 1-1.42 1.4l-5-5a1 1 0 0 1 0-1.4l5-5a1 1 0 0 1 1.42 0z" />
            </svg>
          </button>
          <div className="flex h-full min-h-0">
            <div className={`${sessionPanelCollapsed ? "hidden" : "flex"} min-w-0 flex-1 flex-col`}>
              <div className="border-b border-white/10 px-4 pt-4">
                <div className="flex items-center justify-between gap-2">
                  <p className="text-xs font-medium text-slate-400">会話</p>
                  <button
                    type="button"
                    onClick={startNewConversation}
                    className="inline-flex items-center gap-1 rounded-md border border-cyan-400/30 bg-cyan-400/10 px-2 py-1 text-xs font-semibold text-cyan-200 transition hover:border-cyan-300/60 hover:bg-cyan-400/15"
                  >
                    <svg className="h-3.5 w-3.5" viewBox="0 0 20 20" fill="currentColor" aria-hidden>
                      <path d="M10 4a1 1 0 0 1 1 1v4h4a1 1 0 1 1 0 2h-4v4a1 1 0 1 1-2 0v-4H5a1 1 0 1 1 0-2h4V5a1 1 0 0 1 1-1z" />
                    </svg>
                    新しい会話
                  </button>
                </div>
                <div className="mt-3 flex gap-1 rounded-lg bg-white/5 p-1">
                  {PANEL_TABS.map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setPanelTab(tab.id)}
                      className={`flex-1 rounded-md px-2 py-1.5 text-xs font-medium transition-colors ${
                        panelTab === tab.id ? "bg-cyan-400/15 text-cyan-200 shadow-[0_0_8px_rgba(56,189,248,0.18)]" : "text-slate-400 hover:text-slate-100"
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="h-[22rem] overflow-y-auto p-4 lg:h-[calc(100%-5.75rem)]">
                {panelTab === "chat" ? (
                  <ChatMessages messages={messages} maxVisible={chatMaxVisible} />
                ) : null}
                {panelTab === "history" ? (
                  <ConversationList
                    convList={convList}
                    activeConvId={activeConvId}
                    consultRoles={CONSULT_ROLES}
                    defaultConsultRole={DEFAULT_CONSULT_ROLE}
                    formatConvTime={formatConvTime}
                    onOpen={(conv) => void openConversation(conv)}
                  />
                ) : null}
                {panelTab === "status" ? (
                  <div className="space-y-3">
                    {[
                      ["连接状态", connection === "live" ? "已连接" : connection === "expiring" ? "即将到期" : connection === "queued" ? "排队中" : connection === "connecting" ? "连接中" : connection === "error" ? "连接错误" : "未连接"],
                      ["当前会话", sessionId ?? "未创建"],
                      ["数字人", currentAvatar?.name ?? currentAvatar?.id ?? "等待加载"],
                      ["驱动模型", MODEL_LABELS_FOR_STAGE[model] ?? model],
                      ["语音线路", ttsProvider],
                      ["排队信息", queueInfo ? `${queueInfo.position} · ${queueInfo.message}` : "无排队"],
                    ].map(([label, value]) => (
                      <div key={label} className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                        <p className="text-xs font-medium text-slate-500">{label}</p>
                        <p className="mt-1 break-words text-sm font-semibold text-slate-900">{value}</p>
                      </div>
                    ))}
                  </div>
                ) : null}
                {panelTab === "exports" ? (
                  <div className="space-y-3">
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                      <p className="text-sm font-semibold text-slate-900">实时录制</p>
                      <p className="mt-1 text-xs leading-relaxed text-slate-500">
                        当前状态：{ftRecordPhase === "idle" ? "未录制" : ftRecordPhase === "recording" ? "录制中" : "待保存"}
                      </p>
                    </div>
                    <div className="rounded-lg border border-cyan-200 bg-cyan-50 p-3 text-xs leading-relaxed text-cyan-800">
                      FlashTalk / FlashHead 会话连接后，可在顶部使用录制和离线整段导出。
                    </div>
                    {isFlashRenderer(model) && sessionId ? (
                      <button
                        type="button"
                        disabled={offlineBundleBusy}
                        onClick={() => offlineBundleInputRef.current?.click()}
                        className="w-full rounded-lg bg-cyan-600 px-3 py-2.5 text-sm font-semibold text-white transition hover:bg-cyan-500 disabled:opacity-60"
                      >
                        {offlineBundleBusy ? "离线导出中..." : "上传音频并离线导出"}
                      </button>
                    ) : null}
                  </div>
                ) : null}
              </div>
            </div>
          </div>
        </aside>
      </div>
      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}

/**
 * Top-level App: wraps the actual `AppContent` body in the five domain
 * Providers introduced in F1 of the Open-LLM-VTuber-style refactor.
 *
 * Order matters when a Provider's value depends on another's, but the five
 * here are independent so any order works. Outer-to-inner is purely a
 * readability choice (broadest -> narrowest concern).
 */
export default function App() {
  return (
    <ToastProvider>
      <SettingsProvider>
        <SessionProvider>
          <ConversationProvider>
            <SubtitleProvider>
              <AppContent />
            </SubtitleProvider>
          </ConversationProvider>
        </SessionProvider>
      </SettingsProvider>
    </ToastProvider>
  );
}
