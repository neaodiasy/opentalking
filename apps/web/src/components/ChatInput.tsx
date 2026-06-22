import {
  useRef,
  useState,
  useCallback,
  useEffect,
  type ChangeEvent,
  type KeyboardEvent,
  type MutableRefObject,
} from "react";
import { getVoiceVadConfig } from "../config/voiceVad";
import { isEdgeTts, type TtsProviderExtended } from "../constants/ttsBailian";
import { buildWsUrl } from "../services/api";

/** 浏览器 AudioContext 采样率 → 16kHz PCM（与 DashScope 流式 STT 约定一致） */
const TARGET_SR = 16000;

function floatToInt16Buffer(input: Float32Array): ArrayBuffer {
  const buf = new ArrayBuffer(input.length * 2);
  const view = new DataView(buf);
  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buf;
}

/** 流式 STT：等待服务端 JSON；无超时会导致 uploadLock 永不释放，VAD 永久卡死 */
const STT_WS_REPLY_MS = 55_000;

async function awaitSttWsReply(ws: WebSocket): Promise<{ text?: string; error?: string }> {
  return new Promise((resolve, reject) => {
    let settled = false;
    const settle = (fn: () => void) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      fn();
    };
    const timer = window.setTimeout(() => {
      settle(() =>
        reject(
          new Error(
            `语音识别等待超时（${STT_WS_REPLY_MS / 1000}s）。若后端无 STT 日志，多为连接未到达服务或 DashScope 阻塞。`,
          ),
        ),
      );
    }, STT_WS_REPLY_MS);

    ws.onmessage = (ev) => {
      settle(() => {
        ws.onclose = null;
        try {
          resolve(JSON.parse(ev.data as string) as { text?: string; error?: string });
        } catch {
          reject(new Error("服务器返回非 JSON"));
        }
      });
    };
    ws.onerror = () => settle(() => reject(new Error("WebSocket 出错")));
    ws.onclose = () => {
      settle(() => reject(new Error("连接在收到结果前已关闭")));
    };

    try {
      ws.send(JSON.stringify({ type: "end" }));
    } catch (e) {
      settle(() => reject(e instanceof Error ? e : new Error(String(e))));
    }
  });
}

function downsampleFloat32To16kPcm(input: Float32Array, inputRate: number): ArrayBuffer {
  if (inputRate === TARGET_SR) {
    return floatToInt16Buffer(input);
  }
  const ratio = inputRate / TARGET_SR;
  const outLen = Math.floor(input.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcPos = i * ratio;
    const i0 = Math.floor(srcPos);
    const frac = srcPos - i0;
    const a = input[i0] ?? 0;
    const b = input[i0 + 1] ?? a;
    out[i] = a * (1 - frac) + b * frac;
  }
  return floatToInt16Buffer(out);
}

interface ChatInputProps {
  onSend: (text: string) => void;
  onSpeakAudio?: (blob: Blob) => void | Promise<void>;
  /** FlashTalk：选择本地音频文件，不经 STT/LLM/TTS，由后端解码后直接对口型 */
  onSpeakFlashtalkAudioFile?: (file: File) => void | Promise<void>;
  /** 与 streamingAsrSessionId 同时传入时，语音走 WS 流式 PCM → 后端流式 STT */
  onSpeakAudioStreamResult?: (payload: { text: string }) => void | Promise<void>;
  onSpeakAudioStreamError?: (message: string) => void;
  /** 会议模式：连续旁听。断句后把整段音频 blob 交给上层（STT-only → 判定 → 按需补位），
   *  不走耦合的 speak_audio（不会每句都触发数字人播报）。 */
  meetingMode?: boolean;
  onMeetingSegment?: (blob: Blob) => void | Promise<void>;
  /** 当前会话 id（live 时）：启用真流式 STT */
  streamingAsrSessionId?: string | null;
  onInterrupt: () => void;
  isSpeaking: boolean;
  /** 麦克风检测到用户开始/结束说话，用于状态提示（“聞いています…”）。 */
  onUserSpeaking?: (active: boolean) => void;
  disabled: boolean;
  /** 底部「打开设置」快捷入口（TTS 已迁入设置侧栏） */
  onOpenSettings?: () => void;
  onNotify?: (message: string, tone?: "info" | "success" | "error") => void;
  /** 当前 TTS 选项（用于识别上传 / WS meta；控件在设置侧栏） */
  ttsProvider?: TtsProviderExtended;
  sttProvider?: string;
  edgeVoice?: string;
  edgeRate?: string;
  edgePitch?: string;
  qwenModel?: string;
  qwenVoice?: string;
}

function pickRecorderMime(): string | undefined {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus"];
  for (const t of candidates) {
    if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(t)) {
      return t;
    }
  }
  return undefined;
}

/** 流式 STT：在 VAD 攻击帧确认前保留最近 PCM，连接建立后先补发，减轻句首丢失 */
const PCM_PREROLL_MAX_SAMPLES = 19200; // 1.2s @ 16kHz
/** 给 STT 一个极短“起始缓冲”静音，降低首音节被截断概率 */
const PCM_PREROLL_HEAD_SILENCE_SAMPLES = 1600; // 100ms @ 16kHz

function appendPcmPrerollChunk(pcmAb: ArrayBuffer, store: MutableRefObject<Int16Array>) {
  const add = new Int16Array(pcmAb);
  if (add.length === 0) return;
  const cur = store.current;
  const merged = new Int16Array(cur.length + add.length);
  merged.set(cur, 0);
  merged.set(add, cur.length);
  store.current =
    merged.length > PCM_PREROLL_MAX_SAMPLES
      ? merged.subarray(merged.length - PCM_PREROLL_MAX_SAMPLES)
      : merged;
}

// A segment must contain at least this many clearly-voiced frames (rms >= speechRms)
// or it's ambient noise and must not be transcribed — ASR hallucinates short fillers
// ("はい" / "ええ") from noise-only audio. ~6 frames ≈ 100ms of real voice.
// Kept low so quiet / short real utterances aren't dropped at capture; downstream
// gates (STT empty-on-silence, isAsrNoise, brain noise label) still catch true noise.
const MIN_VOICED_FRAMES = 6;

function computeRms(analyser: AnalyserNode): number {
  const buf = new Float32Array(analyser.fftSize);
  analyser.getFloatTimeDomainData(buf);
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    const x = buf[i];
    sum += x * x;
  }
  return Math.sqrt(sum / buf.length);
}

export function ChatInput({
  onSend,
  onSpeakAudio,
  onSpeakFlashtalkAudioFile,
  onSpeakAudioStreamResult,
  onSpeakAudioStreamError,
  meetingMode = false,
  onMeetingSegment,
  streamingAsrSessionId = null,
  onInterrupt,
  isSpeaking,
  onUserSpeaking,
  disabled,
  onOpenSettings,
  onNotify,
  ttsProvider = "edge",
  sttProvider = "",
  edgeVoice = "",
  edgeRate = "",
  edgePitch = "",
  qwenModel = "",
  qwenVoice = "",
}: ChatInputProps) {
  const voiceCaptureEnabled = !!(
    onSpeakAudio ||
    (streamingAsrSessionId && onSpeakAudioStreamResult) ||
    (meetingMode && onMeetingSegment)
  );
  const [text, setText] = useState("");
  const [voiceMode, setVoiceMode] = useState(false);
  const [segmentHot, setSegmentHot] = useState(false);
  const [voiceBusy, setVoiceBusy] = useState(false);
  const [ftAudioBusy, setFtAudioBusy] = useState(false);
  const ftAudioInputRef = useRef<HTMLInputElement>(null);

  const vadCfg = useRef(getVoiceVadConfig());
  useEffect(() => {
    vadCfg.current = getVoiceVadConfig();
  }, []);

  useEffect(() => {
    voiceModeRef.current = voiceMode;
  }, [voiceMode]);

  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const rafRef = useRef<number>(0);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);

  /** 流式 STT：WebSocket + ScriptProcessor */
  const streamWsRef = useRef<WebSocket | null>(null);
  const pcmSendGateRef = useRef(false);
  /** WebSocket 尚未接通时避免重复触发 startSegment（否则会并发多条连接，VAD 仍停留在「未起段」分支） */
  const segmentConnectingRef = useRef(false);
  /** ScriptProcessor 成功时才走 WS 流式；失败则回退 MediaRecorder + speak_audio */
  const pcmStreamAvailableRef = useRef(false);
  const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const streamMuteRef = useRef<GainNode | null>(null);
  const voiceModeRef = useRef(false);
  const pcmPrerollRef = useRef<Int16Array>(new Int16Array(0));

  const segmentActiveRef = useRef(false);
  const loudFramesRef = useRef(0);
  const softFramesRef = useRef(0);
  const silenceStartRef = useRef<number | null>(null);
  const segmentStartTsRef = useRef<number>(0);
  // Count of clearly-voiced frames in the current segment. Segments without
  // enough real speech energy are discarded instead of sent to ASR, so ambient
  // noise / silence cannot trigger a hallucinated transcript.
  const segVoicedFramesRef = useRef(0);
  const uploadLockRef = useRef(false);
  /** 用户点「打断」时递增，用于丢弃 VAD 已触发的断句上传 */
  const voiceBreakGenRef = useRef(0);

  const uiRef = useRef({ disabled, voiceBusy, isSpeaking });
  uiRef.current = { disabled, voiceBusy, isSpeaking };

  const onSpeakAudioRef = useRef(onSpeakAudio);
  onSpeakAudioRef.current = onSpeakAudio;

  const onSpeakAudioStreamResultRef = useRef(onSpeakAudioStreamResult);
  onSpeakAudioStreamResultRef.current = onSpeakAudioStreamResult;

  const onSpeakAudioStreamErrorRef = useRef(onSpeakAudioStreamError);
  onSpeakAudioStreamErrorRef.current = onSpeakAudioStreamError;

  const meetingModeRef = useRef(meetingMode);
  meetingModeRef.current = meetingMode;

  const onMeetingSegmentRef = useRef(onMeetingSegment);
  onMeetingSegmentRef.current = onMeetingSegment;

  const onInterruptRef = useRef(onInterrupt);
  onInterruptRef.current = onInterrupt;

  const onUserSpeakingRef = useRef(onUserSpeaking);
  onUserSpeakingRef.current = onUserSpeaking;

  // Always read the CURRENT session id (avatar swaps recreate the session). A stale
  // VAD-loop closure must never open the STT WebSocket against the released session.
  const streamingSessionIdRef = useRef(streamingAsrSessionId);
  streamingSessionIdRef.current = streamingAsrSessionId;

  // Keep the mic muted for a short cooldown after the avatar stops "speaking":
  // speech.ended fires when the backend stops sending, but buffered WebRTC audio
  // keeps playing — re-listening immediately re-transcribes the tail (echo loop).
  const prevSpeakingRef = useRef(false);
  const speakCooldownUntilRef = useRef(0);

  const stopVadLoop = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }
  }, []);

  const stopSegmentRecorder = useCallback(async (): Promise<Blob | null> => {
    /** 仅当真开过 WS 录音时才走流式收尾；否则会误伤 MediaRecorder 回退路径（此前无音频上传） */
    if (streamWsRef.current) {
      pcmSendGateRef.current = false;
      const ws = streamWsRef.current;
      streamWsRef.current = null;
      segmentActiveRef.current = false;
      setSegmentHot(false);
      if (ws.readyState !== WebSocket.OPEN) {
        try {
          ws.close();
        } catch {
          /* ignore */
        }
        return null;
      }
      const reply = await awaitSttWsReply(ws);
      try {
        ws.close();
      } catch {
        /* ignore */
      }
      if (reply.error) {
        throw new Error(reply.error);
      }
      const t = (reply.text ?? "").trim();
      // Same noise gate as the MediaRecorder path: a segment without enough voiced
      // frames is ambient noise — don't deliver its (hallucinated) transcript.
      const hadSpeech = segVoicedFramesRef.current >= MIN_VOICED_FRAMES;
      if (t && hadSpeech && onSpeakAudioStreamResultRef.current) {
        await onSpeakAudioStreamResultRef.current({ text: t });
      }
      return null;
    }

    const mr = mediaRecorderRef.current;
    if (!mr || mr.state === "inactive") {
      segmentActiveRef.current = false;
      setSegmentHot(false);
      return null;
    }
    const mime = mr.mimeType || "audio/webm";
    try {
      if (mr.state === "recording") mr.requestData();
    } catch {
      /* ignore */
    }
    await new Promise<void>((resolve) => {
      mr.onstop = () => resolve();
      mr.stop();
    });
    mediaRecorderRef.current = null;
    segmentActiveRef.current = false;
    setSegmentHot(false);

    const parts = chunksRef.current;
    chunksRef.current = [];
    const blob = new Blob(parts, { type: mime });
    if (blob.size < 256) return null;
    return blob;
  }, []);

  /** 不打断、不识别，直接丢掉当前正在录的片段 */
  const discardActiveSegment = useCallback(async () => {
    if (streamWsRef.current) {
      pcmSendGateRef.current = false;
      segmentConnectingRef.current = false;
      try {
        streamWsRef.current.close();
      } catch {
        /* ignore */
      }
      streamWsRef.current = null;
      segmentActiveRef.current = false;
      setSegmentHot(false);
      return;
    }

    const mr = mediaRecorderRef.current;
    if (!mr || mr.state === "inactive") {
      segmentActiveRef.current = false;
      setSegmentHot(false);
      return;
    }
    await new Promise<void>((resolve) => {
      mr.onstop = () => resolve();
      try {
        if (mr.state === "recording") mr.stop();
      } catch {
        /* ignore */
      }
    });
    mediaRecorderRef.current = null;
    chunksRef.current = [];
    segmentActiveRef.current = false;
    setSegmentHot(false);
  }, []);

  const teardownVoicePipeline = useCallback(async () => {
    voiceBreakGenRef.current += 1;
    stopVadLoop();
    uploadLockRef.current = false;
    pcmSendGateRef.current = false;
    segmentConnectingRef.current = false;
    try {
      await stopSegmentRecorder();
    } catch {
      /* stopSegmentRecorder may throw on WS error */
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      try {
        await audioCtxRef.current.close();
      } catch {
        /* ignore */
      }
      audioCtxRef.current = null;
    }
    analyserRef.current = null;
    scriptProcessorRef.current = null;
    streamMuteRef.current = null;
    pcmStreamAvailableRef.current = false;
    pcmPrerollRef.current = new Int16Array(0);
    loudFramesRef.current = 0;
    softFramesRef.current = 0;
    silenceStartRef.current = null;
    setVoiceMode(false);
    setSegmentHot(false);
  }, [stopSegmentRecorder, stopVadLoop]);

  const startSegmentRecorder = useCallback(
    async (stream: MediaStream) => {
      const liveSessionId = streamingSessionIdRef.current;
      if (
        liveSessionId &&
        onSpeakAudioStreamResultRef.current &&
        pcmStreamAvailableRef.current
      ) {
        let wsReady = false;
        if (streamWsRef.current || segmentConnectingRef.current) return;
        segmentConnectingRef.current = true;
        segmentActiveRef.current = true;
        segmentStartTsRef.current = performance.now();
        silenceStartRef.current = null;
        setSegmentHot(true);
        try {
          const url = buildWsUrl(`/sessions/${liveSessionId}/speak_audio_stream`);
          const ws = new WebSocket(url);
          await new Promise<void>((resolve, reject) => {
            ws.onopen = () => resolve();
            ws.onerror = () => reject(new Error("WebSocket 连接失败"));
          });
          ws.send(
            JSON.stringify({
              type: "meta",
              voice: isEdgeTts(ttsProvider)
                ? edgeVoice ?? ""
                : ttsProvider === "sambert"
                  ? ""
                  : qwenVoice ?? "",
              tts_provider: ttsProvider,
              tts_model: !isEdgeTts(ttsProvider) ? qwenModel ?? "" : "",
              tts_rate: isEdgeTts(ttsProvider) ? edgeRate ?? "" : "",
              tts_pitch: isEdgeTts(ttsProvider) ? edgePitch ?? "" : "",
              stt_provider: sttProvider,
            }),
          );
          if (PCM_PREROLL_HEAD_SILENCE_SAMPLES > 0) {
            const headSilence = new Int16Array(PCM_PREROLL_HEAD_SILENCE_SAMPLES);
            ws.send(
              headSilence.buffer.slice(
                headSilence.byteOffset,
                headSilence.byteOffset + headSilence.byteLength,
              ),
            );
          }
          const pre = pcmPrerollRef.current;
          pcmPrerollRef.current = new Int16Array(0);
          const step = 3200;
          for (let i = 0; i < pre.length; i += step) {
            const chunk = pre.subarray(i, Math.min(i + step, pre.length));
            ws.send(chunk.buffer.slice(chunk.byteOffset, chunk.byteOffset + chunk.byteLength));
          }
          streamWsRef.current = ws;
          pcmSendGateRef.current = true;
          wsReady = true;
        } catch (e) {
          console.warn("streaming STT WebSocket failed", e);
          streamWsRef.current = null;
          pcmSendGateRef.current = false;
          segmentActiveRef.current = false;
          setSegmentHot(false);
        } finally {
          segmentConnectingRef.current = false;
        }
        // WS 流式链路就绪，当前分段由 WebSocket 持续发送 PCM。
        if (wsReady) return;
        // WS 链路失败时，不要直接丢段；继续走 MediaRecorder + speak_audio 回退路径。
      }

      if (mediaRecorderRef.current) return;
      const mime = pickRecorderMime();
      const mr = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      mr.start();
      mediaRecorderRef.current = mr;
      segmentActiveRef.current = true;
      segmentStartTsRef.current = performance.now();
      silenceStartRef.current = null;
      setSegmentHot(true);
    },
    [
      edgeVoice,
      edgeRate,
      edgePitch,
      qwenModel,
      qwenVoice,
      sttProvider,
      streamingAsrSessionId,
      ttsProvider,
    ],
  );

  const vadTick = useCallback(() => {
    const stream = streamRef.current;
    const analyser = analyserRef.current;
    /** 仅传流式回调、不传 onSpeakAudio 时也必须跑 VAD（原先误用 speakFn 导致 RMS 一整段不工作）。
     *  会议模式下两个旧回调都为空，必须认 onMeetingSegment，否则 VAD 当场停摆。 */
    const voiceCaptureOk =
      !!onSpeakAudioRef.current ||
      !!onSpeakAudioStreamResultRef.current ||
      (meetingModeRef.current && !!onMeetingSegmentRef.current);
    if (!stream || !analyser || !voiceCaptureOk) {
      return;
    }

    const cfg = vadCfg.current;
    const rms = computeRms(analyser);
    const now = performance.now();
    const { disabled: d, voiceBusy: vb, isSpeaking: spk } = uiRef.current;

    /** 上传中 / 禁用 / 数字人播报中 时整段暂停。播报时停听麦克风可彻底消除
     *  扬声器→麦克风的回声自激（数字人听见自己说话又触发一轮）。语音打断改用界面按钮。 */
    // Pause the mic entirely while the avatar speaks: echo cancellation is not enough
    // to stop the avatar's own voice from being re-transcribed (ASR then hallucinates
    // English). Interruption is via the on-screen Stop button instead of voice barge-in.
    if (prevSpeakingRef.current && !spk) {
      // avatar just finished — block the mic briefly so the buffered tail audio isn't
      // re-transcribed as a phantom user utterance (echo loop). The tail is usually
      // well under a second; VAD attack frames add further protection.
      speakCooldownUntilRef.current = now + 1000;
    }
    prevSpeakingRef.current = spk;
    // 会议模式：连续旁听。处理中(转写/标注/补位)不冻结麦克风，否则上一段还在上传时
    // 用户说的下一句会被整段丢弃（「说了话没上传」）。各段用独立 recorder，可并发处理。
    // 数字人播报中(spk)とその冷却窗は依然停麦，避免把aria自己的声音转写成回声。
    const meeting = meetingModeRef.current;
    const hardPaused = meeting
      ? d || spk || now < speakCooldownUntilRef.current
      : d || vb || uploadLockRef.current || spk || now < speakCooldownUntilRef.current;
    if (!hardPaused) {
      const bargeMode = false;

      if (!segmentActiveRef.current) {
        const speechTh = bargeMode ? cfg.bargeInSpeechRms : cfg.speechRms;
        const attackNeed = bargeMode ? cfg.bargeInAttackFrames : cfg.attackFrames;
        const softStartTh = cfg.softStartRms;
        const softStartNeed = cfg.softStartFrames;
        const triggerStart = () => {
          if (bargeMode) {
            voiceBreakGenRef.current += 1;
            uploadLockRef.current = false;
            onInterruptRef.current();
          }
          onUserSpeakingRef.current?.(true);  // mic picked up the user → show "聞いています…"
          void (async () => {
            await startSegmentRecorder(stream);
            loudFramesRef.current = 0;
            softFramesRef.current = 0;
            segVoicedFramesRef.current = 0;
          })();
        };
        if (rms >= speechTh) {
          loudFramesRef.current += 1;
          if (!bargeMode) softFramesRef.current += 1;
          if (loudFramesRef.current >= attackNeed) {
            triggerStart();
          }
        } else if (!bargeMode && rms >= softStartTh) {
          // 轻声起句保护：允许低能量连续帧触发起段，减少首字被吞。
          loudFramesRef.current = 0;
          softFramesRef.current += 1;
          if (softFramesRef.current >= softStartNeed) {
            triggerStart();
          }
        } else {
          loudFramesRef.current = 0;
          softFramesRef.current = 0;
        }
      } else {
        if (rms >= cfg.speechRms) {
          segVoicedFramesRef.current += 1;
        }
        if (rms <= cfg.silenceRms) {
          if (silenceStartRef.current === null) {
            silenceStartRef.current = now;
          }
          const silentFor = now - silenceStartRef.current;
          const segDur = now - segmentStartTsRef.current;
          if (silentFor >= cfg.silenceMs && segDur >= cfg.minSegmentMs) {
            const startedGen = voiceBreakGenRef.current;
            // Require enough clearly-voiced frames; otherwise the segment is
            // ambient noise / silence and must not be sent (ASR would hallucinate).
            const voicedFrames = segVoicedFramesRef.current;
            const hadSpeech = voicedFrames >= MIN_VOICED_FRAMES;
            if (meetingModeRef.current) {
              console.info(
                `[meeting] seg-end dur=${Math.round(segDur)}ms voicedFrames=${voicedFrames}/${MIN_VOICED_FRAMES} hadSpeech=${hadSpeech}`,
              );
            }
            uploadLockRef.current = true;
            onUserSpeakingRef.current?.(false);  // segment closed → leave "聞いています…"
            void (async () => {
              try {
                const blob = await stopSegmentRecorder();
                if (startedGen !== voiceBreakGenRef.current) return;
                if (!hadSpeech) {
                  if (meetingModeRef.current) {
                    console.warn(
                      `[meeting] DROPPED at capture: too few voiced frames (${voicedFrames}<${MIN_VOICED_FRAMES}) — 说话偏轻/偏短，没达到有声帧门槛`,
                    );
                  }
                  return;  // dropped: not enough real speech in this segment
                }
                if (meetingModeRef.current) {
                  console.info(`[meeting] capture OK → blob=${blob ? blob.size : 0}B, sending to transcribe`);
                }
                // Meeting mode: hand the whole utterance to the turn controller (STT-only →
                // judge → maybe fill in). Never goes through the coupled speak_audio path,
                // so aria doesn't blurt a reply on every overheard sentence.
                const meetingCb = onMeetingSegmentRef.current;
                if (meetingModeRef.current && meetingCb) {
                  if (blob) {
                    setVoiceBusy(true);
                    try {
                      if (startedGen !== voiceBreakGenRef.current) return;
                      await meetingCb(blob);
                    } finally {
                      setVoiceBusy(false);
                    }
                  }
                  return;
                }
                if (blob && onSpeakAudioRef.current) {
                  setVoiceBusy(true);
                  try {
                    if (startedGen !== voiceBreakGenRef.current) return;
                    await onSpeakAudioRef.current(blob);
                  } finally {
                    setVoiceBusy(false);
                  }
                }
              } catch (err) {
                console.warn("voice segment failed", err);
                const message = err instanceof Error ? err.message : String(err);
                onSpeakAudioStreamErrorRef.current?.(message);
              } finally {
                uploadLockRef.current = false;
              }
            })();
          }
        } else {
          silenceStartRef.current = null;
        }
      }
    }

    rafRef.current = requestAnimationFrame(vadTick);
  }, [startSegmentRecorder, stopSegmentRecorder]);

  const enterVoiceMode = useCallback(async () => {
    if (!voiceCaptureEnabled || disabled) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      streamRef.current = stream;

      const AC =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      const ctx = new AC();
      audioCtxRef.current = ctx;
      if (ctx.state === "suspended") {
        await ctx.resume();
      }

      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.35;
      source.connect(analyser);
      analyserRef.current = analyser;

      if (streamingAsrSessionId && onSpeakAudioStreamResult && !meetingModeRef.current) {
        try {
          const SP = ctx.createScriptProcessor(4096, 1, 1);
          scriptProcessorRef.current = SP;
          const mute = ctx.createGain();
          mute.gain.value = 0;
          streamMuteRef.current = mute;
          SP.onaudioprocess = (e) => {
            const input = e.inputBuffer.getChannelData(0);
            const pcm = downsampleFloat32To16kPcm(input, ctx.sampleRate);
            if (voiceModeRef.current && !pcmSendGateRef.current) {
              appendPcmPrerollChunk(pcm, pcmPrerollRef);
            }
            if (!pcmSendGateRef.current) return;
            const w = streamWsRef.current;
            if (!w || w.readyState !== WebSocket.OPEN) return;
            w.send(pcm);
          };
          SP.connect(mute);
          mute.connect(ctx.destination);
          source.connect(SP);
          pcmStreamAvailableRef.current = true;
        } catch (spErr) {
          pcmStreamAvailableRef.current = false;
          console.warn(
            "ScriptProcessor 不可用，连续语音将回退为录音上传（非实时流式）。",
            spErr,
          );
        }
      } else {
        pcmStreamAvailableRef.current = false;
      }

      loudFramesRef.current = 0;
      softFramesRef.current = 0;
      silenceStartRef.current = null;
      segmentActiveRef.current = false;

      setVoiceMode(true);
      rafRef.current = requestAnimationFrame(vadTick);
    } catch (e) {
      console.warn("Voice mode failed", e);
      onNotify?.(
        "无法使用麦克风。请用 localhost 或 HTTPS 打开页面，并允许麦克风权限（纯 IP 的 HTTP 多半会被浏览器拦截）。",
        "error",
      );
    }
  }, [
    disabled,
    onNotify,
    onSpeakAudioStreamResult,
    streamingAsrSessionId,
    vadTick,
    voiceCaptureEnabled,
  ]);

  const toggleVoiceMode = useCallback(async () => {
    if (!voiceCaptureEnabled || disabled) return;
    if (voiceBusy) return;
    if (voiceMode) {
      await teardownVoicePipeline();
      return;
    }
    await enterVoiceMode();
  }, [disabled, enterVoiceMode, teardownVoicePipeline, voiceBusy, voiceCaptureEnabled, voiceMode]);

  useEffect(() => {
    return () => {
      void teardownVoicePipeline();
    };
  }, [teardownVoicePipeline]);

  // Meeting mode: the mic should follow the toggle — turning it on starts continuous
  // listening immediately (no extra mic click); turning it off (when we auto-started)
  // tears the pipeline down. Waits until the session is connected (disabled=false).
  const meetingAutoStartedRef = useRef(false);
  useEffect(() => {
    if (meetingMode && !disabled && !voiceMode && voiceCaptureEnabled) {
      meetingAutoStartedRef.current = true;
      void enterVoiceMode();
    } else if (!meetingMode && voiceMode && meetingAutoStartedRef.current) {
      meetingAutoStartedRef.current = false;
      void teardownVoicePipeline();
    }
  }, [meetingMode, disabled, voiceMode, voiceCaptureEnabled, enterVoiceMode, teardownVoicePipeline]);

  const handleSend = useCallback(() => {
    const trimmed = text.trim();
    if (!trimmed) return;
    if (disabled) {
      onNotify?.("先に「相談を始める」を押し、上部が「接続済み」になってから送信してください。", "info");
      return;
    }
    onSend(trimmed);
    setText("");
  }, [disabled, onNotify, onSend, text]);

  /** 丢弃当前收音 / 取消识别中的请求；若数字人在播报则一并打断 */
  const handleVoiceBreak = useCallback(async () => {
    voiceBreakGenRef.current += 1;
    uploadLockRef.current = false;
    await discardActiveSegment();
    onInterrupt();
  }, [discardActiveSegment, onInterrupt]);

  const handleKey = useCallback(
    (e: KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSend();
      }
    },
    [handleSend],
  );

  const onSpeakFlashtalkAudioFileRef = useRef(onSpeakFlashtalkAudioFile);
  onSpeakFlashtalkAudioFileRef.current = onSpeakFlashtalkAudioFile;

  const handleFtAudioFileChange = useCallback(async (e: ChangeEvent<HTMLInputElement>) => {
    const cb = onSpeakFlashtalkAudioFileRef.current;
    const f = e.target.files?.[0];
    e.target.value = "";
    if (!f || !cb) return;
    setFtAudioBusy(true);
    try {
      await cb(f);
    } finally {
      setFtAudioBusy(false);
    }
  }, []);

  const hasText = !!text.trim();
  const showInterruptButton = (isSpeaking && !hasText) || (voiceMode && (segmentHot || voiceBusy));

  return (
    /*
     * Transparent wrapper — the parent <footer> in App.tsx now owns the glass
     * surface (so the meeting-mode banner and this dock visually merge into
     * one olvw-style 120px footer band). This component just provides the
     * input layout without its own card frame.
     */
    <div className="space-y-2">
      <div className="flex flex-col gap-2">
        {voiceMode ? (
          <p className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-center text-[11px] leading-relaxed text-emerald-700">
            连续对话：静音自动断句并识别。播报时麦克风暂停，点红色「停止」按钮可打断。
          </p>
        ) : onOpenSettings ? (
          <p className="text-center text-[10px] text-slate-500 lg:hidden">
            TTS · 数字人选项在下方配置区，
            <button
              type="button"
              className="underline decoration-slate-300 underline-offset-2 hover:text-slate-800"
              onClick={() => onOpenSettings()}
            >
              点击定位
            </button>
          </p>
        ) : null}
        <div className="flex flex-col gap-2 md:flex-row md:items-end">
          <textarea
            className="min-h-11 flex-1 resize-none rounded-lg border border-white/10 bg-white/5 px-3 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none transition focus:border-cyan-400/50 focus:bg-white/10 disabled:cursor-not-allowed disabled:opacity-60"
            placeholder={
              voiceCaptureEnabled ? "メッセージを入力、またはマイクで音声相談…" : "メッセージを入力…"
            }
            rows={1}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKey}
            disabled={voiceBusy || ftAudioBusy}
          />

          <div className="flex flex-wrap justify-end gap-2">
            {onSpeakFlashtalkAudioFile ? (
              <>
                <input
                  ref={ftAudioInputRef}
                  type="file"
                  accept="audio/*,.mp3,.wav,.webm,.ogg,.m4a,audio/mpeg"
                  className="hidden"
                  aria-hidden
                  tabIndex={-1}
                  onChange={(ev) => void handleFtAudioFileChange(ev)}
                />
                <button
                  type="button"
                  className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-600 transition-colors hover:bg-slate-50 ${
                    disabled || ftAudioBusy ? "opacity-40" : ""
                  }`}
                  title="上传音频：直接对口型（不经语音识别与 TTS）"
                  aria-label="上传音频对口型"
                  disabled={ftAudioBusy}
                  onClick={() => {
                    if (disabled) {
                      onNotify?.("请先点击画面中的「开始对话」，等顶部状态变为「已连接」后再上传音频。", "info");
                      return;
                    }
                    ftAudioInputRef.current?.click();
                  }}
                >
                  <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M9 16h6v-6h4l-7-7-7 7h4v6zm-4 2h14v2H5v-2z" />
                  </svg>
                </button>
              </>
            ) : null}

          {voiceCaptureEnabled ? (
            <button
              type="button"
              className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-lg transition-colors ${
                voiceMode
                  ? segmentHot
                    ? "bg-rose-500 text-white ring-2 ring-rose-300"
                    : "bg-emerald-600 text-white ring-2 ring-emerald-300/80"
                  : `bg-emerald-600 text-white hover:bg-emerald-500 ${disabled ? "opacity-40" : ""}`
              }`}
              title={
                disabled
                  ? "请先连接：点击「开始对话」直到顶部显示「已连接」"
                  : voiceBusy
                    ? "正在识别/上传上一段语音…"
                    : voiceMode
                      ? "退出连续语音"
                      : "连续语音（静音自动断句）"
              }
              aria-label={voiceMode ? "退出连续语音" : "连续语音"}
              disabled={voiceBusy || ftAudioBusy}
              onClick={(e) => {
                e.preventDefault();
                if (disabled) {
                  onNotify?.("请先点击画面中的「开始对话」，等顶部状态变为「已连接」后再使用连续语音。", "info");
                  return;
                }
                void toggleVoiceMode();
              }}
            >
              <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm5.3-3c0 3-2.54 5.1-5.3 5.1S6.7 14 6.7 11H5c0 3.41 2.72 6.23 6 6.72V21h2v-3.28c3.28-.48 6-3.3 6-6.72h-1.7z" />
              </svg>
            </button>
          ) : null}

          {showInterruptButton ? (
            <button
              type="button"
              onClick={() => void handleVoiceBreak()}
              className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-red-600 text-white transition-colors hover:bg-red-500"
              title={
                voiceMode && (segmentHot || voiceBusy)
                  ? "打断：丢弃当前收音或取消识别"
                  : "停止播报"
              }
            >
              <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 16 16" fill="currentColor">
                <rect x="3" y="3" width="10" height="10" rx="1" />
              </svg>
            </button>
          ) : (
            <button
              type="button"
              onClick={handleSend}
              disabled={voiceBusy || ftAudioBusy || !hasText}
              className={`flex h-11 min-w-24 shrink-0 items-center justify-center gap-2 rounded-lg bg-cyan-600 px-4 text-sm font-semibold text-white transition-colors hover:bg-cyan-500 disabled:opacity-40 ${
                disabled ? "cursor-not-allowed opacity-45 hover:bg-cyan-600" : ""
              }`}
              title={disabled ? "先に接続してください" : isSpeaking ? "送信して再生を中断" : "送信"}
            >
              <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M4.5 10.5 12 3m0 0 7.5 7.5M12 3v18" />
              </svg>
              <span>送信</span>
            </button>
          )}
          </div>
        </div>
      </div>
    </div>
  );
}
