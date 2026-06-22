/** Microsoft Edge TTS Neural 精选音色（后端只做 ShortName 格式校验，不限语言）。 */
export const EDGE_ZH_VOICES: { id: string; label: string }[] = [
  { id: "zh-CN-XiaoxiaoNeural", label: "晓晓（中文·女·温和）" },
  { id: "zh-CN-XiaoyiNeural", label: "晓伊（中文·女·活泼）" },
  { id: "zh-CN-YunxiNeural", label: "云希（中文·男·阳光）" },
  { id: "zh-CN-YunjianNeural", label: "云健（中文·男·运动）" },
  { id: "zh-CN-YunyangNeural", label: "云扬（中文·男·新闻）" },
  { id: "zh-CN-YunxiaNeural", label: "云霞（中文·男·可爱）" },
  // 日语音色（中文音色无法合成日语，说日语请选这里）。
  { id: "ja-JP-NanamiNeural", label: "ナナミ（日本語·女）" },
  { id: "ja-JP-KeitaNeural", label: "ケイタ（日本語·男）" },
  // 多语言音色：一个音色可同时合成中/日/英。
  { id: "en-US-AvaMultilingualNeural", label: "Ava（多语言·女·中日英）" },
];

export const DEFAULT_EDGE_VOICE_ID = EDGE_ZH_VOICES[0]?.id ?? "zh-CN-XiaoxiaoNeural";

export const EDGE_VOICE_STORAGE_KEY = "opentalking-edge-voice";
