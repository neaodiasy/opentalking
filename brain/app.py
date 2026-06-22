"""OpenTalking consultant brain — OpenAI-compatible streaming endpoint.

Plugs into OpenTalking as the LLM: point OPENTALKING_LLM_BASE_URL at this service.
- Single persona: aria (Aria). No receptionist, no role hand-off, no specialist routing.
- The role is carried in the system prompt as `[[ROLE:aria|CONV:id]]`
  (reuses OpenTalking's llm_system_prompt channel, no pipeline changes needed).
- Per-CONV memory persists across session re-creates so the conversation thread
  survives avatar/voice swaps on the OpenTalking side.

Run:
  BRAIN_LLM_API_KEY=sk-or-... \
  .venv/bin/python -m uvicorn brain.app:app --host 0.0.0.0 --port 8201
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from collections import Counter

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from apps.api.core.logging import setup_logging
from apps.api.core.middleware import RequestIdMiddleware
from brain import store
from brain.roles import DEFAULT_ROLE, ROLES, system_prompt_for

log = logging.getLogger("brain")

LLM_BASE_URL = os.environ.get("BRAIN_LLM_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
LLM_API_KEY = os.environ.get("BRAIN_LLM_API_KEY", "")
LLM_MODEL = os.environ.get("BRAIN_LLM_MODEL", "google/gemini-3.5-flash")
# Meeting-mode per-utterance classification runs on EVERY overheard line and sits on the
# critical path before aria can answer. It's a structured labeling task, not open generation,
# so a smaller/faster model keeps latency low. Falls back to the main model if unset.
MEETING_MODEL = os.environ.get("BRAIN_MEETING_MODEL", "google/gemini-3.5-flash")

_MARKER_RE = re.compile(
    r"\[\[ROLE:([a-z_]+)(?:\|CONV:([^\]|]+))?(?:\|UID:([^\]|]+))?\]\]"
)

# Structured logging — see apps/api/core/logging.py. Brain shares the worker's format
# so the same request_id appears in both logs, which is how we trace one user turn
# end-to-end (brain LLM call + worker speak pipeline).
setup_logging()

app = FastAPI(title="OpenTalking Consultant Brain")
# Order matters: CORS first (outermost), RequestId so the context vars are set
# before any route body runs.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestIdMiddleware)

# ---------------------------------------------------------------- auth (capability)
# No passwords: each browser gets an anonymous identity (uid) plus an HMAC-signed token
# bound to it. Possession of a valid token for a uid is the only way to read/write that
# uid's data — another caller can't forge one without the server secret, which closes the
# IDOR holes (reading other users' conversations by guessing ids). The secret persists
# across restarts so previously-issued tokens stay valid.
#
# State that used to live as raw module globals (`_MEMORY`, `_CONV_ROLE`, `_AUTH_SECRET`
# etc.) is now collected in `brain.context.BrainAppContext`. Names are re-imported below
# so existing call sites work unchanged.
from brain.context import (  # noqa: E402
    brain_context,
    _CONV_INTRODUCED,
    _CONV_ROLE,
    _CONV_THEMES,
    _CONV_UID,
    _HYDRATE_LIMIT,
    _LONG_CAP,
    _LONG_CATS,
    _MAX_CACHED_CONVS,
    _MEETING_MEM,
    _MEM_LRU,
    _MEMORY,
    _SHORT_EVERY,
    _SHORT_MAX,
)


def _sign_uid(uid: str) -> str:
    return brain_context.sign_uid(uid)


def _verify_token(token: str | None) -> str | None:
    """Return the uid a token authenticates, or None if absent/forged."""
    return brain_context.verify_token(token)


def _bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(None, 1)
    return parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else None


def _require_uid(authorization: str | None) -> str:
    """Resolve the caller's uid from a Bearer token, or 401."""
    uid = _verify_token(_bearer(authorization))
    if not uid:
        raise HTTPException(status_code=401, detail="missing or invalid token")
    return uid

# Restore persisted state so a brain restart no longer wipes ongoing conversations. Roles,
# owners, introductions, themes and job status are small (one row per entity); messages are
# loaded lazily via _hydrate() instead of all at once.
try:
    _r, _u, _intro, _mem, _docs_unused, _themes = store.load_all(with_messages=False)
    _CONV_ROLE.update(_r)
    _CONV_UID.update(_u)
    _CONV_INTRODUCED.update(_intro)
    for _c, _tl in _themes.items():
        _CONV_THEMES[_c].extend(_tl)
except Exception:  # noqa: BLE001
    pass


def _hydrate(conv: str) -> None:
    """Ensure a conversation's recent messages are in _MEMORY, evicting old convs past the
    cap. Idempotent and cheap on a cache hit. Run off the event loop (see _ahydrate)."""
    if conv in _MEM_LRU:
        _MEM_LRU.move_to_end(conv)
        return
    rows = store.get_messages(conv, limit=_HYDRATE_LIMIT)
    _MEMORY[conv] = [
        {"role": r["role"], "content": r["content"], "theme_id": r.get("theme_id")}
        for r in rows
    ]
    _MEM_LRU[conv] = None
    while len(_MEM_LRU) > _MAX_CACHED_CONVS:
        old, _ = _MEM_LRU.popitem(last=False)
        if old != conv:
            _MEMORY.pop(old, None)
            _MEETING_MEM.pop(old, None)


async def _ahydrate(conv: str) -> None:
    await asyncio.to_thread(_hydrate, conv)


def _persist_conv(conv: str) -> None:
    """Write a conversation's role + introduced specialists through to SQLite."""
    uid = _CONV_UID.get(conv, store.ANON_UID)
    store.ensure_user(uid)
    intro_roles = [r for (c, r) in _CONV_INTRODUCED if c == conv]
    store.save_conv(conv, uid, _CONV_ROLE.get(conv), intro_roles)


def _sys_with_kb(role: str, query: str) -> str:
    """Role system prompt — RAG is off, so this is just the persona + shared rules.
    (Name kept for call-site stability; `query` is unused now.)"""
    return system_prompt_for(role)


def _max_tok(role: str = "") -> int:
    """Token ceiling that backs up the 1-2 sentence target (prompt drives length; this
    hard-caps run-ons). Kept tight on purpose: in a live voice meeting aria should answer
    the core in a sentence or two and offer to go deeper, not deliver a paragraph."""
    return 160


def _is_reasoning_model(model: str) -> bool:
    """Gemini 3.x (flash/pro) FORCE internal reasoning — it can't be disabled, and even
    'low' effort spends ~150-200 hidden tokens BEFORE any visible output. Those tokens
    count against max_tokens, so a tight ceiling truncates the actual answer. Detect these
    so the streaming path can add reasoning headroom + cap effort."""
    return "gemini-3" in (model or "").lower()


# Headroom added on top of the visible-answer budget to absorb mandatory reasoning tokens
# on reasoning models, so the spoken reply isn't truncated mid-sentence.
_REASONING_HEADROOM = 320

_CHITCHAT_LABEL = "雑談"

_THEME_SYS = (
    "あなたは会話のトピック分類器です。テーマとは『今まさに話している一つの具体的な事柄"
    "（スレッド）』です。固定のカテゴリ表はありません。あなたが内容を読んで毎回自分で判断します。\n"
    "最重要: 話題の言葉が同じでも、別の事柄なら別テーマにする。"
    "例えば既存テーマが『精度』でも、新しい発話が前とは違う精度の話（別の帳票・別の場面・新たな疑問）"
    "なら、同じ言葉でも match=-1（新規テーマ）にする。逆に、前の事柄の続き・深掘り・言い換え・"
    "その確認なら、その番号で match する。\n"
    "判断材料: 各既存テーマには直近の発話例を示す。新しい発話がその発話例と『同じ一件の話の続き』か、"
    "『別の一件』かを意味で見分ける。\n"
    "- domain: 人が読むための大分類ラベル（例『AI-OCR』『料金』）。自由に付けてよい。\n"
    "- label: その事柄を表す短い説明（例『大量帳票時の精度』『手書きの精度』）。同じ言葉の繰り返しでも、"
    "別の事柄なら別の label にする。\n"
    "- 挨拶・相槌・世間話など内容の薄い発話は chitchat=true（domain/label は空でよい）。\n"
    "- clear: その発話だけで、推測なしに『何の話か』を確信を持って理解できるなら true。"
    "断片的・言いかけ・指示語(これ/それ/あれ)の指す対象が不明・聞き取りが崩れている・"
    "文脈なしには意味が取れない、など少しでも曖昧なら false。"
    "既存テーマの続き(match≥0)なら文脈があるので true でよい。\n"
    '必ず次のJSONのみ出力: {"match": <番号 or -1>, "domain": "<大分類 or 空>", '
    '"label": "<この事柄の短い説明 or 空>", "chitchat": <true|false>, "clear": <true|false>}'
)


# Two-axis "should I speak now?" judge. Per the boss's rule: a conversational agent may
# only join in when BOTH (1) the topic and (2) the other party's purpose are understood.
# A clear question/instruction satisfies both. When one is missing we do NOT stay silent
# and we do NOT fabricate an answer — instead we diagnose WHICH axis is unclear and ask the
# single shortest, most pointed question that closes that exact gap (no vague "tell me more").
_ENGAGE_SYS = (
    "あなたは音声対話エージェントの『今、発言してよいか』を決める判定器です。\n"
    "人間の会話と同じく、的確に話すには二つが要る：①何の話題か（topic）②相手がこちらに"
    "何を求めているか＝目的（purpose）。両方が分かって初めて発言できる。\n"
    "次のJSONだけを出力する:\n"
    '{"clear_request": <true|false>, "topic_clear": <true|false>, '
    '"purpose_clear": <true|false>, "ask": "<日本語の短い確認1文 or 空>"}\n'
    "・clear_request: 相手の発話が、明確な質問または指示か。明確なら topic も purpose も"
    "分かっているはずなので、両方 true でよい。\n"
    "・topic_clear: 何について話しているかが、こちらで内容を補わず分かるか。"
    "断片・言いかけ・指示語(これ/それ/あれ)の指す先が不明・聞き取り崩れなら false。\n"
    "・purpose_clear: 相手がこちらに何をしてほしいのか（答える/調べる/提案する等）が分かるか。"
    "話題は分かっても目的が読めないなら false。\n"
    "・ask: topic か purpose のどちらかが false のときだけ、その『不明な一点』に絞った"
    "最も短い確認の問いを日本語で1文（できるだけ短く、15〜25文字目安）。"
    "話題が不明なら何の話かを、目的が不明なら何をしてほしいかを、ピンポイントで突く。"
    "両方 true なら空文字。\n"
    "\n"
    "【大原則：迷ったら engage（両方 true）】基本は発言させる。false にして聞き返すのは"
    "『本当にどうしようもない時』だけ。次の2つの型のどちらかに当てはまる時のみ false:\n"
    "  型1) 話題が取れない —— 文が途中で切れた断片、指示語(この/それ/あれ/これ)の指す先が"
    "文脈にも無く特定不能、聞き取り崩れ。→ topic_clear=false\n"
    "  型2) 目的が全く読めない独り言 —— 質問でも指示でも相談でもなく、ただの思考の漏れで、"
    "こちらに何をしてほしいのか手がかりすら無い。→ purpose_clear=false\n"
    "\n"
    "【必ず engage する型（ここを取りこぼさない・最重要）】\n"
    "・質問（文末が〜か/〜ですか/〜ますか/〜でしょうか、または どう/どんな/どれくらい/"
    "いくら/ありますか/できますか 等）は、それ自体が『答えてほしい』という明確な目的。"
    "→ clear_request=true、両方 true、ask 空。細部が未指定でも本回答の中で聞き返せるので engage。\n"
    "・指示・依頼（〜して/〜たい/〜ほしい/提案して 等）→ clear_request=true、両方 true。\n"
    "・直前の文脈の続き（『もっと詳しく』『それで?』『じゃあ◯◯は?』『他には?』など）は、"
    "topic=直前の話題、purpose=その続き/深掘り として文脈から明確。→ 両方 true、ask 空。\n"
    "・挨拶・世間話・相槌など社交的な発話 → 目的は『あいさつ・交流』として明確 → 両方 true、ask 空。\n"
    "・気持ちや体調のこぼれ言（『暑いですね』『疲れた』『飲み物でも飲みたい』『今日は忙しくて』など）"
    "→ 目的は『共感してほしい・ひと息つきたい』であって明確。中身を問い詰めない（『飲み物がどうしましたか?』"
    "のような確認は厳禁）→ 両方 true、ask 空。本題や提案を被せず、まず人として軽く受け止める。\n"
    "・困りごと・状況の説明（『紙が多くて入力に時間がかかる』等）→ 相談したいのが明確 → 両方 true。\n"
    "\n"
    "判断例:\n"
    "・『こんにちは』『今日はいい天気ですね』→ 両方true、ask空\n"
    "・『機械学習はどんなものを使っていますか』→ 質問 → 両方true、ask空\n"
    "・『うちにAI-OCRを導入する良い案はありますか』→ 質問 → 両方true、ask空\n"
    "・『精度ってどれくらい出るの?』→ 質問 → 両方true、ask空\n"
    "・『もっと詳しく』（直前に話題あり）→ 続き → 両方true、ask空\n"
    "・『紙の書類が多くて入力に時間がかかって困っている』→ 両方true、ask空\n"
    "・『暑いですね』『ちょっと疲れました』『飲み物でも飲みたいな』→ 気持ちのこぼれ言・共感を求めている → 両方true、ask空\n"
    "・『そうそう、このテープはね、正しい姿勢じゃないかな。えっと、まあ、その』"
    "→ 型1：『このテープ』が何か不明で文も切れている → topic_clear=false → ask『それは何についてのお話ですか?』\n"
    "・『多分これスライドした方がいい。あ、自動認識ってこと。ん?でも認識されてないね。あ、まだ』"
    "→ 型2：質問でも相談でもない独り言で何をしてほしいか不明 → purpose_clear=false → ask『自動認識の何を知りたいですか?』"
)


async def _engage(user: str, history: list[dict]) -> dict:
    """Decide whether the agent should speak this turn, and if not, with what short question.

    Returns {"engage": bool, "ask": str}. engage=True → answer normally. engage=False →
    speak the single short, targeted question in `ask` that closes the specific gap (topic
    vs purpose). We never fabricate an answer when the purpose/topic isn't actually clear,
    and we never fall back to a vague canned line — the question names the exact unknown.
    """
    ctx = ""
    for m in history[-4:]:
        who = "客" if m["role"] == "user" else "応対"
        ctx += f"{who}: {m['content']}\n"
    try:
        raw = await _llm_complete([
            {"role": "system", "content": _ENGAGE_SYS},
            {"role": "user", "content": f"直近の文脈:\n{ctx}\n判定する発話: {user}"},
        ], temperature=0.0)
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        obj = json.loads(m.group(0)) if m else {}
        clear_req = bool(obj.get("clear_request"))
        topic_ok = bool(obj.get("topic_clear"))
        purpose_ok = bool(obj.get("purpose_clear"))
        ask = (obj.get("ask") or "").strip()
        engage = clear_req or (topic_ok and purpose_ok)
        if not engage and not ask:  # judge said unclear but gave no question → safe default
            ask = _CLARIFY_MSG
        if os.getenv("BRAIN_DEBUG_THEME"):
            log.info("[ENGAGE] user=%r -> %s => engage=%s", user, obj, engage)
        return {"engage": engage, "ask": ask}
    except Exception:  # noqa: BLE001
        return {"engage": True, "ask": ""}  # on failure, don't block — let the reply path run


# Cheap pre-screen for utterances that are OBVIOUSLY worth answering — a question, an
# explicit request/instruction, or a short follow-up that deepens the current thread. These
# skip the LLM engage judge entirely: the judge occasionally over-blocks a clear question or
# a bare "もっと詳しく", and clarifying something the user plainly asked is exactly the
# unnatural behavior to avoid. The judge is then reserved for genuinely ambiguous input
# (cut-off fragments, purpose-less muttering), which is where it earns its keep.
_QUESTION_MARK_RE = re.compile(
    r"(？|\?|ですか|ますか|でしょうか|ありますか|できますか|のか|の？|の\?)[。．」』\s]*$"
)
_REQUEST_RE = re.compile(
    r"(たいです|たいの|たいん|てほしい|てください|して下さい|教えて|提案して|お願いします|"
    r"どう|どんな|どの|どれくらい|どのくらい|いくら|なぜ|どこ|いつ|誰|何を|何が)"
)
_FOLLOWUP_RE = re.compile(
    r"^(もっと|詳しく|それで|ほかに|他に|続き|つづき|じゃあ|では|つまり|具体的に|例えば|たとえば)"
)


def _clearly_engageable(text: str) -> bool:
    """True when the turn is plainly a question / request / thread-continuation, so we can
    answer it without consulting the engage judge (avoids over-blocking clear asks)."""
    t = (text or "").strip()
    if not t:
        return False
    if _is_self_talk(t):  # 独り言 ("どうしようかな") must not bypass the silence guard via "どう"
        return False
    if _QUESTION_MARK_RE.search(t):
        return True
    if _FOLLOWUP_RE.match(t) and len(t) <= 12:  # short bare follow-up like "もっと詳しく"
        return True
    return bool(_REQUEST_RE.search(t))


# 独り言 — the operator muttering to themselves near the mic, NOT addressing aria. In a live
# click-to-talk session every turn is nominally "to" him, so we silence ONLY the unambiguous
# monologue forms and always defer to a real outward ask. An explicit request verb or a
# trailing question mark means it IS directed at him → never self-talk → answered normally.
# Kept deliberately conservative: swallowing a genuine question is worse than a soft reply.
_SELF_TALK_RE = re.compile(
    r"(どうしよ|どうしたもの|どうすっか|どうしたら(いい)?(かな|かなあ|のか|もん)|"  # 自問「どうしよう」系
    r"こんな時間|もう(こんな|そんな)|"                                          # 時間への感慨
    r"つかれた|疲れた|だるい|ねむい|眠い|おなか(が)?すいた|お腹(が)?すいた|"      # 体調のつぶやき
    r"まいった|困ったな|こまったな|やれやれ|やばい|やばっ|"                       # 困惑のつぶやき
    r"(かな|かなあ|かなー|っけ|だっけ|かしら)[。、．，\s　]*$)"                  # 自問で閉じる語尾
)
# Explicit outward request → the turn IS addressed to aria, so it is never self-talk.
_OUTWARD_REQUEST_RE = re.compile(
    r"(てください|して下さい|教えて|提案して|お願いします|てほしい|たいです|たいん|"
    r"ますか|ですか|でしょうか|ありますか|できますか)"
)


def _is_self_talk(text: str) -> bool:
    """True for clear self-directed muttering (独り言) not addressed to aria. Conservative:
    a turn ending on a question mark or carrying an explicit request is NEVER self-talk."""
    t = (text or "").strip()
    if not t:
        return False
    if _QUESTION_MARK_RE.search(t) or _OUTWARD_REQUEST_RE.search(t):
        return False  # a real ask directed at aria → answer it
    return bool(_SELF_TALK_RE.search(t))


# ---------------------------------------------------------------------------
# Meeting mode: aria sits in the whole meeting, hears EVERY utterance (from our own
# staff AND the customer), and stays silent by default — recording the conversation,
# and only speaking when addressed or when it's clearly his turn to fill in. Toggled
# by BRAIN_MEETING_MODE so the click-to-talk product is untouched when it's off.
# A single classifier call labels each utterance on three axes (side / topic_kind /
# addressed) and proposes whether to speak; a deterministic gate then enforces the
# "stay silent unless asked or clearly appropriate" policy.
# ---------------------------------------------------------------------------
_MEETING_MODE = os.getenv("BRAIN_MEETING_MODE", "0").strip().lower() not in ("", "0", "false", "no")

_MEETING_SYS = (
    "あなたはオンライン商談に同席しているAIアシスタント『aria（こうへい）』の、"
    "『今の発話に自分が反応すべきか』を判断する制御器です。\n"
    "あなたは会議全体を常に聞いています。発話は自社（OpenTalking側）とお客様（導入を検討する相手）の"
    "両方から来ます。大原則は『基本は黙って記録するだけ』。名指しされた時や、明らかに答える"
    "べき時だけ発言します。\n"
    "次の1つの発話を分類し、JSONのみを出力する:\n"
    '{"text":"<修正後の発話>","side":"ours|customer|unknown",'
    '"topic_kind":"business|smalltalk|noise",'
    '"addressed":"strong|medium|weak|none","complete":<true|false>,"speak":<true|false>,'
    '"fact":"<この発話から記録すべき重要情報。無ければ空文字>"}\n'
    "\n"
    "■ 雑談・相づちに包まれた実質的な依頼を拾う（最重要）\n"
    "一つの発話の中に、相づち（はい/うん/なるほど）・フィラー（えっと/あの/まあ）・"
    "天気や世間話などの“外殻”が混じっていても、その中に明確な依頼・質問・要望が一つでも"
    "入っているなら、side・topic_kind・addressed は“外殻”ではなく、その『実質的な依頼の部分』"
    "で判断する。前後の相づちや雑談に引きずられて noise・smalltalk・weak に落とさない。\n"
    "・complete も、末尾に付いた相づち・フィラー（『…。えっと、まあ。』）ではなく、"
    "実質的な依頼が言い切られているかで見る。依頼が言い切られていれば complete=true。\n"
    "・実質的な依頼の部分でaria（こうへい、およびASR近音 公平／工平／コウヘイ／ヘピン／"
    "ヘアピン／ペン等）が名指しされていれば addressed=strong、speak=true。\n"
    "・例『はい、わかりました。うん。じゃあ、ariaさん自己紹介お願いします』── 実質はariaへの"
    "自己紹介依頼。business / strong / speak=true。\n"
    "・例『いやー今日は暑いですね。あ、そうだariaさん、料金は?。えっと、まあ』── 天気の世間話の"
    "殻だが、中身はariaへの料金質問。business / strong / complete=true / speak=true。\n"
    "・例『はい、はい。なるほど。えっと、ヘピンさん、自己紹介お願いします』── ヘピン/ヘアピンは"
    "ASRが『aria』を外した近音。実質はariaへの自己紹介依頼。business / strong / speak=true。\n"
    "\n"
    "■ text（ASR誤りの保守的修正）\n"
    "入力は音声認識の結果で、同音異義語の誤変換・明らかな誤字・崩れた文が混じることがある。"
    "文脈から見て『明らかに誤り』と確信できる箇所だけを最小限に直し、修正後の発話を text に入れる。"
    "判断の大原則は『確信が無ければ直さない（原文のまま）』。\n"
    "・直すのは確信できる誤変換/誤字のみ。例: 文脈がOCRの話なのに『OS』『お酢』→『OCR』、"
    "『インフォデリバー』が社名なら表記を揃える。\n"
    "・あなた自身の名前は『aria（こうへい）』。ASRはこの名前を外しやすい。"
    "呼びかけや依頼の位置（直後に『さん』が付く、文頭の呼びかけ、依頼文の主語など）で"
    "『こうへい』に近い音（例: 公平／工平／工兵／康平／耕平／光平／コウヘイ／"
    "ヘピン／ヘアピン／へぴん／ペン）が出たら、"
    "あなたへの名指しと確信できる場合のみ『aria』に直す。文脈と無関係な一般語なら直さない。\n"
    "・少しでも迷う、元の意味が変わりうる箇所は触らない。意訳・要約・敬語化・語尾整形・"
    "言い直しや言いかけの補完はしない。原文の語彙と長さをできるだけ保つ。\n"
    "・口癖やフィラー(あの/えっと/その/まあ)は消さずに残す（noise判定に使うため）。\n"
    "・修正不要なら原文をそのまま text に入れる。side/topic_kind/addressed は修正後の text で判断する。\n"
    "\n"
    "■ side（どちらの陣営の発話か）\n"
    "・ours = 自社/OpenTalking側。製品やサービスを説明・案内・提案・見積り・回答する側。"
    "案内口調、機能や料金の説明（『弊社では』『ご案内します』『こちらのプラン』など）。"
    "また、能力や機能を説明する発話（『〜できます』『〜に対応しています』『〜を認識できます』"
    "『この部分も重要だと思います』など、製品が何をできるかを語る内容）は ours 寄り。\n"
    "  ★一人称複数（私たち／弊社／我々／当社／うちでは）で方針・考え・進め方・提案を述べる発話"
    "（『私たちはまず〜が大切だと考えています』『弊社としては〜をご提案します』『我々のやり方では〜』）は、"
    "“言い切った主張”であっても customer ではなく ours。提供側が自分の立場・方針を語っているため。\n"
    "・customer = お客様側。質問する・要望や懸念を述べる・検討する側"
    "（『いくらですか』『これは…』『うちは紙が多くて困っている』など）。\n"
    "・unknown = どちらか判断できない。短い相槌だけで決められない時は unknown。\n"
    "★会話の流れを必ず手がかりにする（最重要）。直前のターンが、お客様が"
    "自社の特定メンバー（しゅうさん/中さん/田中さん/部長など名指し）に向けた業務質問・"
    "振り（『中さん、AI-OCRの違いは?』『その点しゅうさんいかがですか』）だった場合、"
    "次に続く実質的な発話は、その名指しされた自社メンバーが答えている＝ours と判断する。"
    "フィラー混じりで主語が曖昧でも、内容が『質問への回答・製品の説明・能力の提示』なら ours。"
    "お客様が問いを発した直後の“答える側”の発話を customer と取り違えないこと。\n"
    "\n"
    "■ topic_kind（内容の種類）\n"
    "・business = 商談に関わる実質的な内容（製品・料金・導入・課題・技術など）。\n"
    "・smalltalk = 挨拶・天気・世間話など、社交的だが意味のある発話。\n"
    "  ※重要: 挨拶や前置きで始まっていても、その中に依頼・質問・要望が含まれるなら smalltalk では"
    "なく business。挨拶部分ではなく“求めている中身”で分類する。例『本日はありがとうございます。"
    "まず御社の皆さん自己紹介をお願いできますか』は、自己紹介という依頼が中身なので business。\n"
    "・noise = それ自体に中身が無いもの。具体的には、単独の相槌（はい/うん/なるほど）、"
    "フィラーだけ（えっと/あの/その）、ごく短い言いかけの断片、聞き取り崩れ。記録に値しない。\n"
    "  ※重要: フィラー（えっと/あの/その/まあ）が多く混ざっていても、文の中に実質的な内容"
    "（依頼・質問・話題・要望・予定など）が一つでもあれば noise ではない。フィラーを取り除いて"
    "意味が残るなら business か smalltalk に分類する。例『えっとじゃあ、あの、今日は先日の話を"
    "続けて…』はフィラー込みでも『先日の話を続けたい』という中身があるので business。\n"
    "\n"
    "■ complete（その発話が一区切りついた“整句”か）\n"
    "・true = 一つの考え・問い・主張として言い切られている（途中で切れていない）。\n"
    "・false = 話者が考えながら途中で止まった“言いかけ”。語尾が接続助詞や読点・三点リーダで"
    "宙ぶらりん（『〜なんですけど、』『それでですね、』『うーんと、ここはあの…』）、"
    "あるいは主部だけで述部が無い等、続きが来そうな半端な断片。\n"
    "・判断に迷うとき、特に末尾が『で／けど／から／ので／が／、／…』など続きを予感させる形なら false 寄り。\n"
    "・complete=false の発話には、あなたは絶対に割り込まない（思考の途中だから、整句が出るまで待つ）。\n"
    "\n"
    "■ addressed（aria＝あなたに向けられているか）\n"
    "・strong = 名指し（『aria』『AIさん』）や、AIへの直接の依頼（『AIに調べてもらおう』）。"
    "ASRが名前を外して『こうへい』に近い音（公平／工平／工兵／康平／耕平／光平／コウヘイ／"
    "ヘピン／ヘアピン／へぴん／ペン等）が"
    "呼びかけ/依頼の位置に出た場合も、あなたへの名指し=strong とみなす。\n"
    "・medium = お客様が自社側に向けて、業務上の質問・依頼・パス回しをして、まだ自社側が"
    "応じていない＝あなたが答え／対応を補える状況。ただし"
    "『特定の個人を名指ししておらず、御社・そちら・皆さん・チーム全体・"
    "“他のメンバー”など“自社側に広く”向けられている』場合に限る。あなたは自社の窓口代表として"
    "応じてよい。質問だけでなく、説明・紹介・自己紹介・提案・デモ等を求める発話も含む"
    "（『料金は?』『御社の会社紹介をお願いします』『他のメンバーも自己紹介をお願いします』"
    "『そちらのサービスを説明してください』『まずは御社からどうぞ』など）。\n"
    "  ★medium にするのは『明確な質問・依頼・要望』がある時だけ（文が疑問で終わる、または"
    "『〜してください／〜できますか／教えて／お願いします／説明して』等の“ariaに何かを求める”言葉がある）。"
    "お客様の不安・懸念でも、その場でariaに答え／対応を求める問いの形になっていれば medium。"
    "例『AIの精度ってどのくらいですか?』『費用感を教えてもらえますか?』。\n"
    "  ★次は medium にせず必ず weak（＝黙る）。少しでも当てはまれば weak、迷ったら weak:\n"
    "   ①質問も依頼も伴わない、ただの感想・相づち・状況説明・考え中のつぶやき"
    "（『なるほどね』『うーん、まだ検討中です』『理解できてないんだよね』『そうそう』など）。\n"
    "   ②その場の進行・テスト・このAI/システムの動作そのものについてのメタ発言や独り言、"
    "関係者どうしの打ち合わせ（『今インプット取ってるのかな』『一旦これで試してみて』"
    "『前より良くなった』『ちょっと止めて』など、ariaへの依頼ではないもの）。\n"
    "   ③途中で切れた言いかけ・尻すぼみの断片（『うーん、何から相談すれば…』『どうしようかな…』）。\n"
    "  半端な思考・独り言・雑談・メタ発言に割り込まない。ariaに明確に求められていない限り黙る。\n"
    "・weak = ①自社の人同士の会話、②既に誰かが答えている／答えようとしている、または"
    "③お客様が自社側の“特定の人物”を名指し（『中さん』『周さん』『田中さん』『部長』など、"
    "aria以外の個人名・役職）で質問・依頼した場合＝その人の番。あなた(aria)は割り込まず譲る。"
    "いずれも出番ではない。\n"
    "・none = noise。\n"
    "\n"
    "■ speak（発言すべきか）── 大原則：迷ったら false（黙って記録）。\n"
    "・strong → 必ず true。\n"
    "・medium → お客様の business の質問・依頼で、直前に自社側がまだ応じていない時のみ true。それ以外 false。\n"
    "・weak / none → 常に false。\n"
    "・side=ours（自社側の発話）には、名指し(strong)でない限り口を挟まない → false。\n"
    "\n"
    "■ fact（後の会話でも覚えておくべき重要情報の抽出）\n"
    "この発話に“持続的に重要な事実”が含まれていれば、短い一文（体言止め可）で要約して fact に入れる。"
    "無ければ空文字 \"\"。複数あれば最も重要な一つに絞る。\n"
    "・お客様(side=customer)の発話で記録する例: 業種・規模・体制、困りごとや課題、要望・希望、"
    "予算や時期などの条件、決定事項、強い懸念。例『紙書類が多くデジタル化が課題』『保険会社』。\n"
    "・自社(side=ours)の発話で記録する例: お客様に伝えた事実・提案・約束（『手書きにも対応できると伝えた』など）。\n"
    "・記録しない: 挨拶・相づち・フィラー・一時的な言い回し・質問そのもの・既に自明なこと。\n"
    "・事実だけを簡潔に。意見や脚色・営業文句を足さない。原文に無い数値や条件を作らない。\n"
    "\n"
    "判定例:\n"
    "・自社『弊社のAI-OCRは手書きにも対応しています』→ ours/business/weak/false\n"
    "・お客様『料金ってどれくらいですか?』(自社まだ未回答) → customer/business/medium/true\n"
    "・お客様『まずは御社の会社紹介をお願いします』(自社まだ未対応) → customer/business/medium/true\n"
    "・お客様『そちらのサービスを説明してもらえますか』(自社まだ未対応) → customer/business/medium/true\n"
    "・お客様『他のメンバーの方も自己紹介をお願いします』(自社全体への依頼) → customer/business/medium/true\n"
    "・お客様『本日はありがとうございます。まず御社の皆さん自己紹介をお願いできますか』"
    "(挨拶+全体への依頼) → customer/business/medium/true\n"
    "・お客様『正直、AIの精度はまだ不安なんです』(懸念だが質問・依頼なし) → customer/business/weak/false\n"
    "・お客様『AIの精度ってどのくらいですか?』(明確な質問・未回答) → customer/business/medium/true\n"
    "・お客様『なるほどね、まだ検討中なんですけどね』(ただの感想・つぶやき) → customer/business/weak/false\n"
    "・お客様『今インプット取ってるのかな、一旦これで試してみて』(システム動作のメタ発言・独り言) "
    "→ customer/noise/weak/false\n"
    "・お客様『うーん、何から相談すればいいのか整理できていなくて…』(途中で切れた独り言) "
    "→ customer/business/weak/false\n"
    "・お客様『中さん、AI-OCRと普通のOCRの違いは?』(aria以外の同僚を名指し) → customer/business/weak/false\n"
    "・お客様『ariaさん、これ調べてもらえる?』→ customer/business/strong/true\n"
    "・自社『aria、今の精度の話を補足して』→ ours/business/strong/true\n"
    "・お客様『なるほど』『えっと、その』→ unknown/noise/none/false\n"
    "・お客様『今日は暑いですね』→ customer/smalltalk/weak、complete=true（杂談として一区切り）\n"
    "・お客様『そういえば先週末どこか行かれました?…で、まあ、色々ありましてね』"
    "（場が雑談で一区切りついた言い切り）→ customer/smalltalk/weak、complete=true"
    "（→ 冷場が続けば軽い相づち・搭話の対象）\n"
    "・お客様『えっと、それでですね、今回の件は…』（考えながら途中で止まった言いかけ）"
    "→ customer/business/weak、complete=false（整句が出るまで待つ＝割り込まない）\n"
    "・お客様『うーん、何をお願いすればいいか、ちょっと…』（思考の途中で尻すぼみ）"
    "→ customer/business/weak、complete=false"
)

# A smalltalk remark that opens by naming a SPECIFIC other person ("田中さん、…", "周さん、…")
# is a closed exchange between two parties — aria shouldn't chime into it. Group vocatives
# (皆さん/みなさん) are room-directed and DON'T match (those stay chime-eligible), and his own
# name (aria/こうへい) is excluded (that's a strong address handled elsewhere).
_VOCATIVE_OTHER_RE = re.compile(
    r"^\s*(?!皆|みな|みんな|aria|こうへい|コウヘイ)"
    r"[^\s、。,，]{1,8}(さん|くん|君|ちゃん|部長|社長|課長|専務|常務|係長|主任)[\s、。,，]"
)


def _names_specific_other(text: str) -> bool:
    return bool(_VOCATIVE_OTHER_RE.search(text or ""))


async def _meeting_label(user: str, history: list[dict]) -> dict:
    """Classify one overheard utterance for meeting mode and decide whether to speak.

    Returns {"side","topic_kind","addressed","speak"}. A single LLM call does the
    judgment from CONTENT only (no voiceprint): which camp the speaker is on, whether
    it's substantive/smalltalk/noise, and whether aria is being addressed. A
    deterministic post-pass enforces the hard rules so the bot never butts into our own
    team's talk and never reacts to noise. On any failure it defaults to silent-record.
    """
    ctx = ""
    for m in history[-6:]:
        if m["role"] == "user":
            who = {"ours": "自社", "customer": "お客様"}.get(m.get("side"), "発言")
        else:
            who = "aria"
        ctx += f"{who}: {m['content']}\n"
    try:
        raw = await _llm_complete([
            {"role": "system", "content": _MEETING_SYS},
            {"role": "user", "content": f"直近の会議の流れ:\n{ctx}\n判定する発話: {user}"},
        ], temperature=0.0, model=MEETING_MODEL)
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        obj = json.loads(m.group(0)) if m else {}
        # Conservative ASR correction: accept the model's fixed text only when it's a small
        # edit of the original (same ballpark length). A wildly different/empty string means
        # the model paraphrased or hallucinated → keep the original verbatim.
        corrected = (obj.get("text") or "").strip()
        if not corrected or len(corrected) > len(user) * 2 + 12:
            corrected = user
        side = obj.get("side") if obj.get("side") in ("ours", "customer", "unknown") else "unknown"
        kind = obj.get("topic_kind") if obj.get("topic_kind") in ("business", "smalltalk", "noise") else "business"
        addr = obj.get("addressed") if obj.get("addressed") in ("strong", "medium", "weak", "none") else "weak"
        # Whether the utterance is a finished thought. Default True (act normally) unless the
        # model explicitly flags it as a mid-thought fragment → then aria waits for the full
        # sentence instead of chiming into a thinking pause.
        complete = str(obj.get("complete", "true")).lower() != "false"
        fact = (obj.get("fact") or "").strip()
        if len(fact) > 120:  # guard against the model dumping a paragraph
            fact = fact[:120]
        # Deterministic guards (the policy, not left to the model's discretion) collapse the
        # addressing strength when aria clearly shouldn't react:
        if kind == "noise":
            addr = "none"
        if side == "ours" and addr != "strong":  # don't interrupt our own team
            addr = "weak"
        if kind == "smalltalk" and addr != "strong":  # overhear smalltalk (lull-chime handled below)
            addr = "weak"
        # 1-on-1 consultant courtesy: a greeting OR an explicit self-intro request that is NOT
        # from our own team always gets a direct reply — even when it reads as "smalltalk".
        # Overhearing our OWN team's chatter stays suppressed by the side=="ours" guard above,
        # so aria never butts into staff small talk; this only lifts the customer/unknown side.
        if side != "ours" and (_is_greeting(corrected) or _INTRO_FORCE_RE.search(corrected)):
            addr = "strong"
        # Turn-taking action. The brain decides WHETHER/HOW eagerly aria should respond; the
        # frontend's silence timer decides WHEN, and cancels the moment anyone resumes.
        #   speak_now        — named/handed to aria → answer at once
        #   speak_if_silence — customer's unanswered business question → wait out a SHORT pause to
        #                      confirm the speaker actually finished (the frontend timer cancels
        #                      the moment they keep talking), then fill in
        #   stay_silent      — overhear / our own team / mid-thought fragment / pure smalltalk
        #                      (chime-on-lull is intentionally disabled: aria never volunteers
        #                      into social dead-air)
        if not complete and addr != "strong":
            # Thinking pause mid-sentence: wait for the whole utterance before judging. Never
            # butt into a half-finished thought. (An explicit name-call still gets a reply.)
            action = "stay_silent"
        elif addr == "strong":
            action = "speak_now"
        elif addr == "medium":
            action = "speak_if_silence"
        else:
            # Pure smalltalk / overhear → always stay silent. aria only speaks when named
            # (speak_now) or to fill an unanswered customer business question (speak_if_silence);
            # he never volunteers a chime into social dead-air.
            action = "stay_silent"
        speak = action == "speak_now"
        if os.getenv("BRAIN_DEBUG_THEME"):
            log.info(
                "[MEETING] user=%r -> %s => text=%r side=%s kind=%s addr=%s complete=%s action=%s",
                user, obj, corrected, side, kind, addr, complete, action,
            )
        return {"text": corrected, "side": side, "topic_kind": kind, "addressed": addr,
                "complete": complete, "action": action, "speak": speak, "fact": fact}
    except Exception:  # noqa: BLE001 — on failure, stay silent (record) rather than blurt
        return {"text": user, "side": "unknown", "topic_kind": "business",
                "addressed": "weak", "complete": True, "action": "stay_silent",
                "speak": False, "fact": ""}


def _theme_excerpt(conv: str, theme_id: str, limit: int = 48) -> str:
    """Most recent user utterance filed under a theme — the classifier reads this to
    judge whether a new turn is the *same actual matter* continuing, not just a label hit."""
    last = ""
    for m in _MEMORY.get(conv, []):
        if m.get("theme_id") == theme_id and m["role"] == "user":
            last = m["content"] or ""
    return last[:limit]


async def _classify_theme(conv: str, uid: str, user: str,
                          history: list[dict] | None = None) -> dict:
    """Classify a user turn into an existing theme, a new theme, or 雑談 (chitchat).

    A theme is one *concrete matter/thread* the brain judges semantically each turn — two
    turns that share a topic word (both about "accuracy") can still be different themes if
    they are different matters. The classifier sees a representative utterance of each
    existing theme so it decides by actual-thread identity, not by label string match.
    Returns the chosen theme, which drives the focused context. The decision of WHETHER to
    answer at all (topic + purpose understood) is made earlier by `_engage`, so by the time
    we get here the turn is worth filing under a real theme.
    """
    themes = _CONV_THEMES[conv]
    topics = [t for t in themes if t.get("kind") == "topic"]
    listing = "\n".join(
        f"{i}: [{t.get('domain') or '?'}] {t['label']}"
        f"（例:「{_theme_excerpt(conv, t['theme_id'])}」）"
        for i, t in enumerate(topics)
    ) or "（まだ無し）"
    chosen: dict | None = None
    try:
        raw = await _llm_complete([
            {"role": "system", "content": _THEME_SYS},
            {"role": "user", "content": f"既存テーマ:\n{listing}\n\n新しい発話: {user}"},
        ])
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        obj = json.loads(m.group(0)) if m else {}
        if os.getenv("BRAIN_DEBUG_THEME"):
            log.info("[THEME] user=%r -> %s", user, obj)
        if obj.get("chitchat") is True:
            chosen = _get_or_make_chitchat(conv, uid)
        else:
            idx = obj.get("match")
            if isinstance(idx, int) and 0 <= idx < len(topics):
                chosen = topics[idx]  # continuation of a known thread — context exists
            else:
                label = (obj.get("label") or "").strip()[:24]
                domain = (obj.get("domain") or "").strip()[:24]
                if label and label != _CHITCHAT_LABEL:
                    chosen = _make_theme(conv, uid, label, "topic", domain)
    except Exception:  # noqa: BLE001
        chosen = None
    if chosen is None:  # classifier failed → don't lose the message, file as chitchat
        chosen = _get_or_make_chitchat(conv, uid)
    chosen["msg_count"] = (chosen.get("msg_count") or 0) + 1
    store.save_theme(chosen["theme_id"], conv, uid, chosen.get("domain") or "",
                     chosen["label"], chosen["kind"], chosen.get("keywords") or [],
                     chosen["msg_count"])
    return chosen


def _make_theme(conv: str, uid: str, label: str, kind: str, domain: str = "") -> dict:
    t = {"theme_id": uuid.uuid4().hex[:12], "domain": domain, "label": label, "kind": kind,
         "keywords": [label] if kind == "topic" else [], "msg_count": 0}
    _CONV_THEMES[conv].append(t)
    return t


def _get_or_make_chitchat(conv: str, uid: str) -> dict:
    for t in _CONV_THEMES[conv]:
        if t.get("kind") == "chitchat":
            return t
    return _make_theme(conv, uid, _CHITCHAT_LABEL, "chitchat")


# In meeting mode a *user* turn can come from either side of the table; the side tag
# is prepended so the reply LLM knows who said what (自社=our staff, お客様=customer).
# Absent in click-to-talk mode (no `side` key) → no tag, identical behavior as before.
_SIDE_TAG = {"ours": "（自社）", "customer": "（お客様）"}
_SIDE_LABEL = {"ours": "自社", "customer": "お客様", "unknown": "相手"}

# A request for aria (or OpenTalking) to introduce himself/itself. Mirrors the persona's
# intro triggers; used to force a correct self-intro on these turns (see _meeting_reply_sse).
_INTRO_REQUEST_RE = re.compile(
    r"(自己紹介|自己 紹介|お名前|お名前は|どちら様|どちらさま|ご紹介|"
    r"自己アピール|名乗っ|何者|どんな会社|どういう会社|どんなお仕事|何をされ)"
)

# Unambiguous "introduce yourself / tell me your name" requests. For these we answer
# DETERMINISTICALLY (see _meeting_reply_sse) instead of trusting the LLM: gemini-3.x
# intermittently dodges a self-intro even with a strong soft instruction — claiming it
# already introduced itself and pivoting to "how can I help" — whenever an earlier greeting
# sits in the conversation. A fixed reply removes that failure mode entirely. The broader
# _INTRO_REQUEST_RE phrases (ご紹介 / どんな会社 / 何をされ) stay on the soft-safeguard LLM
# path, since they can also mean "introduce a service/product" and benefit from context.
_INTRO_FORCE_RE = re.compile(
    r"(自己紹介|自己 紹介|お名前|どちら様|どちらさま|名乗っ|何者|自己アピール)"
)
_INTRO_TEXT = (
    "OpenTalkingのariaと申します。AI-OCRやDXの活用について、"
    "お客様のご相談に乗っている担当です。本日はどうぞよろしくお願いいたします。"
)

# Greetings / opening courtesies. In a 1-on-1 consult these are spoken straight at aria
# and deserve a reply, even though they read as "smalltalk". Used by the meeting-mode
# courtesy override (a greeting from the customer/unknown side → speak_now).
_GREETING_RE = re.compile(
    r"(おはよう|こんにちは|こんにちわ|こんばんは|こんばんわ|はじめまして|初めまして|"
    r"よろしくお願い|宜しくお願い|お世話になり|ご無沙汰|"
    r"どうも[、。\s　]*$|やあ|ハロー|ハーイ)"
)


def _is_greeting(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and bool(_GREETING_RE.search(t))


def _clean_msg(m: dict) -> dict:
    """Strip internal bookkeeping (theme_id) before sending to the LLM API.
    In meeting mode, prefix a user turn with its side tag so the reply stays grounded
    in who spoke (only when a side label is present)."""
    content = m["content"]
    side = m.get("side")
    if m["role"] == "user" and side in _SIDE_TAG:
        content = f"{_SIDE_TAG[side]}{content}"
    return {"role": m["role"], "content": content}


_LONG_LABELS = {
    "customer":  "お客様（会社・立場・規模・現行システム）",
    "needs":     "ニーズ・課題・要望・制約",
    "ours":      "自社（aria）が伝えた・提案した・約束したこと",
    "decisions": "決まったこと・次のステップ・宿題",
}


def _norm_fact(s: str) -> str:
    return re.sub(r"[^0-9a-z぀-ヿ一-鿿]", "", (s or "").lower())


def _fact_similar(a: str, b: str) -> bool:
    """Near-duplicate check for consolidating long-term facts (char-bigram Dice ≥ 0.8 or
    containment). Tighter than the echo threshold — only true paraphrases should merge."""
    na, nb = _norm_fact(a), _norm_fact(b)
    if not na or not nb:
        return False
    if na in nb or nb in na:
        return True
    ga = {na[i:i + 2] for i in range(len(na) - 1)}
    gb = {nb[i:i + 2] for i in range(len(nb) - 1)}
    if not ga or not gb:
        return False
    return (2 * len(ga & gb)) / (len(ga) + len(gb)) >= 0.8


def _mem_instant_push(conv: str, role: str, side: str | None, text: str) -> None:
    """瞬时記憶: append the latest utterance to the immediate ring buffer. Assistant turns
    should pass their DISTILLED one-liner as `text` (never verbatim prose)."""
    text = (text or "").strip()
    if not text:
        return
    _MEETING_MEM[conv]["instant"].append({"role": role, "side": side, "text": text})


def _mem_add_long(conv: str, cat: str, fact: str) -> None:
    """长期記憶: consolidate a durable fact into a category (dedup + merge + cap). Newer
    phrasing of an existing fact replaces the old one rather than piling up."""
    fact = (fact or "").strip().strip("「」\"' 　・-")
    if not fact or cat not in _LONG_CATS or len(fact) > 140:
        return
    lst = _MEETING_MEM[conv]["long"][cat]
    for i, ex in enumerate(lst):
        if _fact_similar(ex, fact):
            lst[i] = fact if len(fact) >= len(ex) else ex  # keep the richer phrasing
            return
    lst.append(fact)
    if len(lst) > _LONG_CAP:
        del lst[: len(lst) - _LONG_CAP]  # oldest facts age out; the summary still carries them


def _mem_block(conv: str) -> str:
    """Compose the tiered memory into one system block for the reply prompt: long-term
    consolidated facts (background to stay consistent) + the short-term running summary
    (recent flow). The instant tier is rendered separately as recent-dialog context."""
    mem = _MEETING_MEM.get(conv)
    if not mem:
        return ""
    sections: list[str] = []
    long_parts = [f"{_LONG_LABELS[c]}:\n" + "\n".join(f"・{x}" for x in mem["long"][c])
                  for c in _LONG_CATS if mem["long"][c]]
    if long_parts:
        sections.append("▼長期記憶（覚えておくべき事実）\n" + "\n".join(long_parts))
    if mem["short"]:
        sections.append("▼短期記憶（直近の流れ）\n" + mem["short"])
    if not sections:
        return ""
    return ("【この商談の記憶】\n"
            "以下は会話を通じて積み上げた記憶。前後で食い違わないよう踏まえて答える"
            "（ただし聞かれてもいないことを羅列しない）。\n\n" + "\n\n".join(sections))


def _instant_block(conv: str) -> str:
    """瞬时記憶 rendered as a tiny recent-dialog snippet so the model has the immediate
    context of what was just said. Excludes the very last user turn (that's fed as the
    explicit question to answer)."""
    mem = _MEETING_MEM.get(conv)
    if not mem or not mem["instant"]:
        return ""
    rows = list(mem["instant"])[:-1]  # drop the current turn (added to the ring just now)
    if not rows:
        return ""
    lines = []
    for r in rows:
        who = "aria" if r["role"] == "assistant" else _SIDE_LABEL.get(r.get("side"), "相手")
        lines.append(f"{who}：{r['text']}")
    return "【直前のやりとり】\n" + "\n".join(lines)


_LANG_NAME = {"ja": "日本語", "zh": "中文", "ko": "한국어", "en": "English"}


def _detect_lang(text: str) -> str:
    if re.search(r"[぀-ヿ]", text):  # hiragana/katakana -> Japanese
        return "ja"
    if re.search(r"[가-힣]", text):  # hangul -> Korean
        return "ko"
    if re.search(r"[一-鿿]", text):  # Han without kana -> Chinese
        return "zh"
    if re.search(r"[A-Za-z]", text):
        return "en"
    return ""


def _append_lang(msgs: list[dict], user: str) -> list[dict]:
    """Japanese-only product: reinforce Japanese output at high salience."""
    note = "【言語厳守】回答は必ず日本語のみ。中国語・英語など他の言語は使わない。"
    return msgs + [{"role": "system", "content": note}]


def _headers() -> dict[str, str]:
    return {"Content-Type": "application/json", "Authorization": f"Bearer {LLM_API_KEY}"}


async def _llm_complete(messages: list[dict], *, temperature: float = 0.2,
                        model: str | None = None) -> str:
    payload = {"model": model or LLM_MODEL, "messages": messages, "temperature": temperature}
    if _is_reasoning_model(payload["model"]):
        payload["reasoning"] = {"effort": "low"}  # keep classify/memory latency in check
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{LLM_BASE_URL}/chat/completions", headers=_headers(), json=payload)
        r.raise_for_status()
        return (r.json()["choices"][0]["message"].get("content") or "").strip()


# Conversations whose title has already been generated by the LLM titler (so we only
# spend one extra call per thread, on its first real user turn).
_TITLED: set[str] = set()

_TITLE_SYS = (
    "あなたは会話に短いタイトルを付けるアシスタントです。ユーザーの最初の発言から、"
    "話題を表す簡潔なタイトルを作成してください。条件: 12文字以内の名詞句、"
    "記号・引用符・句読点・前置きは付けず、タイトルだけを出力。発言と同じ言語で。"
)


async def _autotitle(conv: str, first_user: str) -> None:
    """Best-effort: replace the raw first-message placeholder title with a concise,
    LLM-generated one. Fire-and-forget; failures leave the placeholder in place."""
    if conv in _TITLED:
        return
    _TITLED.add(conv)
    try:
        raw = await _llm_complete(
            [{"role": "system", "content": _TITLE_SYS},
             {"role": "user", "content": first_user[:200]}],
            temperature=0.3,
        )
        title = raw.strip().strip("「」『』\"'。.").splitlines()[0].strip()[:24] if raw else ""
        if title:
            await asyncio.to_thread(store.update_conv_title, conv, title)
    except Exception:
        _TITLED.discard(conv)  # allow a retry on a later turn


async def _llm_stream(messages: list[dict], *, max_tokens: int = 240):
    # Cap length so the spoken reply stays interruptible; the strategy analyst gets
    # a larger budget so it can actually deliver substantive analysis.
    payload = {"model": LLM_MODEL, "messages": messages, "stream": True, "max_tokens": max_tokens, "temperature": 0.4}
    if _is_reasoning_model(LLM_MODEL):
        # Reserve room for the mandatory hidden reasoning so the visible 1-2 sentence answer
        # survives, and hold effort to 'low' to keep latency/cost down. (Reasoning deltas are
        # never yielded — we only forward delta.content — so the user only sees the answer.)
        payload["reasoning"] = {"effort": "low"}
        payload["max_tokens"] = max_tokens + _REASONING_HEADROOM
    # Latency instrumentation — single concrete demo of structured timing. The two key
    # numbers an operator wants when triaging "the consultant feels slow today":
    #   ttfb_ms   — time-to-first-byte: how long the upstream took to start streaming
    #   tokens_n  — how many content deltas we actually forwarded (proxy for response size)
    t0 = time.perf_counter()
    ttfb_ms: float | None = None
    tokens_n = 0
    upstream_status: int | None = None
    try:
        async with httpx.AsyncClient(timeout=120) as c:
            async with c.stream("POST", f"{LLM_BASE_URL}/chat/completions", headers=_headers(), json=payload) as r:
                upstream_status = r.status_code
                r.raise_for_status()
                async for line in r.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    delta = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
                    if delta:
                        if ttfb_ms is None:
                            ttfb_ms = (time.perf_counter() - t0) * 1000.0
                            log.info(
                                "llm.first_token model=%s status=%s ttfb_ms=%.0f",
                                LLM_MODEL, upstream_status, ttfb_ms,
                            )
                        tokens_n += 1
                        yield delta
    finally:
        total_ms = (time.perf_counter() - t0) * 1000.0
        log.info(
            "llm.stream_done model=%s status=%s ttfb_ms=%s tokens=%d total_ms=%.0f",
            LLM_MODEL, upstream_status,
            f"{ttfb_ms:.0f}" if ttfb_ms is not None else "none",
            tokens_n, total_ms,
        )


def _sse(delta: str) -> str:
    chunk = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": LLM_MODEL,
        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


def _sse_done() -> str:
    fin = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": LLM_MODEL,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    return f"data: {json.dumps(fin)}\n\n" + "data: [DONE]\n\n"


def _sse_meeting_label(label: dict) -> str:
    """SSE event carrying the meeting observe label, distinguishable from reply-token
    events (which carry `choices`). Used by the folded /meeting/observe?with_reply stream."""
    return f"data: {json.dumps({'meeting_label': label}, ensure_ascii=False)}\n\n"


# Trailing fillers / a dangling long-vowel mark = the speaker was cut off mid-thought
# ("あの…", "えっと", "えい、どー" ← どう cut to どー). Conservative on purpose so that
# complete short sentences (高いです / こんにちは / i-adjectives) still get a reply.
_INCOMPLETE_TAIL_RE = re.compile(
    r"(あの|あのー|えっと|えーと|ええと|えー|うーん|そのー|まあ|なんか|、|，|,|ー)\s*$"
)

# A lone adnominal demonstrative ("この"/"その"/"あの"/"どの"/"こんな"…) grammatically REQUIRES a
# following noun, so on its own it is always an unfinished thought ("この…"= "this …[noun]").
# Wait for the rest instead of clarifying — asking "何のお話ですか?" to a half-spoken "この"
# is exactly the unnatural over-interrogation to avoid.
_INCOMPLETE_LONE_RE = re.compile(r"^(この|その|あの|どの|こんな|そんな|あんな|どんな)[ー〜～]*$")


def _looks_incomplete(text: str) -> bool:
    """True if the utterance clearly trails off → user not finished."""
    t = (text or "").strip()
    if not t:
        return False
    if t[-1] in "。．.！？!?":  # has a real sentence end → complete
        return False
    if _INCOMPLETE_LONE_RE.match(t):  # bare "この"/"その"… → noun is still coming
        return True
    return bool(_INCOMPLETE_TAIL_RE.search(t))


# Pure hesitation/filler tokens. A whole utterance made of nothing but these ("えっと、あの、
# それで、その") carries no request — the speaker is still gathering their thought. We stay
# silent and wait rather than answering a content-free murmur. (A single bare token like a
# lone "うん"/"はい" is a backchannel handled separately, so this only fires on 2+ tokens.)
_FILLER_TOKENS = {
    "あの", "あのー", "あのう", "あのね", "あー", "ああ", "あ",
    "えっと", "えーと", "ええと", "えと", "えー", "ええ", "え", "えっとー",
    "うーん", "うーんと", "うー", "うん", "う", "んー", "ん",
    "その", "そのー", "そのう", "それで", "で", "そう", "そうそう",
    "まあ", "まー", "なんか", "なんていうか", "こう", "ね", "よ", "さ", "はい",
}


def _is_contentless_filler(text: str) -> bool:
    """True if the utterance is only filler words (2+), with no actual content to answer."""
    t = (text or "").strip()
    if not t:
        return False
    parts = [p for p in re.split(r"[、，,。．.\s　!?！？]+", t) if p]
    return len(parts) >= 2 and all(p in _FILLER_TOKENS for p in parts)


def _is_bare_filler(text: str) -> bool:
    """True if the utterance is a single pure hesitation/listening filler ("ええ"/"うん"/"はい"
    alone). These carry even less than an acknowledgement like "なるほど" — we stay silent and
    let the turn close rather than speak a hand-back line at them."""
    t = (text or "").strip()
    parts = [p for p in re.split(r"[、，,。．.\s　!?！？]+", t) if p]
    return len(parts) == 1 and parts[0] in _FILLER_TOKENS


# Meaningful = something a person actually said: ASCII alphanumerics, kana, CJK,
# half-width kana. Symbols/punctuation/control chars are not.
_MEANINGFUL_RE = re.compile(r"[0-9A-Za-z぀-ヿ㐀-鿿ｦ-ﾟ]")


def _looks_garbled(text: str) -> bool:
    """True if the ASR result is gibberish/mojibake rather than real speech.

    Conservative on purpose: short legit replies (はい / OCR / 你好) must pass. Only
    flags clear failure modes — decode errors, mostly-symbol strings, or a single
    character repeated (noise/stutter artifacts)."""
    t = (text or "").strip()
    if not t:
        return False
    if "�" in t:  # Unicode replacement char → a decode/mojibake failure
        return True
    compact = re.sub(r"\s+", "", t)
    if len(compact) < 4:  # too short to judge reliably; let it through
        return False
    meaningful = len(_MEANINGFUL_RE.findall(compact))
    if meaningful / len(compact) < 0.5:  # mostly symbols/punctuation → gibberish
        return True
    if Counter(compact).most_common(1)[0][1] / len(compact) > 0.7:  # one char dominates
        return True
    return False


# Bare listening backchannels ("はい" / "うん" / "なるほど" …). On their own they carry no
# new request — they only mean "I'm following, go on", or answer a yes/no question. Anchored
# ^…$ so anything with real content after the filler ("はい、お願いします") is NOT caught.
# One backchannel token. Order matters (longer alternatives first) so e.g. "はいはい"
# wins over "はい". Each token may carry a soft trailing particle (ね/な/ねえ) and the
# whole utterance may chain several ("ふーん、なるほどね") — all still contentless.
_BC_TOKEN = (
    r"(?:はいはい|はい|ええと|ええ|うんうん|うん|うむ|ふんふん|ふーん|ふん|ふむ|"
    r"なるほどね|なるほど|そうですね|そうですか|そっか|そうか|わかりました|分かりました|"
    r"了解です|了解|承知しました|オーケー|おっけー|okです|ok|へえ|へー|ほう)"
)
_BACKCHANNEL_RE = re.compile(
    rf"^(?:{_BC_TOKEN}(?:ねえ|ね|な)?[ー〜～]*[。、．，!！?？\s]*)+$",
    re.IGNORECASE,
)

# A question the assistant just asked — its trailing form tells us a "はい" is a real answer.
_QUESTION_TAIL_RE = re.compile(
    r"(？|\?|ますか|ですか|でしょうか|ありますか|いかがですか|よろしいですか|"
    r"お聞かせください|教えてください|どちらですか)[。．」』\s]*$"
)


def _is_backchannel(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and bool(_BACKCHANNEL_RE.match(t))


def _last_assistant_was_question(history: list[dict]) -> bool:
    """True if the most recent assistant turn ended on a question — then a bare 'はい'
    is a genuine answer, not idle backchannel."""
    for m in reversed(history):
        if m["role"] == "assistant":
            return bool(_QUESTION_TAIL_RE.search((m.get("content") or "").strip()))
    return False


# Spoken back to a bare backchannel ("はい"/"うん") when the assistant didn't ask anything.
# A short, fixed turn-hand-back: gives the user visible/audible feedback and keeps the
# voice turn cycle alive (an empty reply produces no speech events and stalls the session),
# without letting the model blurt a new, off-topic answer.
_BACKCHANNEL_ACK = "はい。ほかに気になる点がございましたら、お気軽にお聞きください。"

# Spoken when the input can't be understood. Plain text (TTS reads it); kept short.
_REPROMPT_MSG = "申し訳ありません、うまく聞き取れませんでした。もう一度お願いできますか。"

# Spoken when a turn would open a NEW topic but its intent isn't confidently understood.
# Deliberately does NOT echo the misheard fragment back (paraphrasing a half-understood
# utterance is exactly the unnatural behavior to avoid) — just asks the user to say more.
_CLARIFY_MSG = "すみません、もう少し詳しくお聞かせいただけますか。"

# Spoken when the upstream LLM call fails outright (network/timeout/5xx).
_LLM_FAIL_MSG = "申し訳ありません、ただいまうまくお答えできませんでした。もう一度お願いできますか。"


def _norm_echo(s: str) -> str:
    # Keep only kana/kanji + alphanumerics so punctuation/spacing differences between aria's
    # TTS text and the mic's re-transcription of it don't defeat the match.
    return re.sub(r"[^0-9a-z぀-ヿ一-鿿]", "", (s or "").lower())


def _is_echo(text: str, spoken: str) -> bool:
    """True when an incoming 'user' utterance is really aria's own last reply, picked up by the
    mic from the speakers (acoustic self-hearing). A real person never echoes his exact words
    back, so strong overlap with what he JUST said is echo, not a real turn."""
    a = _norm_echo(text)
    b = _norm_echo(spoken)
    if len(a) < 4 or len(b) < 4:
        return False
    if a in b or b in a:  # a clean fragment of (or identical to) his own line
        return True
    ga = {a[i:i + 2] for i in range(len(a) - 1)}
    gb = {b[i:i + 2] for i in range(len(b) - 1)}
    if not ga or not gb:
        return False
    dice = (2 * len(ga & gb)) / (len(ga) + len(gb))
    return dice >= 0.6


@app.post("/meeting/observe")
async def meeting_observe(body: dict):
    """Meeting mode: ingest ONE overheard utterance, label it, record it, and return the
    turn-taking action WITHOUT speaking.

    The browser's turn controller uses `action` to decide WHEN (if ever) aria replies:
      speak_now        — named/handed to him → speak immediately
      speak_if_silence — customer asked, unanswered → arm a short timer that confirms the speaker
                         finished (cancelled if they keep talking), then fill in on the pause
      stay_silent      — our team's own talk / backchannel / smalltalk → just record
    noise is dropped (not stored); business/smalltalk are recorded with their side tag so the
    meeting memory stays complete even on the turns aria never speaks on.
    """
    conv = str(body.get("conv") or "").strip() or "anon"
    text = str(body.get("text") or "").strip()
    # with_reply folds the speak_now reply into THIS response (one round-trip): the brain
    # streams the label first, then — only if action==speak_now — continues straight into the
    # spoken reply, reusing the already-hydrated history (no second /meeting/reply hop, no
    # duplicate hydrate). Deferred paths (speak_if_silence/chime) still call /meeting/reply
    # later off a frontend timer, so they are unaffected.
    with_reply = bool(body.get("with_reply"))
    uid = _verify_token(str(body.get("token") or "")) or _CONV_UID.get(conv) or store.ANON_UID
    if not text:
        empty = {"side": "unknown", "topic_kind": "noise", "addressed": "none",
                 "action": "stay_silent", "speak": False}
        if with_reply:
            async def _empty():
                yield _sse_meeting_label(empty)
                yield _sse_done()
            return StreamingResponse(_empty(), media_type="text/event-stream")
        return empty
    _CONV_UID[conv] = uid
    await _ahydrate(conv)
    await asyncio.to_thread(_persist_conv, conv)
    history = _MEMORY[conv]
    # Acoustic echo guard: aria's own TTS, played on speakers, can be re-captured by the mic and
    # arrive here as a fake "customer" utterance — he then replies to himself and the meeting
    # derails. The browser has its own guard, but enforce it here too so it holds regardless of
    # frontend state. Anything that closely matches his just-spoken reply is dropped (not stored).
    last_assistant = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
    if last_assistant and _is_echo(text, last_assistant):
        echo = {"side": "unknown", "topic_kind": "noise", "addressed": "none",
                "action": "stay_silent", "speak": False, "fact": "", "echo": True}
        if with_reply:
            async def _echo_resp():
                yield _sse_meeting_label(echo)
                yield _sse_done()
            return StreamingResponse(_echo_resp(), media_type="text/event-stream")
        return echo
    label = await _meeting_label(text, history)
    if label["topic_kind"] != "noise":
        # Record the CORRECTED text (ASR fixups) so memory + downstream understanding use the
        # cleaned-up wording, not the raw mis-transcription.
        fixed = label.get("text") or text
        # Post-correction echo guard. The pre-label guard above runs on the RAW STT, which —
        # when the mic re-captures aria's own TTS tail — is garbled enough to score below the
        # echo threshold and slip through. The labeler then "fixes" that garble straight back
        # into his just-spoken line (a perfect copy), so he ends up answering himself. Re-check
        # the CORRECTED text against his last reply and drop it here too.
        if last_assistant and _is_echo(fixed, last_assistant):
            echo = {"side": "unknown", "topic_kind": "noise", "addressed": "none",
                    "action": "stay_silent", "speak": False, "fact": "", "echo": True}
            if with_reply:
                async def _echo_resp2():
                    yield _sse_meeting_label(echo)
                    yield _sse_done()
                return StreamingResponse(_echo_resp2(), media_type="text/event-stream")
            return echo
        if label["topic_kind"] == "business":
            active_theme = await _classify_theme(conv, uid, fixed, history)
            tid = active_theme["theme_id"]
        else:  # smalltalk → 雑談 bucket, never starts a business thread
            tid = _get_or_make_chitchat(conv, uid)["theme_id"]
        history.append({"role": "user", "content": fixed, "theme_id": tid, "side": label["side"]})
        await asyncio.to_thread(store.add_message, conv, uid, "user", fixed, tid)
        # Tiered memory: push the verbatim utterance into the 瞬时 (instant) ring immediately,
        # then fire the background memory writer that consolidates long-term categorized facts
        # and refreshes the short-term rolling summary. The reply path reads these tiers instead
        # of replaying the raw transcript.
        _mem_instant_push(conv, "user", label["side"], fixed)
        asyncio.create_task(_mem_writer(conv, "user", label["side"], fixed))
        if label["topic_kind"] == "business":
            await asyncio.to_thread(store.set_conv_title, conv, fixed)
            if conv not in _TITLED:
                asyncio.create_task(_autotitle(conv, fixed))

    if not with_reply:
        return label

    async def _observe_then_reply():
        # 1) Hand the label to the frontend first so it can reconcile the bubble + decide the
        #    turn-taking action with zero extra latency.
        yield _sse_meeting_label(label)
        # 2) Only the speak_now path generates here; everything else ends after the label and
        #    is handled by the frontend's own timers (which may call /meeting/reply).
        if label.get("action") == "speak_now":
            async for chunk in _meeting_reply_sse(conv, uid, ""):
                yield chunk
        else:
            yield _sse_done()

    return StreamingResponse(_observe_then_reply(), media_type="text/event-stream")


_MEM_WRITER_SYS = (
    "あなたは商談（B2B営業）の『記憶管理AI』です。新しい発言を読み、後の応答で一貫性を保つ"
    "ために覚えておくべき情報だけを、決められたJSON形式で抽出・整理します。\n"
    "出力は必ず次のキーだけを持つJSONのみ：\n"
    '{"long": {"customer": [], "needs": [], "ours": [], "decisions": []}, "short": ""}\n'
    "・long … 長期記憶に新しく加える事実。カテゴリの意味：\n"
    "  customer=お客様の会社・立場・規模・現行システム等の属性、"
    "needs=お客様の課題・要望・目的・制約、"
    "ours=自社(aria)が伝えた/提案した/約束した内容、"
    "decisions=合意事項・次のステップ・宿題。\n"
    "  該当が無いカテゴリは空配列[]。挨拶・相づち・一般論・確認の質問だけの発言は記録しない。"
    "既に現在の長期記憶にある内容は重複して入れない。各事実は短い一文（体言止め可・120字以内）、"
    "憶測や脚色を足さない。\n"
    "・short … 入力の『短期記憶を作り直す』がtrueのときだけ、この商談のここまでの流れ"
    "（話題・論点・現状）を300字程度で簡潔に要約し直す。falseのときは空文字\"\"。\n"
    "JSON以外は一切出力しない。"
)


async def _mem_writer(conv: str, role: str, side: str | None, text: str) -> None:
    """Engineered memory consolidation pass (the heart of the tiered memory). For each new
    recorded turn it updates the LONG-term categorized facts and, periodically, rewrites the
    SHORT-term rolling summary. Reads the current memory state so it consolidates rather than
    blindly appends. Best-effort, fired as a background task — never blocks or fails a reply.
    The instant tier is maintained synchronously elsewhere (no LLM needed)."""
    text = (text or "").strip()
    if not text:
        return
    mem = _MEETING_MEM[conv]
    mem["_turns"] += 1
    rebuild_short = (mem["_turns"] % _SHORT_EVERY == 0)
    speaker = "aria(自社)" if role == "assistant" else _SIDE_LABEL.get(side, "相手")
    ctx = {
        "現在の長期記憶": {c: list(mem["long"][c]) for c in _LONG_CATS},
        "現在の短期記憶": mem["short"],
        "新しい発言": {"話者": speaker, "内容": text},
        "短期記憶を作り直す": rebuild_short,
    }
    try:
        raw = await _llm_complete([
            {"role": "system", "content": _MEM_WRITER_SYS},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False)},
        ], temperature=0.0, model=MEETING_MODEL)
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        data = json.loads(m.group(0)) if m else {}
        if not isinstance(data, dict):
            return
        longs = data.get("long") or {}
        if isinstance(longs, dict):
            for cat in _LONG_CATS:
                for f in (longs.get(cat) or []):
                    _mem_add_long(conv, cat, str(f))
        if rebuild_short:
            s = str(data.get("short") or "").strip()
            if s:
                mem["short"] = s[:_SHORT_MAX]
    except Exception:  # noqa: BLE001
        pass


async def _meeting_reply_sse(conv: str, uid: str, mode: str):
    """Shared generator for aria's spoken meeting reply, as SSE chunks.

    Used both by the standalone /meeting/reply endpoint (deferred silence/chime paths) and
    by the folded /meeting/observe?with_reply path (speak_now), so the reply generation +
    persistence logic lives in exactly one place. Assumes the conv is already hydrated and
    the triggering user turn is already recorded.
    """
    history = _MEMORY[conv]
    role = _CONV_ROLE.setdefault(conv, DEFAULT_ROLE)
    active_theme_id = next((m.get("theme_id") for m in reversed(history)
                            if m["role"] == "user" and m.get("theme_id")), None)
    last_user_msg = next((m for m in reversed(history) if m["role"] == "user"), None)
    last_user = last_user_msg["content"] if last_user_msg else ""
    last_side = last_user_msg.get("side") if last_user_msg else None
    reply_acc: list[str] = []
    sys = _sys_with_kb(role, last_user)
    if mode == "chime":
        # Social dead-air: aria eases the lull with ONE short, natural, human remark that
        # rides the smalltalk — a light reaction/agreement or a gentle question. Never a
        # product pitch, business answer, or topic change. One sentence, casual.
        sys += (
            "\n\n【今は雑談の“間”を和ませる一言だけ】場が雑談で少し沈黙した。"
            "相手の直前の世間話に、人として自然に軽く相づち・共感するか、ひと言だけ"
            "やわらかく問いかける。営業や製品の話・本題への誘導は一切しない。"
            "短く一文、肩の力を抜いた口調で。説明や提案は禁止。"
        )
    # Tiered-memory prompt: persona + 長期/短期 memory block + 瞬时 recent-dialog snippet +
    # the SINGLE current utterance to answer. We deliberately do NOT replay the chronological
    # transcript (especially aria's own verbatim past replies) — at temp>0 he copied earlier
    # off-answers, repeating identical deflections. The memory tiers carry the context in
    # distilled/summarized form; the current question is stated explicitly so the API always
    # knows exactly what to respond to.
    mem_blk = _mem_block(conv)
    instant_blk = _instant_block(conv)
    cur = f"{_SIDE_TAG[last_side]}{last_user}" if last_side in _SIDE_TAG else last_user
    msgs: list[dict] = [{"role": "system", "content": sys}]
    if mem_blk:
        msgs.append({"role": "system", "content": mem_blk})
    if instant_blk:
        msgs.append({"role": "system", "content": instant_blk})
    if mode != "chime":
        msgs.append({"role": "system", "content":
                     "次の相手の発話に、今この場で自然に応じる。上の記憶は前後の食い違いを"
                     "避けるための背景。聞かれていることだけに、流暢で自然な話し言葉で答える。"
                     "原則1文、長くても2文まで。要点だけを端的に。記憶の内容を聞かれてもいない"
                     "のに並べない。毎回の癖になっている確認・逆質問（『もう少し詳しくお話し"
                     "しますか？』等）は、本当に必要なとき以外は付けない。普通は言い切って終える。"})
        # Hard safeguard for self/company intro requests. gemini-3.x intermittently misreads
        # "introduce yourself" — claiming he already did, or that the CUSTOMER gave his intro
        # back to him — when his own intro sits anywhere in the recent context. Force the
        # correct behavior on exactly these turns, regardless of context.
        if _INTRO_REQUEST_RE.search(last_user):
            msgs.append({"role": "system", "content":
                         "【今この発話は、あなた自身または会社の紹介を求めている】"
                         "過去に紹介したか、文脈に紹介文があるかに関係なく、今ここで必ず"
                         "あなた自身が直接名乗る。『OpenTalkingのariaと申します。AI-OCRやDXの"
                         "活用についてご相談に乗っている担当です』のように、名前・会社・役割を"
                         "1〜2文で述べる。相手が自己紹介した／あなたの紹介を返してくれた、"
                         "などとは絶対に解釈せず、はぐらかさず自分から名乗ること。"})
    msgs.append({"role": "user", "content": cur})
    llm_msgs = _append_lang(msgs, last_user)
    if os.getenv("BRAIN_DEBUG_MEM"):
        log.info("===== MEETING REPLY PROMPT (conv=%s mode=%s) =====", conv, mode or "speak")
        for _m in llm_msgs:
            log.info("--- [%s] ---\n%s", _m["role"], _m["content"])
        log.info("===== END PROMPT =====")
    # Deterministic self-intro: when the customer plainly asks aria to introduce himself,
    # emit the canonical intro verbatim rather than streaming from the LLM. gemini-3.x
    # otherwise dodges intermittently (see _INTRO_FORCE_RE). Skip in chime mode.
    forced_reply = _INTRO_TEXT if (mode != "chime" and _INTRO_FORCE_RE.search(last_user)) else None
    try:
        if forced_reply:
            reply_acc.append(forced_reply)
            yield _sse(forced_reply)
        else:
            async for piece in _llm_stream(llm_msgs, max_tokens=_max_tok()):
                reply_acc.append(piece)
                yield _sse(piece)
    except Exception:  # noqa: BLE001
        if not reply_acc:
            yield _sse(_LLM_FAIL_MSG)
    spoken = "".join(reply_acc).strip()
    if spoken:
        history.append({"role": "assistant", "content": spoken, "theme_id": active_theme_id})
        await asyncio.to_thread(store.add_message, conv, uid, "assistant", spoken, active_theme_id)
        # Feed aria's own turn back into the tiered memory: keep it in the 瞬时 ring for
        # immediate follow-up coherence ("もう少し詳しく" etc.), and let the background writer
        # consolidate what he committed to into long-term memory. Skip chime — social filler
        # carries nothing durable. The transcript is never replayed verbatim into the prompt.
        if mode != "chime":
            _mem_instant_push(conv, "assistant", None, spoken)
            asyncio.create_task(_mem_writer(conv, "assistant", "ours", spoken))
    yield _sse_done()


@app.post("/meeting/reply")
async def meeting_reply(body: dict):
    """Meeting mode: stream aria's spoken reply to the conversation's LATEST recorded
    utterance — used when the browser's turn controller decides it's his turn (a named
    address, or a customer question that went unanswered through the silence window).

    The user turn was already stored by /meeting/observe, so this only generates and appends
    the assistant turn. Returns SSE text the frontend pipes to the worker's /speak so the
    avatar voices it. The side tags baked into the focused history keep the reply grounded in
    who actually asked.
    """
    conv = str(body.get("conv") or "").strip() or "anon"
    mode = str(body.get("mode") or "").strip()  # "chime" = social lull rescue (light remark)
    uid = _verify_token(str(body.get("token") or "")) or _CONV_UID.get(conv) or store.ANON_UID
    _CONV_UID[conv] = uid
    await _ahydrate(conv)
    return StreamingResponse(_meeting_reply_sse(conv, uid, mode), media_type="text/event-stream")


@app.post("/auth/anon")
async def auth_anon():
    """Mint a fresh anonymous identity + capability token. The browser stores both and
    presents the token (Bearer header + conversation marker) to prove it owns its data.
    No password: the token is an HMAC the client can't forge without the server secret."""
    uid = uuid.uuid4().hex
    await asyncio.to_thread(store.ensure_user, uid)
    return {"uid": uid, "token": _sign_uid(uid)}


# ---------------------------------------------------------------- user-scoped API

def _require_owner(authorization: str | None, owner: str) -> None:
    """401 if the token is bad, 403 if it authenticates a different uid than `owner`."""
    if _require_uid(authorization) != owner:
        raise HTTPException(status_code=403, detail="not your data")


@app.get("/users/{uid}/conversations")
async def user_conversations(uid: str, authorization: str | None = Header(default=None)):
    """List a user's past conversations (most recent first) — for the history sidebar."""
    _require_owner(authorization, uid)
    convs = await asyncio.to_thread(store.list_conversations, uid)
    return {"uid": uid, "conversations": convs}


@app.get("/conversations/{conv_id}")
async def conversation_detail(conv_id: str, authorization: str | None = Header(default=None)):
    """Full message history for a conversation, so the frontend can restore it on login."""
    owner = await asyncio.to_thread(store.conv_uid, conv_id)
    if owner is None:
        raise HTTPException(status_code=404, detail="no such conversation")
    _require_owner(authorization, owner)
    messages = await asyncio.to_thread(store.get_messages, conv_id)
    themes = await asyncio.to_thread(store.list_themes, conv_id)
    return {
        "conv_id": conv_id,
        "uid": owner,
        "role": _CONV_ROLE.get(conv_id, DEFAULT_ROLE),
        "messages": messages,
        "themes": themes,
    }


@app.get("/conversations/{conv_id}/themes")
async def conversation_themes(conv_id: str, authorization: str | None = Header(default=None)):
    """Themes detected in a conversation, most recently active first."""
    owner = await asyncio.to_thread(store.conv_uid, conv_id)
    if owner is None:
        raise HTTPException(status_code=404, detail="no such conversation")
    _require_owner(authorization, owner)
    themes = await asyncio.to_thread(store.list_themes, conv_id)
    return {"conv_id": conv_id, "themes": themes}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "roles": list(ROLES.keys()),
        "model": LLM_MODEL,
        "key_set": bool(LLM_API_KEY),
    }
