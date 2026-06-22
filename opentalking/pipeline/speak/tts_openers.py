"""TTS opener rules + pure helpers for selecting an opener phrase.

Extracted from synthesis_runner.py. Stateless — no async or runner coupling.
The rules drive the "speak before LLM finishes" UX trick: while the LLM is
still composing, we play a short canned phrase whose intent matches the user
input keywords.
"""
from __future__ import annotations

import re

# Opener rules — improvement backlog (not implemented here):
# - Taxonomy: only greeting/task/explain/confirm; no thanks/apology/small-talk,
#   English, typos, or multi-intent utterances.
# - Keywords: hard-coded substrings; no segmentation, negation, or weighting.
# - Text: fixed short lines; not per-avatar / locale / brand / configurable via env.
# - Selection: keyword first match + PCM length + recent-id rotation; no LLM-based
#   intent, confidence, or A/B testing.
TTS_OPENER_RULES: tuple[tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]], ...] = (
    (
        "greeting",
        ("你好", "您好", "哈喽", "嗨", "在吗", "早安", "晚安", "喂"),
        (
            ("greeting_1", "我在，请讲。"),
            ("greeting_2", "听到啦，你说。"),
            ("greeting_3", "随时在。"),
        ),
    ),
    (
        "task",
        ("帮我", "处理", "看下", "看看", "怎么弄", "怎么办", "查一下", "帮忙", "执行", "设置", "找一下"),
        (
            ("task_1", "好的，我来看看。"),
            ("task_2", "明白，马上处理。"),
            ("task_3", "收到，这就去办。"),
        ),
    ),
    (
        "explain",
        ("为什么", "怎么", "是什么", "原理", "区别", "原因", "介绍", "详细", "意思"),
        (
            ("explain_1", "这个我来解释。"),
            ("explain_2", "好，我给你说明。"),
            ("explain_3", "马上为你解答。"),
        ),
    ),
    (
        "confirm",
        ("能不能", "可以吗", "是否", "有没有", "行不行", "对不对", "对吗", "真的"),
        (
            ("confirm_1", "可以，我告诉你。"),
            ("confirm_2", "这个我来确认。"),
            ("confirm_3", "稍等，我核实下。"),
        ),
    ),
    (
        "create",
        ("写一个", "写一篇", "生成", "画", "起名", "设计", "草拟", "大纲"),
        (
            ("create_1", "好的，这就生成。"),
            ("create_2", "收到，我来构思。"),
        ),
    ),
    (
        "calculate",
        ("算一下", "多少", "统计", "计算", "汇总"),
        (
            ("calc_1", "我来算一下。"),
            ("calc_2", "好，这就看数据。"),
        ),
    ),
    (
        "opinion",
        ("觉得", "看法", "建议", "推荐", "评价", "哪个好"),
        (
            ("opinion_1", "我的看法是这样。"),
            ("opinion_2", "好，给你几个建议。"),
        ),
    ),
    (
        "identity",
        ("你叫什么名字", "你的名字", "你是谁", "怎么称呼", "你叫啥"),
        (
            ("identity_1", "嗯，很高兴认识你。"),
        ),
    ),
)

TTS_OPENER_FALLBACKS: tuple[tuple[str, str], ...] = (
    ("fallback_1", "明白，马上处理。"),
    ("fallback_2", "好的，我来看看。"),
    ("fallback_3", "马上为你解答。"),
    ("fallback_4", "收到，请稍等。"),
)

# Japanese opener rules. The opener phrase MUST be synthesized with a matching
# voice, so selection is keyed on language (derived from the TTS voice, then the
# input text) — see opener_lang_for_voice / detect_text_lang below.
TTS_OPENER_RULES_JA: tuple[tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]], ...] = (
    (
        "greeting",
        ("こんにちは", "こんばんは", "おはよう", "やあ", "ねえ", "もしもし", "ハロー", "どうも"),
        (
            ("ja_greeting_1", "はい、お聞きしています。"),
            ("ja_greeting_2", "どうぞ、お話しください。"),
            ("ja_greeting_3", "はい、ここにいます。"),
        ),
    ),
    (
        "task",
        ("手伝", "お願い", "やって", "設定", "調べ", "確認して", "探して", "処理", "して"),
        (
            ("ja_task_1", "はい、確認しますね。"),
            ("ja_task_2", "承知しました、すぐに。"),
            ("ja_task_3", "かしこまりました。"),
        ),
    ),
    (
        "explain",
        ("なぜ", "どうして", "とは", "仕組み", "違い", "理由", "教えて", "説明", "意味"),
        (
            ("ja_explain_1", "はい、説明しますね。"),
            ("ja_explain_2", "では、お答えします。"),
            ("ja_explain_3", "すぐにお答えします。"),
        ),
    ),
    (
        "confirm",
        ("できますか", "ですか", "かどうか", "ありますか", "本当に", "ですよね", "でしょうか"),
        (
            ("ja_confirm_1", "はい、確認しますね。"),
            ("ja_confirm_2", "では、お調べします。"),
            ("ja_confirm_3", "少々お待ちください。"),
        ),
    ),
    (
        "create",
        ("書いて", "作って", "生成", "描いて", "名前", "デザイン", "下書き", "考えて"),
        (
            ("ja_create_1", "はい、作成しますね。"),
            ("ja_create_2", "承知しました、考えます。"),
        ),
    ),
    (
        "opinion",
        ("どう思う", "意見", "おすすめ", "評価", "どっちがいい", "提案", "ほうがいい"),
        (
            ("ja_opinion_1", "そうですね、私の考えでは。"),
            ("ja_opinion_2", "では、いくつか提案します。"),
        ),
    ),
    (
        "identity",
        ("名前は", "お名前", "あなたは誰", "誰ですか", "何て呼べば"),
        (
            ("ja_identity_1", "はい、よろしくお願いします。"),
        ),
    ),
)

TTS_OPENER_FALLBACKS_JA: tuple[tuple[str, str], ...] = (
    ("ja_fallback_1", "はい。"),
    ("ja_fallback_2", "ええと、そうですね。"),
    ("ja_fallback_3", "承知しました。"),
    ("ja_fallback_4", "少々お待ちください。"),
)

# English has no keyword rules yet; fallbacks are enough for a brief filler.
TTS_OPENER_FALLBACKS_EN: tuple[tuple[str, str], ...] = (
    ("en_fallback_1", "Sure, let me see."),
    ("en_fallback_2", "Okay, one moment."),
    ("en_fallback_3", "Right, let me check."),
)


def opener_lang_for_voice(voice_id: str | None) -> str | None:
    """Map a TTS voice ShortName to an opener language, or None if undecidable.

    Multilingual voices return None so the caller falls back to text detection.
    """
    v = (voice_id or "").strip().lower()
    if not v:
        return None
    if "multilingual" in v:
        return None
    if v.startswith("ja"):
        return "ja"
    if v.startswith("zh"):
        return "zh"
    if v.startswith("en"):
        return "en"
    return None


def detect_text_lang(text: str) -> str:
    """Best-effort language of the user text: 'ja' (has kana), 'zh' (Han, no kana), else 'en'."""
    has_han = False
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:  # hiragana / katakana
            return "ja"
        if 0x4E00 <= o <= 0x9FFF:  # CJK ideograph
            has_han = True
    return "zh" if has_han else "en"


def _ruleset_for_lang(
    lang: str,
) -> tuple[tuple[tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]], ...], tuple[tuple[str, str], ...]]:
    if lang == "ja":
        return TTS_OPENER_RULES_JA, TTS_OPENER_FALLBACKS_JA
    if lang == "en":
        return (), TTS_OPENER_FALLBACKS_EN
    return TTS_OPENER_RULES, TTS_OPENER_FALLBACKS


def join_tts_fragments(left: str, right: str) -> str:
    left = left.strip()
    right = right.strip()
    if not left:
        return right
    if not right:
        return left
    if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
        return f"{left} {right}"
    return f"{left}{right}"


def speech_char_count(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def normalize_tts_lookup_text(text: str) -> str:
    return "".join(ch.lower() for ch in text.strip() if not ch.isspace())


def contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword in text for keyword in keywords)


def iter_tts_opener_variants(lang: str | None = None) -> list[tuple[str, str]]:
    """All opener (id, text) variants. With ``lang`` set, only that language's
    variants (used for preload, so we don't synthesize phrases the voice can't speak)."""
    if lang is None:
        rulesets = [
            (TTS_OPENER_RULES, TTS_OPENER_FALLBACKS),
            (TTS_OPENER_RULES_JA, TTS_OPENER_FALLBACKS_JA),
            ((), TTS_OPENER_FALLBACKS_EN),
        ]
    else:
        rulesets = [_ruleset_for_lang(lang)]

    variants: list[tuple[str, str]] = []
    seen: set[str] = set()
    for rules, fallbacks in rulesets:
        for _, _, choices in rules:
            for opener_id, opener_text in choices:
                if opener_id not in seen:
                    variants.append((opener_id, opener_text))
                    seen.add(opener_id)
        for opener_id, opener_text in fallbacks:
            if opener_id not in seen:
                variants.append((opener_id, opener_text))
                seen.add(opener_id)
    return variants


def build_tts_opener_candidates(user_text: str, *, lang: str | None = None) -> list[tuple[str, str]]:
    """Pick opener candidates in the right language. ``lang`` (from the TTS voice)
    wins; otherwise the language is detected from the user text so the opener
    matches the voice that will synthesize it."""
    effective_lang = lang or detect_text_lang(user_text)
    rules, fallbacks = _ruleset_for_lang(effective_lang)
    normalized = normalize_tts_lookup_text(user_text)
    for _, keywords, choices in rules:
        if contains_any(normalized, keywords):
            return list(choices) + list(fallbacks)
    return list(fallbacks)


def strip_redundant_greeting_lead(text: str) -> str:
    """Remove one leading greeting clause (after TTS opener already greeted)."""
    t = text.strip()
    if not t:
        return t
    for pat in (
        r"^你好啊[，,\s]*",
        r"^你好[，,\s]*",
        r"^您好[，,\s]*",
        r"^哈喽[，,\s]*",
        r"^嗨[，,\s]*",
    ):
        nt = re.sub(pat, "", t, count=1)
        if nt != t:
            return nt.strip()
    return t


def merge_spoken_reply(prefix: str, body: str) -> str:
    prefix = prefix.strip()
    body = body.strip()
    if not prefix:
        return body
    if not body:
        return prefix
    if body.startswith(prefix):
        return body
    return join_tts_fragments(prefix, body)
