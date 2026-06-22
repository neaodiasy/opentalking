"""Lightweight retrieval over the knowledge base (no external deps).

The KB markdown files are chunked by heading/paragraph and indexed with a
character-n-gram TF-IDF model (Japanese-friendly, no tokenizer needed). At query
time we inject only the top-K relevant chunks into the prompt instead of dumping
every file — so the KB can grow without blowing up the context window.

Swap `_tokens`/scoring for a dense-embedding backend later without touching callers.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

_KB_DIR = Path(__file__).parent / "knowledge"
_NGRAM_SIZES = (2, 3)

_chunks: list[dict] = []  # {"text","source","vec":Counter,"norm":float}
_idf: dict[str, float] = {}
_loaded = False


def _tokens(text: str) -> list[str]:
    text = text.lower()
    toks: list[str] = re.findall(r"[a-z0-9]+", text)
    for run in re.findall(r"[぀-ヿ一-鿿]+", text):
        if len(run) == 1:
            toks.append(run)
        for n in _NGRAM_SIZES:
            for i in range(len(run) - n + 1):
                toks.append(run[i : i + n])
    return toks


def _chunk_md(text: str) -> list[str]:
    lines = text.splitlines()
    sections: list[list[str]] = []
    cur: list[str] = []
    for ln in lines:
        if re.match(r"^#{1,6}\s", ln) and cur:
            sections.append(cur)
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        sections.append(cur)

    out: list[str] = []
    for sec in sections:
        block = "\n".join(sec).strip()
        if not block:
            continue
        if len(block) <= 600:
            out.append(block)
            continue
        buf = ""
        for para in re.split(r"\n\s*\n", block):
            if buf and len(buf) + len(para) > 500:
                out.append(buf.strip())
                buf = para
            else:
                buf = f"{buf}\n\n{para}" if buf else para
        if buf.strip():
            out.append(buf.strip())
    return out


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    docs: list[Counter] = []
    for md in sorted(_KB_DIR.glob("*.md")):
        try:
            text = md.read_text(encoding="utf-8")
        except OSError:
            continue
        for chunk in _chunk_md(text):
            tf = Counter(_tokens(chunk))
            if not tf:
                continue
            _chunks.append({"text": chunk, "source": md.name, "tf": tf})
            docs.append(tf)
    n = len(docs) or 1
    df: Counter = Counter()
    for tf in docs:
        df.update(tf.keys())
    for term, d in df.items():
        _idf[term] = math.log((n + 1) / (d + 1)) + 1.0
    for c in _chunks:
        vec = {t: f * _idf.get(t, 0.0) for t, f in c["tf"].items()}
        c["vec"] = vec
        c["norm"] = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    _loaded = True


def search(query: str, allowed: list[str] | None = None, k: int = 4) -> str:
    """Return the top-K relevant KB chunks (joined) for the query.

    `allowed` restricts to specific source filenames (a role's knowledge set).
    Falls back to all sources if the restricted search finds nothing.
    """
    _ensure_loaded()
    if not _chunks or not (query or "").strip():
        return ""
    q_tf = Counter(_tokens(query))
    q_vec = {t: f * _idf.get(t, 0.0) for t, f in q_tf.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    allow = set(allowed) if allowed else None

    def score(c: dict) -> float:
        vec = c["vec"]
        dot = sum(q_vec[t] * vec.get(t, 0.0) for t in q_vec)
        return dot / (q_norm * c["norm"])

    pool = [c for c in _chunks if (allow is None or c["source"] in allow)]
    ranked = sorted(pool, key=score, reverse=True)
    top = [c for c in ranked[:k] if score(c) > 0.0]
    if not top and allow is not None:  # nothing matched in the role's files
        ranked_all = sorted(_chunks, key=score, reverse=True)
        top = [c for c in ranked_all[:k] if score(c) > 0.0]
    return "\n\n---\n\n".join(c["text"] for c in top)
