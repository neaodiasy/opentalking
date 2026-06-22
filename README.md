<h1 align="center">OpenTalking</h1>

<p align="center">
  <em>Real-time conversational voice assistant — browser front end, FastAPI back end, swappable LLM / TTS / STT providers.</em>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-brightgreen.svg">
  <img alt="Node" src="https://img.shields.io/badge/node-18%2B-brightgreen.svg">
  <img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-blue.svg">
</p>

---

## What this is

OpenTalking is a single-user, local-first conversational AI demo:

- **Browser** captures the microphone and renders a video portrait + live subtitles.
- **Worker** (FastAPI + WebRTC) bridges browser audio to ASR/LLM/TTS and pipes synthesized audio back as WebRTC.
- **Brain** (FastAPI) holds per-user conversation history and a small file-based knowledge base so the assistant can answer in-context. Each browser gets an anonymous HMAC-signed token; no signup.

It's intentionally **small and readable**. There is no Docker orchestration to chase, no shared database, no auth provider — start it with a script and a browser tab.

```
┌──────────┐   WebRTC audio    ┌──────────┐   HTTP   ┌─────────┐
│ browser  │ ◀────────────────▶│  worker  │ ◀───────▶│  brain  │
│ (vite)   │                   │ (FastAPI)│          │(FastAPI)│
└──────────┘     /api proxy    └──────────┘          └─────────┘
```

## Quick start

Requires Python 3.11+, Node 18+, and an LLM API key. The defaults use [OpenRouter](https://openrouter.ai/) and `edge-tts` (free, no key needed for TTS).

```bash
# 1. Install
git clone <your-fork-url> opentalking && cd opentalking
uv sync --extra dev --python 3.11      # or: python -m venv .venv && pip install -e ".[dev]"
(cd apps/web && npm ci)

# 2. Configure
cp .env.example .env
$EDITOR .env                            # set OPENTALKING_LLM_API_KEY

# 3. Run (mock backend — no GPU, no extra services)
bash scripts/start_unified.sh --mock
```

Then open <http://127.0.0.1:5173/> and click **Start a conversation**.

### What's running

| Service | Port | Purpose |
|---|---|---|
| `opentalking-unified` | `8000` | WebRTC + ASR/TTS + meeting orchestration |
| `brain` (uvicorn) | `8200`* | Conversation history + anonymous auth + RAG knowledge |
| `vite` dev | `5173` | Frontend (proxies `/api/*` → worker) |

\* Start the brain yourself: `.venv/bin/python -m uvicorn brain.app:app --port 8200`. The frontend reads `VITE_BRAIN_BASE` (default `http://127.0.0.1:8200`).

Logs live in `~/run/` and `~/logs/`.

## Repository layout

```
opentalking/
├── apps/
│   ├── unified/main.py     # worker entry (FastAPI app)
│   └── web/                # React + TypeScript + Vite frontend
│       └── src/
│           ├── App.tsx              # top-level component
│           ├── context/             # React Context providers (state)
│           ├── hooks/               # custom hooks (usePersistedState, …)
│           ├── services/            # API / WebRTC / SSE / brain auth
│           └── components/          # UI components
├── brain/
│   ├── app.py              # brain HTTP API (auth, conversations, retrieval)
│   ├── context.py          # in-process state container
│   ├── knowledge/          # drop your own .md files here for RAG
│   ├── retrieval.py        # naive BM25-style retrieval over knowledge/
│   └── roles.py            # consultant persona(s)
├── opentalking/            # worker library — providers/, runtime/, pipeline/
├── examples/avatars/aria/  # placeholder portrait avatar
└── scripts/quickstart/     # bash launchers for local dev
```

The frontend follows a layered architecture (Context Providers → services → hooks → components) so individual surfaces — the conversation panel, the chat input, the start splash — can be swapped without rewriting `App.tsx`.

## Customizing it

### Use a different LLM

Edit `.env`:

```bash
BRAIN_LLM_BASE_URL=https://openrouter.ai/api/v1      # OpenAI-compatible endpoint
BRAIN_LLM_API_KEY=sk-or-…
BRAIN_LLM_MODEL=google/gemini-2.5-flash              # or anthropic/claude-…, openai/gpt-4o-…
```

Any OpenAI-compatible chat-completions endpoint works (OpenRouter, OpenAI, vLLM, llama.cpp server, …).

### Use a different voice

The default is `edge-tts` (Microsoft Edge's read-aloud voice, free). Switch the per-role voice in `brain/roles.py`:

```python
ROLES = {
    "default": {
        "name": "Aria",
        "voice": "en-US-AriaNeural",   # any edge-tts voice
        # or use the Alibaba Bailian provider with qwen_voice/qwen_model
    },
}
```

For DashScope-based Qwen TTS, set `OPENTALKING_TTS_DASHSCOPE_API_KEY` and select the `qwen` provider in the settings panel.

### Use your own avatar

Drop a video + a manifest into `examples/avatars/<your-id>/`:

```
examples/avatars/your-character/
├── manifest.json     # { "id": "...", "name": "...", "default_voice": "..." }
├── preview.png       # shown as the poster image
├── reference.png     # used as a still backdrop when not speaking
└── source/idle.mp4   # the looping idle clip rendered on the stage
```

Then point the frontend at it by changing `CONSULT_AVATAR_ID` in `apps/web/src/App.tsx`.

### Add domain knowledge

Drop Markdown files into `brain/knowledge/`. They're loaded at brain startup and used as retrieval context. See `brain/knowledge/README.md`.

### Run the back end on a different host

The frontend's worker URL is set via `VITE_BACKEND_PORT` (proxied as `/api/*`) and the brain URL via `VITE_BRAIN_BASE`. Both default to `127.0.0.1`. Set them at vite start time:

```bash
VITE_BACKEND_PORT=8100 VITE_BRAIN_BASE=http://my-host:8200 npm run dev
```

## Development

```bash
# back end
.venv/bin/python -m pytest                    # tests
.venv/bin/ruff check .                        # lint

# front end
cd apps/web
./node_modules/.bin/tsc --noEmit              # type check
npm run dev                                   # dev server with HMR
npm run build                                 # production bundle → dist/
```

The frontend has zero state outside of its Context providers and `localStorage` — refresh-safe and easy to reason about. The worker is a single process; the brain is a single process; both bind to local ports and store data on disk.

## What's intentionally missing

- **No multi-user / no auth provider.** Anonymous HMAC tokens only. If you need real accounts, plug in your own.
- **No GPU lip-sync pipeline.** The legacy wav2lip / quicktalk / musetalk / FlashTalk adapters were removed to keep this repository small. The portrait is a looping idle video. If you want real lip-sync, fork and re-add an adapter under `opentalking/synthesis/`.
- **No cloud deployment manifests.** Docker Compose included for local dev only.

## License

Apache 2.0 — see `LICENSE`. This repository is a derivative of an upstream project; original notices preserved.
