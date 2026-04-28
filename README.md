# LifeOS — Smart Speech Chat (SSC)

> A real-time, browser-based voice assistant with session-based mentorship, local LLM inference, and streaming TTS. Built for natural, human-like voice interaction.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [System Architecture Diagram](#system-architecture-diagram)
- [Core Pipeline Flow](#core-pipeline-flow)
- [Session State Machine](#session-state-machine)
- [Intent Classification & Session Gate](#intent-classification--session-gate)
- [No-Input Auto Follow-Up](#no-input-auto-follow-up)
- [Project Structure](#project-structure)
- [Key Modules](#key-modules)
- [Configuration](#configuration)
- [Installation & Setup](#installation--setup)
- [Running the Server](#running-the-server)
- [Testing](#testing)
- [WebSocket Protocol](#websocket-protocol)
- [REST API](#rest-api)
- [TTS Engines](#tts-engines)
- [LLM Backends](#llm-backends)
- [Audio Processing Pipeline](#audio-processing-pipeline)
- [Threading Model](#threading-model)
- [Environment Variables](#environment-variables)

---

## Overview

LifeOS (Smart Speech Chat) is a real-time voice assistant that runs entirely on your local machine. It captures audio from the browser, transcribes speech to text, classifies user intent, generates responses via a local LLM (Ollama or LM Studio), converts text to speech via streaming TTS, and plays audio back in the browser — all with sub-second latency for the first audio chunk.

Key differentiators:

- **Session-based mentorship mode** — Users start explicit sessions for deep guidance. Guidance is blocked outside of active sessions.
- **Local-first LLM** — Runs on Ollama or LM Studio. No cloud APIs required.
- **Streaming TTS** — Quick-answer TTS starts as soon as the first sentence boundary is detected, before the full LLM response finishes.
- **Auto follow-up** — If the user doesn't respond within a configurable timeout, LifeOS generates a contextual follow-up.
- **Intent classification** — Keyword-first with Ollama fallback. Session gating prevents guidance outside active sessions.
- **Session persistence** — All sessions stored in SQLite with LLM-generated summaries.

---

## Architecture

### System Architecture Diagram

```mermaid
graph TB
    subgraph Browser["Browser (Client)"]
        MIC["Microphone<br/>AudioWorklet"]
        WS_CLIENT["WebSocket Client"]
        TTS_PLAY["TTS Playback<br/>AudioWorklet"]
        UI["Voice Assistant UI<br/>index.html + app.js"]
        MIC -->|"PCM Audio<br/>binary frames"| WS_CLIENT
        WS_CLIENT -->|"JSON messages<br/>& TTS chunks"| UI
        WS_CLIENT -->|"base64 PCM<br/>audio chunks"| TTS_PLAY
    end

    subgraph Server["FastAPI Server (Python)"]
        WS_EP["/ws WebSocket<br/>Endpoint"]
        INCOMING["process_incoming_data<br/>Audio + JSON Handler"]
        AUDIO_PROC["AudioInputProcessor<br/>UpsampleOverlap"]
        STT["RealtimeSTT<br/>Whisper + Silero VAD"]
        TURN_DET["TurnDetection<br/>DistilBERT Classifier"]
        CALLBACKS["TranscriptionCallbacks<br/>NoInputHandler"]
        PIPELINE["SpeechPipelineManager<br/>4 Worker Threads"]
        INTENT["IntentRouter<br/>Keyword + Ollama"]
        LLM["LLM Module<br/>Ollama / LM Studio / OpenAI"]
        TTS_ENGINE["AudioProcessor<br/>Kokoro / Coqui / Orpheus"]
        EVENT_STORE["EventStore<br/>SQLite (aiosqlite)"]
        REST_API["REST API<br/>/api/sessions, /api/summaries"]
    end

    Browser <-->|"WebSocket<br/>ws://host:8000/ws"| WS_EP
    WS_EP --> INCOMING
    INCOMING -->|"PCM metadata"| AUDIO_PROC
    AUDIO_PROC --> STT
    STT -->|"partial text"| TURN_DET
    STT -->|"callbacks"| CALLBACKS
    TURN_DET -->|"dynamic<br/>pause duration"| STT
    CALLBACKS -->|"on_potential_sentence"| INTENT
    INTENT -->|"IntentResult"| PIPELINE
    PIPELINE -->|"text + history"| LLM
    LLM -->|"streaming tokens"| PIPELINE
    PIPELINE -->|"quick answer text"| TTS_ENGINE
    PIPELINE -->|"final text (generator)"| TTS_ENGINE
    TTS_ENGINE -->|"PCM audio chunks"| PIPELINE
    PIPELINE -->|"via callbacks"| INCOMING
    PIPELINE -->|"session data"| EVENT_STORE
    REST_API --> EVENT_STORE

    style Browser fill:#1a1a22,stroke:#6C5CE7,color:#f0f0f2
    style Server fill:#131318,stroke:#4a3fcf,color:#f0f0f2
```

---

## Core Pipeline Flow

The main voice interaction follows this pipeline — from microphone capture to audio playback:

```mermaid
sequenceDiagram
    actor User
    participant Browser
    participant WebSocket as Server WebSocket
    participant STT as Speech-to-Text
    participant Turn as TurnDetection
    participant Intent as IntentRouter
    participant Pipeline as PipelineManager
    participant LLM as LLM Backend
    participant TTS as TTS Engine
    participant Store as EventStore

    Note over User,Store: === SPEECH INPUT PHASE ===

    User->>Browser: Speaks into microphone
    Browser->>WebSocket: PCM audio frames (binary)
    WebSocket->>STT: Audio chunks via queue
    STT->>STT: Silero VAD silence detection
    STT-->>Browser: partial_user_request (real-time transcription)
    STT->>Turn: Text segments for pause calculation
    Turn->>Turn: DistilBERT sentence completion probability
    Turn-->>STT: Dynamic pause duration

    Note over STT,Turn: Silence detected → sentence end

    STT-->>WebSocket: on_before_final callback
    WebSocket->>WebSocket: Pause mic, release TTS stream
    STT-->>WebSocket: on_final callback (full transcription)
    WebSocket-->>Browser: final_user_request

    Note over User,Store: === INTENT & GENERATION PHASE ===

    WebSocket->>Intent: classify(transcript, session_state)

    alt Keyword match
        Intent-->>WebSocket: IntentResult (keyword, sync)
    else Ollama fallback
        Intent->>Intent: async classify via Ollama
        Intent-->>WebSocket: IntentResult (llm, async)
    end

    alt Session gate blocks guidance
        Intent-->>WebSocket: SESSION_REQUIRED_REDIRECT
        WebSocket-->>Browser: Deterministic redirect text
    else Command intent (START/END)
        WebSocket-->>Browser: Deterministic response (no LLM)
        WebSocket->>Store: Record session interaction
    else Normal LLM response
        WebSocket->>Pipeline: prepare_generation(text, intent)
        Pipeline->>Pipeline: Format system prompt with session context
        Pipeline->>Pipeline: Add intent-aware user message prefix
        Pipeline->>LLM: generate(text, history, system_prompt)
        LLM-->>Pipeline: Streaming tokens (generator)
        Pipeline->>Pipeline: Detect sentence boundary (TextContext)
        Pipeline-->>Browser: partial_assistant_answer (first sentence)
        Pipeline->>TTS: synthesize(quick_answer)
        TTS-->>Pipeline: PCM audio chunks (queue)
        Pipeline-->>Browser: tts_chunk (base64 PCM)
        Pipeline->>TTS: synthesize_generator(remaining text)
        TTS-->>Pipeline: Remaining PCM audio chunks
        Pipeline-->>Browser: tts_chunk (remaining audio)
        Pipeline-->>Browser: final_assistant_answer
        Pipeline->>Store: Record session interaction
    end

    Note over User,Store: === NO-INPUT FOLLOW-UP (optional) ===

    activate NoInput
    WebSocket->>NoInput: on_generation_complete()
    NoInput->>NoInput: Wait NO_INPUT_TIMEOUT (7s default)
    alt User speaks before timeout
        NoInput-->>WebSocket: Cancelled by on_user_activity()
    else Timeout fires
        NoInput-->>Browser: no_input_followup
        NoInput->>Pipeline: prepare_no_input_followup()
        Pipeline->>LLM: generate(NO_INPUT_FOLLOWUP_PROMPT, history)
        LLM-->>Pipeline: Follow-up text
        Pipeline->>TTS: synthesize(follow-up)
        TTS-->>Browser: tts_chunk (follow-up audio)
    end
    deactivate NoInput

    Note over User,Store: === USER INTERRUPTION ===

    User->>Browser: Starts speaking again
    Browser->>WebSocket: tts_start status
    WebSocket->>WebSocket: Abort generation, clear TTS buffer
    WebSocket-->>Browser: stop_tts, tts_interruption
```

---

## Session State Machine

LifeOS uses a session-based model where mentorship, guidance, and deep conversations are only available inside an active session.

```mermaid
stateDiagram-v2
    [*] --> IDLE

    IDLE --> PENDING: START_SESSION<br/>User says "start session"
    PENDING --> ACTIVE: Auto-confirm<br/>(immediate transition)
    ACTIVE --> COMPLETING: END_SESSION<br/>User says "end session" or thanks
    COMPLETING --> IDLE: Summary generated<br/>Session record persisted

    PENDING --> IDLE: Cancel / Timeout

    state IDLE {
        note right of IDLE
            Lightweight mode.
            Factual questions, small talk,
            trivia work normally.
            Guidance is BLOCKED →
            redirect to "start session".
        end note
    }

    state PENDING {
        note right of PENDING
            Session requested.
            Brief transitional state.
        end note
    }

    state ACTIVE {
        note right of ACTIVE
            Full mentorship mode.
            GUIDED_CLARITY_SYSTEM prompt.
            LLM asks deep questions,
            pushes thinking forward.
            Turn counter increments.
        end note
    }

    state COMPLETING {
        note right of COMPLETING
            Session ending.
            LLM generates summary via
            SUMMARY_PROMPT.
            Persisted to SQLite.
        end note
    }
```

---

## Intent Classification & Session Gate

Intent classification uses a layered approach: fast keyword matching first, then Ollama LLM fallback. A session gate prevents guidance outside active sessions.

```mermaid
flowchart TD
    INPUT["User Transcript"] --> KW["keyword_match()"]
    KW -->|"Match found"| SYNC["classify_sync()"]
    KW -->|"No match"| ASYNC_CHECK{"Ollama<br/>available?"}
    ASYNC_CHECK -->|"Yes"| ASYNC["classify() via Ollama"]
    ASYNC_CHECK -->|"No"| DEFAULT["Default: UNCLEAR"]

    SYNC --> GATE{"Intent ==<br/>REQUEST_GUIDANCE<br/>AND state != ACTIVE?"}
    ASYNC --> GATE
    DEFAULT --> GATE

    GATE -->|"Yes"| REDIRECT["SESSION_REQUIRED_REDIRECT<br/>'Say start session when you are ready.'<br/>method: session_gate<br/>No LLM call"]
    GATE -->|"No"| CMD{"Intent in<br/>COMMAND_INTENTS?<br/>(START/END)"}

    REDIRECT --> RESP["Return IntentResult"]

    CMD -->|"Yes"| DETERM["Deterministic response<br/>_get_command_response()<br/>No LLM call"]
    CMD -->|"No"| LLM["IntentResult.intent set<br/>response_text = None<br/>→ LLM generates response"]

    DETERM --> RESP
    LLM --> RESP

    subgraph Intents["Intent Types"]
        START["START_SESSION<br/>'start session', 'lets go', 'ready'"]
        END["END_SESSION<br/>'end session', 'im done', 'finish'"]
        GUIDANCE["REQUEST_GUIDANCE<br/>'help me', 'im stuck', 'how should i'"]
        FINANCE["REQUEST_FINANCE<br/>'need money', 'send money'"]
        EMAIL["READ_EMAIL<br/>'check email', 'read emails'"]
        CONV["CONVERSATION<br/>'hello', 'how are you', 'thanks'"]
        UNCLEAR["UNCLEAR<br/>(fallback)"]
    end

    style REDIRECT fill:#ff6b6b33,color:#ff6b6b
    style DETERM fill:#4ade8033,color:#4ade80
    style LLM fill:#6c5ce733,color:#6c5ce7
```

---

## No-Input Auto Follow-Up

When LifeOS finishes speaking and the user doesn't respond within the configured timeout, a contextual follow-up is automatically generated.

```mermaid
flowchart TD
    GEN["TTS Generation Complete<br/>All audio chunks sent"] --> START["NoInputHandler<br/>.on_generation_complete()"]
    START --> CANCEL{"Existing<br/>timer running?"}
    CANCEL -->|"Yes"| CANCEL_IT["Cancel existing timer"]
    CANCEL -->|"No"| CHECK{"Retries >=<br/>NO_INPUT_MAX_RETRIES?"}
    CANCEL_IT --> CHECK

    CHECK -->|"Yes"| SILENT["Go silent.<br/>Stop retrying."]
    CHECK -->|"No"| TIMER["Start async timer<br/>NO_INPUT_TIMEOUT seconds"]

    TIMER --> WAIT["await asyncio.sleep()"]
    WAIT --> USER_CHECK{"User activity<br/>detected?"}

    USER_CHECK -->|"Yes (recording, text)"| CANCELLED["Timer cancelled<br/>on_user_activity()"]
    USER_CHECK -->|"No (timeout)"| FOLLOWUP["Trigger Follow-Up"]

    FOLLOWUP --> NOTIFY["Send no_input_followup<br/>to client → 'Following up...'"]
    NOTIFY --> RELEASE["Release TTS stream<br/>Set tts_to_client = True<br/>Pause microphone"]
    RELEASE --> GEN_FOLLOWUP["Pipeline.prepare_no_input_followup()"]
    GEN_FOLLOWUP --> LLM_FOLLOWUP["LLM generates contextual<br/>follow-up using<br/>NO_INPUT_FOLLOWUP_PROMPT + history"]
    LLM_FOLLOWUP --> TTS_FOLLOWUP["TTS synthesizes<br/>follow-up audio"]
    TTS_FOLLOWUP --> PLAY["Audio sent to client"]

    PLAY -->|"If no response again"| TIMER

    subgraph Client["Frontend States"]
        IDLE_S["Idle"]
        FOLLOW_S["'Following up...'"]
        AI_S["AI Speaking"]
        PLAY --> FOLLOW_S --> AI_S --> IDLE_S
    end

    style SILENT fill:#5a5a6333,color:#8e8e96
    style FOLLOWUP fill:#6c5ce733,color:#6c5ce7
```

---

## Project Structure

```
ssc/code/
├── server.py                     # FastAPI app, WebSocket endpoint, REST API, lifespan
├── speech_pipeline_manager.py    # Core pipeline orchestrator (4 worker threads)
├── requirements.txt              # Python dependencies
│
├── core/
│   ├── config.py                 # All configuration constants & env vars
│   ├── ws_handlers.py            # WebSocket message handlers, NoInputHandler, TranscriptionCallbacks
│   ├── session_state.py          # Re-export for session models
│   ├── text_utils.py             # LLM artifact cleaning (LLaMA-2, Gemma formats)
│   ├── colors.py                 # Terminal color utilities
│   └── logsetup.py               # Logging configuration
│
├── llm/
│   ├── llm_module.py             # Unified LLM interface (Ollama / LM Studio / OpenAI)
│   ├── prompts.py                # System prompts: GENERIC, GUIDED, SUMMARY, NO_INPUT_FOLLOWUP
│   ├── text_context.py           # Sentence boundary detection for quick-answer splitting
│   ├── text_similarity.py        # Text similarity comparison (SequenceMatcher)
│   ├── system_prompt.txt         # Base system prompt file
│   └── __init__.py
│
├── intent/
│   ├── router.py                 # IntentRouter: keyword-first classification + session gate
│   ├── keywords.py               # Keyword patterns and Intent enum
│   ├── ollama.py                 # Ollama client for intent classification fallback
│   └── __init__.py
│
├── session/
│   ├── models.py                 # SessionState, SessionContext, SessionRecord, state transitions
│   └── __init__.py
│
├── events/
│   ├── store.py                  # EventStore: SQLite persistence (aiosqlite)
│   ├── schema.py                 # Event schema definitions
│   └── __init__.py
│
├── stt/
│   ├── transcribe.py             # TranscriptionProcessor: RealtimeSTT wrapper
│   ├── turndetect.py             # TurnDetection: DistilBERT sentence completion classifier
│   ├── wake_word_detector.py     # OpenWakeWord integration (optional)
│   └── __init__.py
│
├── audio/
│   ├── audio_module.py           # AudioProcessor: TTS engine abstraction (Kokoro/Coqui/Orpheus)
│   ├── audio_in.py               # AudioInputProcessor: chunk queue, silence detection
│   ├── upsample_overlap.py       # PCM upsampling and audio queue management
│   └── __init__.py
│
├── static/
│   ├── index.html                # Voice assistant UI (dark theme, animated orb)
│   ├── app.js                    # WebSocket client, audio capture, TTS playback, display states
│   ├── pcmWorkletProcessor.js    # AudioWorklet for mic capture (PCM → batched frames)
│   ├── ttsPlaybackProcessor.js   # AudioWorklet for TTS playback (PCM → speakers)
│   └── favicon.ico
│
├── tests/
│   └── test_session_gate.py      # 14 WebSocket integration tests for session gate
│
├── reference_audio.json          # Reference audio config
├── reference_audio.wav           # Reference audio for voice cloning (Coqui)
│
└── db/                           # SQLite database directory (auto-created)
    └── sessions.db               # Session and event data
```

---

## Key Modules

### `speech_pipeline_manager.py` — Core Orchestrator

The central pipeline manager that coordinates all text-to-speech operations. It manages:

- **4 dedicated worker threads**: Request processing, LLM inference, Quick TTS, Final TTS
- **Generation lifecycle**: PipelineRequest → RunningGeneration → audio chunks → WebSocket delivery
- **Abort mechanism**: Text similarity check on new input; if different from running generation, abort and restart
- **Quick answer splitting**: Uses `TextContext` to find the first sentence boundary in the LLM stream, enabling TTS to start before the full response finishes
- **Session management**: Session state transitions, intent-aware prompt formatting, session summary generation
- **No-input follow-up**: Triggers contextual follow-up after configurable timeout

### `core/ws_handlers.py` — WebSocket Handler & Callbacks

- **`process_incoming_data()`**: Handles binary audio frames and JSON messages from the client
- **`send_text_messages()`**: Sends JSON messages to the client
- **`send_tts_chunks()`**: Bridges the pipeline's audio chunk queue to WebSocket delivery
- **`TranscriptionCallbacks`**: 12+ callback methods connecting STT events to pipeline actions
- **`NoInputHandler`**: Async timer-based auto follow-up system

### `llm/llm_module.py` — Unified LLM Interface

Supports three backends with a unified `generate()` API that yields streaming tokens:

| Backend | Connection | Streaming |
|---------|-----------|-----------|
| Ollama | HTTP (requests) | `/api/chat` streaming |
| LM Studio | OpenAI SDK | OpenAI-compatible streaming |
| OpenAI | OpenAI SDK | Native streaming |

Features:
- Lazy initialization with connection health checks
- `ollama ps` fallback when Ollama connection fails
- Automatic model download for Ollama
- Stream cancellation via request tracking
- Reasoning token skip (for models that emit `reasoning_content`)

### `intent/router.py` — Intent Classification

Classification flow:
1. **Keyword match** (synchronous, ~0ms) — pattern matching against 100+ keyword patterns
2. **Ollama fallback** (async, ~500ms) — LLM classification for unmatched inputs
3. **Session default** — In active sessions, unmatched inputs default to `REQUEST_GUIDANCE`

Session gate: `REQUEST_GUIDANCE` in non-ACTIVE state → deterministic redirect, no LLM call.

### `events/store.py` — SQLite Persistence

Tables:
- `sessions` — Session records with status, timestamps, duration, summary
- `events` — Event log with idempotency keys
- `timeline` — Materialized view for session history

---

## Configuration

All configuration is in `core/config.py` with environment variable overrides:

| Setting | Default | Env Var | Description |
|---------|---------|---------|-------------|
| TTS Engine | `kokoro` | — | TTS engine (kokoro, coqui, orpheus) |
| LLM Provider | `ollama` | `LLM_START_PROVIDER` | LLM backend (ollama, lmstudio, openai) |
| LLM Model | `llama3.2:3b` | `LLM_START_MODEL` | Model identifier |
| LM Studio URL | `http://127.0.0.1:1234/v1` | `LMSTUDIO_BASE_URL` | LM Studio API base URL |
| Ollama URL | `http://127.0.0.1:11434` | `OLLAMA_BASE_URL` | Ollama server URL |
| No-Input Timeout | `7.0` seconds | `NO_INPUT_TIMEOUT` | Seconds before auto follow-up |
| No-Input Max Retries | `2` | `NO_INPUT_MAX_RETRIES` | Max consecutive follow-ups |
| Max Audio Queue | `50` | `MAX_AUDIO_QUEUE_SIZE` | Max buffered audio chunks |
| Language | `en` | — | STT language code |

---

## Installation & Setup

### Prerequisites

- **Python 3.10+** with pip
- **Ollama** (recommended) or **LM Studio** — for local LLM inference
- **FFmpeg** — for audio processing
- **Modern browser** — Chrome/Edge for AudioWorklet support

### Install

```bash
# Clone the repository
cd ssc/code

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Download Ollama model (if using Ollama)
ollama pull llama3.2:3b
```

---

## Running the Server

```bash
# Start Ollama (if not already running)
ollama serve

# Start the LifeOS server
python server.py
```

The server starts on `http://0.0.0.0:8000`. Open this URL in your browser.

### LLM Backend Switch

```bash
# Use Ollama (default)
LLM_START_PROVIDER=ollama LLM_START_MODEL=llama3.2:3b python server.py

# Use LM Studio (must be running on port 1234)
LLM_START_PROVIDER=lmstudio LLM_START_MODEL=nvidia/nemotron-3-nano-4b python server.py

# Use OpenAI (requires API key)
OPENAI_API_KEY=sk-... LLM_START_PROVIDER=openai LLM_START_MODEL=gpt-4 python server.py
```

### TTS Engine Switch

```bash
# Kokoro (default, fast, good quality)
TTS_START_ENGINE=kokoro python server.py

# Orpheus (emotion tags, higher latency)
TTS_START_ENGINE=orpheus python server.py

# Coqui (voice cloning, highest quality)
TTS_START_ENGINE=coqui python server.py
```

---

## Testing

### Session Gate Integration Tests

14 tests covering the full session lifecycle via WebSocket:

```bash
# Run all tests (server must be running)
python tests/test_session_gate.py

# Run a single test
python tests/test_session_gate.py --test 5

# Verbose output
python tests/test_session_gate.py -v

# Custom host/port
python tests/test_session_gate.py --host 192.168.1.100 --port 8000
```

Test coverage:
- Guidance blocked in IDLE (redirects to "start session")
- Email/finance correctly says "no access" (NOT redirected)
- Factual questions and greetings work in IDLE
- Start/end session lifecycle
- Guidance allowed in ACTIVE session
- Double start / end without active session edge cases

---

## WebSocket Protocol

All communication happens over a single WebSocket connection at `/ws`.

### Client → Server (Binary)

| Format | Description |
|--------|-------------|
| `[8 bytes header + 2048 PCM samples]` | Audio frame: `[timestamp_ms:u32][flags:u32][pcm:i16*2048]` |
| `flags bit 0` | `1` if TTS is currently playing on client (echo cancellation hint) |

### Client → Server (JSON)

| Type | Payload | Description |
|------|---------|-------------|
| `tts_start` | `{}` | TTS playback started on client |
| `tts_stop` | `{}` | TTS playback stopped on client |
| `clear_history` | `{}` | Clear conversation history |
| `set_speed` | `{ speed: 0-100 }` | Adjust turn detection speed (0=fast, 100=slow) |
| `text_input` | `{ text: "..." }` | Send text directly (bypasses mic/STT) |

### Server → Client (JSON)

| Type | Payload | Description |
|------|---------|-------------|
| `partial_user_request` | `{ content: "..." }` | Real-time STT transcription (streaming) |
| `final_user_request` | `{ content: "..." }` | Final complete transcription |
| `partial_assistant_answer` | `{ content: "..." }` | First sentence of LLM response |
| `final_assistant_answer` | `{ content: "..." }` | Complete LLM response |
| `tts_chunk` | `{ content: "base64..." }` | Base64-encoded PCM audio chunk (24kHz, 16-bit, mono) |
| `stop_tts` | `{ content: "" }` | Stop TTS playback |
| `tts_interruption` | `{ content: "" }` | Clear TTS buffer (user interrupted) |
| `no_input_followup` | `{ content: "" }` | Auto follow-up triggered |

---

## REST API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/sessions` | GET | List all sessions (active, completed, abandoned) |
| `/api/sessions/{id}` | GET | Get full session details including summary |
| `/api/summaries?limit=10` | GET | Get recent completed session summaries |

---

## TTS Engines

```mermaid
flowchart LR
    subgraph Engines["TTS Engines (via RealtimeTTS)"]
        K["Kokoro<br/>Default<br/>Fast, good quality<br/>Voice: af_heart"]
        C["Coqui XTTS<br/>Voice cloning<br/>Highest quality<br/>Reference: reference_audio.wav"]
        O["Orpheus<br/>Emotion tags<br/><laugh> <sigh> <groan>"]
    end

    subgraph Pipeline["TTS Pipeline"]
        TEXT["LLM text"] --> QUICK["Quick TTS<br/>First sentence<br/>Chunk size: 8"]
        TEXT --> FINAL["Final TTS<br/>Remaining text<br/>Chunk size: 30"]
        QUICK --> CHUNKS["PCM audio chunks<br/>24kHz, 16-bit, mono"]
        FINAL --> CHUNKS
        CHUNKS --> BUFFER["Buffering<br/>(streak >= 2<br/>or dur >= 0.5s)"]
        BUFFER --> QUEUE["audio_chunks<br/>Queue"]
        QUEUE --> WS["WebSocket<br/>base64 encoded"]
    end

    K --> Pipeline
    C --> Pipeline
    O --> Pipeline

    style K fill:#4ade8033,color:#4ade80
    style C fill:#fbbf2433,color:#fbbf24
    style O fill:#6c5ce733,color:#6c5ce7
```

### Quick vs Final TTS

The pipeline splits each LLM response into two phases:

1. **Quick TTS** — As soon as the LLM generates the first complete sentence (detected by `TextContext`), TTS synthesis begins immediately. This minimizes the time-to-first-audio.

2. **Final TTS** — After the quick TTS finishes, the remaining text (the "overhang" from the first sentence boundary plus the rest of the LLM stream) is synthesized as a continuous generator. This uses a larger chunk size for throughput.

Both phases feed into the same audio chunk queue, ensuring seamless audio playback.

---

## LLM Backends

```mermaid
flowchart TD
    subgraph LLM["LLM Module"]
        INIT["LLM.__init__()"] --> LAZY["_lazy_initialize_clients()"]
        LAZY -->|"ollama"| OLLAMA_INIT["requests.Session<br/>+ connection check<br/>+ ollama ps fallback"]
        LAZY -->|"lmstudio"| LM_INIT["OpenAI client<br/>base_url=LM Studio URL"]
        LAZY -->|"openai"| OA_INIT["OpenAI client<br/>+ API key"]

        GEN["generate(text, history)"] --> MSG["Build messages<br/>[system, ...history, user]"]
        MSG -->|"ollama"| OLLAMA_GEN["POST /api/chat<br/>stream=true"]
        MSG -->|"lmstudio"| LM_GEN["chat.completions.create<br/>stream=true"]
        MSG -->|"openai"| OA_GEN["chat.completions.create<br/>stream=true"]

        OLLAMA_GEN --> YIELD["_yield_ollama_chunks()"]
        LM_GEN --> YIELD_OPEN["_yield_openai_chunks()"]
        OA_GEN --> YIELD_OPEN
    end

    subgraph Features["Features"]
        PREWARM["Prewarm on startup<br/>(background thread)"]
        CANCEL["Cancel generation<br/>(close stream)"]
        REASON["Skip reasoning_content<br/>(LM Studio)"]
        ARTIFACTS["Clean model artifacts<br/>(LLaMA-2, Gemma)"]
        DOWNLOAD["Auto-download<br/>Ollama models"]
    end

    INIT --> PREWARM
    YIELD --> ARTIFACTS
    YIELD_OPEN --> REASON

    style OLLAMA_INIT fill:#4ade8033,color:#4ade80
    style LM_INIT fill:#fbbf2433,color:#fbbf24
    style OA_INIT fill:#6c5ce733,color:#6c5ce7
```

---

## Audio Processing Pipeline

```mermaid
flowchart LR
    subgraph Client["Browser Audio Pipeline"]
        MIC["Microphone"] -->|"24kHz mono"| WORKLET["pcmWorkletProcessor<br/>AudioWorklet"]
        WORKLET -->|"Batched frames<br/>2048 samples"| WS["WebSocket<br/>8-byte header + PCM"]
        WS_IN["WebSocket<br/>base64 chunks"] --> TTS_W["ttsPlaybackProcessor<br/>AudioWorklet"]
        TTS_W -->|"PCM"| SPEAKERS["Speakers"]
    end

    subgraph Server["Server Audio Pipeline"]
        WS -->|"metadata"| UPSAMPLE["UpsampleOverlap<br/>+ queue management"]
        UPSAMPLE -->|"16kHz PCM"| STT_PROC["RealtimeSTT<br/>Whisper + VAD"]
        TTS_OUT["TTS Engine"] -->|"24kHz PCM"| CHUNKS["audio_chunks<br/>Queue"]
        CHUNKS -->|"PCM bytes"| BASE64["base64 encode"]
        BASE64 --> WS_IN
    end
```

---

## Threading Model

```mermaid
flowchart TD
    subgraph Main["Main Thread (asyncio)"]
        FASTAPI["FastAPI / Uvicorn<br/>Event Loop"]
        WS_TASK["WebSocket Handler Task"]
        MSG_TASK["send_text_messages Task"]
        TTS_TASK["send_tts_chunks Task"]
        AUDIO_TASK["AudioInputProcessor Task"]
    end

    subgraph Workers["Background Threads (daemon)"]
        REQ["Request Processing<br/>Thread"]
        LLM_T["LLM Inference<br/>Thread"]
        QTTS["Quick TTS<br/>Thread"]
        FTTS["Final TTS<br/>Thread"]
        PREWARM["LLM Prewarm<br/>Thread (one-shot)"]
        TURN["TurnDetection<br/>Worker Thread"]
        SILENCE["Silence Monitor<br/>Thread"]
        ABORT["Abort Worker<br/>Thread"]
    end

    subgraph Queues["Synchronization"]
        RQ["requests_queue<br/>(Queue)"]
        AC["audio_chunks<br/>(Queue)"]
        MQ["message_queue<br/>(asyncio.Queue)"]
        AQ["incoming audio<br/>(asyncio.Queue)"]
        EV1["generator_ready_event"]
        EV2["llm_answer_ready_event"]
        EV3["tts_quick_allowed_event"]
        EV4["stop_*_request events"]
    end

    WS_TASK -->|"audio frames"| AQ
    AQ --> AUDIO_TASK
    AUDIO_TASK -->|"STT callbacks"| REQ
    REQ --> RQ
    REQ --> EV1
    EV1 --> LLM_T
    LLM_T --> EV2
    EV2 --> QTTS
    QTTS --> AC
    AC --> TTS_TASK
    TTS_TASK --> MQ
    MSG_TASK --> MQ

    FTTS --> AC

    style Main fill:#1a1a22,stroke:#6C5CE7,color:#f0f0f2
    style Workers fill:#131318,stroke:#4a3fcf,color:#f0f0f2
    style Queues fill:#0c0c10,stroke:#8e8e96,color:#8e8e96
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_START_PROVIDER` | `ollama` | LLM backend provider |
| `LLM_START_MODEL` | `llama3.2:3b` | LLM model name |
| `LMSTUDIO_BASE_URL` | `http://127.0.0.1:1234/v1` | LM Studio API URL |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2:3b` | Ollama model for intent classification |
| `OPENAI_API_KEY` | — | OpenAI API key (if using OpenAI backend) |
| `NO_INPUT_TIMEOUT` | `7.0` | No-input follow-up timeout (seconds) |
| `NO_INPUT_MAX_RETRIES` | `2` | Max consecutive auto follow-ups |
| `MAX_AUDIO_QUEUE_SIZE` | `50` | Max buffered audio chunks |
| `LOG_LEVEL` | `INFO` | Logging level |

---

## Prompt Architecture

```mermaid
flowchart TD
    subgraph Prompts["System Prompt Construction"]
        BASE["DEFAULT_SYSTEM_PROMPT<br/>'You are LifeOS — a personal<br/>operating system...'"]

        CAP["CAPABILITY_CONTEXT<br/>Email: NOT connected<br/>Finance: NOT connected<br/>Calendar: NOT connected"]

        SESSION_CTX["SESSION_STATE_CONTEXT<br/>IDLE: factual questions only<br/>ACTIVE: full mentorship mode"]

        GENERIC["GENERIC_RESPONSE_SYSTEM<br/>+ capability_context<br/>+ session_state_context<br/>+ session_state<br/>+ intent"]

        GUIDED["GUIDED_CLARITY_SYSTEM<br/>+ capability_context<br/>+ session_state_context<br/>+ session_state: ACTIVE<br/>+ intent<br/>+ turn_number"]

        NOINPUT["NO_INPUT_FOLLOWUP_PROMPT<br/>'The user hasn't responded.<br/>Follow up naturally...'"]

        SUMMARY["SUMMARY_PROMPT<br/>GOAL, QUESTIONS, ACTIONS,<br/>FOLLOW_UP extraction"]
    end

    subgraph Selection["_format_system_prompt()"]
        STATE{"Session State"}
        STATE -->|"IDLE / COMPLETING"| USE_GENERIC["Use GENERIC_RESPONSE_SYSTEM"]
        STATE -->|"ACTIVE"| USE_GUIDED["Use GUIDED_CLARITY_SYSTEM"]
    end

    subgraph Prefix["Intent-Aware User Message Prefix"]
        EMAIL["READ_EMAIL:<br/>[You do NOT have email access.<br/>You MUST tell the user...]"]
        FIN["REQUEST_FINANCE:<br/>[You do NOT have finance access...]"]
        OTHER["No prefix<br/>(normal LLM conversation)"]
    end

    USE_GENERIC --> LLM_CALL["LLM.generate()"]
    USE_GUIDED --> LLM_CALL
    EMAIL --> LLM_CALL
    FIN --> LLM_CALL
    OTHER --> LLM_CALL

    style GENERIC fill:#6c5ce733,color:#6c5ce7
    style GUIDED fill:#4ade8033,color:#4ade80
    style NOINPUT fill:#fbbf2433,color:#fbbf24
```

---

## License

This project is proprietary. All rights reserved.
