# server.py

import os
import sys
import asyncio
import logging
import time
from typing import Any, Dict
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.responses import HTMLResponse, JSONResponse, Response, FileResponse
import uvicorn

from core.logsetup import setup_logging
from core.colors import Colors

# Import config and handlers
from core.config import (
    TTS_START_ENGINE, TTS_ORPHEUS_MODEL,
    LLM_START_PROVIDER, LLM_START_MODEL, NO_THINK, DIRECT_STREAM,
    LMSTUDIO_BASE_URL,
    LANGUAGE, MAX_AUDIO_QUEUE_SIZE, TTS_DEFAULT_SPEED,
)
from core.ws_handlers import (
    TranscriptionCallbacks, process_incoming_data,
    send_text_messages, send_tts_chunks
)

from audio.upsample_overlap import UpsampleOverlap
from audio.audio_in import AudioInputProcessor
from speech_pipeline_manager import SpeechPipelineManager
from session.models import SessionState
from events.store import EventStore

setup_logging(logging.INFO)
logger = logging.getLogger(__name__)

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DB_PATH = os.path.join(BASE_DIR, "db", "sessions.db")

# Ensure db directory exists
os.makedirs(os.path.join(BASE_DIR, "db"), exist_ok=True)

class NoCacheStaticFiles(StaticFiles):
    """Serves static files without allowing client-side caching."""
    async def get_response(self, path: str, scope: Dict[str, Any]) -> Response:
        response: Response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        if "etag" in response.headers:
             response.headers.__delitem__("etag")
        if "last-modified" in response.headers:
             response.headers.__delitem__("last-modified")
        return response

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manages the application's lifespan, initializing and shutting down resources."""
    logger.info("Welcome to LifeOS Human Operating System")
    logger.info(f"Starting TTS Audio engine: {TTS_START_ENGINE}")
    logger.info(f" Direct streaming: {'ON' if DIRECT_STREAM else 'OFF'}")
    logger.info(" Server starting up")

    # Initialize event store
    event_store = EventStore(DB_PATH)
    await event_store.initialize()
    app.state.EventStore = event_store

    app.state.SpeechPipelineManager = SpeechPipelineManager(
        tts_engine=TTS_START_ENGINE,
        llm_provider=LLM_START_PROVIDER,
        llm_model=LLM_START_MODEL,
        llm_base_url=LMSTUDIO_BASE_URL if LLM_START_PROVIDER == "lmstudio" else None,
        no_think=NO_THINK,
        orpheus_model=TTS_ORPHEUS_MODEL,
    )
    # Wire event store into pipeline
    app.state.SpeechPipelineManager.set_event_store(event_store)
    # Store event loop reference for thread→async bridging (session transitions)
    app.state.SpeechPipelineManager.set_event_loop(asyncio.get_running_loop())

    app.state.Upsampler = UpsampleOverlap()
    app.state.AudioInputProcessor = AudioInputProcessor(
        LANGUAGE,
        is_orpheus=(TTS_START_ENGINE == "orpheus"),
        pipeline_latency=app.state.SpeechPipelineManager.full_output_pipeline_latency / 1000,
    )
    app.state.Aborting = False 

    yield

    logger.info("Server shutting down")
    app.state.AudioInputProcessor.shutdown()
    await event_store.close()

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", NoCacheStaticFiles(directory=STATIC_DIR), name="static")

@app.get("/favicon.ico")
async def favicon():
    return FileResponse(os.path.join(STATIC_DIR, "favicon.ico"))

@app.get("/")
async def get_index() -> HTMLResponse:
    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

# ── API: Session Summaries (for Timeline) ────────────────────────

@app.get("/api/summaries")
async def get_summaries(limit: int = 10):
    """Return recent completed session summaries for the Timeline panel."""
    try:
        summaries = await app.state.EventStore.get_recent_summaries(limit=limit)
        return JSONResponse(content={"summaries": summaries})
    except Exception as e:
        logger.error("Failed to fetch summaries: %s", e)
        return JSONResponse(content={"summaries": [], "error": str(e)}, status_code=500)


@app.get("/api/sessions")
async def get_sessions():
    """Return all sessions (active, completed, abandoned)."""
    try:
        sessions = await app.state.EventStore.get_sessions()
        return JSONResponse(content={"sessions": sessions})
    except Exception as e:
        logger.error("Failed to fetch sessions: %s", e)
        return JSONResponse(content={"sessions": [], "error": str(e)}, status_code=500)


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    """Return a single session with full details."""
    try:
        session = await app.state.EventStore.get_session(session_id)
        if session is None:
            return JSONResponse(content={"error": "Session not found"}, status_code=404)
        return JSONResponse(content={"session": session})
    except Exception as e:
        logger.error("Failed to fetch session %s: %s", session_id, e)
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """Handles the main WebSocket connection for real-time voice chat."""
    await ws.accept()
    logger.info("Client connected via WebSocket.")

    message_queue = asyncio.Queue()
    audio_chunks = asyncio.Queue()

    callbacks = TranscriptionCallbacks(app, message_queue)

    app.state.AudioInputProcessor.realtime_callback = callbacks.on_partial
    app.state.AudioInputProcessor.transcriber.potential_sentence_end = callbacks.on_potential_sentence
    app.state.AudioInputProcessor.transcriber.on_tts_allowed_to_synthesize = callbacks.on_tts_allowed_to_synthesize
    app.state.AudioInputProcessor.transcriber.potential_full_transcription_callback = callbacks.on_potential_final
    app.state.AudioInputProcessor.transcriber.potential_full_transcription_abort_callback = callbacks.on_potential_abort
    app.state.AudioInputProcessor.transcriber.full_transcription_callback = callbacks.on_final
    app.state.AudioInputProcessor.transcriber.before_final_sentence = callbacks.on_before_final
    app.state.AudioInputProcessor.recording_start_callback = callbacks.on_recording_start
    app.state.AudioInputProcessor.silence_active_callback = callbacks.on_silence_active

    app.state.SpeechPipelineManager.on_partial_assistant_text = callbacks.on_partial_assistant_text

    # Wire session_complete callback — sends session_ended to frontend when
    # the summary finishes and session state resets to IDLE.
    def _on_session_complete():
        try:
            message_queue.put_nowait({"type": "session_ended", "content": ""})
            logger.info("Sent session_ended via on_session_complete callback.")
        except Exception:
            logger.exception("Failed to send session_ended via callback.")

    app.state.SpeechPipelineManager.on_session_complete = _on_session_complete

    message_queue.put_nowait({
        "type": "playback_rate",
        "content": str(TTS_DEFAULT_SPEED),
    })

    tasks = [
        asyncio.create_task(process_incoming_data(ws, app, audio_chunks, callbacks)),
        asyncio.create_task(app.state.AudioInputProcessor.process_chunk_queue(audio_chunks)),
        asyncio.create_task(send_text_messages(ws, message_queue)),
        asyncio.create_task(send_tts_chunks(app, message_queue, callbacks)),
    ]

    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            if not task.done():
                task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    except Exception as e:
        logger.error(f"{Colors.apply('ERROR').red} in WebSocket session: {repr(e)}")
    finally:
        # ── Session cleanup on disconnect ──
        pipeline = app.state.SpeechPipelineManager
        if pipeline.session.state == SessionState.COMPLETING:
            # Summary generation is still running in the background (scheduled
            # via _schedule_async).  Do NOT mark as ABANDONED — the summary
            # coroutine will write the COMPLETED record when the LLM finishes.
            # We only force_reset() so the pipeline is clean for the next WS
            # connection.  _pending_summary is intentionally left True so the
            # summary coroutine's finally-block can handle it.
            logger.info("WebSocket closed during COMPLETING — summary generation will handle session completion.")
            pipeline.session.force_reset()
        elif pipeline.session.state in (SessionState.ACTIVE, SessionState.PENDING):
            # If a session is ACTIVE when the user disconnects, mark it as abandoned
            # so the timeline shows it and the state machine resets for the next connection.
            sid = pipeline.session.session_id
            logger.info("WebSocket disconnected with active session %s — marking abandoned", sid)
            try:
                if sid and app.state.EventStore:
                    from session.models import SessionRecord, SessionStatus
                    duration_ms = pipeline.session.get_duration_ms()
                    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    abandoned_record = SessionRecord(
                        session_id=sid,
                        status=SessionStatus.ABANDONED,
                        started_at=pipeline.session.started_at.isoformat() if pipeline.session.started_at else now_iso,
                        abandoned_at=now_iso,
                        duration_ms=duration_ms,
                        intent_transcript=pipeline.session.intent_transcript,
                        summary="Session interrupted — user disconnected.",
                    )
                    await app.state.EventStore.update_session(abandoned_record)
                    await app.state.EventStore.append_event("session.abandoned", sid, {"reason": "disconnect"})
            except Exception as cleanup_err:
                logger.error("Failed to mark session abandoned on disconnect: %s", cleanup_err)
            pipeline.session.force_reset()
            pipeline._pending_summary = False

        logger.info("Cleaning up WebSocket tasks...")
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        logger.info("WebSocket session ended.")

if __name__ == "__main__":
    logger.info("Starting server without SSL.")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, log_config=None)
