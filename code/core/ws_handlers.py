import asyncio
import struct
import json
import time
import threading
from datetime import datetime
import logging
from queue import Empty
from typing import Dict, Any, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from core.colors import Colors
from core.config import (
    MAX_AUDIO_QUEUE_SIZE, TTS_FINAL_TIMEOUT, NO_INPUT_TIMEOUT, NO_INPUT_MAX_RETRIES,
    SCREEN_LAYER_ENABLED, SCREEN_LAYER_LLM_TIMEOUT, TTS_DEFAULT_SPEED,
)
from core.text_utils import clean_llm_output
from llm.screen_layer import extract_with_fallback, should_trigger_context_map
from intent.router import IntentResult
from intent.keywords import Intent, keyword_match
from session.models import SessionState

logger = logging.getLogger(__name__)


# ── No-Input Handler ──────────────────────────────────────────────────

class NoInputHandler:
    """
    Manages the no-input timeout timer.

    After LifeOS finishes speaking, a countdown starts. If the user doesn't
    respond within NO_INPUT_TIMEOUT seconds, a contextual follow-up is
    automatically generated. This can repeat up to NO_INPUT_MAX_RETRIES
    consecutive times before going silent (prevents infinite loops).

    The timer is cancelled whenever:
    - User starts recording (on_recording_start)
    - User sends text (on_potential_sentence / text_input)
    - Any new generation begins (preparing new generation cancels previous timer)
    """

    def __init__(self, pipeline, message_queue: asyncio.Queue, callbacks=None):
        self.pipeline = pipeline
        self.message_queue = message_queue
        self._callbacks = callbacks  # TranscriptionCallbacks — needed to release TTS stream
        self._timer_task: Optional[asyncio.Task] = None
        self._consecutive_retries: int = 0
        self._enabled: bool = True
        self._lock = asyncio.Lock()

    @property
    def is_active(self) -> bool:
        return self._timer_task is not None and not self._timer_task.done()

    def cancel(self):
        """Cancel any pending no-input timer and reset retry counter."""
        if self._timer_task and not self._timer_task.done():
            self._timer_task.cancel()
            self._timer_task = None
        self._consecutive_retries = 0

    async def on_generation_complete(self):
        """
        Called after a full TTS generation cycle completes on the server side.
        Starts the no-input countdown timer.
        """
        async with self._lock:
            # Cancel any existing timer first
            self.cancel()
            if not self._enabled:
                return
            if self._consecutive_retries >= NO_INPUT_MAX_RETRIES:
                logger.info(
                    f" No-input follow-up limit reached ({NO_INPUT_MAX_RETRIES}). "
                    "Going silent until user interacts."
                )
                return
            # Schedule the timer
            self._timer_task = asyncio.ensure_future(self._wait_and_followup())
            logger.info(
                f" No-input timer started ({NO_INPUT_TIMEOUT}s timeout, "
                f"retry {self._consecutive_retries + 1}/{NO_INPUT_MAX_RETRIES})"
            )

    async def _wait_and_followup(self):
        """Wait for the timeout, then trigger a follow-up generation."""
        try:
            await asyncio.sleep(NO_INPUT_TIMEOUT)
            logger.info(" No-input timeout fired — triggering follow-up")
            # Notify client that LifeOS is following up
            self.message_queue.put_nowait({
                "type": "no_input_followup",
                "content": ""
            })
            self._consecutive_retries += 1

            # ── Release TTS stream & pause mic (mirrors on_before_final) ──
            # This is critical: without tts_to_client = True, send_tts_chunks
            # will silently drop all audio chunks and the follow-up is never heard.
            cb = self._callbacks
            if cb:
                cb.user_interrupted = False
                cb.tts_to_client = True
                # Pause microphone so it doesn't cut in while LifeOS speaks
                if not cb.app.state.AudioInputProcessor.interrupted:
                    cb.app.state.AudioInputProcessor.interrupted = True
                    cb.interruption_time = time.time()

            # Trigger the pipeline to generate a follow-up
            self.pipeline.prepare_no_input_followup()
        except asyncio.CancelledError:
            # Timer was cancelled — user started speaking or new generation began
            pass

    def on_user_activity(self):
        """Called when the user starts any interaction (recording, text, etc.)."""
        self.cancel()


# ── JSON / Timestamp Helpers ──────────────────────────────────────────

def parse_json_message(text: str) -> dict:
    """Safely parses a JSON string into a dictionary."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        logger.warning(" Ignoring client message with invalid JSON")
        return {}

def format_timestamp_ns(timestamp_ns: int) -> str:
    """Formats a nanosecond timestamp into a human-readable HH:MM:SS.fff string."""
    seconds = timestamp_ns // 1_000_000_000
    remainder_ns = timestamp_ns % 1_000_000_000
    dt = datetime.fromtimestamp(seconds)
    time_str = dt.strftime("%H:%M:%S")
    milliseconds = remainder_ns // 1_000_000
    formatted_timestamp = f"{time_str}.{milliseconds:03d}"
    return formatted_timestamp


# ── WebSocket Data Processing ─────────────────────────────────────────

async def process_incoming_data(ws: WebSocket, app: FastAPI, incoming_chunks: asyncio.Queue, callbacks: 'TranscriptionCallbacks') -> None:
    try:
        while True:
            msg = await ws.receive()
            if "bytes" in msg and msg["bytes"]:
                raw = msg["bytes"]
                if len(raw) < 8:
                    logger.warning(" Received packet too short for 8‑byte header.")
                    continue

                timestamp_ms, flags = struct.unpack("!II", raw[:8])
                client_sent_ns = timestamp_ms * 1_000_000

                metadata = {
                    "client_sent_ms":           timestamp_ms,
                    "client_sent":              client_sent_ns,
                    "client_sent_formatted":    format_timestamp_ns(client_sent_ns),
                    "isTTSPlaying":             bool(flags & 1),
                }

                server_ns = time.time_ns()
                metadata["server_received"] = server_ns
                metadata["server_received_formatted"] = format_timestamp_ns(server_ns)
                metadata["pcm"] = raw[8:]

                current_qsize = incoming_chunks.qsize()
                if current_qsize < MAX_AUDIO_QUEUE_SIZE:
                    await incoming_chunks.put(metadata)
                else:
                    logger.warning(f" Audio queue full ({current_qsize}/{MAX_AUDIO_QUEUE_SIZE}); dropping chunk. Possible lag.")

            elif "text" in msg and msg["text"]:
                data = parse_json_message(msg["text"])
                msg_type = data.get("type")
                logger.info(Colors.apply(f" ←←Client: {data}").orange)

                if msg_type == "ping":
                    # Heartbeat ping from client — respond with pong immediately
                    await ws.send_json({"type": "pong"})
                elif msg_type == "tts_start":
                    logger.info(" Received tts_start from client.")
                    callbacks.tts_client_playing = True
                elif msg_type == "tts_stop":
                    logger.info(" Received tts_stop from client.")
                    callbacks.tts_client_playing = False
                    # ── FIX: Start no-input timer ONLY when TTS playback ENDS on client ──
                    # Old bug: timer started when TTS generation completed (server-side),
                    # but audio was still playing on client → AI cut itself off mid-speech.
                    # New fix: timer starts only when client confirms playback finished.
                    # Also skip no-input timer when session is ending (COMPLETING state)
                    if not callbacks.user_interrupted:
                        pipeline = app.state.SpeechPipelineManager
                        if pipeline.session.state == SessionState.COMPLETING:
                            logger.info(" Session is ending, skipping no-input timer.")
                            # ── BUG FIX: Send session_ended IMMEDIATELY when TTS playback
                            # finishes during session end.  The old 2-second delay in
                            # send_final_assistant_answer caused the mic to stay active
                            # (showing "Listening...") after the closing TTS finished. ──
                            message_queue.put_nowait({"type": "session_ended", "content": ""})
                            logger.info(" Sent session_ended signal (tts_stop during COMPLETING).")
                        else:
                            logger.info(" [FIX] TTS playback ended naturally — starting no-input timer.")
                            asyncio.ensure_future(callbacks.no_input_handler.on_generation_complete())
                elif msg_type in ("clear_history", "full_reset"):
                    logger.info(f" Received {msg_type} from client — full reset.")
                    callbacks.no_input_handler.on_user_activity()
                    callbacks.tts_client_playing = False
                    callbacks.user_interrupted = False
                    app.state.SpeechPipelineManager.reset()
                elif msg_type == "text_input":
                    text = data.get("text", "").strip()
                    if text:
                        logger.info(f" Received text_input: '{text}' → dispatching to on_potential_sentence")
                        # Cancel no-input timer — user is responding
                        callbacks.no_input_handler.on_user_activity()
                        callbacks.on_potential_sentence(text)
                        # Schedule on_before_final after a short delay to release the TTS stream.
                        # Without this, tts_to_client stays False (only set by STT on_before_final)
                        # and send_tts_chunks never delivers the response to the client.
                        async def _simulate_turn_end(t=text, cb=callbacks):
                            await asyncio.sleep(1.0)
                            cb.on_before_final(b"", t)
                        asyncio.ensure_future(_simulate_turn_end())
                    else:
                        logger.warning(" Received empty text_input, ignoring.")

    except asyncio.CancelledError:
        pass
    except WebSocketDisconnect as e:
        logger.warning(f" {Colors.apply('WARNING').red} disconnect in process_incoming_data: {repr(e)}")
    except RuntimeError as e:
        logger.error(f"{Colors.apply('RUNTIME_ERROR').red} in process_incoming_data: {repr(e)}")
    except Exception as e:
        logger.exception(f"{Colors.apply('EXCEPTION').red} in process_incoming_data: {repr(e)}")


# ── WebSocket Message Senders ─────────────────────────────────────────

async def send_text_messages(ws: WebSocket, message_queue: asyncio.Queue) -> None:
    try:
        logger.info(" send_text_messages coroutine started")
        while True:
            await asyncio.sleep(0.001)
            data = await message_queue.get()
            msg_type = data.get("type")
            if msg_type != "tts_chunk":
                logger.info(Colors.apply(f" →→Client: {data}").orange)
            await ws.send_json(data)
    except asyncio.CancelledError:
        logger.info(" send_text_messages cancelled (normal shutdown)")
    except WebSocketDisconnect as e:
        logger.warning(f" {Colors.apply('WARNING').red} disconnect in send_text_messages: {repr(e)}")
    except RuntimeError as e:
        logger.error(f"{Colors.apply('RUNTIME_ERROR').red} in send_text_messages: {repr(e)}")
    except Exception as e:
        logger.exception(f"{Colors.apply('EXCEPTION').red} in send_text_messages: {repr(e)}")
    finally:
        # Log loudly when this coroutine exits — if it dies, ALL client messages stop
        logger.error(
            " ╔══════════════════════════════════════════════════════════╗\n"
            " ║  send_text_messages COROUTINE EXITED!                  ║\n"
            " ║  The client will stop receiving ALL messages.           ║\n"
            " ║  This usually means the WebSocket disconnected.         ║\n"
            " ╚══════════════════════════════════════════════════════════╝"
        )

async def _reset_interrupt_flag_async(app: FastAPI, callbacks: 'TranscriptionCallbacks'):
    await asyncio.sleep(1)
    if app.state.AudioInputProcessor.interrupted:
        logger.info(f"{Colors.apply('  Microphone continued (async reset)').cyan}")
        app.state.AudioInputProcessor.interrupted = False
        callbacks.interruption_time = 0
        logger.info(Colors.apply(" interruption flag reset after TTS chunk (async)").cyan)


async def send_tts_chunks(app: FastAPI, message_queue: asyncio.Queue, callbacks: 'TranscriptionCallbacks') -> None:
    try:
        logger.info(" Starting TTS chunk sender")
        last_quick_answer_chunk = 0
        last_chunk_sent = 0
        prev_status = None
        tts_first_chunk_deadline = None  # Track when we started waiting for the first TTS chunk

        while True:
            await asyncio.sleep(0.001)

            if app.state.AudioInputProcessor.interrupted and callbacks.interruption_time and time.time() - callbacks.interruption_time > 2.0:
                app.state.AudioInputProcessor.interrupted = False
                callbacks.interruption_time = 0
                logger.info(Colors.apply(" interruption flag reset after 2 seconds").cyan)

            is_tts_finished = app.state.SpeechPipelineManager.is_valid_gen() and app.state.SpeechPipelineManager.running_generation.audio_quick_finished

            def log_status():
                nonlocal prev_status
                last_quick_answer_chunk_decayed = (
                    last_quick_answer_chunk
                    and time.time() - last_quick_answer_chunk > TTS_FINAL_TIMEOUT
                    and time.time() - last_chunk_sent > TTS_FINAL_TIMEOUT
                )

                curr_status = (
                    int(callbacks.tts_to_client),
                    int(callbacks.tts_client_playing),
                    int(callbacks.tts_chunk_sent),
                    1,
                    int(callbacks.is_hot),
                    int(callbacks.synthesis_started),
                    int(app.state.SpeechPipelineManager.running_generation is not None),
                    int(app.state.SpeechPipelineManager.is_valid_gen()),
                    int(is_tts_finished),
                    int(app.state.AudioInputProcessor.interrupted)
                )

                if curr_status != prev_status:
                    status = Colors.apply(" State ").red
                    logger.info(
                        f"{status} ToClient {curr_status[0]}, "
                        f"ttsClientON {curr_status[1]}, "
                        f"ChunkSent {curr_status[2]}, "
                        f"hot {curr_status[4]}, synth {curr_status[5]}"
                        f" gen {curr_status[6]}"
                        f" valid {curr_status[7]}"
                        f" tts_q_fin {curr_status[8]}"
                        f" mic_inter {curr_status[9]}"
                    )
                    prev_status = curr_status

            if not callbacks.tts_to_client:
                await asyncio.sleep(0.001)
                log_status()
                continue

            if not app.state.SpeechPipelineManager.running_generation:
                await asyncio.sleep(0.001)
                log_status()
                continue

            if app.state.SpeechPipelineManager.running_generation.abortion_started:
                await asyncio.sleep(0.001)
                log_status()
                continue

            if not app.state.SpeechPipelineManager.running_generation.audio_quick_finished:
                app.state.SpeechPipelineManager.running_generation.tts_quick_allowed_event.set()

            if not app.state.SpeechPipelineManager.running_generation.quick_answer_first_chunk_ready:
                # ── BUG FIX: Timeout for first TTS chunk ──
                # If TTS synthesis fails (model loading error, crash, etc.),
                # quick_answer_first_chunk_ready is NEVER set to True,
                # causing this loop to spin forever and blocking all message delivery.
                # Fix: track when we started waiting, and bail out after 15 seconds.
                gen = app.state.SpeechPipelineManager.running_generation

                # Start the deadline clock on the first wait
                if tts_first_chunk_deadline is None:
                    tts_first_chunk_deadline = time.time() + 15.0

                # Check if TTS has already aborted/finished without producing audio
                tts_failed = (
                    gen.audio_quick_aborted
                    or gen.audio_quick_finished
                    or gen.abortion_started
                )

                # Check timeout
                timed_out = time.time() >= tts_first_chunk_deadline

                if tts_failed or timed_out:
                    reason = "TTS aborted/finished without audio" if tts_failed else f"TTS first chunk timeout ({time.time() - (tts_first_chunk_deadline - 15.0):.1f}s)"
                    logger.warning(
                        f" [FIX] {reason} — forcing text-only delivery. "
                        f"quick_answer_first_chunk_ready={gen.quick_answer_first_chunk_ready}, "
                        f"audio_quick_aborted={gen.audio_quick_aborted}, "
                        f"audio_quick_finished={gen.audio_quick_finished}"
                    )
                    # Send final answer without audio
                    callbacks.send_final_assistant_answer()
                    # Clean up generation
                    app.state.SpeechPipelineManager.running_generation = None
                    callbacks.tts_chunk_sent = False
                    callbacks.reset_state()
                    tts_first_chunk_deadline = None
                else:
                    await asyncio.sleep(0.01)  # Longer sleep when waiting — reduces CPU spin
                log_status()
                continue

            # First chunk arrived — reset the deadline for next generation
            tts_first_chunk_deadline = None

            chunk = None
            try:
                chunk = app.state.SpeechPipelineManager.running_generation.audio_chunks.get_nowait()
                if chunk:
                    last_quick_answer_chunk = time.time()
            except Empty:
                # ── Safety drain: grab any late-arriving chunks from the TTS thread ──
                # The TTS workers run on separate threads and may have put chunks into
                # the queue between this get_nowait() call and the previous one, or
                # between the final buffer flush and the audio_final_finished flag being set.
                drained = []
                while True:
                    try:
                        drained.append(app.state.SpeechPipelineManager.running_generation.audio_chunks.get_nowait())
                    except Empty:
                        break
                if drained:
                    logger.info(f" Safety drain: recovered {len(drained)} late TTS chunk(s) before cycle finish.")
                    for dc in drained:
                        base64_chunk = app.state.Upsampler.get_base64_chunk(dc)
                        message_queue.put_nowait({
                            "type": "tts_chunk",
                            "content": base64_chunk
                        })
                        last_chunk_sent = time.time()
                    if not callbacks.tts_chunk_sent:
                        asyncio.create_task(_reset_interrupt_flag_async(app, callbacks))
                    callbacks.tts_chunk_sent = True
 
                # ── If zero chunks were sent, wait briefly before giving up ──
                # This handles the edge case where on_first_audio_chunk_synthesize
                # fired but the TTS thread hasn't finished flushing its buffer yet.
                if not callbacks.tts_chunk_sent:
                    await asyncio.sleep(0.05)
                    # One more drain attempt after the brief wait
                    late_chunks = []
                    try:
                        while True:
                            late_chunks.append(app.state.SpeechPipelineManager.running_generation.audio_chunks.get_nowait())
                    except Empty:
                        pass
                    if late_chunks:
                        logger.info(f" Late drain (after 50ms wait): recovered {len(late_chunks)} chunk(s).")
                        for lc in late_chunks:
                            base64_chunk = app.state.Upsampler.get_base64_chunk(lc)
                            message_queue.put_nowait({
                                "type": "tts_chunk",
                                "content": base64_chunk
                            })
                            last_chunk_sent = time.time()
                        if not callbacks.tts_chunk_sent:
                            asyncio.create_task(_reset_interrupt_flag_async(app, callbacks))
                        callbacks.tts_chunk_sent = True
                #added
                
                final_expected = app.state.SpeechPipelineManager.running_generation.quick_answer_provided
                audio_final_finished = app.state.SpeechPipelineManager.running_generation.audio_final_finished

                if not final_expected or audio_final_finished:
                    if not callbacks.tts_chunk_sent:
                        logger.warning(
                            " TTS cycle finishing with ZERO audio chunks sent! "
                            "Text answer will be delivered but no audio was played. "
                            "This indicates a race condition between TTS synthesis and chunk delivery."
                        )
                    logger.info(" Sending of TTS chunks and 'user request/assistant answer' cycle finished.")
                    # Snapshot generation ref before it can be cleared by another coroutine
                    gen = app.state.SpeechPipelineManager.running_generation
                    if gen:
                        callbacks.send_final_assistant_answer()

                    # Clear generation reference first to prevent stale access
                    app.state.SpeechPipelineManager.running_generation = None

                    callbacks.tts_chunk_sent = False
                    callbacks.reset_state()

                    # ── Start no-input timer after generation cycle completes ──
                    # This gives the user time to respond after hearing LifeOS speak.
                    # if gen and not callbacks.user_interrupted:
                    #     asyncio.ensure_future(callbacks.no_input_handler.on_generation_complete())

                await asyncio.sleep(0.001)
                log_status()
                continue

            base64_chunk = app.state.Upsampler.get_base64_chunk(chunk)
            message_queue.put_nowait({
                "type": "tts_chunk",
                "content": base64_chunk
            })
            last_chunk_sent = time.time()

            if not callbacks.tts_chunk_sent:
                asyncio.create_task(_reset_interrupt_flag_async(app, callbacks))

            callbacks.tts_chunk_sent = True

    except asyncio.CancelledError:
        pass
    except WebSocketDisconnect as e:
        logger.warning(f" {Colors.apply('WARNING').red} disconnect in send_tts_chunks: {repr(e)}")
    except RuntimeError as e:
        logger.error(f"{Colors.apply('RUNTIME_ERROR').red} in send_tts_chunks: {repr(e)}")
    except Exception as e:
        logger.exception(f"{Colors.apply('EXCEPTION').red} in send_tts_chunks: {repr(e)}")


# ── Transcription Callbacks ───────────────────────────────────────────

class TranscriptionCallbacks:
    def __init__(self, app: FastAPI, message_queue: asyncio.Queue):
        self.app = app
        self.message_queue = message_queue
        self.final_transcription = ""
        self.abort_text = ""
        self.last_abort_text = ""

        self.tts_to_client: bool = False
        self.user_interrupted: bool = False
        self.tts_chunk_sent: bool = False
        self.tts_client_playing: bool = False
        self.interruption_time: float = 0.0

        self.silence_active: bool = True
        self.is_hot: bool = False
        self.user_finished_turn: bool = False
        self.synthesis_started: bool = False
        self.assistant_answer: str = ""
        self.final_assistant_answer: str = ""
        self.is_processing_potential: bool = False
        self.is_processing_final: bool = False
        self.last_inferred_transcription: str = ""
        self.final_assistant_answer_sent: bool = False
        self.partial_transcription: str = ""

        self.reset_state()

        self.abort_request_event = threading.Event()
        self.abort_worker_thread = threading.Thread(target=self._abort_worker, name="AbortWorker", daemon=True)
        self.abort_worker_thread.start()

        # ── No-Input Handler ──
        # Manages auto-follow-up when user doesn't respond after LifeOS speaks
        self.no_input_handler = NoInputHandler(
            pipeline=app.state.SpeechPipelineManager,
            message_queue=message_queue,
            callbacks=self,  # Pass callbacks so the handler can release TTS stream
        )

    def reset_state(self):
        self.tts_to_client = False
        self.user_interrupted = False
        self.tts_chunk_sent = False
        self.interruption_time = 0.0

        self.silence_active = True
        self.is_hot = False
        self.user_finished_turn = False
        self.synthesis_started = False
        self.assistant_answer = ""
        self.final_assistant_answer = ""
        self.is_processing_potential = False
        self.is_processing_final = False
        self.last_inferred_transcription = ""
        self.final_assistant_answer_sent = False
        self.partial_transcription = ""

        self.app.state.AudioInputProcessor.abort_generation()

    def _abort_worker(self):
        while True:
            was_set = self.abort_request_event.wait(timeout=0.1)
            if was_set:
                self.abort_request_event.clear()
                if self.last_abort_text != self.abort_text:
                    self.last_abort_text = self.abort_text
                    logger.debug(f" Abort check triggered by partial: '{self.abort_text}'")
                    self.app.state.SpeechPipelineManager.check_abort(self.abort_text, False, "on_partial")

    def on_partial(self, txt: str):
        self.final_assistant_answer_sent = False
        self.final_transcription = ""
        self.partial_transcription = txt
        self.message_queue.put_nowait({"type": "partial_user_request", "content": txt})
        self.abort_text = txt
        self.abort_request_event.set()
        # Cancel no-input timer — user is speaking
        self.no_input_handler.on_user_activity()

    def safe_abort_running_syntheses(self, reason: str):
        pass

    def on_tts_allowed_to_synthesize(self):
        if self.app.state.SpeechPipelineManager.running_generation and not self.app.state.SpeechPipelineManager.running_generation.abortion_started:
            logger.info(f"{Colors.apply(' TTS ALLOWED').blue}")
            self.app.state.SpeechPipelineManager.running_generation.tts_quick_allowed_event.set()

    def on_potential_sentence(self, txt: str):
        logger.debug(f" Potential sentence: '{txt}'")
        pipeline = self.app.state.SpeechPipelineManager

        # Cancel no-input timer — user is responding
        self.no_input_handler.on_user_activity()

        # ── Fast synchronous keyword intent check ──
        # This avoids async delay for deterministic intents (email, finance, etc.)
        keyword_intent = keyword_match(txt)
        if keyword_intent is not None:
            # Build an IntentResult with the response_text from the router
            current_state = pipeline.session.state_label
            intent_result = pipeline.intent_router.classify_sync(txt, keyword_intent, current_state)
            logger.info(f" Sync keyword intent: {intent_result.intent.value} (state={current_state}) → queuing immediately")
            pipeline.prepare_generation(txt, intent_result)
            return

        # ── Async Ollama fallback for intents not caught by keywords ──
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                asyncio.ensure_future(self._classify_and_prepare(txt))
                return
        except RuntimeError:
            pass
        # Fallback: queue without intent classification
        pipeline.prepare_generation(txt)

    async def _classify_and_prepare(self, txt: str):
        """Run intent classification, then dispatch to pipeline."""
        pipeline = self.app.state.SpeechPipelineManager
        try:
            intent_result = await pipeline.classify_and_route(txt)
        except Exception as e:
            logger.warning("Intent classification failed: %s", e)
            intent_result = None
        pipeline.prepare_generation(txt, intent_result)

    def on_potential_final(self, txt: str):
        logger.info(f"{Colors.apply(' HOT: ').magenta}{txt}")

    def on_potential_abort(self):
        pass

    def on_before_final(self, audio: bytes, txt: str):
        logger.info(Colors.apply(' =================== USER TURN END ===================').light_gray)
        self.user_finished_turn = True
        self.user_interrupted = False
        if self.app.state.SpeechPipelineManager.is_valid_gen():
            logger.info(f"{Colors.apply(' TTS ALLOWED (before final)').blue}")
            self.app.state.SpeechPipelineManager.running_generation.tts_quick_allowed_event.set()

        if not self.app.state.AudioInputProcessor.interrupted:
            logger.info(f"{Colors.apply(' ⏸ Microphone interrupted (end of turn)').cyan}")
            self.app.state.AudioInputProcessor.interrupted = True
            self.interruption_time = time.time()

        logger.info(f"{Colors.apply(' TTS STREAM RELEASED').blue}")
        self.tts_to_client = True

        user_request_content = self.final_transcription if self.final_transcription else self.partial_transcription
        self.message_queue.put_nowait({
            "type": "final_user_request",
            "content": user_request_content
        })

        if self.app.state.SpeechPipelineManager.is_valid_gen():
            if self.app.state.SpeechPipelineManager.running_generation.quick_answer and not self.user_interrupted:
                self.assistant_answer = self.app.state.SpeechPipelineManager.running_generation.quick_answer
                self.message_queue.put_nowait({
                    "type": "partial_assistant_answer",
                    "content": self.assistant_answer
                })

        logger.info(f" Adding user request to history: '{user_request_content}'")
        self.app.state.SpeechPipelineManager.history.append({"role": "user", "content": user_request_content})
        # Record interaction in session context
        self.app.state.SpeechPipelineManager.session.record_interaction("user", user_request_content)

    def on_final(self, txt: str):
        logger.info(f"\n{Colors.apply(' FINAL USER REQUEST (STT Callback): ').green}{txt}")
        if not self.final_transcription:
             self.final_transcription = txt

    def abort_generations(self, reason: str):
        logger.info(f"{Colors.apply(' Aborting generation:').blue} {reason}")
        self.app.state.SpeechPipelineManager.abort_generation(reason=f"server.py abort_generations: {reason}")

    def on_silence_active(self, silence_active: bool):
        self.silence_active = silence_active

    async def _send_screen_layer_llm(self, user_text: str, ai_text: str):
        """Generate and send context map — ONLY during ACTIVE sessions.

        Steps:
        1. Check session is ACTIVE (never show in IDLE/COMPLETING).
        2. Run lightweight trigger heuristic (skip on trivial exchanges).
        3. Call LLM for Meaning/Action/Progress extraction.
        4. Respect the LLM's own Show: yes/no decision.
        """
        pipeline = self.app.state.SpeechPipelineManager

        # Gate: only generate context map during ACTIVE sessions
        if pipeline.session.state != SessionState.ACTIVE:
            logger.info("Context map skipped — session not ACTIVE (state=%s)", pipeline.session.state_label)
            return

        # Gate: lightweight trigger check — skip trivial exchanges
        if not should_trigger_context_map(user_text, ai_text):
            logger.info("Context map skipped — trigger heuristic says no value")
            # Explicitly tell client to hide context map
            self.message_queue.put_nowait({
                "type": "screen_layer_update",
                "content": {"show": False},
            })
            return

        try:
            loop = asyncio.get_running_loop()
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None, extract_with_fallback, user_text, ai_text, pipeline.llm
                ),
                timeout=SCREEN_LAYER_LLM_TIMEOUT,
            )
            # Add a delay so the context map fades in AFTER the AI response
            # The delay is handled client-side, but we add the flag here
            result["_fade_delay"] = 500  # ms
            self.message_queue.put_nowait({
                "type": "screen_layer_update",
                "content": result,
            })
        except Exception as e:
            logger.info("Screen layer LLM failed: %s, hiding context map", e)
            self.message_queue.put_nowait({
                "type": "screen_layer_update",
                "content": {"show": False},
            })

    def on_partial_assistant_text(self, txt: str):
        logger.info(f"{Colors.apply(' PARTIAL ASSISTANT ANSWER: ').green}{txt}")
        cleaned = clean_llm_output(txt)
        if not cleaned:
            return
        if not self.user_interrupted:
            self.assistant_answer = cleaned
            if self.tts_to_client:
                self.message_queue.put_nowait({
                    "type": "partial_assistant_answer",
                    "content": cleaned
                })

    def on_recording_start(self):
        logger.info(f"{Colors.ORANGE} Recording started.{Colors.RESET} TTS Client Playing: {self.tts_client_playing}")

        # ── Cancel no-input timer — user is responding ──
        self.no_input_handler.on_user_activity()

        if self.tts_client_playing:
            self.tts_to_client = False
            self.user_interrupted = True
            logger.info(f"{Colors.apply(' INTERRUPTING TTS due to recording start').blue}")

            logger.info(Colors.apply(" Sending final assistant answer (forced on interruption)").pink)
            self.send_final_assistant_answer(forced=True)

            self.tts_chunk_sent = False

            logger.info(" Sending stop_tts to client.")
            self.message_queue.put_nowait({
                "type": "stop_tts",
                "content": ""
            })

            logger.info(f"{Colors.apply(' RECORDING START ABORTING GENERATION').red}")
            self.abort_generations("on_recording_start, user interrupts, TTS Playing")

            logger.info(" Sending tts_interruption to client.")
            self.message_queue.put_nowait({
                "type": "tts_interruption",
                "content": ""
            })

    def send_final_assistant_answer(self, forced=False):
        final_answer = ""
        if self.app.state.SpeechPipelineManager.is_valid_gen():
            final_answer = self.app.state.SpeechPipelineManager.running_generation.quick_answer + self.app.state.SpeechPipelineManager.running_generation.final_answer

        if not final_answer:
            if forced and self.assistant_answer:
                 final_answer = self.assistant_answer
                 logger.warning(f" Using partial answer as final (forced): '{final_answer}'")
            else:
                logger.warning(f" Final assistant answer was empty, not sending.")
                return

        logger.debug(f" Attempting to send final answer: '{final_answer}' (Sent previously: {self.final_assistant_answer_sent})")

        if not self.final_assistant_answer_sent and final_answer:
            cleaned_answer = clean_llm_output(final_answer)

            if cleaned_answer:
                logger.info(f"\n{Colors.apply(' FINAL ASSISTANT ANSWER (Sending): ').green}{cleaned_answer}")
                self.message_queue.put_nowait({
                    "type": "final_assistant_answer",
                    "content": cleaned_answer
                })
                self.app.state.SpeechPipelineManager.history.append({"role": "assistant", "content": cleaned_answer})
                # Record interaction in session context
                self.app.state.SpeechPipelineManager.session.record_interaction("assistant", cleaned_answer)
                self.final_assistant_answer_sent = True
                self.final_assistant_answer = cleaned_answer

                if SCREEN_LAYER_ENABLED:
                    try:
                        loop = asyncio.get_running_loop()
                        asyncio.ensure_future(self._send_screen_layer_llm(
                            user_text=self.final_transcription or self.partial_transcription,
                            ai_text=cleaned_answer,
                        ))
                    except RuntimeError as re_err:
                        logger.warning("Screen layer scheduling failed (no event loop): %s", re_err)

                # If session is ending, hide context map immediately.
                # session_ended is now sent from the tts_stop handler (client-side
                # TTS playback confirmed done) instead of a fixed 2-second delay.
                pipeline = self.app.state.SpeechPipelineManager
                if pipeline.session.state == SessionState.COMPLETING:
                    self.message_queue.put_nowait({
                        "type": "screen_layer_update",
                        "content": {"show": False},
                    })
                    logger.info(" Sent context-map hide (session COMPLETING).")
            else:
                logger.warning(f" {Colors.YELLOW}Final assistant answer was empty after cleaning.{Colors.RESET}")
                self.final_assistant_answer_sent = False
                self.final_assistant_answer = ""
        elif forced and not final_answer:
             logger.warning(f" {Colors.YELLOW}Forced send of final assistant answer, but it was empty.{Colors.RESET}")
             self.final_assistant_answer = ""
