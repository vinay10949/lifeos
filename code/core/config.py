import os
import logging
from core.colors import Colors

logger = logging.getLogger(__name__)

# TTS Settings
TTS_START_ENGINE = "kokoro"
TTS_ORPHEUS_MODEL = "orpheus-3b-0.1-ft-Q8_0-GGUF/orpheus-3b-0.1-ft-q8_0.gguf"

# LLM Settings
LLM_START_PROVIDER = os.getenv("LLM_START_PROVIDER", "ollama")
LLM_START_MODEL = os.getenv("LLM_START_MODEL", "llama3.2:3b")
NO_THINK = False

# Response length limit (tokens). ~150 tokens ≈ 2-3 short sentences.
# Hard cap enforced at the LLM API level — the model cannot exceed this.
# Override via env var MAX_RESPONSE_TOKENS.
MAX_RESPONSE_TOKENS = int(os.getenv("MAX_RESPONSE_TOKENS", "150"))

# LM Studio Settings
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1")

# Ollama Settings (used by intent/ollama.py for intent classification)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

DIRECT_STREAM = (TTS_START_ENGINE == "orpheus")

# Define the maximum allowed size for the incoming audio queue
try:
    MAX_AUDIO_QUEUE_SIZE = int(os.getenv("MAX_AUDIO_QUEUE_SIZE", 50))
    if __name__ == "__main__":
        logger.info(f"Audio queue size limit set to: {str(MAX_AUDIO_QUEUE_SIZE)}")
except ValueError:
    if __name__ == "__main__":
        logger.warning("Invalid MAX_AUDIO_QUEUE_SIZE env var. Using default: 50")
    MAX_AUDIO_QUEUE_SIZE = 50

LANGUAGE = "en"
TTS_FINAL_TIMEOUT = 1.0

# No-Input Timeout: If user doesn't reply after LifeOS finishes speaking,
# auto-generate a contextual follow-up after this many seconds.
NO_INPUT_TIMEOUT = float(os.getenv("NO_INPUT_TIMEOUT", "5.0"))
# Max consecutive no-input follow-ups before going silent (prevents infinite loop)
NO_INPUT_MAX_RETRIES = int(os.getenv("NO_INPUT_MAX_RETRIES", "2"))

# Screen Layer: LLM-powered meaning/action/progress context map
# Only shown during ACTIVE sessions, and only when trigger heuristic agrees.
SCREEN_LAYER_ENABLED = True
SCREEN_LAYER_LLM_TIMEOUT = 8.0
SCREEN_LAYER_MAX_TOKENS = 80
# Delay (ms) before context map fades in on the client after AI responds
SCREEN_LAYER_FADE_DELAY_MS = 500

# TTS Pacing: fixed pause durations for natural speech rhythm
TTS_DEFAULT_SPEED = float(os.getenv("TTS_DEFAULT_SPEED", "1.0"))
TTS_COMMA_PAUSE = float(os.getenv("TTS_COMMA_PAUSE", "0.35"))
TTS_SENTENCE_PAUSE = float(os.getenv("TTS_SENTENCE_PAUSE", "0.65"))
