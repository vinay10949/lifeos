import logging

import httpx

from intent.keywords import Intent
from core.config import OLLAMA_BASE_URL, OLLAMA_MODEL

logger = logging.getLogger(__name__)

# Ollama LLM fallback config flag
INTENT_LLM_FALLBACK_ENABLED = True

INTENT_PROMPT_TEXT = (
    "Classify the user's intent into exactly one of:\n"
    "- START_SESSION (user wants to begin a session)\n"
    "- END_SESSION (user wants to finish the current session)\n"
    "- REQUEST_GUIDANCE (user is asking what to do)\n"
    "- READ_EMAIL (user wants to check, read, or manage their emails)\n"
    "- REQUEST_FINANCE (user is asking for or about money, payments, or finance)\n"
    "- CONVERSATION (user is greeting, making small talk, or being casual)\n"
    "- UNCLEAR (cannot determine intent)\n\n"
    'User said: "{transcript}"\n\n'
    "Respond with ONLY the intent name, nothing else."
)


def _format_intent_prompt(transcript: str) -> str:
    """Format the intent classification prompt."""
    return INTENT_PROMPT_TEXT.replace("{transcript}", transcript)


class OllamaClient:
    """Lightweight Ollama-based intent classifier using direct HTTP."""

    def __init__(self):
        self.available = False

    async def check_availability(self) -> bool:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"{OLLAMA_BASE_URL}/api/tags",
                    timeout=2.0,
                )
                self.available = resp.status_code == 200
        except Exception:
            self.available = False

        return self.available

    async def classify(self, transcript: str) -> Intent | None:
        if not self.available:
            return None
        try:
            prompt = _format_intent_prompt(transcript)
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(
                    f"{OLLAMA_BASE_URL}/api/generate",
                    json={
                        "model": OLLAMA_MODEL,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.0,
                            "num_predict": 20,
                        },
                    },
                )
                resp.raise_for_status()
                result = resp.json().get("response", "").strip().upper()
                if not result:
                    return None
                # Handle if LLM returns extra text after the intent name
                for intent in Intent:
                    if intent.value in result:
                        return intent
                return Intent(result)
        except ValueError:
            logger.debug("Ollama returned unrecognized intent")
            return None
        except Exception as e:
            logger.debug("Ollama classify failed: %s", e)
            return None
