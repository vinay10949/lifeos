"""
Intent router: keyword-first classification with optional Ollama fallback.

The router's job is CLASSIFICATION ONLY — it identifies what the user wants.
Response generation is handled by:
  - START_SESSION / END_SESSION → deterministic text (fast commands, no LLM needed)
  - Everything else → the LLM, using the enriched system prompt with intent context
"""
import logging
from dataclasses import dataclass
from intent.keywords import Intent, keyword_match
from intent.ollama import INTENT_LLM_FALLBACK_ENABLED

logger = logging.getLogger(__name__)


@dataclass
class IntentResult:
    intent: Intent
    transcript: str
    method: str           # "keyword" | "llm" | "session_default"
    response_text: str | None  # Only set for deterministic commands (start/end). None = let LLM handle it.


# Only these intents bypass the LLM — they are fast commands with fixed responses.
COMMAND_INTENTS = {Intent.START_SESSION, Intent.END_SESSION, Intent.GET_SUMMARY}

# Redirect message when user asks for guidance outside an active session.
SESSION_REQUIRED_REDIRECT = (
    "Let's dig into that inside a session. "
    "Say start session when you're ready."
)


class IntentRouter:
    def __init__(self, ollama_client=None):
        self.ollama = ollama_client

    async def classify(self, transcript: str, current_state: str) -> IntentResult:
        """Classify intent from transcript. Returns IntentResult."""
        logger.debug("Classifying transcript: %r (state=%s)", transcript[:80], current_state)
        intent = keyword_match(transcript)
        method = "keyword"

        if intent is None and current_state == "session_active":
            intent = Intent.REQUEST_GUIDANCE
            method = "session_default"
        elif intent is None and self.ollama and INTENT_LLM_FALLBACK_ENABLED:
            logger.debug("No keyword match — trying Ollama fallback")
            intent = await self.ollama.classify(transcript)
            method = "llm" if intent else "keyword"

        if intent is None:
            intent = Intent.UNCLEAR

        # Session gate: guidance outside an active session → redirect, no LLM
        if intent == Intent.REQUEST_GUIDANCE and current_state != "session_active":
            logger.info("Session gate: REQUEST_GUIDANCE in %s state → redirect to session", current_state)
            return IntentResult(
                intent=intent,
                transcript=transcript,
                method="session_gate",
                response_text=SESSION_REQUIRED_REDIRECT,
            )

        # Only commands get a hardcoded response — everything else goes to the LLM.
        response_text = self._get_command_response(intent, current_state) if intent in COMMAND_INTENTS else None

        logger.info("Classified: intent=%s method=%s cmd_response=%s",
                    intent.value, method, "yes" if response_text else "no (LLM)")

        return IntentResult(
            intent=intent,
            transcript=transcript,
            method=method,
            response_text=response_text,
        )

    def classify_sync(self, transcript: str, intent: Intent, current_state: str = "idle") -> IntentResult:
        """Synchronous classify when intent is already known from keyword match."""
        # Session gate: guidance outside an active session → redirect, no LLM
        if intent == Intent.REQUEST_GUIDANCE and current_state != "session_active":
            logger.info("Session gate (sync): REQUEST_GUIDANCE in %s state → redirect to session", current_state)
            return IntentResult(
                intent=intent,
                transcript=transcript,
                method="session_gate",
                response_text=SESSION_REQUIRED_REDIRECT,
            )

        response_text = self._get_command_response(intent, current_state) if intent in COMMAND_INTENTS else None
        logger.info("Sync classify: intent=%s state=%s cmd_response=%s", intent.value, current_state, "yes" if response_text else "no (LLM)")
        return IntentResult(
            intent=intent,
            transcript=transcript,
            method="keyword",
            response_text=response_text,
        )

    @staticmethod
    def _get_command_response(intent: Intent, state: str, summary_text: str | None = None) -> str | None:
        """Return a fixed response ONLY for command intents (start/end/get_summary)."""
        if intent == Intent.START_SESSION:
            if state == "session_active":
                return "A session is already active."
            return "Starting your session."
        elif intent == Intent.END_SESSION:
            if state not in ("session_active", "completing"):
                return "No active session to end."
            return "You moved something forward. Take a pause."
        elif intent == Intent.GET_SUMMARY:
            if summary_text:
                return summary_text
            return "No summary available for this session."
        return None
