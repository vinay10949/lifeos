import logging
import re
from enum import Enum

from core.text_utils import normalize_text

logger = logging.getLogger(__name__)


class Intent(str, Enum):
    START_SESSION = "START_SESSION"
    END_SESSION = "END_SESSION"
    GET_SUMMARY = "GET_SUMMARY"
    REQUEST_GUIDANCE = "REQUEST_GUIDANCE"
    REQUEST_FINANCE = "REQUEST_FINANCE"
    READ_EMAIL = "READ_EMAIL"
    CONVERSATION = "CONVERSATION"
    UNCLEAR = "UNCLEAR"


# More specific patterns first within each group
KEYWORD_PATTERNS: list[tuple[list[str], Intent]] = [
    # START_SESSION — multi-word first
    (
        [
            "start session", "start a session", "begin session",
            "lets go", "let's go", "lets start", "let's start",
            "im ready", "i'm ready", "ready to start",
            "prepare",
        ],
        Intent.START_SESSION,
    ),
    (["start", "begin", "ready"], Intent.START_SESSION),
    # END_SESSION — multi-word first
    (
        [
            "end session", "finish session", "terminate session",
            "im done", "i'm done", "i am done",
            "session done", "stop session",
        ],
        Intent.END_SESSION,
    ),
    (["finish", "end", "terminate", "stop"], Intent.END_SESSION),
    # GET_SUMMARY — user wants to retrieve a session summary
    (
        [
            "what is the summary", "what's the summary", "whats the summary",
            "show my summary", "show the summary", "show summary",
            "session summary", "tell me the summary", "give me the summary",
            "what happened in the session", "session recap", "recap",
            "what did we talk about", "what did we discuss",
            "summary of session", "last session summary",
        ],
        Intent.GET_SUMMARY,
    ),
    # REQUEST_FINANCE — must be before guidance to catch "i need" patterns
    (
        [
            "i need $", "i need money", "need money",
            "ask my parent", "ask my parents",
            "send me money", "send money",
            "i need 10", "i need 20", "i need 30", "i need 40", "i need 50",
            "i need 100", "some money", "someone money", "need some money",
        ],
        Intent.REQUEST_FINANCE,
    ),
    # READ_EMAIL
    (
        [
            "check my email", "check my emails", "check email", "check emails",
            "read my email", "read my emails", "read email", "read emails",
            "any new emails", "any new email", "any emails",
            "show my emails", "show my email", "show emails",
            "do i have emails", "do i have email",
            "open my email", "open email", "open emails",
            "email me", "my emails", "my email",
            "whats in my inbox", "what's in my inbox", "check inbox",
        ],
        Intent.READ_EMAIL,
    ),
    # REQUEST_GUIDANCE — mentorship, advice, deep help, personal decisions
    # Placed BEFORE conversation so phrases like "can you help me" don't match greetings.
    (
        [
            # Direct help / guidance requests
            "help me with", "i need help", "can you help", "i need some help",
            "guide me", "mentor me", "advice on", "give me advice",
            # Stuck / struggling signals
            "im struggling with", "im stuck on", "i feel stuck",
            "i feel lost", "i dont know what to do", "i cant figure out",
            # Decision-seeking
            "how should i handle", "how do i deal with", "what should i do about",
            "what do you think i should", "i need direction", "i need clarity",
            # Deep conversation / talk-through requests
            "i want to talk about", "lets talk about", "can we discuss",
            "lets talk", "let's talk", "i want to discuss",
            # Learning / mentorship
            "teach me", "explain to me", "walk me through",
            # Existing guidance patterns
            "what should i do", "what can i do",
            "what do i want to move forward",
            "show my timeline", "show timeline", "my timeline",
            "what did i do", "what have i done",
            "help", "what now",
        ],
        Intent.REQUEST_GUIDANCE,
    ),
    # CONVERSATION — greetings and casual chat
    (
        [
            "good morning", "good afternoon", "good evening", "good night",
            "how are you", "how is your day", "how's your day",
            "how are things", "how's it going", "hows it going",
            "whats up", "what's up",
            "hey there", "hi there", "hello there",
            "thank you", "thanks a lot",
            "have a good day", "have a nice day",
            "nice to see you", "nice talking",
        ],
        Intent.CONVERSATION,
    ),
    (["hello", "hi", "hey", "morning", "evening", "yo", "sup", "thanks"], Intent.CONVERSATION),
]


def keyword_match(transcript: str) -> Intent | None:
    normalized = normalize_text(transcript)
    logger.debug("Keyword match — normalized: %r", normalized)
    if not normalized:
        return None

    word_count = len(normalized.split())

    # Conversational starters like "let's go" are too noisy in longer sentences.
    # Keep them as commands only when the full utterance is short and command-like.
    soft_start_phrases = {
        "lets go", "let's go", "lets start", "let's start",
        "im ready", "i'm ready", "ready to start", "prepare",
    }

    for patterns, intent in KEYWORD_PATTERNS:
        for pattern in patterns:
            if " " in pattern:
                # Multi-word patterns: substring match is generally safe, except
                # soft start phrases that should only trigger in short utterances.
                if pattern in normalized:
                    if (
                        intent == Intent.START_SESSION
                        and pattern in soft_start_phrases
                        and word_count > 6
                    ):
                        logger.debug(
                            "Keyword skip: %r not treated as START_SESSION in long utterance (%d words)",
                            pattern,
                            word_count,
                        )
                        continue
                    logger.debug("Keyword matched: %r → %s (multi-word)", pattern, intent.value)
                    return intent
            else:
                # Single-word patterns: require word boundaries AND short sentence length
                # (< 6 words) to prevent aggressive false positives during conversation.
                if word_count <= 5 and re.search(r'\b' + re.escape(pattern) + r'\b', normalized):
                    logger.debug("Keyword matched: %r → %s (word-boundary, short-text)", pattern, intent.value)
                    return intent
    logger.debug("No keyword match for: %r", normalized)
    return None
