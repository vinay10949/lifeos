import re
import logging
import uuid
from typing import Optional

from llm.prompts import SCREEN_LAYER_PROMPT
from core.config import SCREEN_LAYER_MAX_TOKENS

logger = logging.getLogger(__name__)


def parse_screen_layer_response(raw_text: str) -> Optional[dict]:
    meaning = re.search(r'Meaning:\s*(.+)', raw_text)
    action = re.search(r'Action:\s*(.+)', raw_text)
    progress = re.search(r'Progress:\s*(.+)', raw_text)
    show = re.search(r'Show:\s*(.+)', raw_text)

    if not (meaning and action and progress):
        return None

    # Respect the LLM's Show decision
    # If the LLM says "no" or the field is missing, don't show the context map
    should_show = False
    if show:
        show_val = show.group(1).strip().lower()
        should_show = show_val in ("yes", "true", "1")
    # If Show field is missing entirely, don't show (safe default)

    return {
        "show": should_show,
        "meaning": meaning.group(1).strip()[:60],
        "action": action.group(1).strip()[:60],
        "progress": progress.group(1).strip()[:60],
    }


def generate_screen_layer(user_text: str, ai_text: str, llm_instance) -> Optional[dict]:
    prompt = SCREEN_LAYER_PROMPT.format(
        user_text=(user_text or "")[:200],
        ai_text=(ai_text or "")[:200],
    )

    request_id = f"screen-layer-{uuid.uuid4()}"
    tokens = []
    for token in llm_instance.generate(
        text=prompt,
        history=None,
        use_system_prompt=False,
        request_id=request_id,
        num_predict=SCREEN_LAYER_MAX_TOKENS,
        max_tokens=SCREEN_LAYER_MAX_TOKENS,
        temperature=0.3,
    ):
        tokens.append(token)

    raw = "".join(tokens)
    logger.info("Screen layer raw response: %s", raw)
    return parse_screen_layer_response(raw)


def extract_with_fallback(user_text: str, ai_text: str, llm_instance) -> dict:
    # Default: DON'T show context map
    fallback = {
        "show": False,
        "meaning": "",
        "action": "",
        "progress": "",
    }

    try:
        result = generate_screen_layer(user_text, ai_text, llm_instance)
        if result:
            return result
        logger.debug("Screen layer LLM response could not be parsed, using fallback")
        return fallback
    except Exception as e:
        logger.debug("Screen layer LLM extraction failed: %s", e)
        return fallback


def should_trigger_context_map(user_text: str, ai_text: str) -> bool:
    """Lightweight heuristic to decide if context map generation is worth an LLM call.

    Only triggers when the exchange has substance — confusion, intent,
    direction-giving, or a meaningful pause point.
    """
    if not user_text or not user_text.strip():
        return False
    if not ai_text or not ai_text.strip():
        return False

    user_lower = user_text.lower().strip()

    # Skip very short non-substantive inputs (single words that are just fillers)
    trivial_patterns = [
        r'^hmm?\.?$', r'^okay?\.?$', r'^yeah\.?$', r'^right\.?$',
        r'^sure\.?$', r'^huh\.?$', r'^uh?huh\.?$', r'^mm+\.?$',
        r'^no$',
    ]
    for pattern in trivial_patterns:
        if re.match(pattern, user_lower):
            return False

    # Trigger on expressions of confusion
    confusion_patterns = [
        r"i('?m| am) (confused|lost|not sure|uncertain)",
        r"(don'?t|do not) (know|understand|get it)",
        r"what (do|does) (you|that) mean",
        r"i('?m| am) stuck",
        r"(how|why) (do|should|can) i",
        r"i('?m| am) struggling",
        r"it'?s (complicated|messy|unclear|confusing)",
    ]

    # Trigger on expressions of intent or direction
    intent_patterns = [
        r"i (want|need|think|feel|believe|guess|realize|decided|wonder)",
        r"i('?m| am) (trying|planning|considering|thinking about|working on|dealing with)",
        r"my (goal|plan|problem|issue|challenge|situation)",
        r"(help|guide|advise|suggest) me",
        r"let'?s (talk|think|figure|work) (about|through|on|out)",
        r"the (thing|issue|problem|question) is",
    ]

    # Trigger on questions
    question_patterns = [
        r"\?$",
        r"^(what|how|why|when|where|which|who|can|could|would|should|is|are|do|does)\b",
    ]

    for pattern_list in [confusion_patterns, intent_patterns, question_patterns]:
        for pattern in pattern_list:
            if re.search(pattern, user_lower):
                return True

    # If user said something substantial (5+ words), likely worth generating
    words = user_lower.split()
    if len(words) >= 5:
        return True

    return False
