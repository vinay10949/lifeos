"""Shared text utilities for cleaning LLM output and normalizing text."""

import re
import logging

logger = logging.getLogger(__name__)

# ── LLM Artifact Cleaning ──────────────────────────────────────────

# Match [INST: N], [/INST: N], [ INST: N], [/ INST: N], [INST], [/INST] — all LLaMA-2 variants
_RE_INST = re.compile(r'\[/?\s*INST\s*:\s*\d*\]|\[/?\s*INST\s*\]')
_RE_SYS = re.compile(r'<<\s*/?\s*SYS\s*>>')
_RE_S = re.compile(r'</?s>')

# Gemma template artifacts: <start_of_turn>user|model|system</start_of_turn>, <end_of_turn>, <eos>, <bos>
_RE_GEMMA_TURN = re.compile(r'<start_of_turn>\w*</start_of_turn>')
_RE_GEMMA_END = re.compile(r'<end_of_turn>')
_RE_GEMMA_EOS_BOS = re.compile(r'</?(?:eos|bos)>')

# Nemotron ESM template artifacts: <extra_id_0>, <extra_id_1>, <toolcall>, <tool>
_RE_EXTRA_ID = re.compile(r'<extra_id_\d+>')
_RE_TOOL_TAG = re.compile(r'</?tool(?:call)?>')
_RE_NEWLINES = re.compile(r'[\r\n]+')
_RE_WHITESPACE = re.compile(r'\s+')

# Unicode replacements for TTS
_UNICODE_MAP = {
    "\u2014": "-",   # em dash
    "\u201c": '"',   # left double quote
    "\u201d": '"',   # right double quote
    "\u2018": "'",   # left single quote
    "\u2019": "'",   # right single quote
    "\u2026": "...", # ellipsis
}


def clean_llm_artifacts(text: str, *, for_tts: bool = False) -> str:
    """Strip LLaMA-2 / Mistral / Gemma / Nemotron instruction format artifacts from text.

    Removes: [INST: N], [/INST], <<SYS>>, <</SYS>>, <s>, </s>,
             <start_of_turn>...</start_of_turn>, <end_of_turn>, <eos>, <bos>,
             <extra_id_N>, <tool>, <toolcall>

    Args:
        text: Raw LLM output text.
        for_tts: If True, also applies Unicode → ASCII replacements
                 and normalizes whitespace (used before TTS synthesis).

    Returns:
        Cleaned text.
    """
    text = _RE_INST.sub('', text)
    text = _RE_SYS.sub('', text)
    text = _RE_S.sub('', text)
    text = _RE_GEMMA_TURN.sub('', text)
    text = _RE_GEMMA_END.sub('', text)
    text = _RE_GEMMA_EOS_BOS.sub('', text)
    text = _RE_EXTRA_ID.sub('', text)
    text = _RE_TOOL_TAG.sub('', text)

    if for_tts:
        for old, new in _UNICODE_MAP.items():
            text = text.replace(old, new)

    return text


def clean_llm_output(text: str) -> str:
    """Clean LLM output for display to the user.

    Strips instruction artifacts, collapses newlines/whitespace,
    and removes escaped newlines.
    """
    text = clean_llm_artifacts(text)
    text = _RE_NEWLINES.sub(' ', text)
    text = text.replace('\\n', ' ')
    text = _RE_WHITESPACE.sub(' ', text).strip()
    return text


# ── Text Normalization ─────────────────────────────────────────────

_RE_NON_ALPHANUM = re.compile(r"[^\w\s']")


def normalize_text(text: str) -> str:
    """Normalize text for keyword matching and comparison.

    Lowercases, strips punctuation (except apostrophes), collapses whitespace.
    """
    text = text.lower().strip()
    text = _RE_NON_ALPHANUM.sub('', text)
    text = _RE_WHITESPACE.sub(' ', text)
    return text
