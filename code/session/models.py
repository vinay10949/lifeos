"""Session data models for the SSC application."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional
import uuid


class SessionStatus(str, Enum):
    ACTIVE = "active"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


class SessionState(str, Enum):
    """Mentorship session state machine states."""
    IDLE = "idle"
    PENDING = "pending"          # User requested start, awaiting confirmation
    ACTIVE = "session_active"    # Session confirmed and running
    COMPLETING = "completing"    # User requested end, generating summary


@dataclass
class SessionRecord:
    """Represents a persisted session row in SQLite."""
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: SessionStatus = SessionStatus.ACTIVE
    session_type: str = "focus"
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    abandoned_at: Optional[str] = None
    duration_ms: Optional[int] = None
    intent_transcript: Optional[str] = None
    completion_transcript: Optional[str] = None
    summary: Optional[str] = None


# ── State Transition Table ──────────────────────────────────────────
#
#   IDLE ──START_SESSION──► PENDING
#   PENDING ──confirm──► ACTIVE   (user confirms)
#   PENDING ──timeout/cancel──► IDLE
#   ACTIVE ──END_SESSION──► COMPLETING
#   COMPLETING ──summary_done──► IDLE
#
# During ACTIVE state, all inputs default to REQUEST_GUIDANCE intent
# unless a specific keyword match overrides them.
# ────────────────────────────────────────────────────────────────────

VALID_TRANSITIONS: dict[SessionState, set[SessionState]] = {
    SessionState.IDLE: {SessionState.PENDING},
    SessionState.PENDING: {SessionState.ACTIVE, SessionState.IDLE},
    SessionState.ACTIVE: {SessionState.COMPLETING},
    SessionState.COMPLETING: {SessionState.IDLE},
}


@dataclass
class SessionContext:
    """Holds the live session state and metadata for the current WS connection."""
    state: SessionState = SessionState.IDLE
    session_id: Optional[str] = None
    session_type: str = "guidance"  # Detected from user's opening message
    started_at: Optional[datetime] = None
    intent_transcript: Optional[str] = None
    completion_transcript: Optional[str] = None
    turn_number: int = 0
    interaction_log: list = field(default_factory=list)  # [{role, content, timestamp}]

    def transition(self, new_state: SessionState) -> bool:
        """Attempt a state transition. Returns True on success, False on invalid."""
        allowed = VALID_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            return False
        self.state = new_state
        return True

    @property
    def state_label(self) -> str:
        """Human-readable state for prompts and logging."""
        return self.state.value

    def start_session(self, transcript: str, session_id: Optional[str] = None) -> bool:
        """Move from IDLE → PENDING."""
        if not self.transition(SessionState.PENDING):
            return False
        self.intent_transcript = transcript
        self.session_id = session_id or str(uuid.uuid4())
        self.started_at = datetime.now(timezone.utc)
        self.turn_number = 0
        self.interaction_log = []
        return True

    def confirm_session(self) -> bool:
        """Move from PENDING → ACTIVE."""
        if not self.transition(SessionState.ACTIVE):
            return False
        return True

    def end_session(self, transcript: str) -> bool:
        """Move from ACTIVE → COMPLETING."""
        if not self.transition(SessionState.COMPLETING):
            return False
        self.completion_transcript = transcript
        return True

    def complete_session(self) -> bool:
        """Move from COMPLETING → IDLE."""
        if not self.transition(SessionState.IDLE):
            return False
        self.session_id = None
        self.session_type = "guidance"
        self.started_at = None
        self.intent_transcript = None
        self.completion_transcript = None
        self.turn_number = 0
        self.interaction_log = []
        return True

    def force_reset(self):
        """Force-reset to IDLE regardless of current state.

        Used when a WebSocket disconnects mid-session or when the pipeline
        needs to recover from an inconsistent state.  Unlike the normal
        transition table, this always succeeds.
        """
        self.state = SessionState.IDLE
        self.session_id = None
        self.session_type = "guidance"
        self.started_at = None
        self.intent_transcript = None
        self.completion_transcript = None
        self.turn_number = 0
        self.interaction_log = []

    def cancel_pending(self) -> bool:
        """Move from PENDING → IDLE (user cancelled)."""
        if not self.transition(SessionState.IDLE):
            return False
        self.session_id = None
        self.session_type = "guidance"
        self.started_at = None
        self.intent_transcript = None
        return True

    def record_interaction(self, role: str, content: str):
        """Append a user/assistant interaction to the log."""
        self.interaction_log.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        if role == "user":
            self.turn_number += 1

    def get_duration_ms(self) -> Optional[int]:
        """Calculate session duration in milliseconds."""
        if self.started_at is None:
            return None
        end = datetime.now(timezone.utc)
        delta = end - self.started_at
        return int(delta.total_seconds() * 1000)
