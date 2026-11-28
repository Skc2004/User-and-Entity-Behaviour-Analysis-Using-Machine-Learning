"""
Sessionization Engine for Enterprise Activity Sequences.

Groups atomic log events into contiguous behavioral sessions bounded by:
1. Explicit authentication boundaries (Logon -> Logoff)
2. Inactivity idle thresholds (Delta tau > 30 minutes between consecutive actions)
3. Workstation switches (switching to a different PC_ID initiates a distinct session)

These action sequences form the input representations for Sub-Detector 3 (Pattern Anomaly Engine).
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, Iterator, List, Optional
import uuid

from src.ingestion.schemas import LogonActivity, LogSource, UnifiedEvent
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class UserSession:
    """
    A contiguous sequence of user activities on a specific workstation.
    
    Attributes:
        session_id: Unique identifier for this session.
        user_id: Target employee identifier.
        pc_id: Workstation where the session occurred.
        start_time: Timestamp of the first event in the session.
        end_time: Timestamp of the final event in the session.
        duration_seconds: Total elapsed time from start to end.
        action_tokens: Chronological list of discrete action strings (e.g., ['Logon', 'HttpRequest', ...]).
        events: The raw list of UnifiedEvents comprising this session.
        is_after_hours: True if any event in the session occurred after-hours or on weekends.
    """
    session_id: str
    user_id: str
    pc_id: str
    start_time: datetime
    end_time: datetime
    action_tokens: List[str] = field(default_factory=list)
    events: List[UnifiedEvent] = field(default_factory=list)
    is_after_hours: bool = False

    @property
    def duration_seconds(self) -> float:
        return max(0.0, (self.end_time - self.start_time).total_seconds())

    @property
    def event_count(self) -> int:
        return len(self.action_tokens)


class Sessionizer:
    """
    Stateful event stream chunker that produces discrete UserSessions.
    
    Attributes:
        idle_timeout: Maximum elapsed time between actions before a session times out.
    """

    def __init__(self, idle_timeout_minutes: int = 30):
        self.idle_timeout = timedelta(minutes=idle_timeout_minutes)
        # Active sessions keyed by user_id
        self._active_sessions: Dict[str, UserSession] = {}

    def _create_new_session(self, event: UnifiedEvent) -> UserSession:
        """Initializes a new UserSession from an incoming event."""
        return UserSession(
            session_id=str(uuid.uuid4())[:8],
            user_id=event.user_id,
            pc_id=event.pc_id,
            start_time=event.timestamp,
            end_time=event.timestamp,
            action_tokens=[self._extract_action_token(event)],
            events=[event],
            is_after_hours=event.is_after_hours()
        )

    @staticmethod
    def _extract_action_token(event: UnifiedEvent) -> str:
        """
        Normalizes atomic event into a compact, standardized vocabulary token 
        suitable for sequence models (LSTM / Transformer).
        """
        if event.source == LogSource.LOGON:
            return event.activity_type  # 'Logon' or 'Logoff'
        elif event.source == LogSource.DEVICE:
            return f"USB_{event.activity_type}"  # 'USB_Connect' or 'USB_Disconnect'
        elif event.source == LogSource.FILE:
            return "File_Access"
        elif event.source == LogSource.EMAIL:
            is_ext = event.metadata.get("is_external", False)
            return "Email_External" if is_ext else "Email_Internal"
        elif event.source == LogSource.HTTP:
            return "HTTP_Request"
        return "Unknown_Action"

    def process_event(self, event: UnifiedEvent) -> Optional[UserSession]:
        """
        Ingests a single event in chronological order.
        If this event triggers the completion of an existing session, returns the completed session;
        otherwise buffers into active state and returns None.
        """
        user_id = event.user_id
        active = self._active_sessions.get(user_id)

        # Case 1: No active session for this user -> start new one
        if active is None:
            self._active_sessions[user_id] = self._create_new_session(event)
            return None

        # Case 2: Check for session boundary triggers:
        # a) Workstation switch
        switched_pc = (event.pc_id != active.pc_id)
        # b) Inactivity idle timeout
        timed_out = (event.timestamp - active.end_time > self.idle_timeout)
        # c) Explicit Logon while another session is still open (abrupt re-login)
        is_new_logon = (event.source == LogSource.LOGON and event.activity_type == LogonActivity.LOGON.value)

        if switched_pc or timed_out or is_new_logon:
            # Terminate and yield the previous session
            completed_session = active
            # Begin the new session with the current event
            self._active_sessions[user_id] = self._create_new_session(event)
            return completed_session

        # Case 3: Event belongs to current active session
        active.end_time = event.timestamp
        active.action_tokens.append(self._extract_action_token(event))
        active.events.append(event)
        if event.is_after_hours():
            active.is_after_hours = True

        # Case 4: Explicit Logoff cleanly terminates the active session
        if event.source == LogSource.LOGON and event.activity_type == LogonActivity.LOGOFF.value:
            completed_session = active
            del self._active_sessions[user_id]
            return completed_session

        return None

    def flush_remaining_sessions(self) -> List[UserSession]:
        """Flushes and returns all open sessions remaining at the end of stream processing."""
        remaining = list(self._active_sessions.values())
        self._active_sessions.clear()
        return remaining

    def sessionize_stream(self, events: Iterator[UnifiedEvent]) -> Iterator[UserSession]:
        """Generator that yields completed UserSessions from a chronological stream of events."""
        for event in events:
            completed = self.process_event(event)
            if completed is not None:
                yield completed

        # Flush any trailing open sessions
        for trailing in self.flush_remaining_sessions():
            yield trailing
