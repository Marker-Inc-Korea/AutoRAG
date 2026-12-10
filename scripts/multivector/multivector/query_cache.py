import math
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field


@dataclass
class _QuerySession:
    query: str
    accessed_at: float
    embeddings: OrderedDict[Hashable, object] = field(default_factory=OrderedDict)


class QueryEmbeddingCache:
    def __init__(
        self,
        max_sessions: int = 32,
        ttl_seconds: float = 300,
        max_entries_per_session: int = 16,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_sessions = self._positive_integer(max_sessions, "max_sessions")
        self.max_entries_per_session = self._positive_integer(
            max_entries_per_session, "max_entries_per_session"
        )
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(ttl_seconds)
            or ttl_seconds <= 0
        ):
            raise ValueError("query_cache.ttl_seconds must be positive and finite")
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock
        self._sessions: OrderedDict[str, _QuerySession] = OrderedDict()

    @staticmethod
    def _positive_integer(value: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"query_cache.{name} must be a positive integer")
        return value

    @staticmethod
    def validate_session(session_id: str) -> None:
        if (
            not isinstance(session_id, str)
            or not session_id.strip()
            or len(session_id) > 128
        ):
            raise ValueError(
                "query_session must be a nonempty string of at most 128 characters"
            )

    def _expire(self, now: float) -> None:
        expired = [
            name
            for name, session in self._sessions.items()
            if now - session.accessed_at >= self.ttl_seconds
        ]
        for name in expired:
            del self._sessions[name]

    def __len__(self) -> int:
        self._expire(self._clock())
        return len(self._sessions)

    def get(self, session_id: str, query: str, encoder_key: Hashable) -> object | None:
        self.validate_session(session_id)
        now = self._clock()
        self._expire(now)
        session = self._sessions.get(session_id)
        if session is None or session.query != query:
            return None
        value = session.embeddings.get(encoder_key)
        if value is None:
            return None
        session.accessed_at = now
        session.embeddings.move_to_end(encoder_key)
        self._sessions.move_to_end(session_id)
        return value

    def put(
        self, session_id: str, query: str, encoder_key: Hashable, value: object
    ) -> None:
        self.validate_session(session_id)
        now = self._clock()
        self._expire(now)
        session = self._sessions.get(session_id)
        if session is None or session.query != query:
            session = _QuerySession(query, now)
            self._sessions[session_id] = session
        session.embeddings[encoder_key] = value
        session.embeddings.move_to_end(encoder_key)
        session.accessed_at = now
        self._sessions.move_to_end(session_id)
        while len(session.embeddings) > self.max_entries_per_session:
            session.embeddings.popitem(last=False)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def clear(self) -> None:
        self._sessions.clear()
