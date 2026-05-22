from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass

from .providers.base import ChatMessage


@dataclass
class MemorySnapshot:
    facts: list[str]
    turns: list[ChatMessage]


class ShortTermMemory:
    def __init__(self, max_turns: int) -> None:
        self.max_turns = max_turns
        self._turns: dict[str, deque[ChatMessage]] = defaultdict(lambda: deque(maxlen=max_turns * 2))
        self._facts: dict[str, list[str]] = defaultdict(list)

    def snapshot(self, session_id: str) -> MemorySnapshot:
        return MemorySnapshot(
            facts=list(self._facts[session_id])[-8:],
            turns=list(self._turns[session_id])[-self.max_turns * 2 :],
        )

    def add_user_message(self, session_id: str, content: str) -> None:
        self._turns[session_id].append({"role": "user", "content": content})
        self._extract_facts(session_id, content)

    def add_assistant_message(self, session_id: str, content: str) -> None:
        self._turns[session_id].append({"role": "assistant", "content": content})

    def clear(self, session_id: str) -> None:
        self._turns.pop(session_id, None)
        self._facts.pop(session_id, None)

    def _extract_facts(self, session_id: str, content: str) -> None:
        patterns = [
            r"\bmy name is ([A-Za-z][A-Za-z\s-]{0,40})",
            r"\bremember that ([^.!\n]{3,120})",
            r"\bi prefer ([^.!\n]{3,120})",
        ]
        for pattern in patterns:
            match = re.search(pattern, content, re.I)
            if match:
                fact = match.group(1).strip()
                normalized = fact.lower()
                existing = {item.lower() for item in self._facts[session_id]}
                if normalized not in existing:
                    self._facts[session_id].append(fact)

