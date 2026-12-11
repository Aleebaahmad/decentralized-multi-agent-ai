"""Structured message and communication-decision logger with JSONL export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from communication.message import Message


class MessageLogger:
    """Collects attempted, delivered, and suppressed communication events for analysis and datasets."""

    def __init__(self) -> None:
        self.messages: list[Message] = []
        self._messages_by_id: dict[str, Message] = {}
        self.decision_logs: list[dict[str, Any]] = []

    def log_message(self, message: Message) -> None:
        """Record an attempted/delivered message."""
        self.messages.append(message)
        self._messages_by_id[message.message_id] = message

    def mark_messages_influenced(self, message_ids: list[str]) -> None:
        """Mark delivered messages that measurably changed a receiver agent's subsequent decision."""
        for mid in message_ids:
            msg = self._messages_by_id.get(mid)
            if msg is not None:
                msg.influenced_decision = True

    def log_decision(
        self,
        episode_id: str,
        timestep: int,
        agent_id: str,
        strategy: str,
        should_communicate: bool,
        reason: str,
        num_messages_sent: int,
        uncertainty_score: float,
    ) -> None:
        """Record both transmit and remain-silent communication decisions."""
        self.decision_logs.append(
            {
                "episode_id": episode_id,
                "timestep": int(timestep),
                "agent_id": agent_id,
                "strategy": strategy,
                "should_communicate": bool(should_communicate),
                "reason": reason,
                "num_messages_sent": int(num_messages_sent),
                "uncertainty_score": round(float(uncertainty_score), 6),
            }
        )

    def to_event_records(self) -> list[dict[str, Any]]:
        """Return all message events formatted for JSONL/Parquet export."""
        return [msg.to_record() for msg in self.messages]

    def export_jsonl(self, output_path: str | Path) -> Path:
        """Write all logged message events to a JSONL file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for msg in self.messages:
                handle.write(json.dumps(msg.to_record()) + "\n")
        return path

    def clear(self) -> None:
        """Reset logger buffers."""
        self.messages.clear()
        self._messages_by_id.clear()
        self.decision_logs.clear()
