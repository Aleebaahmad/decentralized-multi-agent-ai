"""Message schema and cost definitions for decentralized multi-agent communication."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any


class MessageType(str, Enum):
    """Supported inter-agent message types."""

    SHARE = "SHARE"
    REQUEST = "REQUEST"
    ALERT = "ALERT"


def compute_payload_bytes(payload: dict[str, Any]) -> int:
    """Return deterministic UTF-8 byte length of serialized JSON payload."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return len(serialized.encode("utf-8"))


@dataclass
class Message:
    """Structured message exchanged between autonomous agents."""

    message_id: str
    episode_id: str
    timestep: int
    sender_id: str
    receiver_id: str
    message_type: MessageType
    payload: dict[str, Any]
    communication_trigger: str
    uncertainty_at_transmission: float
    payload_bytes: int
    message_cost: float
    delivered: bool
    influenced_decision: bool = False

    def to_record(self) -> dict[str, Any]:
        """Serialize message event into the dataset communication_events schema."""
        return {
            "message_id": self.message_id,
            "episode_id": self.episode_id,
            "timestep": int(self.timestep),
            "sender_agent": self.sender_id,
            "receiver_agent": self.receiver_id,
            "message_type": self.message_type.value,
            "message_content": self.payload,
            "communication_trigger": self.communication_trigger,
            "uncertainty_at_transmission": round(float(self.uncertainty_at_transmission), 6),
            "payload_bytes": int(self.payload_bytes),
            "message_cost": round(float(self.message_cost), 6),
            "delivered": bool(self.delivered),
            "influenced_decision": bool(self.influenced_decision),
        }
