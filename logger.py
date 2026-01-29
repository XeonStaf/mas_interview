"""Structured JSON logger for InterviewCoach."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TurnLog:
    """Represents a single interview exchange."""

    turn_id: int
    agent_visible_message: str
    user_message: str
    internal_thoughts: Dict[str, Any]


@dataclass
class InterviewLogger:
    """Aggregate logger that persists the full interview trace."""

    team_name: str = "Team Alpha"
    log_path: Path = Path("interview_log_3.json")
    turns: List[TurnLog] = field(default_factory=list)
    final_feedback: Optional[Dict[str, Any]] = None
    candidate_profile: Dict[str, str] = field(default_factory=dict)

    def add_turn(
        self,
        *,
        turn_id: int,
        agent_visible_message: str,
        user_message: str,
        internal_thoughts: Dict[str, Any],
    ) -> None:
        self.turns.append(
            TurnLog(
                turn_id=turn_id,
                agent_visible_message=agent_visible_message,
                user_message=user_message,
                internal_thoughts=internal_thoughts,
            )
        )

    def set_final_feedback(self, feedback: Dict[str, Any]) -> None:
        self.final_feedback = feedback

    def to_dict(self) -> Dict[str, Any]:
        return {
            "team_name": self.team_name,
            "candidate_profile": self.candidate_profile,
            "turns": [asdict(turn) for turn in self.turns],
            "final_feedback": self.final_feedback,
        }

    def persist(self) -> Path:
        """Writes the interview log to disk."""
        data = self.to_dict()
        with self.log_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        return self.log_path

    def build_turn_summary(self) -> str:
        """Creates a compact textual summary of all turns."""
        if not self.turns:
            return "Нет завершённых раундов."
        fragments = []
        for turn in self.turns:
            agent_msg = turn.agent_visible_message.replace("\n", " ").strip()
            user_msg = turn.user_message.replace("\n", " ").strip()
            fragments.append(
                f"Раунд {turn.turn_id}: агент -> {agent_msg[:120]} | кандидат -> {user_msg[:120]}"
            )
        return "\n".join(fragments)
