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
    """Aggregate logger that persists both full and simplified traces."""

    team_name: str = "Team Alpha"
    scenario_id: str = "1"
    turns: List[TurnLog] = field(default_factory=list)
    final_feedback: Optional[Dict[str, Any]] = None
    off_topic_questions: List[Dict[str, Any]] = field(default_factory=list)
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

    def to_full_dict(self) -> Dict[str, Any]:
        return {
            "team_name": self.team_name,
            "candidate_profile": self.candidate_profile,
            "turns": [asdict(turn) for turn in self.turns],
            "off_topic_questions": self.off_topic_questions,
            "final_feedback": self.final_feedback,
        }

    def to_simple_dict(self) -> Dict[str, Any]:
        summary_turns = []
        for turn in self.turns:
            internal_summary = self._format_internal_thoughts(turn.internal_thoughts)
            summary_turns.append(
                {
                    "turn_id": turn.turn_id,
                    "agent_visible_message": turn.agent_visible_message,
                    "user_message": turn.user_message,
                    "internal_thoughts": internal_summary,
                }
            )
        return {
            "participant_name": self.candidate_profile.get("name", "Unknown"),
            "turns": summary_turns,
            "final_feedback": self._format_final_feedback(),
        }

    def persist(self) -> None:
        """Writes both logs to disk."""
        full_path = Path(f"interview_log_full_{self.scenario_id}.json")
        simple_path = Path(f"interview_log_{self.scenario_id}.json")
        full_data = self.to_full_dict()
        with full_path.open("w", encoding="utf-8") as file:
            json.dump(full_data, file, ensure_ascii=False, indent=2)

        simple_data = self.to_simple_dict()
        with simple_path.open("w", encoding="utf-8") as file:
            json.dump(simple_data, file, ensure_ascii=False, indent=2)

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

    def log_off_topic(self, item: Dict[str, Any]) -> None:
        self.off_topic_questions.append(item)

    def _format_internal_thoughts(self, thoughts: Dict[str, Any]) -> str:
        parts = []
        for key, value in thoughts.items():
            if isinstance(value, dict):
                snippet = "; ".join(
                    f"{k}: {v}" for k, v in value.items() if k not in {"confidence"}
                )
                parts.append(f"[{key}]: {snippet}")
            else:
                parts.append(f"[{key}]: {value}")
        return "\n".join(parts)

    def _format_final_feedback(self) -> str:
        if not self.final_feedback:
            return ""
        decision = self.final_feedback.get("decision", {})
        hard = self.final_feedback.get("technical_review", {})
        soft = self.final_feedback.get("soft_skills", {})
        roadmap = self.final_feedback.get("roadmap", {})
        hr_questions = self.final_feedback.get("questions_for_hr", [])
        suggested = self.final_feedback.get("suggested_roadmap", [])
        documentation = self.final_feedback.get("documentation_references")
        recommended_resources = self.final_feedback.get("recommended_resources", [])
        lines = []
        if decision:
            lines.append(
                f"Grade: {decision.get('grade')} | Recommendation: {decision.get('hiring_recommendation')} "
                f"| Confidence: {decision.get('confidence_score')}"
            )
        confirmed = hard.get("confirmed_skills") or []
        gaps = hard.get("knowledge_gaps") or []
        if confirmed:
            lines.append("Confirmed: " + ", ".join(confirmed))
        if gaps:
            lines.append(
                "Gaps: "
                + ", ".join(
                    f"{gap.get('topic')}: {gap.get('details')}" for gap in gaps
                )
            )
        if soft:
            lines.append(f"Soft skills: {soft.get('overall_soft_skills', '')}")
        if roadmap:
            steps = roadmap.get("next_steps") or []
            if steps:
                lines.append(
                    "Next steps: " + ", ".join(step.get("topic") for step in steps)
                )
        if suggested:
            lines.append(
                "Suggested roadmap: "
                + ", ".join(
                    step.get("topic", "topic") if isinstance(step, dict) else str(step)
                    for step in suggested
                )
            )
        if documentation:
            lines.append(f"Документация: {documentation}")
        if recommended_resources:
            lines.append(
                "Рекомендуемые материалы: "
                + ", ".join(recommended_resources)
            )
        if hr_questions:
            lines.append(
                "Вопросы для HR и команды: "
                + "; ".join(item.get("question", "") for item in hr_questions)
            )
        return "\n".join(line for line in lines if line)
