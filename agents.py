"""Agent definitions and orchestration for InterviewCoach."""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import load_llm_settings
from langfuse_service import LangfuseService
from llm_service import LLMService
from prompt_templates import (
    EVALUATOR_TEMPLATE,
    FACT_CHECKER_TEMPLATE,
    INTERVIEWER_TEMPLATE,
    OBSERVER_TEMPLATE,
    QUESTION_GENERATOR_TEMPLATE,
)


def _format_history(history: List[Dict[str, Any]], candidate_profile: str = "") -> str:
    lines = []
    if candidate_profile:
        lines.append(f"Кандидат: {candidate_profile}")
    if not history:
        lines.append("Диалог ещё не начался.")
        return "\n".join(lines)
    for idx, entry in enumerate(history, start=1):
        question = entry.get("question", "—")
        answer = entry.get("answer", "—")
        focus = entry.get("focus_area")
        focus_part = f"[Тема: {focus}] " if focus else ""
        lines.append(f"{idx}. {focus_part}Q: {question} | A: {answer}")
    return "\n".join(lines)


def _extract_json(text: str) -> Dict[str, Any]:
    """Attempts to parse the first JSON block inside a text blob."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    raise ValueError("LLM did not return JSON.")


@dataclass
class StructuredAgent:
    name: str
    template: Any
    llm_service: LLMService
    candidate_profile: str = ""

    def run(self, **kwargs: Any) -> Dict[str, Any]:
        if "candidate_profile" not in kwargs:
            kwargs["candidate_profile"] = self.candidate_profile or "Неизвестно"
        user_prompt = self.template.format(**kwargs)
        response = asyncio.run(
            self.llm_service.complete(
                generation_name=self.name,
                system_prompt=self._build_system_prompt(),
                user_prompt=user_prompt,
                metadata={"agent": self.name},
            )
        )
        return _extract_json(response)

    def _build_system_prompt(self) -> str:
        return (
            f"Ты агент {self.name} команды InterviewCoach. "
            "Всегда возвращай валидный JSON без комментариев."
        )


class QuestionGeneratorAgent(StructuredAgent):
    def generate(
        self,
        history: List[Dict[str, Any]],
        analysis_hint: Optional[str],
        candidate_profile: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        history_insights = _format_history(history, self.candidate_profile)
        forced_topic = self._detect_topic_loop(history)
        if analysis_hint:
            hint = analysis_hint
        elif not history and candidate_profile:
            hint = (
                f"Стартовый вопрос для позиции {candidate_profile.get('position', 'N/A')} "
                f"грейда {candidate_profile.get('grade', 'N/A')}."
            )
        else:
            hint = "Проверить фундаментальные знания Python."

        if forced_topic:
            hint = (
                f"Смена темы: последние вопросы были про {forced_topic}. "
                "Сформируй вопрос в другой области."
            )
        return self.run(history_insights=history_insights, analysis_hint=hint)

    def _detect_topic_loop(self, history: List[Dict[str, Any]]) -> Optional[str]:
        topics = [turn.get("focus_area") for turn in history if turn.get("focus_area")]
        if len(topics) < 3:
            return None
        if topics[-1] == topics[-2] == topics[-3]:
            return topics[-1]
        return None


class ObserverAgent(StructuredAgent):
    def review(
        self,
        question: str,
        answer: str,
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        history_insights = _format_history(history, self.candidate_profile)
        return self.run(question=question, answer=answer, history_insights=history_insights)


class FactCheckerAgent(StructuredAgent):
    def review(
        self, question: str, answer: str, history: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        history_insights = _format_history(history, self.candidate_profile)
        return self.run(question=question, answer=answer, history_insights=history_insights)


class InterviewerAgent(StructuredAgent):
    def present_question(
        self,
        question_bundle: Dict[str, Any],
        history: List[Dict[str, Any]],
        guidance: Optional[str],
    ) -> Dict[str, Any]:
        history_insights = _format_history(history, self.candidate_profile)
        question_text = question_bundle.get("question", "Опишите ключевой проект из резюме.")
        guidance_text = guidance or "Следуй стандартному темпу интервью."
        return self.run(
            question=question_text,
            history_insights=history_insights,
            guidance=guidance_text,
        )


class EvaluatorAgent(StructuredAgent):
    def create_report(
        self, history: List[Dict[str, Any]], turn_summary: str
    ) -> Dict[str, Any]:
        history_insights = _format_history(history, self.candidate_profile)
        return self.run(history_insights=history_insights, turn_summary=turn_summary)


def _default_interviewer_model() -> str:
    return os.getenv("INTERVIEWER_MODEL", os.getenv("LITELLM_INTERVIEWER_MODEL", "gpt-4o-mini"))


def _default_analyst_model() -> str:
    return os.getenv("ANALYST_MODEL", os.getenv("LITELLM_ANALYST_MODEL", "gpt-4o-mini"))


@dataclass
class AgentRegistry:
    candidate_profile: str = ""
    interviewer_model: str = field(default_factory=_default_interviewer_model)
    analyst_model: str = field(default_factory=_default_analyst_model)

    def __post_init__(self) -> None:
        langfuse = LangfuseService()
        analyst_llm = LLMService(load_llm_settings(self.analyst_model), langfuse)
        interviewer_llm = (
            analyst_llm
            if self.interviewer_model == self.analyst_model
            else LLMService(load_llm_settings(self.interviewer_model), langfuse)
        )
        self.question_generator = QuestionGeneratorAgent(
            name="QuestionGenerator",
            template=QUESTION_GENERATOR_TEMPLATE,
            llm_service=analyst_llm,
            candidate_profile=self.candidate_profile,
        )
        self.observer = ObserverAgent(
            name="Observer",
            template=OBSERVER_TEMPLATE,
            llm_service=analyst_llm,
            candidate_profile=self.candidate_profile,
        )
        self.fact_checker = FactCheckerAgent(
            name="FactChecker",
            template=FACT_CHECKER_TEMPLATE,
            llm_service=analyst_llm,
            candidate_profile=self.candidate_profile,
        )
        self.interviewer = InterviewerAgent(
            name="Interviewer",
            template=INTERVIEWER_TEMPLATE,
            llm_service=interviewer_llm,
            candidate_profile=self.candidate_profile,
        )
        self.evaluator = EvaluatorAgent(
            name="Evaluator",
            template=EVALUATOR_TEMPLATE,
            llm_service=analyst_llm,
            candidate_profile=self.candidate_profile,
        )

    def generate_question(
        self,
        history: List[Dict[str, Any]],
        analysis_hint: Optional[str],
        profile_dict: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return self.question_generator.generate(history, analysis_hint, profile_dict)

    def analyze_answer(
        self, question: str, answer: str, history: List[Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        observer = self.observer.review(question, answer, history)
        fact_checker = self.fact_checker.review(question, answer, history)
        return {"observer": observer, "fact_checker": fact_checker}

    def next_interviewer_message(
        self,
        question_bundle: Dict[str, Any],
        history: List[Dict[str, Any]],
        internal_guidance: Optional[str],
    ) -> Dict[str, Any]:
        return self.interviewer.present_question(
            question_bundle, history, internal_guidance
        )

    def final_evaluation(
        self, history: List[Dict[str, Any]], turn_summary: str
    ) -> Dict[str, Any]:
        return self.evaluator.create_report(history, turn_summary)
