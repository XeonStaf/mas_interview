"""Agent definitions and orchestration for InterviewCoach."""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import load_llm_settings
from context7_client import Context7Client
from langfuse_service import LangfuseService
from llm_service import LLMService
from prompt_templates import (
    DECISION_TEMPLATE,
    EVALUATOR_TEMPLATE,
    FACT_CHECKER_TEMPLATE,
    HARD_SKILLS_TEMPLATE,
    INTERVIEWER_TEMPLATE,
    OBSERVER_TEMPLATE,
    OFF_TOPIC_TEMPLATE,
    QUESTION_GENERATOR_TEMPLATE,
    RESPONSE_CLASSIFIER_TEMPLATE,
    ROADMAP_TEMPLATE,
    SOFT_SKILLS_TEMPLATE,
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
        classification = entry.get("classification", {})
        status = ""
        if isinstance(classification, dict):
            label = classification.get("classification")
            if label:
                status = f"(classification: {label}) "
        lines.append(f"{idx}. {focus_part}{status}Q: {question} | A: {answer}")
    return "\n".join(lines)


def _history_to_json(history: List[Dict[str, Any]]) -> str:
    structured = []
    for entry in history:
        structured.append(
            {
                "question": entry.get("question"),
                "answer": entry.get("answer"),
                "focus_area": entry.get("focus_area"),
                "observer": entry.get("observer"),
                "fact_checker": entry.get("fact_checker"),
                "classification": entry.get("classification"),
            }
        )
    return json.dumps(structured, ensure_ascii=False)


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
    llm_retry: int = field(default_factory=3)
    llm_retry: int = 0

    def run(self, **kwargs: Any) -> Dict[str, Any]:
        if "candidate_profile" not in kwargs:
            kwargs["candidate_profile"] = self.candidate_profile or "Неизвестно"
        user_prompt = self.template.format(**kwargs)
        attempts = self.llm_retry
        for attempt in range(attempts + 1):
            response = asyncio.run(
                self.llm_service.complete(
                    generation_name=self.name,
                    system_prompt=self._build_system_prompt(),
                    user_prompt=user_prompt,
                    metadata={"agent": self.name},
                )
            )
            try:
                return _extract_json(response)
            except ValueError:
                if attempt == attempts:
                    raise
        raise ValueError("LLM did not return JSON after retries.")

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
            conversation_style=self._conversation_style(history),
        )

    def _conversation_style(self, history: List[Dict[str, Any]]) -> str:
        if not history:
            return "Начало интервью: поддержи кандидата и задай первый вопрос."
        last_turn = history[-1]
        answer = last_turn.get("answer", "")
        sentiment = "Ответ был коротким; мотивируй раскрыться."
        if len(answer.split()) > 60:
            sentiment = "Ответ был подробным; похвали и задай углубляющий вопрос."
        return sentiment


class EvaluatorAgent(StructuredAgent):
    def create_report(
        self, history: List[Dict[str, Any]], turn_summary: str
    ) -> Dict[str, Any]:
        history_insights = _format_history(history, self.candidate_profile)
        return self.run(history_insights=history_insights, turn_summary=turn_summary)


class SoftSkillsAgent(StructuredAgent):
    def review(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        history_insights = _format_history(history, self.candidate_profile)
        return self.run(history_insights=history_insights)


class DecisionAgent(StructuredAgent):
    def verdict(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        history_json = _history_to_json(history)
        return self.run(history_json=history_json, candidate_profile=self.candidate_profile)


class HardSkillsAgent(StructuredAgent):
    def analyze(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        history_json = _history_to_json(history)
        return self.run(history_json=history_json, candidate_profile=self.candidate_profile)


class RoadmapAgent(StructuredAgent):
    def __init__(self, *args: Any, context7_client: Optional[Context7Client] = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.context7_client = context7_client

    def advise(
        self,
        history: List[Dict[str, Any]],
        gap_topics: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        history_json = _history_to_json(history)
        resources = self._collect_resources(gap_topics or [])
        result = self.run(
            history_json=history_json,
            candidate_profile=self.candidate_profile,
            context_resources=resources,
        )
        result["documentation_references"] = resources
        return result

    def _collect_resources(self, topics: List[str]) -> str:
        if not topics or not self.context7_client:
            return "Нет дополнительных ссылок"
        entries: List[str] = []
        for topic in topics:
            results = self.context7_client.search(topic, limit=2)
            if not results:
                continue
            for res in results:
                title = res.get("title", "Resource")
                url = res.get("url", "")
                summary = res.get("summary") or res.get("description", "")
                snippet = f"- {topic}: {title} {url} — {summary}"
                entries.append(snippet.strip())
        return "\n".join(entries) if entries else "Нет найденных ссылок"


class OffTopicAgent(StructuredAgent):
    def respond(
        self,
        question: str,
        question_type: str,
        job_description: Dict[str, Any],
        current_question: str,
    ) -> Dict[str, Any]:
        job_desc_text = json.dumps(job_description, ensure_ascii=False)
        return self.run(
            question=question,
            question_type=question_type,
            job_description=job_desc_text,
            current_question=current_question,
        )


class ResponseClassifierAgent(StructuredAgent):
    def evaluate(
        self,
        question: str,
        user_message: str,
        job_description: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        job_desc_text = json.dumps(job_description, ensure_ascii=False)
        history_insights = _format_history(history, self.candidate_profile)
        return self.run(
            question=question,
            user_message=user_message,
            job_description=job_desc_text,
            history_insights=history_insights,
        )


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
        self.context7_client = Context7Client()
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
        self.soft_skills = SoftSkillsAgent(
            name="SoftSkillsEvaluator",
            template=SOFT_SKILLS_TEMPLATE,
            llm_service=analyst_llm,
            candidate_profile=self.candidate_profile,
        )
        self.decision = DecisionAgent(
            name="DecisionEvaluator",
            template=DECISION_TEMPLATE,
            llm_service=analyst_llm,
            candidate_profile=self.candidate_profile,
        )
        self.hard_skills = HardSkillsAgent(
            name="HardSkillsEvaluator",
            template=HARD_SKILLS_TEMPLATE,
            llm_service=analyst_llm,
            candidate_profile=self.candidate_profile,
        )
        self.roadmap = RoadmapAgent(
            name="LearningAdvisor",
            template=ROADMAP_TEMPLATE,
            llm_service=analyst_llm,
            candidate_profile=self.candidate_profile,
            context7_client=self.context7_client,
        )
        self.off_topic = OffTopicAgent(
            name="OffTopicHandler",
            template=OFF_TOPIC_TEMPLATE,
            llm_service=interviewer_llm,
            candidate_profile=self.candidate_profile,
        )
        self.classifier = ResponseClassifierAgent(
            name="ResponseClassifier",
            template=RESPONSE_CLASSIFIER_TEMPLATE,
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

    def soft_skills_report(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self.soft_skills.review(history)

    def decision_report(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self.decision.verdict(history)

    def hard_skills_report(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self.hard_skills.analyze(history)

    def roadmap_report(
        self, history: List[Dict[str, Any]], gap_topics: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        return self.roadmap.advise(history, gap_topics)

    def handle_off_topic(
        self,
        question: str,
        question_type: str,
        job_description: Dict[str, Any],
        current_question: str,
    ) -> Dict[str, Any]:
        return self.off_topic.respond(
            question=question,
            question_type=question_type,
            job_description=job_description,
            current_question=current_question,
        )

    def classify_input(
        self,
        question: str,
        user_message: str,
        job_description: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return self.classifier.evaluate(
            question, user_message, job_description, history
        )
