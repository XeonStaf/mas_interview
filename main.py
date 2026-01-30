"""CLI entry point for the InterviewCoach multi-agent system."""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agents import AgentRegistry
from logger import InterviewLogger

STOP_WORDS = {"stop", "стоп", "exit", "quit"}
JOB_DESCRIPTION_PATH = Path("job_description.json")


def run_cli() -> None:
    scenario_id = input("Введите номер тестового сценария (1-5): ").strip() or "1"
    profile, profile_summary = collect_candidate_profile()
    job_description = load_job_description()
    registry = AgentRegistry(candidate_profile=profile_summary)
    logger = InterviewLogger(
        team_name="Team Alpha",
        candidate_profile=profile,
        scenario_id=scenario_id,
    )
    history: List[Dict[str, Any]] = []

    print("\nВведите 'стоп' в любой момент, чтобы завершить интервью.\n")

    question_bundle = registry.generate_question(
        history,
        analysis_hint=(
            f"Позиция: {profile['position']}, грейд: {profile['grade']}, "
            f"опыт: {profile['experience']}. Начальный вопрос для разогрева."
        ),
        profile_dict=profile,
    )
    interviewer_message = registry.next_interviewer_message(
        question_bundle,
        history,
        f"Обращайся по имени {profile['name']} и учитывай позицию {profile['position']}.",
    )
    print(interviewer_message["message"])
    turn_id = 1

    while True:
        user_answer = input("\nВаш ответ (или 'стоп'): ").strip()
        if not user_answer:
            continue
        if user_answer.lower() in STOP_WORDS:
            final_thoughts = {
                "finalizer": {
                    "note": "Кандидат попросил завершить интервью. Формируем финальный отчёт."
                }
            }
            history.append(
                {
                    "question": question_bundle.get("question"),
                    "answer": user_answer,
                    "focus_area": question_bundle.get("focus_area"),
                    "classification": {"classification": "interview_end"},
                }
            )
            logger.add_turn(
                turn_id=turn_id,
                agent_visible_message=interviewer_message["message"],
                user_message=user_answer,
                internal_thoughts=final_thoughts,
            )
            finalize_interview(registry, logger, history)
            break

        classification = registry.classify_input(
            question_bundle.get("question", ""),
            user_answer,
            job_description,
            history,
        )
        next_action = classification.get("next_action")
        if next_action == "off_topic":
            off_topic_type = classification.get("classification", "other")
            off_topic_payload = registry.handle_off_topic(
                user_answer,
                off_topic_type,
                job_description,
                question_bundle.get("question", ""),
            )
            logger.log_off_topic(
                {
                    "question": user_answer,
                    "question_type": off_topic_type,
                    "classification": classification,
                    "agent_response": off_topic_payload,
                }
            )
            logger.add_turn(
                turn_id=turn_id,
                agent_visible_message=interviewer_message["message"],
                user_message=user_answer,
                internal_thoughts={
                    "classifier": classification,
                    "off_topic_handler": off_topic_payload,
                },
            )
            turn_id += 1
            reply = format_off_topic_message(off_topic_payload, question_bundle)
            print("\n" + reply + "\n")
            print(interviewer_message["message"])
            continue
        if next_action == "skip_with_new_topic":
            history.append(
                {
                    "question": question_bundle.get("question"),
                    "answer": user_answer,
                    "focus_area": question_bundle.get("focus_area"),
                    "classification": classification,
                }
            )
            logger.add_turn(
                turn_id=turn_id,
                agent_visible_message=interviewer_message["message"],
                user_message=user_answer,
                internal_thoughts={"classifier": classification},
            )
            turn_id += 1
            suggestion = (
                "Кандидат признал, что не знает ответ. Перейти к новой теме."
            )
            question_bundle = registry.generate_question(
                history,
                suggestion,
                profile,
            )
            interviewer_message = registry.next_interviewer_message(
                question_bundle, history, suggestion
            )
            print(
                "\nСпасибо за честность. Перейдём к следующему вопросу."
                f"\n{interviewer_message['message']}"
            )
            continue

        analysis = registry.analyze_answer(
            question_bundle.get("question", ""), user_answer, history
        )
        history.append(
            {
                "question": question_bundle.get("question"),
                "answer": user_answer,
                "focus_area": question_bundle.get("focus_area"),
                "observer": analysis["observer"],
                "fact_checker": analysis["fact_checker"],
                "classification": classification,
            }
        )
        logger.add_turn(
            turn_id=turn_id,
            agent_visible_message=interviewer_message["message"],
            user_message=user_answer,
            internal_thoughts=analysis,
        )

        next_hint = analysis["observer"].get("suggestion") or analysis[
            "fact_checker"
        ].get("suggestion")
        question_bundle = registry.generate_question(history, next_hint, profile)
        interviewer_message = registry.next_interviewer_message(
            question_bundle, history, next_hint or "Продолжай углубляться."
        )
        print("\n" + interviewer_message["message"])
        turn_id += 1


def finalize_interview(
    registry: AgentRegistry, logger: InterviewLogger, history: List[Dict[str, Any]]
) -> None:
    """Runs evaluator agent, saves logs, and prints final feedback."""
    turn_summary = logger.build_turn_summary()
    try:
        decision = registry.decision_report(history)
        hard_skills = registry.hard_skills_report(history)
        soft_skills = registry.soft_skills_report(history)
        gap_topics = [
            gap.get("topic")
            for gap in hard_skills.get("knowledge_gaps", [])
            if isinstance(gap, dict)
        ]
        roadmap = registry.roadmap_report(history, gap_topics)
        recommended_resources: List[str] = []
        for step in roadmap.get("next_steps", []):
            resources = step.get("recommended_resources") if isinstance(step, dict) else None
            if isinstance(resources, list):
                for item in resources:
                    if isinstance(item, str):
                        recommended_resources.append(item)
        narrative = registry.final_evaluation(history, turn_summary)
        final_report = {
            "decision": decision,
            "technical_review": hard_skills,
            "soft_skills": soft_skills,
            "roadmap": roadmap,
            "general_summary": narrative,
            "questions_for_hr": logger.off_topic_questions,
            "suggested_roadmap": roadmap.get("next_steps", []),
            "documentation_references": roadmap.get("documentation_references", ""),
            "recommended_resources": recommended_resources,
        }
    except Exception as exc:  # pragma: no cover
        final_report = {
            "error": f"Не удалось сформировать полный отчёт: {exc}",
            "questions_for_hr": logger.off_topic_questions,
            "suggested_roadmap": [],
            "documentation_references": "",
            "recommended_resources": [],
        }
    logger.set_final_feedback(final_report)
    logger.persist()
    print("\n✅ Интервью завершено. Финальный отчёт:")
    print(json.dumps(final_report, ensure_ascii=False, indent=2))
    print(
        f"\nЛоги сохранены в interview_log_full_{logger.scenario_id}.json и "
        f"interview_log_{logger.scenario_id}.json"
    )


def collect_candidate_profile() -> Tuple[Dict[str, str], str]:
    """Collects required candidate info before the interview starts."""

    def ask(prompt: str) -> str:
        while True:
            value = input(prompt).strip()
            if value:
                return value
            print("Поле обязательно, попробуйте ещё раз.")

    print("Перед началом интервью укажите данные кандидата.")
    name = ask("Имя: ")
    position = ask("Позиция: ")
    grade = ask("Грейд: ")
    experience = ask("Опыт (лет/описание): ")
    profile = {
        "name": name,
        "position": position,
        "grade": grade,
        "experience": experience,
    }
    summary = f"{name}, позиция {position}, грейд {grade}, опыт {experience}"
    return profile, summary


def load_job_description() -> Dict[str, Any]:
    if JOB_DESCRIPTION_PATH.exists():
        with JOB_DESCRIPTION_PATH.open("r", encoding="utf-8") as file:
            return json.load(file)
    return {}


def format_off_topic_message(
    payload: Dict[str, Any], question_bundle: Dict[str, Any]
) -> str:
    acknowledgement = payload.get("acknowledgement", "")
    answer = payload.get("answer", "")
    follow_up = payload.get("follow_up", "")
    reminder = payload.get("reminder", "")
    question_text = question_bundle.get(
        "question", "продолжим техническую часть интервью."
    )
    parts = [
        acknowledgement,
        answer,
        follow_up,
        reminder,
        # f"Текущий технический вопрос: {question_text}",
    ]
    return "\n".join(part for part in parts if part)


def main() -> None:
    run_cli()


if __name__ == "__main__":
    main()
logging.getLogger().setLevel(logging.ERROR)
warnings.filterwarnings("ignore")
