"""CLI entry point for the InterviewCoach multi-agent system."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from agents import AgentRegistry
from logger import InterviewLogger

STOP_WORDS = {"stop", "стоп", "exit", "quit"}


def run_cli() -> None:
    profile, profile_summary = collect_candidate_profile()
    registry = AgentRegistry(candidate_profile=profile_summary)
    logger = InterviewLogger(team_name="Team Alpha", candidate_profile=profile)
    history: List[Dict[str, Any]] = []

    print(
        f"\n👋 Привет, {profile['name']}! Добро пожаловать в InterviewCoach. "
        "Введите 'стоп' для завершения.\n"
    )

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
            finalize_interview(registry, logger, history)
            break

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
    final_feedback = registry.final_evaluation(history, turn_summary)
    logger.set_final_feedback(final_feedback)
    log_path = logger.persist()
    print("\n✅ Интервью завершено. Финальный отчёт:")
    print(json.dumps(final_feedback, ensure_ascii=False, indent=2))
    print(f"\nЛог сохранён в {log_path}")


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


def main() -> None:
    run_cli()


if __name__ == "__main__":
    main()
