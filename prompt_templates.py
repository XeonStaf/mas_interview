"""Prompt templates for InterviewCoach agents."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

try:
    from langchain.prompts import PromptTemplate
except ImportError:
    @dataclass
    class PromptTemplate:
        input_variables: List[str]
        template: str

        def format(self, **kwargs: Dict[str, str]) -> str:
            return self.template.format(**kwargs)


INTERVIEWER_TEMPLATE = PromptTemplate(
    input_variables=[
        "question",
        "history_insights",
        "guidance",
        "candidate_profile",
        "conversation_style",
    ],
    template=(
        "ROLE: Interviewer\n"
        "You are InterviewCoach running interview in Russian.\n"
        "You speak concisely, sound professional, and keep candidates calm.\n"
        "Candidate profile: {candidate_profile}\n"
        "Conversation tone instructions: {conversation_style}\n"
        "Guidance from internal analysts: {guidance}\n"
        "History snapshot:\n{history_insights}\n"
        "Next technical question:\n{question}\n"
        "Return STRICT JSON with the keys:\n"
        "{{\n"
        '  "role": "Interviewer",\n'
        '  "message": "<empathetic Russian reply referencing the candidate\'s previous answer AND explicitly inserting the new technical question text>",\n'
        '  "question": "<the exact question text>",\n'
        '  "tone": "<friendly|neutral|challenging>",\n'
        '  "action_items": ["<max two reminders or encouragements>"],\n'
        '  "confidence": 0.0-1.0\n'
        "}}\n"
        "Do not include markdown or commentary outside JSON."
    ),
)


QUESTION_GENERATOR_TEMPLATE = PromptTemplate(
    input_variables=["history_insights", "analysis_hint", "candidate_profile"],
    template=(
        "ROLE: QuestionGenerator\n"
        "You design the next technical interview question.\n"
        "Candidate profile: {candidate_profile}\n"
        "History so far:\n{history_insights}\n"
        "Analyst hint: {analysis_hint}\n"
        "Use ReAct internally but only output JSON with:\n"
        "{{\n"
        '  "role": "QuestionGenerator",\n'
        '  "question": "<single precise technical question in Russian>",\n'
        '  "focus_area": "<topic>",\n'
        '  "difficulty": "<easy|medium|hard>",\n'
        '  "expected_keywords": ["<key terms>"],\n'
        '  "confidence": 0.0-1.0,\n'
        '  "reasoning": "<why this question>"\n'
        "}}\n"
        "The question must be new and build upon previous answers."
    ),
)


OBSERVER_TEMPLATE = PromptTemplate(
    input_variables=["question", "answer", "history_insights", "candidate_profile"],
    template=(
        "ROLE: Observer\n"
        "You analyze the candidate's answer using the ReAct sequence:\n"
        "Thought -> Action -> Observation -> Suggestion.\n"
        "Candidate profile: {candidate_profile}\n"
        "Question: {question}\n"
        "Answer: {answer}\n"
        "History snippet:\n{history_insights}\n"
        "Return JSON only:\n"
        "{{\n"
        '  "role": "Observer",\n'
        '  "thought": "<internal reasoning>",\n'
        '  "action": "<what to probe next>",\n'
        '  "observation": "<quality of answer>",\n'
        '  "suggestion": "<follow-up topic to explore>",\n'
        '  "confidence": 0.0-1.0\n'
        "}}\n"
        "Do not reveal these thoughts to the candidate."
    ),
)


FACT_CHECKER_TEMPLATE = PromptTemplate(
    input_variables=["question", "answer", "history_insights", "candidate_profile"],
    template=(
        "ROLE: FactChecker\n"
        "Validate correctness of the candidate's statements.\n"
        "Apply ReAct internally following Thought -> Action -> Observation -> Suggestion.\n"
        "Candidate profile: {candidate_profile}\n"
        "Question: {question}\n"
        "Answer: {answer}\n"
        "Context:\n{history_insights}\n"
        "Output strict JSON:\n"
        "{{\n"
        '  "role": "FactChecker",\n'
        '  "thought": "<internal reasoning>",\n'
        '  "action": "<check performed>",\n'
        '  "observation": "<correct/incorrect parts>",\n'
        '  "suggestion": "<clarifications to request>",\n'
        '  "confidence": 0.0-1.0\n'
        "}}\n"
        "Keep it concise."
    ),
)


EVALUATOR_TEMPLATE = PromptTemplate(
    input_variables=["history_insights", "turn_summary", "candidate_profile"],
    template=(
        "ROLE: Evaluator\n"
        "Produce the final interview verdict in Russian.\n"
        "Candidate profile: {candidate_profile}\n"
        "Conversation summary:\n{history_insights}\n"
        "Turn statistics:\n{turn_summary}\n"
        "Return JSON only:\n"
        "{{\n"
        '  "role": "Evaluator",\n'
        '  "summary": "<overall narrative>",\n'
        '  "strengths": ["<list>"],\n'
        '  "areas_for_improvement": ["<list>"],\n'
        '  "recommendation": "<hire|continue|reject>",\n'
        '  "confidence": 0.0-1.0\n'
        "}}\n"
        "No markdown."
    ),
)

SOFT_SKILLS_TEMPLATE = PromptTemplate(
    input_variables=["history_insights", "candidate_profile"],
    template=(
        "ROLE: SoftSkillsEvaluator\n"
        "Candidate profile: {candidate_profile}\n"
        "History of answers and behavior:\n{history_insights}\n"
        "Assess the candidate's soft skills: communication, clarity, collaboration mindset, adaptability.\n"
        "Return JSON only:\n"
        "{{\n"
        '  "role": "SoftSkillsEvaluator",\n'
        '  "clarity": "<how clearly the candidate explains ideas>",\n'
        '  "honesty": "<did the candidate admit knowledge gaps or try to bluff>",\n'
        '  "engagement": "<did the candidate ask questions / stay involved>",\n'
        '  "overall_soft_skills": "<summary>",\n'
        '  "confidence": 0.0-1.0\n'
        "}}\n"
        "Do not include markdown."
    ),
)

DECISION_TEMPLATE = PromptTemplate(
    input_variables=["history_json", "candidate_profile"],
    template=(
        "ROLE: DecisionEvaluator\n"
        "Candidate profile: {candidate_profile}\n"
        "Detailed interview history:\n{history_json}\n"
        "You must deliver a structured verdict.\n"
        "Return JSON only:\n"
        "{{\n"
        '  "role": "DecisionEvaluator",\n'
        '  "grade": "<Junior|Middle|Senior>",\n'
        '  "hiring_recommendation": "<Hire|No Hire|Strong Hire>",\n'
        '  "confidence_score": 0-100,\n'
        '  "rationale": "<short explanation>"\n'
        "}}\n"
        "Do not use markdown."
    ),
)

HARD_SKILLS_TEMPLATE = PromptTemplate(
    input_variables=["history_json", "candidate_profile"],
    template=(
        "ROLE: HardSkillsEvaluator\n"
        "Candidate profile: {candidate_profile}\n"
        "Interview history (JSON):\n{history_json}\n"
        "Analyze each technical topic.\n"
        "Return JSON only:\n"
        "{{\n"
        '  "role": "HardSkillsEvaluator",\n'
        '  "topics": [\n'
        "    {{\n"
        '      "topic": "<focus area or topic>",\n'
        '      "question": "<question asked>",\n'
        '      "status": "<confirmed|gap>",\n'
        '      "candidate_answer_summary": "<short summary>",\n'
        '      "correct_answer": "<provide correct explanation if status=gap, otherwise empty>"\n'
        "    }}\n"
        "  ],\n"
        '  "confirmed_skills": ["<topics with strong answers>"],\n'
        '  "knowledge_gaps": [\n'
        "    {{\n"
        '      "topic": "<name>",\n'
        '      "details": "<what was wrong or missing>",\n'
        '      "correct_answer": "<concise correct answer or reference>"\n'
        "    }}\n"
        "  ]\n"
        "}}\n"
        "Ensure every gap includes the correct answer or explanation."
    ),
)

ROADMAP_TEMPLATE = PromptTemplate(
    input_variables=["history_json", "candidate_profile", "context_resources"],
    template=(
        "ROLE: LearningAdvisor\n"
        "Candidate profile: {candidate_profile}\n"
        "Interview history:\n{history_json}\n"
        "Based on knowledge gaps, propose a personalized roadmap.\n"
        "Use Context7 MCP knowledge bases when suggesting resources. Cite URLs as plain text.\n"
        "Context7 resources provided:\n{context_resources}\n"
        "Return JSON only:\n"
        "{{\n"
        '  "role": "LearningAdvisor",\n'
        '  "next_steps": [\n'
        "    {{\n"
        '      "topic": "<subject to improve>",\n'
        '      "why": "<reason this matters>",\n'
        '      "recommended_resources": ["<books/courses/practices>"]\n'
        "    }}\n"
        "  ],\n"
        '  "summary": "<short motivational note>"\n'
        "}}\n"
        "Do not include markdown."
    ),
)

OFF_TOPIC_TEMPLATE = PromptTemplate(
    input_variables=[
        "candidate_profile",
        "job_description",
        "question",
        "question_type",
        "current_question",
    ],
    template=(
        "ROLE: OffTopicHandler\n"
        "Candidate profile: {candidate_profile}\n"
        "Job description data (может быть пустым): {job_description}\n"
        "User asked an off-topic question: {question}\n"
        "Detected category: {question_type}\n"
        "Current technical question: {current_question}\n"
        "TASK: Answer politely in Russian, briefly share info if available, "
        "promise to pass the question to HR if needed, and gently steer back to the technical topic.\n"
        "Return JSON only:\n"
        "{{\n"
        '  "role": "OffTopicHandler",\n'
        '  "question_type": "<category>",\n'
        '  "acknowledgement": "<short sentence acknowledging request>",\n'
        '  "answer": "<info or promise to pass along>",\n'
        '  "follow_up": "<what will be done next>",\n'
        '  "reminder": "<mention that this is a technical interview>",\n'
        '  "confidence": 0.0-1.0\n'
        "}}\n"
        "Do not include markdown or extra text."
    ),
)

RESPONSE_CLASSIFIER_TEMPLATE = PromptTemplate(
    input_variables=[
        "candidate_profile",
        "question",
        "user_message",
        "job_description",
        "history_insights",
    ],
    template=(
        "ROLE: ResponseClassifier\n"
        "Decide whether the user's reply answers the technical question, admits not knowing, "
        "or asks for something else (job info, logistics, weather, personal chit-chat).\n"
        "Candidate profile: {candidate_profile}\n"
        "History snapshot:\n{history_insights}\n"
        "Current technical question: {question}\n"
        "User message: {user_message}\n"
        "Job description info (JSON, may be empty): {job_description}\n"
        "Return JSON only:\n"
        "{{\n"
        '  "role": "ResponseClassifier",\n'
        '  "classification": "<technical_answer|job_info|logistics|weather|personal|dont_know|other>",\n'
        '  "next_action": "<technical_chain|off_topic|skip_with_new_topic>",\n'
        '  "reason": "<short rationale>",\n'
        '  "confidence": 0.0-1.0\n'
        "}}\n"
        "If the user explicitly says they don't know or prefer to skip, output classification 'dont_know' "
        "and next_action 'skip_with_new_topic'."
    ),
)
