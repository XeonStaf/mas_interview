# InterviewCoach

InterviewCoach — это консольная мультиагентная система для проведения
технических собеседований. Она задаёт вопросы, анализирует ответы,
фиксирует скрытые рассуждения агентов и формирует подробный финальный
отчёт с вердиктом, анализом hard/soft skills и персональным roadmap.

## Возможности
- **Мультиагентный цикл**: QuestionGenerator, Interviewer, Observer,
  FactChecker, ResponseClassifier, OffTopicHandler, DecisionEvaluator,
  HardSkillsEvaluator, SoftSkillsEvaluator и LearningAdvisor работают
  совместно через LangChain/LiteLLM.
- **Off-topic обработка**: вопросы про вакансию/погоду/организацию, а
  также ответы «не знаю» автоматически маршрутизируются, логируются и
  либо передаются HR, либо переключают тему.
- **Контекстный Roadmap**: LearningAdvisor использует Context7 MCP
  (HTTP API) для поиска ссылок на документацию и курсы по выявленным
  пробелам.
- **Ретраи LLM**: все агенты повторяют запросы, если модель вернула
  невалидный JSON, поэтому финальный отчёт стабилен.
- **Структурированные логи**:
  - `interview_log_full.json` — полный трейс (внутренние мысли,
    off-topic, оценки).
  - `interview_log.json` — сжатый лог под сдачу.
- **Кастомизация**: модели/бэкенды выбираются через `.env`
  (`INTERVIEWER_MODEL`, `ANALYST_MODEL`, `LITELLM_PROVIDER`,
  `CONTEXT7_API_KEY` и т.д.).

## Быстрый старт
1. Создайте и активируйте virtualenv (`python3 -m venv .venv && source
   .venv/bin/activate`).
2. Установите зависимости: `pip install -r requirements.txt` (или
   `pip install litellm langchain` плюс провайдерские SDK).
3. Заполните `.env`: модели, ключи (`LITELLM_API_KEY`, `GROQ_API_KEY`,
   `CONTEXT7_API_KEY` и т.п.).
4. Запустите: `python3 main.py`. Введите профиль кандидата, отвечайте на
   вопросы, используйте `стоп` для завершения.
5. Финальный отчёт появится в консоли, а логи — в
   `interview_log_full.json` и `interview_log.json`.

## Архитектура агентов
```mermaid
flowchart LR
    subgraph CLI & Registry
        CLI{{CLI}} -->|profile| REG[AgentRegistry]
    end

    REG --> QG[QuestionGenerator]
    QG --> INT[Interviewer]
    INT -->|вопрос| USER
    USER --> RC[ResponseClassifier]

    RC -->|tech answer| OBS[Observer]
    RC -->|tech answer| FC[FactChecker]
    RC -->|off-topic/dont know| OFF[OffTopicHandler]
    OFF -->|reply| USER

    %% главное — цикл
    OBS --> QG
    FC --> QG

    OBS --> LOG
    FC --> LOG
    INT --> LOG

    subgraph LOGGING
        LOG[InterviewLogger]
    end

    REG --> DEC[DecisionEvaluator]
    REG --> HARD[HardSkillsEvaluator]
    REG --> SOFT[SoftSkillsEvaluator]
    REG --> ROAD[LearningAdvisor]
    HARD --> ROAD
    ROAD --> CTX[(Context7 API)]

    LOG --> OUT1[(interview_log.json)]
    LOG --> OUT2[(interview_log_full.json)]

```

- **ResponseClassifier** решает, является ли ответ техническим,
  off-topic или «не знаю» и направляет поток.
- **Observer/FactChecker** дают скрытый ReAct-анализ, который
  сохраняется в лог и помогает следующему вопросу.
- **Decision/HardSkills/SoftSkills/Evaluator** формируют финальные
  разделы отчёта.
- **LearningAdvisor** получает темы-глубы и контекстные ссылки от
  Context7, чтобы выдать roadmap.

## Папки/файлы
- `main.py` — CLI и основной цикл.
- `agents.py` — все агенты и их взаимодействие.
- `prompt_templates.py` — промпты для LangChain.
- `llm_service.py`, `langfuse_service.py` — обёртки над LiteLLM и
  наблюдаемостью.
- `context7_client.py` — HTTP-клиент MCP.
- `logger.py` — структурированные логи.
- `job_description.json` — шаблон информации о вакансии для OffTopic.

## Персонализация
- Подмените `INTERVIEWER_MODEL`/`ANALYST_MODEL` в `.env`, чтобы выбрать
  другой LLM.
- Отредактируйте `job_description.json`, чтобы OffTopic давал актуальные
  ответы.
- Настройте `LLM_JSON_RETRIES`, `LLM_RATE_LIMIT_DELAY` и прочие env для
  управления стабильностью.

