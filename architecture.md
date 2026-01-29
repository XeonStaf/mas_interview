# InterviewCoach Agent Graph

```mermaid
flowchart TD
    U[Пользователь] -->|ввод профиля| CLI
    CLI -->|profile| Registry
    subgraph Core Agents
        Registry --> QG[QuestionGenerator]
        QG -->|question bundle| INT[Interviewer]
        INT -->|вопрос| U
        U -->|ответ| INT
        INT -->|ответ| Analyzer
        subgraph Analyzer
            OBS[Observer] -->|ReAct JSON| Logger
            FC[FactChecker] -->|ReAct JSON| Logger
        end
        Analyzer -->|hint| QG
        Analyzer -->|guidance| INT
        Registry -->|history summary| EVAL[Evaluator]
        EVAL -->|итоговый отчёт| Logger
    end
    Logger -->|interview_log.json| Output
```

## Объяснение
- **Пользователь** запускает `main.py`, вводит профиль (имя, позиция, грейд, опыт) и отвечает на вопросы.
- **CLI** (функция `run_cli`) обращается к **AgentRegistry**, который инициализирует все агенты через `LLMService`.
- **QuestionGenerator** учитывает историю, подсказки аналитиков и профиль, формируя новый вопрос. Если три последних темы одинаковые, он принудительно переключает фокус.
- **Interviewer** получает вопрос + guidance и выдает пользователю структурированный JSON для отображения.
- После ответа пользователя **Observer** и **FactChecker** выполняют ReAct-цепочку и возвращают скрытые аналитические JSON-блоки (логируются, но не отображаются).
- Подсказки этих агентов помогают **QuestionGenerator** и **Interviewer** настроить следующий вопрос.
- Когда пользователь вводит `стоп`, **Evaluator** делает финальный отчет по истории.
- Все циклы (включая внутренние мысли агентов) сохраняются в `interview_log.json` через `InterviewLogger`.
