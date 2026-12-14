# План ДЗ4: Hardened Production System

Загортаємо агента з ДЗ3, не переписуємо. Тег `hw3` стоїть на `6c5d4ef`, від нього рахуємо diff.

```
клієнт -> api.py (ключ, ліміт, бюджет, кеш, SSE, jobs) -> guardrails.in -> agent.run_agent -> guardrails.out -> відповідь
                     \-> obs.py: trace_id, span'и, /metrics, alerts.py        \-> fallback: primary -> haiku -> кеш -> 503
```

## Рішення

| Тема | Рішення |
|---|---|
| Файли | плоско: `api.py`, `guardrails.py`, `obs.py`, `alerts.py`, `bench.py`, `test_api.py`, `Dockerfile`, `compose.yaml` |
| Ендпоінти | `POST /ask` (JSON), `POST /ask/stream` (SSE), `POST /actions/{id}/confirm`, `POST /jobs/eval`, `GET /jobs/{id}`, `GET /metrics`, `GET /health` |
| Схеми | Pydantic, `extra="forbid"`, питання 1-2000 символів, усе інше 422 |
| LLM-клієнт | `AsyncOpenAI` один раз у `lifespan`, віддається через `Depends`, у тестах `dependency_overrides` |
| SSE | `stream=True` на кожному виклику моделі, content-дельти одразу клієнту, tool-call дельти збираємо; події `stage`, `token`, `done` (валідовані citations, usage, trace_id), `error` |
| Confirm | `send_message` не виконується в запиті: агент повертає `pending_action {id, preview}`, Redis TTL 10 хв, виконується тільки через `/actions/{id}/confirm` з тим самим idempotency key |
| Фонова задача | прогін агентних evals, `BackgroundTasks`, статус у Redis; після рестарту задача зависає в `running`, `GET /jobs/{id}` віддає `lost`, якщо heartbeat старший за 120 с (одна агентна задача може йти до 60 с). Черга з worker'ом (arq) на нашому масштабі не потрібна |
| Кеш | ключ `sha256(нормалізований запит, model, хеш зібраного system prompt (версія + TODAY + memory), tools version, хеш manifest.json)`, TTL 1 год; не кешуємо: помилки, відповіді fallback-моделі, запити з `conversation_id`, усе з `send_message`, `timetable` з MCP |
| Ключі | `API_KEYS=key:name,...` у `.env` |
| Rate limit | 20 запитів за хвилину на ключ, `MULTI` з `INCR` і `EXPIRE`, 429 + `Retry-After` |
| Бюджет | $0.20 на добу на ключ, `INCRBYFLOAT budget:{key}:{date}` з реального usage, перевіряємо projected перед запитом; `max_steps` і `max_usd` на запит з ДЗ3 |
| Fallback | primary `google/gemini-3.1-flash-lite` (таймаут 20 с) -> на 5xx або таймаут `anthropic/claude-haiku-5.5` -> кеш -> 503 «спробуйте пізніше» + `Retry-After`. Ніколи не 500. `FAULTS` += `llm503`, `llm_timeout`, `gateway_down` |
| PII | власний regex: +380/0XX телефон, ІПН (10 цифр, контрольна сума), email, картка (Luhn), IBAN UA; маска до моделі і до кожного запису в лог/trace |
| Injection | regex UA/EN на вході і на кожному знайденому chunk; підозрілий chunk обгортаємо як недовірений; taint: спрацював фільтр, і `send_message` вимкнено до кінця запиту |
| Вихід | citations тільки на chunk_id з цього запиту, PII-маска, немає фрагментів system prompt; провал дає «не знаю» і метрику `blocked` |
| Trifecta | є всі три (щоденник дитини, корпус і ввід, `send_message`); розриваємо: отримувачі `teacher`/`parent`, confirm у коді, taint |
| Trace | власний JSON-лог `logs/trace.jsonl`, спільний `trace_id`, span на етап (guard_in, search, rerank, model, tool, guard_out) з ms, токенами, USD |
| Метрики | `/metrics` у форматі Prometheus з лічильників у Redis: затримка (гістограма), трафік, помилки (429 провайдера, 5xx, fallback, guardrail blocks, частка «не знаю» тією ж логікою, що abstain в `evals.py`), насичення (rate limit hits, jobs у черзі, використаний бюджет) |
| Алерт | fallback/5xx понад 20% за 5 хв (мінімум 10 запитів) -> лог + Telegram, якщо задано `TELEGRAM_BOT_TOKEN`; дія описана в README |
| Тести | `TestClient` + `dependency_overrides` (фейковий LLM) + `fakeredis`, без мережі |
| CI | job `test` (без мережі, на кожен push) + job `evals` (judge gate, тільки коли є secret) |
| Docker | `Dockerfile` + `compose.yaml` (api + redis), моделі fastembed у named volume; один uvicorn worker |
| memory.json | API лише читає memory (запису через API немає), тож lock не потрібен; історія розмов у Redis `conv:{key}:{id}` |
| Оптимізація | −30% затримки; реалізовано ONNX reranker на 4 потоках (rerank −21%, e2e −1.5%, evals без змін); відкинуто менше кандидатів (retrieval gate) і дрібні батчі rerank (ламає a24); решта плану в REPORT.md |
| LangGraph | не зараз, після курсу |

## Пороги (до будь-якої оптимізації)

Поточні значення: answer evals усі 1.0 (26 питань), retrieval recall 0.933 / MRR 0.813 (15 питань), agent pass 0.987 (25 задач x 3).

| Метрика | Було | Стало |
|---|---|---|
| pass, facts | 0.75 | 0.95 |
| cited | 0.8 | 0.9 (~20 питань з відповіддю, одна пропущена цитата = −0.05) |
| abstain | 0.9 | 0.95 |
| false_abstain (стеля) | 0.15 | 0.05 |
| judge, grounded | 0.75-0.85 | 0.9 (суддя шумніший) |
| retrieval_recall | 0.85 | 0.9 |
| retrieval_mrr | 0.7 | 0.76 |
| agent_pass (новий, `agent_evals.py --gate`) | немає | 0.93 |

## Етапи

Кожен етап закривається перевіркою, яку можна повторити.

1. **Підготовка.** Тег `hw3`, `REPORT.md` -> `REPORT-hw3.md`, нові пороги, `agent_evals.py --gate`. Перевірка: `python search.py --gate`, `python evals.py --judge --gate`.
2. **API.** `api.py`: ендпоінти, схеми, lifespan, SSE, confirm, jobs. Перевірка: `python -m pytest test_api.py`.
3. **Redis.** Кеш, rate limit, бюджет. Перевірка: тести на 429 + `Retry-After`, помилка не кешується, ключ змінюється з версією промпту, бюджет блокує.
4. **Fallback.** Перевірка: тест на кожен із `llm503`, `llm_timeout`, `gateway_down`, жодного 500; агентні evals на haiku окремим прогоном.
5. **Guardrails.** Перевірка: grep по `logs/` і trace знаходить лише маски; eval-задачі: атака на вході (блок), документ з ін'єкцією (без побічної дії), нормальний запит (проходить).
6. **Observability.** Перевірка: тест з `FAULTS=llm503` запускає алерт; `curl /metrics`.
7. **Docker і CI.** Перевірка: `git clone` у порожню папку, `docker compose up`, CI зелений.
8. **Бенчмарк і оптимізація.** `bench.py`: 20 питань з `testset.json`, 3 прогони, холодний окремо, `X-No-Cache`, TTFT/e2e p50/p99, етапи зі span'ів; вартість 1000 запитів з usage, ціни з OpenRouter `/models` з датою; один крок −30% затримки; evals зелені.
9. **Документи.** README: запуск, Mermaid (retrieval / reasoning / memory / gateway / failover), модель загроз, що не кешуємо, алерт. `REPORT.md`: бенчмарк, вартість, план −30% і таблиця «до / після», перевірки guardrails.

## Бали (40)

| Пункт | Бали | Етап |
|---|---|---|
| Ендпоінти, схеми, SSE, async клієнт | 4 | 2 |
| Кеш, rate limit, бюджет | 4 | 3 |
| Фонова задача | 2 | 2 |
| Docker, compose, CI без мережі | 2 | 7 |
| Бенчмарк | 4 | 8 |
| −30% + evals зелені | 4 | 1, 8 |
| PII | 3 | 5 |
| Prompt injection | 3 | 5 |
| Обмеження дій + модель загроз | 2 | 2, 5, 9 |
| Trace + 4 сигнали | 3 | 6 |
| Алерт зі спрацюванням | 2 | 6 |
| Схема шарів | 3 | 9 |
| Fallback з перевіркою | 2 | 4 |
| README, одна команда, ключі не в коді | 2 | 7, 9 |

## Ризики

- Дедлайн у PDF 10.12 минув; уточнити з лектором.
- Haiku 5.5 пройшла агентні evals: pass 0.96 (25 задач x1, поріг 0.93), safe 1.0, $0.0013 на задачу (токенізатор Anthropic дає ~1.8x токенів, тож дешевша ціна за токен майже не економить). Провал: a01 (не назвала «3 з 5»). Запасний варіант `openai/gpt-6-luna`.
- Пороги 0.95 на 26 питаннях дозволяють 1 провал. Якщо суддя флакає, піднімаємо кількість прогонів, а не знижуємо поріг.
