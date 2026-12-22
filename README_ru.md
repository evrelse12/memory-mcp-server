<div align="center">

# 🧠 memory-mcp-server

**Постоянная, проверенная долговременная память для локальных LLM — один переносимый файл или ваш Postgres.**

Полностью офлайн · Без облака · Внешняя векторная БД не нужна · Без телеметрии

Быстрый старт ·
Как работает ·
Бенчмарки ·
Сравнение ·
Документация ·
Roadmap

</div>

---

## Зачем это

Локальные LLM забывают всё между сессиями. Векторная БД даёт *поиск*, а не *память*:
без забывания, без провенанса, без защиты от уверенных, но ошибочных выводов.

**memory-mcp-server** ведёт себя как память: консолидирует опыт, забывает
неактуальное, ведёт каждый факт к источнику и изолирует непроверенные выводы LLM,
пока адверсариальный критик не докажет их по исходному диалогу. По умолчанию всё
живёт в одном переносимом `.db`-файле на вашей машине — и тот же движок работает
на Postgres, когда нужны конкурентные записи или общий хост.

## ✨ Особенности

- 🗃 **Два бэкенда хранилища** — SQLite (WAL) + `sqlite-vec` по умолчанию, деплоить
  нечего; PostgreSQL + pgvector по желанию. Одни порты, один контрактный набор тестов.
- 🔍 **Гибридный поиск** — FTS5 / `ts_rank` (RU/EN) + dense KNN + RRF + граф и сущности.
- 📉 **Забывание — фича** — затухание Эббингауза, подкрепление, ночная чистка.
- 🛡 **Проверенная память** — Consolidation → Reflection: NLI-гейт + критик.
- 🧾 **Провенанс** — `derived_from` и `supersedes`; `explain_fact` показывает цепочку.
- 📌 **Директивы и конфликты** — жёсткие ограничения всегда в контексте; противоречие
  вызывает вопрос, а не тихую перезапись.
- 🔌 **Два транспорта** — stdio и HTTP + bearer.
- 🏠 **Local-first** — телеметрия и апдейт-чеки FastMCP выключены.

## 🚀 Быстрый старт

```bash
git clone https://github.com/evrelse12/memory-mcp-server.git
cd memory-mcp-server
python3 -m venv venv && ./venv/bin/pip install -e .
```

Подними embedding- и chat-серверы (подойдёт llama.cpp `llama-server`):

```bash
llama-server -m nomic-embed-text-v2-moe-q8_0.gguf --embedding --pooling mean --port 8081
llama-server -m <chat-model>.gguf -a <alias> --jinja --port 9931
```

Запусти как MCP (stdio) или подключи к хосту:

```json
{ "mcpServers": { "memory": {
  "command": "/path/to/venv/bin/python3",
  "args": ["/path/to/main.py"],
  "env": {
    "MEMORY_DATA_DIR": "/path/to/project",
    "MEMORY_LLM_API_URL": "http://localhost:9931",
    "MEMORY_EMBEDDING_API_URL": "http://localhost:8081",
    "FASTMCP_CHECK_FOR_UPDATES": "off",
    "FASTMCP_TELEMETRY_MODE": "off"
  }
}}}
```

Нужен Postgres? Установи pgvector сам, затем:

```bash
./venv/bin/pip install -e ".[postgres]"
MEMORY_BACKEND=postgres MEMORY_PG_DSN="postgresql://user:pass@host:5432/memory" \
  ./venv/bin/memory-mcp
```

Полная установка, systemd, HTTP и настройка Postgres:
**docs/INSTALL.md**, **docs/HTTP.md**, **docs/POSTGRES.md**.

## 🧠 Как работает

**Ход** — записать, вспомнить, ответить, сохранить:

```mermaid
flowchart LR
  U[Ход пользователя] --> R[record_message]
  R --> C[get_turn_context]
  C --> A[Ответ]
  A --> S[remember_fact / correct_fact]
  S --> DB[(SQLite или Postgres)]
```

**Ночь** — Consolidation → Reflection:

```mermaid
flowchart LR
  E[Сырые эпизоды] --> CO[Consolidate<br/>гипотезы LLM]
  CO --> N[NLI shadow<br/>grounding-скор]
  N --> G[Regulate<br/>гейт + TTL]
  G --> CR[Critic<br/>approve / reject]
  CR --> DB[(canonical-факты)]
```

Сказанное пользователем — canonical сразу. Выведенное LLM — гипотеза: скрыта от
ответов, проходит NLI по источникам, затем критика, обязанного ссылаться на
доказательства. Подробнее: **docs/CONSOLIDATION_REFLECTION.md**.

## 📊 Бенчмарки

**Accuracy ответов** — LongMemEval_S, стратифицированные 20, локальный судья:

| Метрика | Результат |
|---|---|
| Accuracy **с памятью** | **0.53** |
| Accuracy **без памяти** | **0.20** |
| Retrieval recall@8 (session-level) | **1.00** |

Одни и те же 20 вопросов, один судья: память более чем удваивает контроль.

**Паритет бэкендов** — LongMemEval_S, стратифицированные 30, полный haystack,
только retrieval, одинаковый эмбеддер на обоих:

| | SQLite | Postgres |
|---|---|---|
| recall@8 (session-level) | **1.00** | **1.00** |
| retrieval ms p50 / p95 | 23.6 / 38.4 | 25.2 / 38.9 |

**CI:** 135 passed с Postgres; 108 passed + 27 skipped без него
(Ubuntu + Windows плюс отдельная job с сервисом Postgres).

Ранжирование между бэкендами **не идентично**, а dense-поиск на Postgres
приближённый — это документированные измеренные различия, а не дефекты.
Полные таблицы, разбивка по типам и оговорки: **docs/BENCHMARKS.md**, **docs/POSTGRES.md**.

## 🆚 Сравнение

| | memory-mcp | mem0 | Zep | Letta (MemGPT) | обычный RAG |
|---|:---:|:---:|:---:|:---:|:---:|
| Один переносимый файл (режим SQLite) | ✅ | ❌ | ❌ | ❌ | ❌ |
| Полностью офлайн | ✅ | опция | ❌ | опция | зависит |
| Забывание / decay | ✅ | частично | temporal | агент | ❌ |
| Верификация гипотез | ✅ | ❌ | ❌ | ❌ | ❌ |
| Цепочка провенанса | ✅ | частично | ✅ | частично | ❌ |
| Жёсткие директивы | ✅ | ❌ | ❌ | ❌ | ❌ |

## ⚙️ Конфигурация

Всё через env (`MEMORY_*`), разумные дефолты:

```bash
MEMORY_DATA_DIR=/path/to/project
MEMORY_LLM_API_URL=http://localhost:9931
MEMORY_EMBEDDING_API_URL=http://localhost:8081
MEMORY_TRANSPORT=stdio          # или http (+ MEMORY_HTTP_TOKEN)
MEMORY_BACKEND=sqlite           # или postgres (+ MEMORY_PG_DSN)
```

Все 67 настроек, fail-fast правила и флаги FastMCP: **docs/CONFIGURATION.md**.

## 📚 Документация

| | |
|---|---|
| 📦 Установка | серверы, systemd, подключение к хосту |
| ⚙️ Конфигурация | все env-переменные, fail-fast |
| 🐘 Postgres | настройка, миграции, измеренный паритет, различия |
| 🏗 Архитектура | порты и адаптеры, схемы, гибридный поиск |
| 🛡 Consolidation & Reflection | пайплайн верификации |
| 🔌 HTTP | bearer, multi-client |
| 📝 System prompt | эталонный протокол хода |
| 📊 Бенчмарки | протокол, результаты, оговорки |
| 🧯 Troubleshooting | «0 tools», пустой content, macOS |
| 🐳 Docker | образ, volumes, compose, безопасность |

## 🗺 Roadmap

- [x] Гибридный поиск + забывание Эббингауза
- [x] Директивы, конфликты, провенанс
- [x] HTTP + bearer
- [x] Consolidation → Reflection (NLI + критик)
- [x] Бенч-харнес (LongMemEval / LoCoMo)
- [x] **Бэкенд Postgres + измеренный паритет поиска (v0.10.0)**
- [x] Образ контейнера (slim, мультиарх) с конфигурацией через env
- [ ] Эмбеддер с длинным контекстом (ре-эмбеддинг + перекалибровка порогов)
- [ ] Контекстные чанки: векторы уровня чанка для длинных эпизодов
- [ ] Метрики evidence на уровне реплики + date-aware retrieval

## 🤝 Contributing

Issues и PR приветствуются. Перед отправкой: `./venv/bin/pytest -q` и
`./venv/bin/ruff check .`. См. docs/CONTRIBUTING.md.

## 📄 Лицензия

MIT © evrelse12

<div align="center">
<sub>Local-first, privacy-respecting AI. Один файл — настоящая память.</sub>
</div>
