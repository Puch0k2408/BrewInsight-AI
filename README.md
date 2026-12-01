# BrewInsight AI

[![Tests](https://github.com/Puch0k2408/BrewInsight-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Puch0k2408/BrewInsight-AI/actions/workflows/ci.yml)

**Customer feedback intelligence · FMCG · ML / LLM / SQL**

Исследовательский MVP для маркетинга и контроля качества: обработка отзывов, приоритизация товаров для ручной проверки, классификация тональности и извлечение причин жалоб. Учебный проект, не продукт или данные конкретной пивоваренной компании.

## Результаты

Эксперименты воспроизведены автором на Windows 11 и (ETL, SQL, классический ML) в Docker/Linux с PostgreSQL 16. Разработка с помощью ИИ; автор выполнил установку, исправления, запуск экспериментов, проверку инфраструктуры и самостоятельную разметку 30 отзывов.

| Показатель | Результат |
|---|---:|
| Входные отзывы | 10 000 |
| После очистки | 9 509 (491 дубликат) |
| Товары | 1 412 |
| Train / holdout по товарам | 7 063 / 2 446 |
| TF-IDF + Logistic Regression, полный holdout | Macro-F1 0.6175 |
| LLM-запросы в основном сравнении | 900 / 900 успешных |
| Автотесты до обновления интерфейса | 19 / 19 в Windows и Docker |

### Сравнение на одной выборке

300 отзывов из holdout, по 100 каждого класса; seed=42. Хеш ID совпал у всех трёх LLM. Метки получены из оценок, а не экспертной разметки текстов.

| Модель | Macro-F1 | Accuracy | Recall negative | Precision negative | Recall neutral | Медиана LLM, мс |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.6228 | 64.7% | 68% | 64.2% | 34% | — |
| **Qwen 2.5 7B / Ollama** | **0.7179** | **74.0%** | 92% | 62.2% | 37% | 421.5 |
| Qwen3 4B / Ollama, think=false | 0.5875 | 67.3% | 98% | 53.6% | 8% | 458.2 |
| GPT-OSS 20B / Groq | 0.5984 | 67.3% | 96% | 54.2% | 11% | 512.6 |

Qwen 2.5 дала прирост Macro-F1 на 0.0951 (+15.3% относительно LogReg) на данной выборке и сократила число пропущенных низких оценок с 32 до 8. При этом число ложных негативных предсказаний выросло с 38 до 56. Выбор основной LLM сделан по этому эксперименту, не является независимой финальной валидацией.

Задержка измерена на успешных запросах, без пауз ограничения частоты; локальные LLM запускались на RTX 4060 Laptop (8 ГБ VRAM), 16 ГБ RAM, i5-12450H. Тариф Groq проверяется отдельно; локальная плата за API нулевая, электричество и оборудование не учитываются.

### Извлечение жалоб

Пилотная слепая ручная разметка 30 отзывов из той же выборки, 22 положительные пары «отзыв — аспект», один разметчик.

| Модель | Precision micro | Recall micro | F1 micro |
|---|---:|---:|---:|
| Qwen 2.5 7B | 0.4318 | 0.8636 | 0.5758 |
| Qwen3 4B | 0.2698 | 0.7727 | 0.4000 |
| GPT-OSS 20B | 0.4571 | 0.7273 | 0.5614 |

Низкая точность извлечения аспектов требует проверки человеком. Исходные отзывы, предсказания по отдельным строкам и ключи в Git не публикуются. Таблицы выше — агрегированные результаты предоставленных автором логов, не предсказания на новом наборе.

## Быстрый старт (Python 3.12)

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m brewinsight.pipeline --demo
python -m streamlit run app.py
```

http://localhost:8501 — демо не требует API. **Не запускайте pipeline повторно поверх сохранённых экспериментов:** он заменяет данные выделенной БД и очищает `llm_*.csv/json` в каталоге вывода. Делайте резервную копию `artifacts` или используйте отдельную копию проекта и отдельную БД. Никогда не загружайте чужие `joblib`-артефакты.

## Реальные данные

[Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews), исторические англоязычные отзывы о пищевых товарах. Проверьте условия использования. Скачайте `Reviews.csv` вручную в `data/raw/`; исходные тексты не включены в репозиторий. Берутся первые 10 000 записей, а не случайная выборка. Для Amazon неизвестные производители/категории помечаются как неизвестные. Исходный BeerAdvocate SNAP более не распространяется Stanford по просьбе правообладателя.

```powershell
python -m brewinsight.pipeline --input data/raw/Reviews.csv --limit 10000
python -m streamlit run app.py
```

Метки: overall ≤2.5 — negative, ≤3.5 — neutral, иначе positive. В ML подаётся только текст. Точные дубликаты удаляются до группового разделения по ID товаров. Контроль похожих текстов и временная валидация остаются ограничениями.

## Архитектура

```mermaid
flowchart TD
  A[CSV / synthetic demo] --> B[ETL: pandas + NumPy]
  B --> C[(SQLite / PostgreSQL)]
  C --> D[JOIN / CTE / DENSE_RANK / LAG]
  B --> E[Product-disjoint holdout]
  E --> F[TF-IDF + Logistic Regression]
  E --> G[Fixed balanced benchmark]
  G --> H[Ollama / Qwen]
  G --> J[Groq / GPT-OSS]
  H --> K[JSON validation and metrics]
  J --> K
  B --> L[Correlation and regression]
  D --> M[Streamlit]
  F --> M
  K --> M
  L --> M
  N[Manual complaint annotation] --> M
```

| Компонент | Реализация |
|---|---|
| `brewinsight/data.py` | Импорт, нормализация, дедупликация |
| `brewinsight/db.py`, `sql/` | Нормализованные таблицы, SQL-отчёты |
| `brewinsight/model.py` | Групповой holdout, ML и метрики |
| `brewinsight/stats.py` | Pearson r, p-value, OLS, CI |
| `brewinsight/llm.py` | Ollama, Groq, опциональные OpenAI API / Kimi |
| `brewinsight/benchmark.py` | Фиксированный сэмпл, coverage, задержка, метрики |
| `brewinsight/reporting.py` | Проверка хеша выборки, сопоставление отчётов |
| `annotate_reviews.py` | Ручная слепая разметка жалоб и offline scoring |
| `app.py` | Обзор, SQL, метрики, анализ текста, сравнение моделей |

## Воспроизведение LLM-экспериментов

Запустите локальный сервер Ollama (если уже запущен, второй сервер не нужен), скачайте модели. Все команды ниже — PowerShell из папки проекта. Сохраняйте отчёты после каждого прогона, поскольку имена `llm_ollama.*` перезаписываются.

```powershell
ollama pull qwen2.5:7b
ollama pull qwen3:4b
$env:OLLAMA_MODEL='qwen2.5:7b'
python -m brewinsight.benchmark --provider ollama --limit 300
Copy-Item artifacts/llm_ollama.json artifacts/llm_qwen25_7b_300.json
Copy-Item artifacts/llm_ollama.csv artifacts/llm_qwen25_7b_300.csv
ollama stop qwen2.5:7b
$env:OLLAMA_MODEL='qwen3:4b'
python -m brewinsight.benchmark --provider ollama --limit 300
Copy-Item artifacts/llm_ollama.json artifacts/llm_qwen3_4b_300.json
Copy-Item artifacts/llm_ollama.csv artifacts/llm_qwen3_4b_300.csv
$env:OLLAMA_MODEL='qwen2.5:7b'
```

Groq опционален: скопируйте `.env.example` в `.env`, задайте `GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-20b`. Уточните квоты и стоимость. Внешнему API передаётся текст; не отправляйте конфиденциальную информацию. Поддержка прямых OpenAI API и Kimi предусмотрена, но с ними реальные эксперименты не проводились.

```powershell
python -m brewinsight.benchmark --provider groq --limit 300 --confirm-api-cost
Copy-Item artifacts/llm_groq.json artifacts/llm_gptoss_20b_300.json
Copy-Item artifacts/llm_groq.csv artifacts/llm_gptoss_20b_300.csv
python -m streamlit run annotate_reviews.py --server.port 8502
```

## Docker / PostgreSQL

```powershell
docker compose config --quiet
docker compose build app
docker compose up -d --wait db
docker compose run --rm app python -m pytest -q
docker compose run --rm app python -m brewinsight.pipeline --input /input/Reviews.csv --limit 10000
docker compose exec db psql -U brew -d brew -c "SELECT COUNT(*) AS reviews, COUNT(DISTINCT product_id) AS products FROM reviews;"
docker compose up -d app
```

http://localhost:8503. Для чистого демо замените команду pipeline на `--demo`. Именованные тома Docker изолированы от Windows `artifacts`; CSV подключается read-only. Остановить: `docker compose down` (без `-v`). В контейнер не передаются ключи и не подключён Ollama Windows; сохранённые LLM-отчёты доступны в локальной версии приложения, не в контейнере. См. `docs/DOCKER.md`.

## Ограничения и бизнес-решение

- Выборка из исторических отзывов не отражает текущий российский рынок и не является выборкой конкретной компании.
- Звёздочные метки — приближение к тональности; при смешанном отзыве возможны разумные расхождения с моделью.
- Нейтральный класс сложен для всех моделей; требуется независимая ручная разметка тональности и свежий holdout.
- Ручная разметка аспектов пилотная; низкий precision означает дополнительную нагрузку на сотрудников.
- Pearson r=-0.0630, p=0.0178, R²=0.00397 (1 412 средних по товарам): слабая связь длины отзыва и оценки, не причинность. Практическая польза длины текста как единственного признака мала.
- Система помогает приоритизировать проверку, не принимает производственные решения автоматически. Структурированный JSON и граница инструкций не гарантируют защиту от prompt injection.

Подробные результаты: `docs/RESULTS.md`; подготовка к интервью: `docs/INTERVIEW.md` и `docs/PORTFOLIO.md`.
