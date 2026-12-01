# Docker + PostgreSQL (local integration check)

The Compose project `brewinsight-docker` uses a dedicated PostgreSQL 16 database and two Docker-managed named volumes. The Windows `artifacts/` directory and `.env` are not mounted or copied into the image. `data/raw/` is mounted read-only at `/input`. The database is not published to the host; the `brew` credentials are intentionally development-only. Streamlit binds to localhost port 8503 on the host. There is no automatic training on startup.

## Windows PowerShell, from the project directory

Keep a backup of your Windows artifacts. If this is a fresh checkout, create `data/raw/` and use the demo command instead of the real-data command.

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
docker compose config --quiet
docker compose build app
docker compose up -d --wait db
docker compose run --rm app python -m pytest -q
```

Initialize the Docker-only dataset explicitly (choose exactly one):

```powershell
docker compose run --rm app python -m brewinsight.pipeline --input /input/Reviews.csv --limit 10000
# OR for a fresh checkout without a downloaded dataset:
# docker compose run --rm app python -m brewinsight.pipeline --demo
```

The pipeline replaces the contents of the dedicated database and its generated artifacts. Stop the containerized app before rerunning this command. No Windows benchmark or annotation files are affected.

```powershell
docker compose exec db psql -U brew -d brew -c "SELECT COUNT(*) AS reviews, COUNT(DISTINCT product_id) AS products FROM reviews;"
docker compose exec db psql -U brew -d brew -c "SELECT label, COUNT(*) FROM reviews GROUP BY label ORDER BY label;"
docker compose up -d app
docker compose ps
```

Open http://localhost:8503 and check the Overview, SQL reports and classic model text classification. The pipeline generates SQL reports through the PostgreSQL connection; they are displayed from its generated CSVs. The app does not automatically copy prior Windows LLM benchmarks, connect to host Ollama or receive any cloud API credentials. Keep using the Windows app for those experiments. No LLM calls are needed for this check.

Stop containers without deleting volumes:

```powershell
docker compose down
```

Do not use `down -v` unless you intend to delete the Docker-only database and artifacts.
