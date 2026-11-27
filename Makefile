.PHONY: install test lint eval-retrieval eval-agent run api core qdrant

install:
	uv sync --extra local-embeddings

test:
	uv run pytest -q

lint:
	uv run ruff check src tests eval && uv run ruff format --check src tests eval

eval-retrieval:
	uv run python eval/run_eval.py retrieval

eval-agent:
	uv run python eval/run_eval.py agent -n 3

run:
	uv run bank-agent run duplicate

api:
	uv run uvicorn bank_agent.api:app --reload --port 8000

# Run the mock legacy core system as a separate service (then set CORE_BASE_URL=http://localhost:8100)
core:
	uv run python -m bank_agent.core_banking.serve

qdrant:
	docker compose up -d qdrant
