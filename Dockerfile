FROM python:3.11-slim
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
RUN uv pip install --system ".[local-embeddings]"
ENV PYTHONUNBUFFERED=1
EXPOSE 8000 8100
