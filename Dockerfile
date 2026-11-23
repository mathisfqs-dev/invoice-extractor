# Stage 1
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app/
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --no-dev
COPY ./app ./app

# Stage 2
FROM python:3.13-slim
RUN useradd --create-home appuser
WORKDIR /app/
COPY --from=builder /app/.venv /app/.venv 
COPY --from=builder /app/app /app/app

ENV PATH="/app/.venv/bin:$PATH"
USER appuser

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0"]
