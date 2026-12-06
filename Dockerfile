FROM python:3.13-slim

WORKDIR /app

# Install uv for fast dependency installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy dependency files first for better layer caching
COPY pyproject.toml uv.lock ./

# Install production dependencies into the system environment
RUN uv sync --frozen --no-dev

# Copy application code and trained models
COPY src/ ./src/
COPY models/ ./models/

EXPOSE 8000

CMD ["uv", "run", "--no-dev", "uvicorn", "src.app.app:app", "--host", "0.0.0.0", "--port", "8000"]