FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Create non-root application user
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup \
       --create-home appuser

# Copy application source
COPY --chown=appuser:appgroup app/ ./app/

# Copy database migrations
COPY --chown=appuser:appgroup alembic/ ./alembic/
COPY --chown=appuser:appgroup alembic.ini .

# Create persistent storage directories
RUN mkdir -p /app/data \
    /app/chroma_db \
    /app/app/uploads/pdfs \
    && chown -R appuser:appgroup /app

# Default container configuration
ENV DATABASE_URL=sqlite:////app/data/rag.db
ENV UPLOAD_DIR=/app/app/uploads/pdfs

# Run as non-root user
USER appuser

EXPOSE 8000

# Apply database migrations and start API
CMD ["sh", "-c", "python -m alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]