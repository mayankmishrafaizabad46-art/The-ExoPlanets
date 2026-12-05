FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY src/ ./src/
COPY models/ ./models/
COPY results/ ./results/
COPY docs/ ./docs/
COPY data/processed/ ./data/processed/

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.web_server:app --host 0.0.0.0 --port ${PORT:-7860}"]
