FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# pip bawaan python:3.11-slim (24.0) gagal membaca metadata index besar
# saat resolver berjalan; pin pip yang terverifikasi untuk build M24.
RUN python -m pip install --no-cache-dir --upgrade pip==26.3.1 \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
