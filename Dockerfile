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

# Modul 27: itsdangerous di layer terpisah agar layer requirements.txt
# (torch/sentence-transformers) tetap kena cache saat rebuild.
RUN pip install --no-cache-dir --timeout 120 --retries 10 itsdangerous==2.2.0

# Modul 28: redis + rq di layer terpisah agar layer requirements.txt tetap kena cache.
RUN pip install --no-cache-dir --timeout 120 --retries 10 redis==5.0.8 rq==1.16.2

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
