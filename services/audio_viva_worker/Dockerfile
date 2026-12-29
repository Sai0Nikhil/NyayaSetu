FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY shared /shared
RUN pip install --no-cache-dir /shared \
    && pip install --no-cache-dir "faster-whisper>=1.1.0" "python-multipart>=0.0.12" "uvicorn[standard]>=0.32.0"

COPY services/audio_viva_worker/main.py /app/main.py

EXPOSE 8006
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8006"]
