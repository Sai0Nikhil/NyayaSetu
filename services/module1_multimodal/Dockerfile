FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY shared /shared
RUN pip install --no-cache-dir /shared \
    && pip install --no-cache-dir "motor>=3.6.0" "pymupdf>=1.24.0" "pillow>=11.0.0" "python-multipart>=0.0.12" "uvicorn[standard]>=0.32.0"

COPY services/module1_multimodal/citations.py /app/citations.py
COPY services/module1_multimodal/main.py /app/main.py

EXPOSE 8002
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]
