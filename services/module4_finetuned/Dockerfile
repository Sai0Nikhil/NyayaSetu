FROM python:3.12-slim

WORKDIR /app

COPY shared /shared
RUN pip install --no-cache-dir /shared \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" \
    && pip install --no-cache-dir "tokenizers>=0.20.0,<1.0.0" "transformers>=4.51.0" "peft>=0.15.0" "accelerate>=1.0.0" "uvicorn[standard]>=0.32.0"

COPY services/module4_finetuned/main.py /app/main.py
COPY models/module4 /app/models/module4

EXPOSE 8005
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8005"]
