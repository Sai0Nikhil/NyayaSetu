FROM python:3.12-slim

WORKDIR /app

COPY shared /shared
RUN pip install --no-cache-dir /shared \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" \
    && pip install --no-cache-dir "tokenizers>=0.20.0,<1.0.0" "uvicorn[standard]>=0.32.0"

COPY services/module2_transformers/architectures.py /app/architectures.py
COPY services/module2_transformers/main.py /app/main.py
COPY data/module2/indian_legal_bpe.json /app/data/module2/indian_legal_bpe.json
COPY models/module2 /app/models/module2

EXPOSE 8003
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8003"]
