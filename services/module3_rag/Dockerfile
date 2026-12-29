FROM python:3.12-slim

WORKDIR /app

COPY shared /shared
RUN pip install --no-cache-dir /shared \
    && pip install --no-cache-dir \
        "chromadb>=1.0.0" \
        "fastembed>=0.5.0" \
        "rank-bm25>=0.2.2" \
        "beautifulsoup4>=4.12.0" \
        "pymupdf>=1.24.0" \
        "python-multipart>=0.0.12" \
        "uvicorn[standard]>=0.32.0"

COPY services/module3_rag/chunker.py /app/chunker.py
COPY services/module3_rag/corpus_loader.py /app/corpus_loader.py
COPY services/module3_rag/retriever.py /app/retriever.py
COPY services/module3_rag/verifier.py /app/verifier.py
COPY services/module3_rag/main.py /app/main.py
COPY data/corpus /app/data/corpus

EXPOSE 8004
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8004"]
