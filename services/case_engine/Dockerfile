FROM python:3.12-slim

WORKDIR /app

COPY shared /shared
RUN pip install --no-cache-dir /shared fastapi==0.115.6 uvicorn==0.32.1 \
    numpy==2.1.3 fastembed==0.4.2 pymupdf==1.25.1 google-genai==1.2.0 httpx==0.28.1

COPY services/case_engine /app/services/case_engine
COPY data/cases /app/data/cases

ENV CASES_DATA_DIR=/app/data/cases
EXPOSE 8004
CMD ["uvicorn", "services.case_engine.main:app", "--host", "0.0.0.0", "--port", "8004"]
