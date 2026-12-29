FROM python:3.12-slim

WORKDIR /app

COPY shared /shared
RUN pip install --no-cache-dir /shared \
    && pip install --no-cache-dir "pwdlib[argon2]>=0.2.1" "bcrypt>=4.2.0" "motor>=3.6.0" "uvicorn[standard]>=0.32.0"

COPY services/auth_service/main.py /app/main.py

EXPOSE 8001
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
