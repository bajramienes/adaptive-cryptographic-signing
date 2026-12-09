FROM python:3.11-slim AS gateway
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN pip install --no-cache-dir cryptography==44.0.3
COPY gateway.py .
CMD ["python", "gateway.py"]

FROM gateway AS runner
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY run.py scheduling.py train.py ./
CMD ["python", "run.py"]
