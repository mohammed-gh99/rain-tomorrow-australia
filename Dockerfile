FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/appuser

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements.txt

# Create a dedicated non-root runtime user.
RUN groupadd --gid 10001 appuser && \
    useradd \
        --uid 10001 \
        --gid appuser \
        --create-home \
        --home-dir /home/appuser \
        --shell /usr/sbin/nologin \
        --no-log-init \
        appuser

COPY predict.py .
COPY app/ ./app/
COPY models/model.bin models/
COPY models/preprocessor.joblib models/
COPY models/model.onnx models/

EXPOSE 8000

USER 10001:10001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
